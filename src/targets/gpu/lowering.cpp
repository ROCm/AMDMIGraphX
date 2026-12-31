/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2015-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */
#include <iterator>
#include <functional>
#include <algorithm>
#include <cstdint>
#include <limits>

#include <migraphx/manage_ptr.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/instruction_ref.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/program.hpp>
#include <migraphx/fp8_types.hpp>
#include <migraphx/sym.hpp>

#include <migraphx/op/common.hpp>
#include <migraphx/op/dot.hpp>
#include <migraphx/op/if_op.hpp>
#include <migraphx/op/quant_dot.hpp>
#include <migraphx/op/select_module.hpp>

#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/lowering.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <migraphx/gpu/gemm.hpp>
#include <migraphx/gpu/hip_gemm.hpp>
#include <migraphx/gpu/miopen.hpp>
#include <migraphx/gpu/rocblas.hpp>
#include <migraphx/gpu/hipblaslt.hpp>
#include <migraphx/gpu/compiler.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_SET_GEMM_PROVIDER)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_ENABLE_MIOPEN_POOLING)

struct miopen_apply
{
    module* mod              = nullptr;
    module_pass_manager* mpm = nullptr;
    const lowering* pass     = nullptr;
    std::unordered_map<std::string, std::function<instruction_ref(instruction_ref)>> apply_map{};
    instruction_ref last{};
    bool offload_copy = false;
    bool compute_fp32 = false;

    context& get_context() const
    {
        assert(pass != nullptr);
        assert(pass->ctx != nullptr);
        return *pass->ctx;
    }

    void check_shape(shape x, instruction_ref i)
    {
        assert(x == i->get_shape());
        (void)x;
        (void)i;
    }

    void init()
    {
        assert(mod != nullptr);
        assert(pass != nullptr);
#if MIGRAPHX_USE_ROCBLAS
        compute_fp32 = get_compute_fp32_flag();
#endif
        offload_copy = (mod == mpm->get_root_module()) ? pass->offload_copy : false;

        add_extend_op("fixed_pad");
        add_generic_op("contiguous");
        add_pooling_op();
#if MIGRAPHX_USE_MIOPEN
        add_convolution_op("convolution");
        add_convolution_op("convolution_backwards");
        add_convolution_op("quant_convolution");
        add_extend_op("lrn");
#endif
#if MIGRAPHX_USE_ROCBLAS or MIGRAPHX_USE_HIPBLASLT
        add_gemm_op<op::dot>("dot");
        add_gemm_op<op::quant_dot>("quant_dot");
#endif
        add_if_op();
        add_loop_op();
        add_neg_op();
        add_lrn_op();
        add_dyn_concat_op();
        add_nms_op();
        add_nonzero_op();
        add_convolution_backwards_op();
        add_select_module_op();
        add_select_module_index_op();
        add_concat_past_present_op();
        add_scan_slice_op();
        add_fill_op();
        add_dyn_slice_op();
        add_dynamic_allocate_op();
        add_dimensions_of_op();
        add_eval_expr_from_shape_op();
        add_dynamic_range_op();
    }

    void copy_params() const
    {
        if(not offload_copy)
            return;

        for(auto ins : iterator_for(*mod))
        {
            if(ins->name() != "@param")
                continue;

            // parameter no outputs, no need to insert copy to gpu
            if(ins->outputs().empty())
                continue;

            auto pos = std::next(ins);
            auto a   = insert_allocation(pos, ins->get_shape());
            auto c   = mod->insert_instruction(pos, make_op("hip::copy_to_gpu"), ins, a);
            mod->replace_instruction(ins, c);
        }

        // return instruction
        auto ret = std::prev(mod->end());
        if(ret->name() == "@return")
        {
            const auto& inputs = ret->inputs();

            // each input of ret need to be copied from gpu to host, and replace
            // output with copy output
            for(const auto& in : inputs)
            {
                auto p_output = mod->insert_instruction(ret, make_op("hip::copy_from_gpu"), in);
                instruction::replace_argument(ret, in, p_output);
            }
        }
        // else branch to handle legacy program without the return instruction
        else
        {
            auto output = mod->add_instruction(make_op("hip::copy_from_gpu"), ret);
            mod->add_return({output});
        }
    }

    void apply()
    {
        init();
        for(auto it = mod->begin(); it != mod->end(); it++)
        {
            auto s     = it->get_shape();
            auto attrs = it->get_operator().attributes();
            if(apply_map.count(it->name()) > 0)
            {
                check_shape(s, apply_map.at(it->name())(it));
            }
            else if(has_compiler_for(it->name()))
            {
                if(not s.dynamic() and s.type() != shape::tuple_type and s.elements() == 0)
                {
                    auto output = insert_allocation(it, s);
                    check_shape(s, mod->replace_instruction(it, output));
                    continue;
                }
                check_shape(s, insert_precompile_op(it));
                check_shape(s, insert_dynamic_code_object_op(it));
            }
            else if(attrs.contains("target"))
            {
                check_shape(s, insert_custom_op(it, attrs));
            }
            if(attrs.contains("prefill"))
            {
                insert_fill(it, attrs.at("prefill"));
            }
        }
        copy_params();
    }

    void insert_fill(instruction_ref ins, value v) const
    {
        auto aliases = instruction::get_output_alias(ins, true);
        if(aliases.size() == 1 and aliases.front() == ins)
            return;
        for(instruction_ref alloc : aliases)
        {
            auto fill = mod->insert_instruction(ins, make_op("hip::fill", {{"value", v}}), alloc);
            instruction::replace_argument(ins, alloc, fill);
        }
    }

    instruction_ref lower_to_host(instruction_ref ins) const
    {
        std::vector<instruction_ref> cpu_inputs;
        auto inputs = ins->inputs();
        if(inputs.empty())
            MIGRAPHX_THROW("gpu::lower_to_host: host fallback requires an output buffer input");
        auto output = inputs.back();
        std::transform(inputs.begin(), inputs.end(), std::back_inserter(cpu_inputs), [&](auto in) {
            return mod->insert_instruction(ins, make_op("hip::copy_from_gpu"), in);
        });
        auto cpu_out = mod->insert_instruction(ins, ins->get_operator(), cpu_inputs);
        auto gpu_out = mod->insert_instruction(ins, make_op("hip::copy_to_gpu"), cpu_out, output);
        return mod->replace_instruction(ins, gpu_out);
    }

    instruction_ref insert_custom_op(instruction_ref ins, const value& attrs) const
    {
        if(attrs.at("target") == "cpu")
            return lower_to_host(ins);
        return ins;
    }

    instruction_ref insert_precompile_op(instruction_ref ins) const
    {
        auto output                       = insert_allocation(ins, ins->get_shape());
        std::vector<instruction_ref> refs = ins->inputs();
        refs.push_back(output);

        return mod->replace_instruction(
            ins,
            make_op("gpu::precompile_op", {{"op", to_value(ins->get_operator())}}),
            refs,
            ins->module_inputs());
    }

    instruction_ref insert_dynamic_code_object_op(instruction_ref ins) const
    {
        assert(ins->get_operator().name() == "gpu::precompile_op");
        // some op returns a tuple shape e.g. TopK
        // A kernel bakes in the lengths of its inputs, so an op with a dynamic input is also
        // compiled at run time, whatever its output
        const auto& inputs = ins->inputs();
        if(not ins->get_shape().any_of_dynamic() and
           std::none_of(inputs.begin(), inputs.end(), [](instruction_ref in) {
               return in->get_shape().any_of_dynamic();
           }))
            return ins;

        return mod->replace_instruction(
            ins,
            make_op("gpu::dynamic_code_object_op", {{"pre_op", to_value(ins->get_operator())}}),
            ins->inputs(),
            ins->module_inputs());
    }

    instruction_ref insert_allocation(instruction_ref ins, const shape& s) const
    {
        return mod->insert_instruction(ins, make_op("allocate", {{"shape", to_value(s)}}));
    }

#if MIGRAPHX_USE_ROCBLAS or MIGRAPHX_USE_HIPBLASLT
    template <typename Op>
    void add_gemm_op(const std::string& name)
    {
        apply_map.emplace(name, [=](instruction_ref ins) {
            std::vector<instruction_ref> refs = ins->inputs();
            assert(refs.size() == 2);
            auto output = insert_allocation(ins, ins->get_shape());
            refs.push_back(output);

            bool has_fp8_inputs =
                std::any_of(ins->inputs().begin(), ins->inputs().end(), [](auto i_input) {
                    return contains(fp8_types{}.get(), i_input->get_shape().type());
                });

            // Check if user explicitly sets rocBLAS as GEMM provider, or
            // if the hardware cannot support hipblaslt, or
            // if the hardware is defaulted to use rocBLAS (such as gfx90).
            bool use_rocblas = (string_value_of(MIGRAPHX_SET_GEMM_PROVIDER{}) == "rocblas") or
                               not hipblaslt_supported() or gpu::gfx_default_rocblas();
            if(not has_fp8_inputs and use_rocblas)
            {
                return mod->replace_instruction(
                    ins, rocblas_gemm<Op>{Op{}, 1, 0, compute_fp32}, refs);
            }
            std::string op_name = "gpu::hip_gemm";
            if(contains(name, "quant_"))
            {
                op_name = "gpu::hip_quant_gemm";
            }
            operation gemm_op = make_op(op_name);
            return mod->replace_instruction(
                ins,
                make_op("gpu::hipblaslt_op", {{"op", to_value(gemm_op)}}),
                ins->inputs().at(0),
                ins->inputs().at(1),
                output);
        });
    }
#endif

#if MIGRAPHX_USE_MIOPEN
    void add_convolution_op(const std::string& name)
    {
        apply_map.emplace(name, [=](instruction_ref ins) {
            operation conv = make_op("gpu::" + name, {{"op", ins->get_operator().to_value()}});
            auto output    = insert_allocation(ins, ins->get_shape());

            return mod->replace_instruction(ins,
                                            make_op("gpu::miopen_op", {{"op", to_value(conv)}}),
                                            ins->inputs().at(0),
                                            ins->inputs().at(1),
                                            output);
        });
    }
#endif
    // add_generic_op just constructs the operator with no fields whereas add_extend_op copies over
    // the fields Since it doesn't have fields its default constructed

    void add_generic_op(const std::string& name) { add_generic_op(name, "gpu::" + name); }

    void add_generic_op(const std::string& op_name, const std::string& gpu_name)
    {
        apply_map.emplace(op_name, [=](instruction_ref ins) {
            auto output                       = insert_allocation(ins, ins->get_shape());
            std::vector<instruction_ref> refs = ins->inputs();
            refs.push_back(output);

            return mod->replace_instruction(ins, make_op(gpu_name), refs);
        });
    }

    void add_extend_op(const std::string& name) { add_extend_op(name, "gpu::" + name); }

    void add_extend_op(const std::string& op_name, const std::string& gpu_name)
    {
        apply_map.emplace(op_name, [=](instruction_ref ins) {
            auto&& op                         = ins->get_operator();
            auto output                       = insert_allocation(ins, ins->get_shape());
            std::vector<instruction_ref> refs = ins->inputs();
            refs.push_back(output);

            return mod->replace_instruction(ins, make_op(gpu_name, op.to_value()), refs);
        });
    }

    static bool use_miopen_pooling(instruction_ref ins)
    {
        if(not enabled(MIGRAPHX_ENABLE_MIOPEN_POOLING{}))
            return false;
        if(not contains({shape::float_type, shape::half_type}, ins->get_shape().type()))
            return false;
        if(ins->get_shape().dynamic())
            return false;
        auto&& op   = ins->get_operator();
        auto op_val = op.to_value();
        auto mode   = op_val.at("mode").to<op::pooling_mode>();
        if(op_val.at("count_include_pad").to<bool>() and mode == op::pooling_mode::average)
            return false;
        if(mode == op::pooling_mode::lpnorm)
            return false;
        auto op_padding = op_val.at("padding").to_vector<size_t>();
        auto kdims      = ins->get_shape().lens().size() - 2;
        return std::equal(op_padding.begin(),
                          op_padding.begin() + kdims,
                          op_padding.begin() + kdims,
                          op_padding.end());
    }

    void add_pooling_op()
    {
        apply_map.emplace("pooling", [=](instruction_ref ins) {
            if(not use_miopen_pooling(ins))
            {
                auto preop = insert_precompile_op(ins);
                return insert_dynamic_code_object_op(preop);
            }
#if MIGRAPHX_USE_MIOPEN
            auto output                       = insert_allocation(ins, ins->get_shape());
            std::vector<instruction_ref> refs = ins->inputs();
            auto&& op                         = ins->get_operator();
            refs.push_back(output);
            return mod->replace_instruction(ins, make_op("gpu::pooling", op.to_value()), refs);
#else
            auto preop = insert_precompile_op(ins);
            return insert_dynamic_code_object_op(preop);
#endif
        });
    }

    // use 0 - input to represent neg
    void add_neg_op()
    {
        apply_map.emplace("neg", [=](instruction_ref ins) {
            auto s = ins->get_shape();
            std::vector<float> zeros(s.elements(), 0.0f);
            auto l0     = mod->add_literal(literal(s, zeros));
            auto output = insert_allocation(ins, s);
            return mod->replace_instruction(
                ins, make_op("gpu::sub"), l0, ins->inputs().front(), output);
        });
    }

    // hip::load_scalar allocates its pinned host buffer once in finalize() instead of on every
    // eval like hip::copy_from_gpu, but only supports static inputs that occupy a single element
    instruction_ref insert_host_scalar(instruction_ref ins, instruction_ref input) const
    {
        const auto& s = input->get_shape();
        if(s.dynamic() or s.element_space() != 1)
            return mod->insert_instruction(ins, make_op("hip::copy_from_gpu"), input);
        return mod->insert_instruction(ins, make_op("hip::load_scalar"), input);
    }

    // add input and output argument for the if operator
    void add_if_op()
    {
        apply_map.emplace("if", [=](instruction_ref ins) {
            std::vector<instruction_ref> inputs = ins->inputs();
            inputs.front()                      = insert_host_scalar(ins, inputs.front());
            return mod->replace_instruction(ins, ins->get_operator(), inputs, ins->module_inputs());
        });
    }

    // replace the loop operator with gpu_loop operator
    void add_loop_op()
    {
        apply_map.emplace("loop", [=](instruction_ref ins) {
            std::vector<instruction_ref> inputs = ins->inputs();
            inputs.at(0)                        = insert_host_scalar(ins, inputs.at(0));
            inputs.at(1)                        = insert_host_scalar(ins, inputs.at(1));
            auto copy_inputs = inputs;
            std::transform(copy_inputs.begin(),
                           copy_inputs.end(),
                           std::back_inserter(inputs),
                           [&](auto in) { return insert_allocation(ins, in->get_shape()); });

            auto mod_args = ins->module_inputs();
            auto output   = insert_allocation(ins, ins->get_shape());

            const auto* sub_mod = mod_args.front();
            auto cond_out       = insert_allocation(ins, sub_mod->get_output_shapes().front());

            // add cond and mod outputs to the argument list
            inputs.push_back(cond_out);
            inputs.push_back(output);

            return mod->replace_instruction(
                ins, make_op("gpu::loop", ins->get_operator().to_value()), inputs, mod_args);
        });
    }

    void add_dyn_concat_op()
    {
        apply_map.emplace("dyn_concat", [=](instruction_ref ins) {
            auto inputs = ins->inputs();
            if(all_of(range(inputs.begin() + 1, inputs.end()),
                      [](instruction_ref input) { return input->get_shape().has_fixed_strides(); }))
                return insert_precompile_op(ins);
            inputs.push_back(insert_allocation(ins, ins->get_shape()));
            return mod->replace_instruction(
                ins, make_op("gpu::dyn_concat", ins->get_operator().to_value()), inputs);
        });
    }

    // Lowers `nonmaxsuppression` to the gpu::nms_sort -> nms_filter ->
    // nms_compact pipeline, or to a host ref-op fallback when the input shape
    // is dynamic or exceeds a kernel limit.
    void add_nms_op()
    {
        apply_map.emplace("nonmaxsuppression", [=](instruction_ref ins) {
            const auto& boxes_s  = ins->inputs()[0]->get_shape();
            const auto& scores_s = ins->inputs()[1]->get_shape();
            if(boxes_s.dynamic() or scores_s.dynamic())
                return lower_tuple_op_to_ref(ins);
            const auto num_boxes = boxes_s.lens().at(1);
            const auto num_bc    = boxes_s.lens().at(0) * scores_s.lens().at(1);
            // Route to ref (CPU) when:
            // - num_boxes < 2: Single box or no boxes, no sort or IoU comparison needed.
            // - num_bc > 8192: shared-memory limit on the compact kernel.
            if(num_boxes < 2 or num_bc == 0 or num_bc > 8192)
                return lower_tuple_op_to_ref(ins);

            constexpr std::size_t mask_bits = std::numeric_limits<std::uint32_t>::digits;
            const auto col_blocks           = num_boxes / mask_bits + (num_boxes % mask_bits != 0);
            constexpr auto max_kernel_elements = std::numeric_limits<std::uint32_t>::max();
            // GPU tensor views use 32-bit element indices. Check the rectangular mask without
            // overflowing the host-side size calculation.
            if(num_boxes > max_kernel_elements / col_blocks or
               num_bc > max_kernel_elements / (num_boxes * col_blocks))
                return lower_tuple_op_to_ref(ins);
            return lower_nms_to_gpu_pipeline(ins);
        });
    }

    // The nonzero kernel bakes the input lengths into its code object, so a dynamic input has to
    // run on the host.
    void add_nonzero_op()
    {
        apply_map.emplace("nonzero", [=](instruction_ref ins) {
            if(ins->inputs().front()->get_shape().dynamic())
                return lower_tuple_op_to_ref(ins);
            // An apply_map entry shadows apply()'s has_compiler_for branch, so the precompile_op
            // has to be inserted here. That branch also calls insert_dynamic_code_object_op,
            // which is a no-op here since the output sub-shapes are always static.
            return insert_precompile_op(ins);
        });
    }

    // Static GPU pipeline. Each gpu::nms_* is wrapped in precompile_op inline
    // because the main lowering loop walks forward and would skip them.
    instruction_ref lower_nms_to_gpu_pipeline(instruction_ref ins) const
    {
        auto inputs            = ins->inputs();
        const auto& boxes_s    = inputs[0]->get_shape();
        const auto& scores_s   = inputs[1]->get_shape();
        const auto num_batches = boxes_s.lens()[0];
        const auto num_boxes   = boxes_s.lens()[1];
        const auto num_classes = scores_s.lens()[1];
        assert(num_boxes > 0);

        // Fill in missing optional scalar inputs with default literals.
        const shape default_max_s{shape::int64_type, {1}};
        const shape default_iou_s{shape::float_type, {1}};
        const shape default_thr_s{shape::float_type, {1}};
        if(inputs.size() < 3)
            inputs.push_back(mod->insert_literal(ins, literal{default_max_s, {std::int64_t{0}}}));
        if(inputs.size() < 4)
            inputs.push_back(mod->insert_literal(ins, literal{default_iou_s, {0.0f}}));
        if(inputs.size() < 5)
            inputs.push_back(mod->insert_literal(ins, literal{default_thr_s, {0.0f}}));

        bool center_point_box = ins->get_operator().to_value().at("center_point_box").to<bool>();

        // Scratch mask; replace_allocate later turns it into hip::allocate.
        constexpr std::size_t mask_bits = std::numeric_limits<std::uint32_t>::digits;
        const auto col_blocks =
            num_boxes / mask_bits + static_cast<std::size_t>(num_boxes % mask_bits != 0);
        shape mask_shape{shape::uint32_type, {num_batches * num_classes, num_boxes * col_blocks}};
        auto mask_alloc = insert_allocation(ins, mask_shape);

        auto sorted = mod->insert_instruction(
            ins,
            make_op("gpu::nms_sort", {{"center_point_box", center_point_box}}),
            inputs[0],
            inputs[1]);
        sorted = insert_precompile_op(sorted);

        auto filter = mod->insert_instruction(ins,
                                              make_op("gpu::nms_filter",
                                                      {{"num_batches", num_batches},
                                                       {"num_classes", num_classes},
                                                       {"num_boxes", num_boxes}}),
                                              sorted,
                                              inputs[2],
                                              inputs[3],
                                              inputs[4],
                                              mask_alloc);
        filter      = insert_precompile_op(filter);

        auto raw_output =
            mod->insert_instruction(ins, make_op("get_tuple_elem", {{"index", 0}}), filter);
        auto bc_counts =
            mod->insert_instruction(ins, make_op("get_tuple_elem", {{"index", 1}}), filter);

        auto compact =
            mod->insert_instruction(ins, make_op("gpu::nms_compact"), bc_counts, raw_output);
        compact = insert_precompile_op(compact);
        insert_fill(compact, 0);

        return mod->replace_instruction(ins, compact);
    }

    // Host fallback for a tuple-returning op the GPU kernels can't take. copy_to_gpu is not
    // tuple-aware, so the tuple is split host-side and each get_tuple_elem consumer is repointed
    // at the copied sub-buffer.
    instruction_ref lower_tuple_op_to_ref(instruction_ref ins) const
    {
        auto inputs = ins->inputs();
        std::vector<instruction_ref> cpu_inputs;
        cpu_inputs.reserve(inputs.size());
        std::transform(inputs.begin(), inputs.end(), std::back_inserter(cpu_inputs), [&](auto in) {
            return mod->insert_instruction(ins, make_op("hip::copy_from_gpu"), in);
        });

        auto cpu_out = mod->insert_instruction(ins, ins->get_operator(), cpu_inputs);

        const auto& sub_shapes = ins->get_shape().sub_shapes();
        std::vector<instruction_ref> gpu_subs;
        gpu_subs.reserve(sub_shapes.size());
        for(std::size_t i = 0; i < sub_shapes.size(); ++i)
        {
            auto cpu_sub =
                mod->insert_instruction(ins, make_op("get_tuple_elem", {{"index", i}}), cpu_out);
            auto gpu_alloc = insert_allocation(ins, sub_shapes[i]);
            gpu_subs.push_back(
                mod->insert_instruction(ins, make_op("hip::copy_to_gpu"), cpu_sub, gpu_alloc));
        }

        // TODO: this needs cleanup
        // Snapshot since we mutate the graph below.
        auto consumers = ins->outputs();
        for(auto consumer : consumers)
        {
            if(consumer->name() != "get_tuple_elem")
                MIGRAPHX_THROW("gpu::lower_tuple_op_to_ref: the host fallback expects only "
                               "get_tuple_elem consumers of " +
                               ins->name() + "; got: " + consumer->name());
            auto idx = consumer->get_operator().to_value().at("index").to<std::size_t>();
            assert(idx < gpu_subs.size());
            mod->replace_instruction(consumer, gpu_subs[idx]);
        }

        // Leave `ins` for dead_code_elimination; return it so the apply-loop
        // tuple-shape check passes.
        return ins;
    }

    void add_lrn_op()
    {
        apply_map.emplace("lrn", [=](instruction_ref ins) {
            auto s      = ins->get_shape();
            auto output = insert_allocation(ins, s);
            std::vector<instruction_ref> cpu_inputs;
            auto inputs = ins->inputs();
            std::transform(
                inputs.begin(), inputs.end(), std::back_inserter(cpu_inputs), [&](auto in) {
                    return mod->insert_instruction(ins, make_op("hip::copy_from_gpu"), in);
                });
            auto cpu_out = mod->insert_instruction(ins, ins->get_operator(), cpu_inputs);
            auto gpu_out =
                mod->insert_instruction(ins, make_op("hip::copy_to_gpu"), cpu_out, output);
            return mod->replace_instruction(ins, gpu_out);
        });
    }

    void add_convolution_backwards_op()
    {
        apply_map.emplace("convolution_backwards", [=](instruction_ref ins) {
            auto s      = ins->get_shape();
            auto output = insert_allocation(ins, s);
            std::vector<instruction_ref> cpu_inputs;
            auto inputs = ins->inputs();
            std::transform(
                inputs.begin(), inputs.end(), std::back_inserter(cpu_inputs), [&](auto in) {
                    return mod->insert_instruction(ins, make_op("hip::copy_from_gpu"), in);
                });
            auto cpu_out = mod->insert_instruction(ins, ins->get_operator(), cpu_inputs);
            auto gpu_out =
                mod->insert_instruction(ins, make_op("hip::copy_to_gpu"), cpu_out, output);
            return mod->replace_instruction(ins, gpu_out);
        });
    }

    // Adds one allocation per submodule output; a dynamic output is allocated at its maximum
    // extent.
    void add_select_module_op()
    {
        apply_map.emplace("select_module", [=](instruction_ref ins) {
            const auto& sub_shapes = ins->get_shape().sub_shapes();
            std::vector<instruction_ref> outputs;
            std::transform(sub_shapes.begin(),
                           sub_shapes.end(),
                           std::back_inserter(outputs),
                           [&](const shape& s) {
                               return insert_allocation(
                                   ins, s.dynamic() ? shape{s.type(), s.max_lens()} : s);
                           });

            std::vector<instruction_ref> inputs = ins->inputs();
            const auto shapes                   = to_shapes(inputs);
            auto sm                             = any_cast<op::select_module>(ins->get_operator());
            for(const_module_ref sub : ins->module_inputs())
            {
                auto names = sm.get_input_parameter_names(sub);
                if(names.size() != inputs.size() or
                   not op::select_module::accepts_inputs(sub, names, shapes))
                    continue;
                std::transform(inputs.begin(),
                               inputs.end(),
                               names.begin(),
                               inputs.begin(),
                               [&](auto input, const auto& name) {
                                   auto expected      = sub->get_parameter_shape(name);
                                   const auto& actual = input->get_shape();
                                   if(expected.dynamic() or actual.dynamic() or
                                      op::select_module::compatible_input_shape(actual, expected))
                                       return input;
                                   auto copy =
                                       expected.standard() ? "gpu::contiguous" : "hip::copy";
                                   return mod->insert_instruction(
                                       ins, make_op(copy), input, insert_allocation(ins, expected));
                               });
            }
            inputs.insert(inputs.end(), outputs.begin(), outputs.end());
            return mod->replace_instruction(ins, ins->get_operator(), inputs, ins->module_inputs());
        });
    }

    /**
     * Adds an output allocation like select_module. The index is read on the host,
     * so the device scalar is copied back with hip::load_scalar before the select.
     */
    void add_select_module_index_op()
    {
        apply_map.emplace("select_module_index", [=](instruction_ref ins) {
            std::vector<instruction_ref> inputs = ins->inputs();
            inputs.front() =
                mod->insert_instruction(ins, make_op("hip::load_scalar"), inputs.front());
            auto s      = ins->get_shape();
            auto output = insert_allocation(ins, s);
            inputs.push_back(output);
            return mod->replace_instruction(ins, ins->get_operator(), inputs, ins->module_inputs());
        });
    }

    void add_concat_past_present_op()
    {
        apply_map.emplace("concat_past_present", [=](instruction_ref ins) {
            return mod->replace_instruction(ins,
                                            make_op("gpu::precompile_op",
                                                    {{"op", to_value(ins->get_operator())},
                                                     {"output_shape", to_value(ins->get_shape())}}),
                                            ins->inputs());
        });
    }

    void add_scan_slice_op()
    {
        apply_map.emplace("scan_slice", [=](instruction_ref ins) {
            auto inputs  = ins->inputs();
            auto cpu_idx = mod->insert_instruction(ins, make_op("hip::copy_from_gpu"), inputs[1]);
            inputs[1]    = cpu_idx;
            return mod->replace_instruction(
                ins, mod->insert_instruction(ins, ins->get_operator(), inputs));
        });
    }

    void add_fill_op()
    {
        apply_map.emplace("fill", [=](instruction_ref ins) {
            return mod->replace_instruction(ins,
                                            make_op("gpu::precompile_op",
                                                    {{"op", to_value(ins->get_operator())},
                                                     {"output_shape", to_value(ins->get_shape())}}),
                                            ins->inputs());
        });
    }

    // An allocate with dims that are only known at run time gets a buffer of the maximum size of
    // its shape, which is planned like any other, and a view of it with the dims. The ops that
    // read the shape of the buffer then see the dims and not the symbolic shape. An allocate with
    // only a buffer type has no maximum size and is left as it is.
    void add_dynamic_allocate_op()
    {
        apply_map.emplace("allocate", [=](instruction_ref ins) {
            const auto& s = ins->get_shape();
            if(ins->inputs().size() != 1 or not s.any_of_dynamic() or
               ins->get_operator().to_value().at("shape").is_null())
                return ins;
            auto buffer = insert_allocation(ins, shape{s.type(), s.max_lens()});
            auto dims =
                mod->insert_instruction(ins, make_op("hip::copy_from_gpu"), ins->inputs().front());
            return mod->replace_instruction(
                ins, make_op("hip::view_dims", {{"shape", to_value(s)}}), buffer, dims);
        });
    }

    void add_dyn_slice_op()
    {
        auto lower_runtime_bounds = [=](instruction_ref ins) {
            auto inputs = ins->inputs();
            if(inputs.size() > 1)
            {
                // The data input stays on GPU since slice and broadcast_with_dims create an aliased
                // view into it. Copy only the runtime metadata inputs.
                for(std::size_t i = 1; i < inputs.size(); ++i)
                {
                    inputs[i] =
                        mod->insert_instruction(ins, make_op("hip::copy_from_gpu"), inputs[i]);
                }
                return mod->replace_instruction(
                    ins, mod->insert_instruction(ins, ins->get_operator(), inputs));
            }
            return ins;
        };
        apply_map.emplace("slice", lower_runtime_bounds);
        apply_map.emplace("dyn_slice", lower_runtime_bounds);
        // The dims of broadcast_with_dims are run-time metadata as well, read on the host
        apply_map.emplace("broadcast_with_dims", lower_runtime_bounds);
    }

    // Get the argument's shape dimensions on host and then copy to gpu
    void add_dimensions_of_op()
    {
        apply_map.emplace("dimensions_of", [=](instruction_ref ins) {
            auto output   = insert_allocation(ins, ins->get_shape());
            auto host_out = mod->insert_instruction(ins, ins->get_operator(), ins->inputs());
            auto gpu_out =
                mod->insert_instruction(ins, make_op("hip::copy_to_gpu"), host_out, output);
            return mod->replace_instruction(ins, gpu_out);
        });
    }

    // dynamic_range has no GPU kernel, so it runs on the host from its inputs copied back from
    // the GPU. A bounded length allocates the output for its bound, outside of the operator, and
    // the result is copied into it. An unbounded length cannot be allocated, so it is left as is.
    void add_dynamic_range_op()
    {
        apply_map.emplace("dynamic_range", [=](instruction_ref ins) {
            if(not ins->get_shape().symbolic())
                return ins;
            auto output = insert_allocation(ins, ins->get_shape());
            std::vector<instruction_ref> cpu_inputs;
            std::transform(ins->inputs().begin(),
                           ins->inputs().end(),
                           std::back_inserter(cpu_inputs),
                           [&](auto in) {
                               return mod->insert_instruction(
                                   ins, make_op("hip::copy_from_gpu"), in);
                           });
            cpu_inputs.front() =
                mod->insert_instruction(ins, make_op("hip::sync_stream"), cpu_inputs);
            auto host_out = mod->insert_instruction(ins, ins->get_operator(), cpu_inputs);
            auto gpu_out =
                mod->insert_instruction(ins, make_op("hip::copy_to_gpu"), host_out, output);
            return mod->replace_instruction(ins, gpu_out);
        });
    }

    void add_eval_expr_from_shape_op()
    {
        apply_map.emplace("eval_expr_from_shape", [=](instruction_ref ins) {
            auto output   = insert_allocation(ins, ins->get_shape());
            auto host_out = mod->insert_instruction(ins, ins->get_operator(), ins->inputs());
            auto gpu_out =
                mod->insert_instruction(ins, make_op("hip::copy_to_gpu"), host_out, output);
            return mod->replace_instruction(ins, gpu_out);
        });
    }
};

void lowering::apply(module_pass_manager& mpm) const
{
    miopen_apply{&mpm.get_module(), &mpm, this}.apply();
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
