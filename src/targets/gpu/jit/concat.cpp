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
#include <migraphx/gpu/compiler.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/compile_hip_code_object.hpp>
#include <migraphx/gpu/compile_hip.hpp>
#include <migraphx/gpu/compile_gen.hpp>
#include <migraphx/gpu/compile_pointwise.hpp>
#include <migraphx/algorithm.hpp>
#include <algorithm>
#include <cassert>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

using namespace migraphx::gpu::gen; // NOLINT

// NOLINTNEXTLINE
static const char* const concat_kernel = R"__migraphx__(
#include <migraphx/kernels/concat.hpp>
#include <migraphx/kernels/vectorize.hpp>
#include <migraphx/kernels/ops.hpp>
#include <args.hpp>

namespace migraphx {

${preamble}

extern "C" {

MIGRAPHX_GLOBAL void ${kernel}(${params}) 
{
    transform_args(make_tensors(), ${transformers})(${args})([](auto y, ${concat_params}, auto... xs) {
        concat::run<concat::${algo}, ${axis}>(${concat_args})(${post}, y, xs...);
    });
}

}

} // namespace migraphx

)__migraphx__";

struct concat_compiler : compiler<concat_compiler>
{
    std::vector<std::string> names() const { return {"fused_concat", "concat"}; }

    static std::size_t
    max_size(const std::vector<shape>& inputs, std::size_t ninputs, std::size_t axis)
    {
        // the first ninputs virtual inputs are the concat inputs; the output is last
        assert(ninputs > 0 and ninputs < inputs.size());
        return std::max_element(inputs.begin(),
                                inputs.begin() + ninputs,
                                by(std::less<>{}, [&](const shape& s) { return s.lens()[axis]; }))
            ->lens()[axis];
    }

    operation compile_op(context& ctx, const std::vector<shape>& inputs, const value& v) const
    {
        hip_compile_options options;
        options.inputs         = inputs;
        options.output         = inputs.back();
        auto concat_axis       = v.at("axis").to<std::size_t>();
        options.virtual_inputs = reduce_dims_axis(inputs, concat_axis);
        options.kernel_name    = v.get("kernel", "concat_kernel");
        auto axis              = find_fast_axis(options.virtual_inputs);
        auto op_names          = v.at("ops").to_vector<std::string>();
        auto args              = v.at("args");
        vectorize vec{};
        if(axis != concat_axis and v.get("vectorize", true))
            vec = vectorize::elements(ctx, axis, options.virtual_inputs);
        const auto& output = options.virtual_inputs.back();
        options.emplace_param("-Wno-float-equal");
        std::vector<std::string> concat_params;
        std::vector<std::string> concat_args;
        for(auto i : range(op_names.size()))
        {
            const auto& name = op_names[i];
            auto n           = args.at(name).to<std::size_t>();
            // Delimit name from index so e.g. pointwise1 at 112 and pointwise11 at 12 stay distinct
            auto prefix = to_c_id(name + "_" + std::to_string(i) + "_concat_x");
            transform(range(n), std::back_inserter(concat_params), [&](auto j) {
                return "auto " + prefix + std::to_string(j);
            });
            std::vector<std::string> pack_args = {"MIGRAPHX_LIFT(" + name + ")"};
            transform(range(n), std::back_inserter(pack_args), [&](auto j) {
                return prefix + std::to_string(j);
            });
            concat_args.push_back("pack(" + join_strings(pack_args, ", ") + ")");
        }
        auto ninputs             = concat_params.size();
        auto max_elements_per_op = max_size(options.virtual_inputs, ninputs, concat_axis);
        auto avg_elements_per_op = output.lens()[concat_axis] / op_names.size();
        std::size_t group        = 1;
        if(concat_axis > 0)
            group = tile::compute_factor(output.lens()[concat_axis - 1], 16);
        // block_tile stores a group * nops * max_size tile in LDS. The tile holds the input ops'
        // results, not the output, so it is sized by their element type (they differ when the
        // post op converts, e.g. float -> fp8). A concat without input ops stages its inputs
        // unchanged.
        auto stage_size = v.get("stage_size", inputs.front().type_size());
        auto tile_bytes = group * op_names.size() * max_elements_per_op * stage_size;
        std::string algo;
        if(concat_axis == axis and max_elements_per_op < 64 and
           max_elements_per_op == avg_elements_per_op and tile_bytes <= 65536)
        {
            auto nslices = output.elements() / output.lens()[concat_axis];
            // compute_factor returns a divisor of lens()[concat_axis - 1], so group divides nslices
            assert(nslices % group == 0);
            auto block_size = compute_block_size(ctx, max_elements_per_op * group, 256);
            algo            = "block_tile<" + std::to_string(group) + ">";
            options.set_launch_params(v, (nslices / group) * block_size, block_size);
        }
        else
        {
            algo                  = "simple";
            auto nelements_per_op = output.elements() / op_names.size();
            options.set_launch_params(v, compute_global_for(ctx, nelements_per_op / vec.size, 256));
        }

        // The arguments passed to make_tensors() are rotated so the output pointer comes first,
        // which saves the kernel a rotate_last over the whole pack and its quadratic
        // instantiations. make_tensors() pairs its i-th argument with make_tensor<i>, generated
        // from virtual_inputs[i], so virtual_inputs is rotated the same way to keep each pointer
        // with its own shape.
        std::rotate(options.virtual_inputs.rbegin(),
                    options.virtual_inputs.rbegin() + 1,
                    options.virtual_inputs.rend());
        std::vector<std::string> kernel_args = {"private_p" + std::to_string(inputs.size() - 1)};
        transform(range(inputs.size() - 1), std::back_inserter(kernel_args), [](auto i) {
            return "private_p" + std::to_string(i);
        });
        auto src = interpolate_string(concat_kernel,
                                      {{"kernel", options.kernel_name},
                                       {"params", enum_params(inputs.size(), "void * private_p")},
                                       {"args", join_strings(kernel_args, ",")},
                                       {"concat_params", join_strings(concat_params, ", ")},
                                       {"concat_args", join_strings(concat_args, ", ")},
                                       {"post", v.get("post", std::string{"op::id{}"})},
                                       {"transformers", make_transformer_args(vec)},
                                       {"preamble", v.get("preamble", std::string{})},
                                       {"algo", algo},
                                       {"axis", std::to_string(concat_axis)}});
        return compile_hip_code_object(ctx, src, options);
    }

    compiler_replace compile(context& ctx, instruction_ref ins, const operation& op) const
    {
        auto v = op.to_value();
        // A value of a type that cannot form a vector, such as an fp8 intermediate, inside one of
        // the fused modules rules out vectorizing the kernel
        if(not std::all_of(ins->module_inputs().begin(),
                           ins->module_inputs().end(),
                           [](const_module_ref mod) { return is_vectorizable_module(mod); }))
            v["vectorize"] = false;
        if(op.name() == "fused_concat")
        {
            std::unordered_map<std::string, std::string> mod_names_lookup;
            v["preamble"] = transform_accumulate(
                ins->module_inputs().begin(),
                ins->module_inputs().end(),
                std::string{},
                std::plus<>{},
                [&](module_ref mod) -> std::string {
                    auto [it, inserted] = mod_names_lookup.emplace(
                        mod->name(), "pointwise" + std::to_string(mod_names_lookup.size()));
                    if(not inserted)
                        return "";
                    return generate_pointwise(*mod, it->second) + "\n";
                });
            std::vector<std::string> mod_names;
            std::transform(ins->module_inputs().begin(),
                           ins->module_inputs().end() - 1,
                           std::back_inserter(mod_names),
                           [&](module_ref mod) { return mod_names_lookup.at(mod->name()); });
            v["ops"]            = mod_names;
            module_ref last_mod = ins->module_inputs().back();
            v["post"]           = "MIGRAPHX_LIFT(" + mod_names_lookup.at(last_mod->name()) + ")";
            std::unordered_map<std::string, std::size_t> mod_args;
            std::transform(ins->module_inputs().begin(),
                           ins->module_inputs().end() - 1,
                           std::inserter(mod_args, mod_args.end()),
                           [&](module_ref mod) {
                               const auto& name = mod_names_lookup.at(mod->name());
                               return std::make_pair(name, mod->get_parameter_names().size());
                           });
            v["args"] = mod_args;
            // The tile holds what the input ops produce, so it is sized by the widest of their
            // result types
            v["stage_size"] = transform_accumulate(
                ins->module_inputs().begin(),
                ins->module_inputs().end() - 1,
                std::size_t{0},
                [](std::size_t a, std::size_t b) { return std::max(a, b); },
                [](module_ref mod) { return mod->get_output_shapes().front().type_size(); });
            auto prefix_name = transform_accumulate(ins->module_inputs().begin(),
                                                    ins->module_inputs().end() - 1,
                                                    std::string{},
                                                    std::plus<>{},
                                                    [&](module_ref mod) -> std::string {
                                                        auto name = generate_name_from_ops(*mod);
                                                        if(name.empty())
                                                            return "";
                                                        return name + "_";
                                                    });
            v["kernel"]      = prefix_name + "concat_" +
                               generate_name_from_ops(*(ins->module_inputs().back())) + "_kernel";
        }
        else if(op.name() == "concat")
        {
            auto concat_inputs = ins->inputs().size() - 1;
            if(not ins->module_inputs().empty())
            {
                auto* pm      = ins->module_inputs().front();
                concat_inputs = ins->inputs().size() - pm->get_parameter_names().size();
                v["preamble"] = generate_pointwise(*pm, "post_concat");
                v["post"]     = "MIGRAPHX_LIFT(post_concat)";
                v["kernel"]   = "concat_" + generate_name_from_ops(*pm) + "_kernel";
            }
            std::vector<std::string> mod_names(concat_inputs, "op::id{}");
            v["ops"]                                              = mod_names;
            std::unordered_map<std::string, std::size_t> mod_args = {{"op::id{}", 1}};
            v["args"]                                             = mod_args;
        }
        return compile_op(ctx, to_shapes(ins->inputs()), v);
    }
};

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
