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
#include <migraphx/reduce_dims.hpp>
#include <migraphx/gpu/compiler.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/compile_hip_code_object.hpp>
#include <migraphx/gpu/compile_hip.hpp>
#include <migraphx/gpu/compile_gen.hpp>
#include <migraphx/gpu/compile_pointwise.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

using namespace migraphx::gpu::gen; // NOLINT

static const char* const pointwise_kernel = R"__migraphx__(
#include <migraphx/kernels/index.hpp>
#include <migraphx/kernels/pointwise.hpp>
#include <args.hpp>

namespace migraphx {

${preamble}

extern "C" {
MIGRAPHX_GLOBAL void ${kernel}(${params}) 
{
    auto idx = make_index();
    pointwise<${noutputs}, ${tiled}>(idx, ${transformers})(${lambda}, ${args});
}
    
}

} // namespace migraphx

)__migraphx__";

struct pointwise_compiler : compiler<pointwise_compiler>
{
    std::vector<std::string> names() const
    {
        return {"pointwise", "contiguous", "layout", "hip::copy"};
    }

    static std::size_t oversubscribe_if(bool b)
    {
        if(b)
            return 256;
        else
            return 1;
    }

    static bool use_cached_layout(const context& ctx, const std::vector<shape>& inputs)
    {
        const auto& x = inputs.front();
        // Cached reads slow down some gfx1201 layout copies below 4 MiB, depending on cache reuse.
        constexpr std::size_t min_cached_bytes = 4 * 1024 * 1024;
        return ctx.get_current_device().get_gfx_name() == "gfx1201" and x.packed() and
               x.type() == shape::float_type and x.bytes() >= min_cached_bytes and
               x.transposed() and inputs.back().standard() and x.strides().back() == 1 and
               x.lens().back() * x.type_size() == 64;
    }

    hip_src make_src(context& ctx, const std::vector<shape>& inputs, const value& v) const
    {
        hip_compile_options options;
        options.inputs         = flatten_tuple_shapes(inputs);
        options.output         = inputs.back();
        options.virtual_inputs = reduce_dims(normalize_permutation(options.inputs));
        if(v.get("layout", false) and use_cached_layout(ctx, options.virtual_inputs))
            options.emplace_param("-DMIGRAPHX_NONTEMPORAL_LOADS=0");
        options.emplace_param("-Wno-float-equal");
        auto axis           = find_fast_axis(options.virtual_inputs);
        auto vec = v.get("vectorize", true) ? vectorize::elements(ctx, axis, options.virtual_inputs)
                                            : vectorize{1, axis};
        options.kernel_name = v.get("kernel", "kernel");
        auto noutputs       = options.inputs.size() - inputs.size() + 1;
        auto t              = tile::elements(options.virtual_inputs, noutputs);
        // auto t = tile{};
        if(t.ntiles == 0)
            options.set_launch_params(
                v, compute_global_for(ctx, options.inputs.front().elements() / vec.size, 256));
        else
            options.set_launch_params(
                v, compute_global_for(ctx, t.ntiles * t.block_size, 256), t.block_size);
        auto src =
            interpolate_string(pointwise_kernel,
                               {{"kernel", options.kernel_name},
                                {"params", enum_params(options.inputs.size(), "void * private_p")},
                                {"args", enum_params(options.inputs.size(), "private_p")},
                                {"lambda", v.at("lambda").to<std::string>()},
                                {"transformers", make_transformer_args(t, vec)},
                                {"tiled", t.ntiles > 0 ? "true" : "false"},
                                {"noutputs", std::to_string(noutputs)},
                                {"preamble", v.get("preamble", std::string{})}});
        return {src, options};
    }

    operation compile_op(context& ctx, const std::vector<shape>& inputs, const value& v) const
    {
        return compile_hip_code_object(ctx, make_src(ctx, inputs, v));
    }

    static value make_value(instruction_ref ins, const operation& op)
    {
        if(contains({"layout", "contiguous", "hip::copy"}, op.name()))
        {
            return {{"lambda", "[](auto x) { return make_tuple(x); }"},
                    {"kernel", to_c_id(op.name()) + "_kernel"},
                    {"layout", op.name() == "layout"}};
        }
        assert(not ins->module_inputs().empty());
        return pointwise_options(ins->module_inputs().front());
    }

    compiler_replace compile(context& ctx, instruction_ref ins, const operation& op) const
    {
        return compile_op(ctx, to_shapes(ins->inputs()), make_value(ins, op));
    }

    std::string
    compile_key(context& ctx, instruction_ref ins, const operation& op, const value&) const
    {
        return hip_compile_key(ctx, make_src(ctx, to_shapes(ins->inputs()), make_value(ins, op)));
    }
};
} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
