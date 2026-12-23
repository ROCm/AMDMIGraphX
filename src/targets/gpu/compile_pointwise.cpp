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
#include <migraphx/gpu/compile_pointwise.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/compile_gen.hpp>
#include <migraphx/gpu/compiler.hpp>
#include <migraphx/module.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/fp8_types.hpp>
#include <migraphx/ranges.hpp>
#include <algorithm>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

value pointwise_options(const_module_ref pm)
{
    auto pf            = gen::generate_pointwise(*pm, "inner_pointwise", true);
    std::string lambda = "MIGRAPHX_LIFT(inner_pointwise)";
    auto kernel_name   = gen::generate_name_from_ops(*pm, "kernel");
    // The fp8 and e8m0 classes cannot form vectors, so a value of one of them inside the kernel,
    // such as from a float -> e8m0 -> float round trip, rules out vectorizing it
    const auto fp8    = fp8_types{}.get();
    bool vectorizable = std::none_of(pm->begin(), pm->end(), [&](const instruction& ins) {
        auto t = ins.get_shape().type();
        return contains(fp8, t) or t == shape::fp8e8m0fnu_type;
    });
    return {
        {"lambda", lambda}, {"preamble", pf}, {"kernel", kernel_name}, {"vectorize", vectorizable}};
}

operation
compile_pointwise(context& ctx, const std::vector<migraphx::shape>& in_shapes, const_module_ref pm)
{
    return gpu::compile_op("pointwise", ctx, in_shapes, pointwise_options(pm));
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
