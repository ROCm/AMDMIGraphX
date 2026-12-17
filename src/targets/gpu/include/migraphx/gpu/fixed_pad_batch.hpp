/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
#ifndef MIGRAPHX_GUARD_GPU_FIXED_PAD_BATCH_HPP
#define MIGRAPHX_GUARD_GPU_FIXED_PAD_BATCH_HPP

#include <migraphx/argument.hpp>
#include <migraphx/reflect.hpp>
#include <migraphx/shape.hpp>
#include <numeric>
#include <string>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

struct context;

/// Several fixed_pads in one operator: the first half of the inputs are padded into the buffers in
/// the second half, and the result is a tuple. Inputs that already have the padded shape are
/// returned as they are, and the rest are padded in a single kernel launch where possible.
struct hip_fixed_pad_batch
{
    float value = 0.0f;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.value, "value"));
    }

    std::string name() const { return "gpu::fixed_pad_batch"; }
    shape compute_shape(std::vector<shape> inputs) const;
    argument compute(context& ctx, const shape&, const std::vector<argument>& args) const;
    std::vector<std::size_t> output_alias(const std::vector<shape>& shapes) const
    {
        std::vector<std::size_t> result(shapes.size());
        std::iota(result.begin(), result.end(), 0);
        return result;
    }
};

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif // MIGRAPHX_GUARD_GPU_FIXED_PAD_BATCH_HPP
