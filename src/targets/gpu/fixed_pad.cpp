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
#include <migraphx/gpu/fixed_pad.hpp>
#include <migraphx/gpu/fixed_pad_batch.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/device/fixed_pad.hpp>
#include <migraphx/float_equal.hpp>
#include <migraphx/errors.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

shape hip_fixed_pad::compute_shape(std::vector<shape> inputs) const
{
    inputs.pop_back();
    check_shapes{inputs, *this, true}.has(1);
    return op.compute_shape(inputs);
}

argument hip_fixed_pad::compute(context& ctx, const shape&, const std::vector<argument>& args) const
{
    return device::fixed_pad(ctx.get_stream().get(), args.back(), args.front(), op.value);
}

shape hip_fixed_pad_batch::compute_shape(std::vector<shape> inputs) const
{
    if(inputs.empty() or inputs.size() % 2 != 0)
        MIGRAPHX_THROW("FIXED_PAD_BATCH: expects an input and a buffer for each pad");
    auto n = inputs.size() / 2;
    std::vector<shape> outputs;
    outputs.reserve(n);
    for(std::size_t i = 0; i < n; i++)
        outputs.push_back(
            hip_fixed_pad{op::fixed_pad{value}}.compute_shape({inputs[i], inputs[n + i]}));
    return shape{outputs};
}

argument
hip_fixed_pad_batch::compute(context& ctx, const shape&, const std::vector<argument>& args) const
{
    auto stream = ctx.get_stream().get();
    auto n      = args.size() / 2;
    std::vector<argument> results;
    results.reserve(n);
    std::vector<std::pair<argument, argument>> pads;
    for(std::size_t i = 0; i < n; i++)
    {
        const auto& arg    = args[i];
        const auto& result = args[n + i];
        if(arg.get_shape() == result.get_shape())
        {
            results.push_back(arg);
        }
        else if(float_equal(value, 0.0f) and
                device::fixed_pad_is_prefix_copy(result.get_shape(), arg.get_shape()))
        {
            pads.emplace_back(result, arg);
            results.push_back(result);
        }
        else
        {
            results.push_back(device::fixed_pad(stream, result, arg, value));
        }
    }
    if(not pads.empty())
        device::fixed_pad_zero_batch(stream, pads);
    return argument{results};
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
