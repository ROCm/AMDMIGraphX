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
#include <migraphx/shape.hpp>
#include <migraphx/argument.hpp>
#include <migraphx/gpu/device/nary.hpp>
#include <migraphx/gpu/device/fixed_pad.hpp>
#include <migraphx/gpu/device/tensor.hpp>
#include <migraphx/gpu/device/types.hpp>
#include <migraphx/gpu/device/launch.hpp>
#include <migraphx/clamp.hpp>
#include <migraphx/float_equal.hpp>
#include <migraphx/functional.hpp>
#include <algorithm>
#include <cassert>
#include <iterator>
#include <type_traits>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {
namespace device {

static argument
fixed_pad_base_impl(hipStream_t stream, const argument& result, const argument& arg, float value)
{
    // visit_all accepts every type, unlike hip_visit_all
    visit_all(result, arg)([&](auto output_v, auto input_v) {
        using type     = typename decltype(output_v)::value_type;
        auto pad_value = device_cast(pad_clamp<type>(value));
        hip_visit_views(output_v, input_v)([&](auto output, auto input) {
            gs_launch(stream, result.get_shape().elements())([=](auto i) __device__ {
                auto input_bounds = input.get_shape().lens;
                auto idx          = output.get_shape().multi(i);

                bool in_bounds = sequence(idx.size(), [&](auto... js) {
                    return ((idx[js] < input_bounds[js]) and ...);
                });

                output[idx] = in_bounds ? input[idx] : pad_value;
            });
        });
    });
    return result;
}

static argument fixed_pad_standard_impl(hipStream_t stream,
                                        const argument& result,
                                        const argument& arg,
                                        float value)
{
    index_int nelements = result.get_shape().elements();
    index_int ielements = arg.get_shape().elements();
    hip_pointer_visit_all(result, arg)([&](auto output, auto input) {
        using type     = std::remove_pointer_t<decltype(output)>;
        auto pad_value = device_cast(pad_clamp<host_type<type>>(value));
        gs_launch(stream, nelements)(
            [=](auto i) __device__ { output[i] = (i < ielements) ? input[i] : pad_value; });
    });
    return result;
}

static bool can_use_standard_pad(const shape& output_shape, const shape& input_shape)
{
    if(not output_shape.standard() or not input_shape.standard())
        return false;

    const auto& input_lens  = input_shape.lens();
    const auto& output_lens = output_shape.lens();
    assert(input_lens.size() == output_lens.size());
    auto [input_mismatch, output_mismatch] =
        std::mismatch(input_lens.begin(), input_lens.end(), output_lens.begin(), output_lens.end());
    if(input_mismatch == input_lens.end())
        return true;
    if(*input_mismatch > *output_mismatch or
       not std::all_of(input_lens.begin(), input_mismatch, [](auto x) { return x == 1; }))
        return false;
    return std::equal(
        std::next(input_mismatch), input_lens.end(), std::next(output_mismatch), output_lens.end());
}

argument fixed_pad(hipStream_t stream, const argument& result, const argument& arg, float value)
{
    if(result.get_shape() == arg.get_shape())
        return arg;

    if(can_use_standard_pad(result.get_shape(), arg.get_shape()))
        return fixed_pad_standard_impl(stream, result, arg, value);
    return fixed_pad_base_impl(stream, result, arg, value);
}

} // namespace device
} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
