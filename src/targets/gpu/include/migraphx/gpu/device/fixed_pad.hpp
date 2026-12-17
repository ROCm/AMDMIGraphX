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
#ifndef MIGRAPHX_GUARD_RTGLIB_DEVICE_FIXED_PAD_HPP
#define MIGRAPHX_GUARD_RTGLIB_DEVICE_FIXED_PAD_HPP

#include <migraphx/argument.hpp>
#include <utility>
#include <vector>
#include <migraphx/gpu/device/config.hpp>
#include <hip/hip_runtime_api.h>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {
namespace device {

argument MIGRAPHX_DEVICE_EXPORT fixed_pad(hipStream_t stream,
                                          const argument& result,
                                          const argument& arg,
                                          float value);

/// Whether padding arg into result is a copy of arg's bytes followed by padding at the end, which
/// fixed_pad_zero_batch can do.
bool MIGRAPHX_DEVICE_EXPORT fixed_pad_is_prefix_copy(const shape& result, const shape& arg);

/// Pad each arg into its result with zeros, for (result, arg) pairs that satisfy
/// fixed_pad_is_prefix_copy, in as few kernel launches as possible.
void MIGRAPHX_DEVICE_EXPORT
fixed_pad_zero_batch(hipStream_t stream, const std::vector<std::pair<argument, argument>>& pads);

} // namespace device
} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
