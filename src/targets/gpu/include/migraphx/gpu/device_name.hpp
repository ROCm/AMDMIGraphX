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
#ifndef MIGRAPHX_GUARD_GPU_DEVICE_NAME_HPP
#define MIGRAPHX_GUARD_GPU_DEVICE_NAME_HPP

#include <migraphx/gpu/config.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/stringutils.hpp>
#include <cstddef>
#include <set>
#include <string>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

struct context;

MIGRAPHX_GPU_EXPORT std::string get_device_name();

MIGRAPHX_GPU_EXPORT std::string get_gfx_name(const std::string& device_name);

/// The major architecture number: 9 for gfx90a and gfx942, 11 for gfx1151, 12 for gfx1201.
/// A '-' suffix does not change the generation: gfx1250-strict is 12, like gfx1250.
/// Returns 0 when the name is not a gfx architecture.
MIGRAPHX_GPU_EXPORT std::size_t get_gfx_generation(const std::string& device_name);

MIGRAPHX_GPU_EXPORT int get_device_id();

// The direct convolution kernel relies on out-of-range buffer loads returning zero.
inline bool supports_direct_conv_buffer_loads(const std::string& gfx_name)
{
    return contains({"gfx1100", "gfx1151"}, gfx_name) or starts_with(gfx_name, "gfx12");
}

MIGRAPHX_GPU_EXPORT bool gfx_has_fp8fnuz_intrinsics();
MIGRAPHX_GPU_EXPORT bool gfx_has_fp8fnuz_intrinsics(const context& ctx);

MIGRAPHX_GPU_EXPORT bool gfx_has_fp8ocp_intrinsics();
MIGRAPHX_GPU_EXPORT bool gfx_has_fp8ocp_intrinsics(const context& ctx);

MIGRAPHX_GPU_EXPORT bool gfx_has_bf16_intrinsics();
MIGRAPHX_GPU_EXPORT bool gfx_has_bf16_intrinsics(const context& ctx);

MIGRAPHX_GPU_EXPORT bool gfx_has_mx_intrinsics();
MIGRAPHX_GPU_EXPORT bool gfx_has_mx_intrinsics(const context& ctx);

MIGRAPHX_GPU_EXPORT bool gfx_needs_k_packed_fp4(const context& ctx);
MIGRAPHX_GPU_EXPORT std::set<std::size_t> gfx_mx_block_sizes(const context& ctx);

MIGRAPHX_GPU_EXPORT bool gfx_has_mx_fp8_and_e4m3(const context& ctx);

MIGRAPHX_GPU_EXPORT bool gfx_has_fp8fnuz_support();

MIGRAPHX_GPU_EXPORT bool gfx_default_rocblas();
MIGRAPHX_GPU_EXPORT bool gfx_default_rocblas(const context& ctx);

MIGRAPHX_GPU_EXPORT bool hipblaslt_supported();
MIGRAPHX_GPU_EXPORT bool hipblaslt_supported(const context& ctx);

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
#endif // MIGRAPHX_GUARD_GPU_DEVICE_NAME_HPP
