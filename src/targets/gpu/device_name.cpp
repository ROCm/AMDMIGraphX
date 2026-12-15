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
#include <migraphx/charconv.hpp>
#include <migraphx/env.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/rocblas.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/rank.hpp>
#include <migraphx/stringutils.hpp>
#include <hip/hip_runtime_api.h>

#include <iostream>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_SET_GEMM_PROVIDER)

std::string get_gfx_name(const std::string& device_name)
{
    return trim(split_string(device_name, ':').front());
}

std::size_t get_gfx_generation(const std::string& device_name)
{
    // A '-' suffix (gfx1250-strict) names a target that is distinct for codegen but shares the
    // ISA generation with its unsuffixed form, so it is not part of the number.
    auto gfx = split_string(get_gfx_name(device_name), '-').front();
    // gfx<major><minor><stepping>, where minor and stepping are one hex digit each
    if(not starts_with(gfx, "gfx") or gfx.size() < 6)
        return 0;
    auto major         = gfx.substr(3, gfx.size() - 5);
    std::size_t result = 0;
    const auto* end    = major.data() + major.size();
    auto [ptr, ec]     = from_chars(major.data(), end, result);
    if(ec != std::errc{} or ptr != end)
        return 0;
    return result;
}

int get_device_id()
{
    int device;
    auto status = hipGetDevice(&device);
    if(status != hipSuccess)
        MIGRAPHX_THROW("No device");
    return device;
}

std::string get_device_name()
{
    hipDeviceProp_t props{};
    auto status = hipGetDeviceProperties(&props, get_device_id());
    if(status != hipSuccess)
        MIGRAPHX_THROW("Failed to get device properties");
    return props.gcnArchName;
}

static bool gfx_has_fp8fnuz_intrinsics_impl(const std::string& gfx_name)
{
    return (starts_with(gfx_name, "gfx94"));
}

bool gfx_has_fp8fnuz_intrinsics()
{
    return gfx_has_fp8fnuz_intrinsics_impl(get_gfx_name(get_device_name()));
}

bool gfx_has_fp8fnuz_intrinsics(const context& ctx)
{
    return gfx_has_fp8fnuz_intrinsics_impl(
        get_gfx_name(ctx.get_current_device().get_device_name()));
}

static bool gfx_has_fp8ocp_intrinsics_impl(const std::string& gfx_name)
{
    bool is_gfx117x_or_gfx12_with_fp8ocp =
        (starts_with(gfx_name, "gfx12") and gfx_name >= "gfx1200") or
        starts_with(gfx_name, "gfx117");
    bool is_gfx9_with_fp8ocp = starts_with(gfx_name, "gfx9") and gfx_name >= "gfx950";
    return (is_gfx117x_or_gfx12_with_fp8ocp or is_gfx9_with_fp8ocp);
}

bool gfx_has_fp8ocp_intrinsics()
{
    return gfx_has_fp8ocp_intrinsics_impl(get_gfx_name(get_device_name()));
}

bool gfx_has_fp8ocp_intrinsics(const context& ctx)
{
    return gfx_has_fp8ocp_intrinsics_impl(get_gfx_name(ctx.get_current_device().get_device_name()));
}

static bool gfx_has_bf16_intrinsics_impl(const std::string& gfx_name)
{
    return not(starts_with(gfx_name, "gfx1030"));
}

bool gfx_has_bf16_intrinsics()
{
    return gfx_has_bf16_intrinsics_impl(get_gfx_name(get_device_name()));
}

bool gfx_has_bf16_intrinsics(const context& ctx)
{
    return gfx_has_bf16_intrinsics_impl(get_gfx_name(ctx.get_current_device().get_device_name()));
}

// Scaled MFMA on gfx950 and scaled WMMA on gfx1250
static bool gfx_has_mx_intrinsics_impl(const std::string& gfx_name)
{
    return (starts_with(gfx_name, "gfx9") and gfx_name >= "gfx950") or
           starts_with(gfx_name, "gfx125");
}

bool gfx_has_mx_intrinsics() { return gfx_has_mx_intrinsics_impl(get_gfx_name(get_device_name())); }

bool gfx_has_mx_intrinsics(const context& ctx)
{
    return gfx_has_mx_intrinsics_impl(get_gfx_name(ctx.get_current_device().get_device_name()));
}

// gfx1250's scaled WMMA reads FP4 packed along K, and Triton can only repack it on the fly on
// gfx950
bool gfx_needs_k_packed_fp4(const context& ctx)
{
    return starts_with(get_gfx_name(ctx.get_current_device().get_device_name()), "gfx125");
}

// gfx1250 has scaled WMMA for blocks of 16 (v_wmma_scale16) as well as 32
std::set<std::size_t> gfx_mx_block_sizes(const context& ctx)
{
    if(starts_with(get_gfx_name(ctx.get_current_device().get_device_name()), "gfx125"))
        return {16, 32};
    return {32};
}

// gfx1250's scaled WMMA also takes FP8 data, and E4M3 block scales on FP4 data
bool gfx_has_mx_fp8_and_e4m3(const context& ctx)
{
    return starts_with(get_gfx_name(ctx.get_current_device().get_device_name()), "gfx125");
}

#if MIGRAPHX_USE_HIPBLASLT

static bool gfx_default_rocblas_impl(const std::string& gfx_name)
{
    return ((string_value_of(MIGRAPHX_SET_GEMM_PROVIDER{}) == "hipblaslt")
                ? false
                : (gfx_name == "gfx90a"));
}

static bool hipblaslt_supported_impl(const std::string& gfx_name)
{
    return (gfx_name == "gfx90a" or (starts_with(gfx_name, "gfx94") and gfx_name >= "gfx942") or
            (starts_with(gfx_name, "gfx95") and gfx_name >= "gfx950") or
            starts_with(gfx_name, "gfx110") or starts_with(gfx_name, "gfx115") or
            starts_with(gfx_name, "gfx120"));
}
#endif

bool gfx_default_rocblas()
{
#if !MIGRAPHX_USE_HIPBLASLT
    return false;
#else
    return gfx_default_rocblas_impl(get_gfx_name(get_device_name()));
#endif
}

bool gfx_default_rocblas(const context& ctx)
{
#if !MIGRAPHX_USE_HIPBLASLT
    (void)ctx;
    return false;
#else
    return gfx_default_rocblas_impl(get_gfx_name(ctx.get_current_device().get_device_name()));
#endif
}

bool hipblaslt_supported()
{
#if !MIGRAPHX_USE_HIPBLASLT
    return false;
#else
    return hipblaslt_supported_impl(get_gfx_name(get_device_name()));
#endif
}

bool hipblaslt_supported(const context& ctx)
{
#if !MIGRAPHX_USE_HIPBLASLT
    (void)ctx;
    return false;
#else
    return hipblaslt_supported_impl(get_gfx_name(ctx.get_current_device().get_device_name()));
#endif
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
