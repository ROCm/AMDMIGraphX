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
#ifndef MIGRAPHX_GUARD_GPU_COMPILE_HIP_CODE_OBJECT_HPP
#define MIGRAPHX_GUARD_GPU_COMPILE_HIP_CODE_OBJECT_HPP

#include <migraphx/gpu/config.hpp>
#include <migraphx/operation.hpp>
#include <migraphx/compile_src.hpp>
#include <migraphx/stringutils.hpp>
#include <map>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

struct context;

struct hip_compile_options
{
    // Total number of work-items
    std::size_t global;
    // Number of work-items that make up a work-group
    std::size_t local;
    std::vector<shape> inputs;
    shape output;
    std::string kernel_name                    = "kernel";
    std::vector<std::string> params            = {};
    std::vector<shape> virtual_inputs          = {};
    std::vector<src_file> additional_src_files = {};
    std::int64_t output_arg                    = -1;
    std::string src_name                       = "main.cpp";
    // Overrides the C++ type used in the generated make_tensor for an input,
    // keyed by input index. Used for kernel-side-only types such as packed
    // int4 which have no shape::type_t equivalent.
    std::map<std::size_t, std::string> type_overrides = {};
    // Extra attributes for the code object, returned by its attributes(). For example
    // "indexed_inputs" lists inputs the kernel reads only at index-selected positions (gather
    // data), which lets write_literals leave such a literal in host memory.
    value annotations = value::object{};

    /**
     * @brief Set the launch parameters but allow v to override the values
     *
     * @param v A value class which can have a "global" and/or "local" keys to override the default
     * global and local
     * @param compute_global A function used to compute the global based on the local
     * @param default_local The defaul local to use if its missing from the v parameter
     */
    void set_launch_params(const value& v,
                           const std::function<std::size_t(std::size_t local)>& compute_global,
                           std::size_t default_local = 1024);

    void
    set_launch_params(const value& v, std::size_t default_global, std::size_t default_local = 1024)
    {
        set_launch_params(v, [=](auto) { return default_global; }, default_local);
    }

    void emplace_param(std::string_view s) { params.emplace_back(s); }
};

/// A kernel to be compiled: its source along with the options that shape the result. Compilers
/// build one of these so the same description can be used to compile the kernel or to identify
/// it without compiling.
struct hip_src
{
    std::string content;
    hip_compile_options options;
};

/**
 * A string identifying the code object that would be produced from src.
 *
 * This covers everything handed to the compiler: the source, the tensor views generated for it,
 * the final parameter list including the launch bounds and device defines, and the fields that
 * end up on the code object rather than in the binary. The embedded kernel headers are not
 * included, since callers distinguish those separately.
 */
MIGRAPHX_GPU_EXPORT std::string hip_compile_key(const context& ctx, const hip_src& src);

/// Compute global for n elements, but max out on target-specific upper limit
MIGRAPHX_GPU_EXPORT std::function<std::size_t(std::size_t local)>
compute_global_for(const context& ctx, std::size_t n, std::size_t over = 1);

MIGRAPHX_GPU_EXPORT std::vector<char>
compile_hip_raw(context& ctx, const std::string& content, hip_compile_options options);

MIGRAPHX_GPU_EXPORT operation compile_hip_code_object(context& ctx,
                                                      const std::string& content,
                                                      hip_compile_options options);

/// Compile the kernel a hip_src describes.
MIGRAPHX_GPU_EXPORT operation compile_hip_code_object(context& ctx, hip_src src);

MIGRAPHX_GPU_EXPORT std::size_t
compute_block_size(const context& ctx, std::size_t n, std::size_t max_block_size = 1024);

/// Block size for n lanes of work selecting the top k of each reduction, capped
/// so the per-wave candidates fit in lds
MIGRAPHX_GPU_EXPORT std::size_t
compute_topk_block_size(const context& ctx, std::size_t k, std::size_t n);

/// Whether the topk kernel can select the top k of n elements
MIGRAPHX_GPU_EXPORT bool topk_fits_kernel(const context& ctx, std::size_t k, std::size_t n);

template <class T>
std::string generate_index_ints(const std::vector<T>& v)
{
    return "index_ints<" + to_string_range(v) + ">{}";
}

MIGRAPHX_GPU_EXPORT std::string generate_make_shape(const shape& s);

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
#endif // MIGRAPHX_GUARD_GPU_COMPILE_HIP_CODE_OBJECT_HPP
