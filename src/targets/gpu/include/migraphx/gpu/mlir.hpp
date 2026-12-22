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
#ifndef MIGRAPHX_GUARD_RTGLIB_GPU_MLIR_HPP
#define MIGRAPHX_GUARD_RTGLIB_GPU_MLIR_HPP

#include <string>
#include <vector>
#include <migraphx/value.hpp>
#include <migraphx/filesystem.hpp>
#include <migraphx/gpu/config.hpp>
#include <migraphx/gpu/code_object_op.hpp>
#include <migraphx/instruction_ref.hpp>
#include <migraphx/gpu/tuning_config.hpp>
#include <migraphx/shape.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
struct module;
namespace gpu {

MIGRAPHX_GPU_EXPORT std::string dump_mlir(module m);
MIGRAPHX_GPU_EXPORT std::string dump_mlir(module m, const std::vector<shape>& inputs);
MIGRAPHX_GPU_EXPORT void dump_mlir_to_file(const context& migraphx_ctx,
                                           module m,
                                           const std::vector<shape>& inputs,
                                           const fs::path& location);

MIGRAPHX_GPU_EXPORT bool
is_module_fusible(const module& m, const context& migraphx_ctx, const value& solution);

MIGRAPHX_GPU_EXPORT instruction_ref find_final_split(instruction_ref split_ins);

// Throws if the module contains anything other than pointwise, literal, parameter, or return
// instructions.
MIGRAPHX_GPU_EXPORT void validate_pointwise_module(const module& m);

struct MIGRAPHX_GPU_EXPORT mlir_code_object
{
    code_object_op cop;
    std::vector<size_t> prefill_indices = {};
    std::vector<value> prefill_values   = {};
};

// Replace the standard parameters with the actual input layouts and pin the
// output layout, returning the shapes to compile the module with
MIGRAPHX_GPU_EXPORT std::vector<shape> adjust_param_shapes(module& m,
                                                           const std::vector<shape>& inputs);

MIGRAPHX_GPU_EXPORT mlir_code_object compile_mlir(const context& migraphx_ctx,
                                                  module m,
                                                  const std::vector<shape>& in_shapes,
                                                  const value& solution);

/**
 * A string identifying the code object compile_mlir would produce for these arguments.
 *
 * Built from the mlir module as parsed, before any pipeline runs, so it is far cheaper than
 * compiling.
 */
MIGRAPHX_GPU_EXPORT std::string mlir_compile_key(const context& migraphx_ctx,
                                                 module m,
                                                 const std::vector<shape>& in_shapes,
                                                 const value& solution);

MIGRAPHX_GPU_EXPORT instruction_ref insert_mlir(module& m,
                                                instruction_ref ins,
                                                code_object_op co,
                                                const std::vector<instruction_ref>& inputs);

MIGRAPHX_GPU_EXPORT tuning_config get_tuning_config_mlir(const context& migraphx_ctx,
                                                         module m,
                                                         const std::vector<shape>& inputs,
                                                         bool exhaustive);

MIGRAPHX_GPU_EXPORT void
dump_mlir_to_mxr(module m, const std::vector<instruction_ref>& inputs, const fs::path& location);

// Returns true if rocMLIR estimates that a two-gemm problem with
// the given second gemm's output dimension (gemm_o) fits within the target arch's LDS budget
MIGRAPHX_GPU_EXPORT bool mlir_lds_usage_fits_arch(int64_t gemm_o,
                                                  const std::string& arch,
                                                  shape::type_t elem_type,
                                                  const module* m = nullptr);

// True if the linked rocMLIR has the API to ask for a chain of convolutions in one kernel.
// Whether it can build one is answered per module by mlir_fuses_conv_chain.
MIGRAPHX_GPU_EXPORT bool mlir_supports_conv_chains();

// True if rocMLIR can fuse the convolution chain in `m` into one kernel on this device with the
// cluster size requested by mlir_num_ctas. `inputs` are the shapes the kernel is compiled with,
// output last, as for compile_mlir.
MIGRAPHX_GPU_EXPORT bool
mlir_fuses_conv_chain(const context& migraphx_ctx, module m, const std::vector<shape>& inputs);
} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
