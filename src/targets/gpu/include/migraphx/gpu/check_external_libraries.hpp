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
#ifndef MIGRAPHX_GUARD_GPU_CHECK_EXTERNAL_LIBRARIES_HPP
#define MIGRAPHX_GUARD_GPU_CHECK_EXTERNAL_LIBRARIES_HPP

#include <migraphx/gpu/config.hpp>
#include <migraphx/instruction_ref.hpp>
#include <migraphx/optional.hpp>
#include <string>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct module;

namespace gpu {

/// The external library an instruction runs or is built from (MIOpen, rocBLAS, hipBLASLt or CK),
/// or nothing otherwise. What such an instruction holds is valid only for the device it was
/// compiled for and recompile cannot regenerate it.
MIGRAPHX_GPU_EXPORT optional<std::string> external_library(instruction_ref ins);

/// Throw when the module has an instruction that uses an external library, since a recompilable
/// program cannot be recompiled for another device with one. Runs before compile_ops, so the
/// compile stops before the JIT and MLIR kernels are compiled.
struct MIGRAPHX_GPU_EXPORT check_external_libraries
{
    std::string name() const { return "gpu::check_external_libraries"; }
    void apply(const module& m) const;
};

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
#endif // MIGRAPHX_GUARD_GPU_CHECK_EXTERNAL_LIBRARIES_HPP
