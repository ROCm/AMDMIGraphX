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
#include <migraphx/gpu/check_external_libraries.hpp>
#include <migraphx/gpu/compile_ops.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/module.hpp>
#include <migraphx/stringutils.hpp>
#include <iterator>
#include <set>
#include <string>
#include <unordered_map>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

optional<std::string> external_library(instruction_ref ins)
{
    static const std::unordered_map<std::string, std::string> libraries = {
        {"gpu::convolution", "MIOpen"},
        {"gpu::quant_convolution", "MIOpen"},
        {"gpu::convolution_backwards", "MIOpen"},
        {"gpu::miopen_op", "MIOpen"},
        {"gpu::miopen_fusion", "MIOpen"},
        {"gpu::conv_bias", "MIOpen"},
        {"gpu::conv_bias_relu", "MIOpen"},
        {"gpu::lrn", "MIOpen"},
        {"gpu::pooling", "MIOpen"},
        {"gpu::gemm", "rocBLAS"},
        {"gpu::quant_gemm", "rocBLAS"},
        {"gpu::hip_gemm", "hipBLASLt"},
        {"gpu::hip_quant_gemm", "hipBLASLt"},
        {"gpu::hipblaslt_op", "hipBLASLt"}};
    const auto name = ins->name();
    auto it         = libraries.find(name);
    if(it != libraries.end())
        return it->second;
    // CK is a precompile_op before compile_ops and a code_object with a CK recipe after
    auto pre = name == "gpu::precompile_op" ? optional<instruction_ref>{ins} : find_recipe(ins);
    if(pre.has_value() and starts_with(recipe_op_name(*pre), "gpu::ck_"))
        return "CK";
    return nullopt;
}

static std::string describe(instruction_ref ins)
{
    auto name = ins->name();
    if(name == "gpu::precompile_op")
        name += "[" + recipe_op_name(ins) + "]";
    return name + " (" + *external_library(ins) + ")";
}

void check_external_libraries::apply(const module& m) const
{
    // A set, so each kind of instruction is named once
    std::set<std::string> names;
    auto inss = iterator_for(m);
    transform_if(
        inss.begin(),
        inss.end(),
        std::inserter(names, names.end()),
        [](instruction_ref ins) { return external_library(ins).has_value(); },
        &describe);
    if(names.empty())
        return;
    MIGRAPHX_THROW("compile: a recompilable program cannot use external libraries, and these "
                   "instructions do: " +
                   join_strings(names, ", ") +
                   "; they cannot be recompiled for another device, so compile without "
                   "recompilable (--recompilable) to use them");
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
