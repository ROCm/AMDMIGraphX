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

#include <migraphx/onnx/reshape_helpers.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/runtime_shape.hpp>
#include <migraphx/symbolic_shape_helpers.hpp>

#include <algorithm>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace onnx {

std::optional<std::vector<instruction_ref>>
find_runtime_shape_sources(const onnx_parser::node_info& info,
                           instruction_ref input,
                           const std::vector<shape::dynamic_dimension>& dims,
                           const std::vector<instruction_ref>& extra_shape_sources)
{
    std::vector<instruction_ref> preferred_sources{input};
    preferred_sources.insert(
        preferred_sources.end(), extra_shape_sources.begin(), extra_shape_sources.end());
    std::vector<sym::expr> expressions(dims.size());
    std::transform(dims.begin(), dims.end(), expressions.begin(), [](const auto& dim) {
        return dim.sym_expr;
    });
    return find_expression_sources(*info.mod, preferred_sources, expressions);
}

instruction_ref add_symbolic_reshape(const onnx_parser::node_info& info,
                                     instruction_ref input,
                                     const std::vector<shape::dynamic_dimension>& dims,
                                     const std::vector<instruction_ref>& extra_shape_sources)
{
    auto shape_sources = find_runtime_shape_sources(info, input, dims, extra_shape_sources);
    if(not shape_sources.has_value())
        MIGRAPHX_THROW("Reshape: symbolic dimensions require direct runtime shape sources");

    auto result = migraphx::try_add_runtime_reshape(*info.mod, input, dims, *shape_sources);
    if(not result.has_value())
        MIGRAPHX_THROW("Reshape: symbolic dimensions require direct runtime shape sources");
    return *result;
}

} // namespace onnx
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
