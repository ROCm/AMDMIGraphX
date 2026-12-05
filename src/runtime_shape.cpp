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

#include <migraphx/runtime_shape.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/symbolic_shape_helpers.hpp>
#include <migraphx/value.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

std::size_t fixed_dimension(const shape& s,
                            std::size_t axis,
                            const std::string& operation_name,
                            const std::string& dimension_name)
{
    if(not s.dynamic())
        return s.lens().at(axis);
    auto result = sym::fixed_value(s.dyn_dims().at(axis).sym_expr);
    if(not result.has_value())
        MIGRAPHX_THROW(operation_name + ": " + dimension_name + " must be fixed");
    return sym::to<std::size_t>(*result);
}

namespace {

std::optional<instruction_ref>
try_runtime_allocation(module& m,
                       instruction_ref ins,
                       shape::type_t type,
                       const std::vector<shape::dynamic_dimension>& dims,
                       const std::vector<instruction_ref>& shape_sources)
{
    std::vector<sym::expr> expressions(dims.size());
    transform(dims, expressions.begin(), [](const auto& dim) { return dim.sym_expr; });
    if(shape_sources.empty() or
       find_unresolved_shape_expression(to_shapes(shape_sources), expressions).has_value())
        return std::nullopt;
    auto resolved_dims = m.insert_instruction(
        ins,
        make_op("eval_expr_from_shape", {{"expressions", to_value(expressions)}}),
        shape_sources);
    return m.insert_instruction(
        ins, make_op("allocate", {{"shape", to_value(shape{type, dims})}}), resolved_dims);
}

} // namespace

std::optional<instruction_ref>
try_add_runtime_allocation(module& m,
                           shape::type_t type,
                           const std::vector<shape::dynamic_dimension>& dims,
                           const std::vector<instruction_ref>& shape_sources)
{
    return try_runtime_allocation(m, m.insert_end(), type, dims, shape_sources);
}

std::optional<instruction_ref>
try_insert_runtime_reshape(module& m,
                           instruction_ref ins,
                           instruction_ref input,
                           const std::vector<shape::dynamic_dimension>& dims,
                           const std::vector<instruction_ref>& shape_sources)
{
    auto allocation =
        try_runtime_allocation(m, ins, input->get_shape().type(), dims, shape_sources);
    if(not allocation.has_value())
        return std::nullopt;
    return m.insert_instruction(ins, make_op("reshape"), input, *allocation);
}

std::optional<instruction_ref>
try_add_runtime_reshape(module& m,
                        instruction_ref input,
                        const std::vector<shape::dynamic_dimension>& dims,
                        const std::vector<instruction_ref>& shape_sources)
{
    return try_insert_runtime_reshape(m, m.insert_end(), input, dims, shape_sources);
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
