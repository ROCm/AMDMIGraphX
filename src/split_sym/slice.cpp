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
#include <migraphx/split_sym/analyzer.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/value.hpp>
#include <algorithm>
#include <optional>
#include <utility>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace split_sym {
namespace {

std::optional<std::vector<sym::expr>> find_slice_expressions(instruction_ref ins,
                                                             const value& attributes,
                                                             std::size_t input_index,
                                                             const std::string& name)
{
    if(attributes.contains(name))
        return from_value<std::vector<sym::expr>>(attributes.at(name));
    auto value = ins->inputs().at(input_index)->sym_eval();
    if(value.empty())
        return std::nullopt;
    return value.get().to_vector();
}

bool is_shape_metadata_source(instruction_ref ins)
{
    if(ins->name() == "@literal")
        return true;
    if(ins->name() != "eval_expr_from_shape")
        return false;
    return all_of(ins->inputs(), [](instruction_ref input) { return input->name() == "@param"; });
}

struct dyn_slice_bounds
{
    std::vector<sym::expr> starts;
    std::vector<sym::expr> ends;
};

// Prefix bounds remain valid when inputs are padded to a larger specialization target.
std::optional<dyn_slice_bounds> prefix_stable_dyn_slice_bounds(instruction_ref ins,
                                                               const value& attributes)
{
    const auto& inputs = ins->inputs();
    if(inputs.size() != 3)
        return std::nullopt;
    if(not attributes.contains("axes"))
        return std::nullopt;
    auto starts = find_slice_expressions(ins, attributes, 1, "starts");
    auto ends   = find_slice_expressions(ins, attributes, 2, "ends");
    if(not starts.has_value() or not ends.has_value())
        return std::nullopt;
    auto axes = attributes.at("axes").to_vector<int64_t>();
    if(axes.size() != starts->size() or axes.size() != ends->size())
        return std::nullopt;

    const auto& input = inputs.front()->get_shape();
    auto input_dims   = input.to_symbolic().dyn_dims();
    auto zero         = sym::lit(int64_t{0});
    for(std::size_t i = 0; i < axes.size(); ++i)
    {
        auto axis         = normalize_axis(axes.at(i), input.ndim());
        const auto& start = starts->at(i);
        if(not axis.has_value() or not sym::find_variables(start).empty() or
           sym::strict_less(start, zero).value_or(false))
            return std::nullopt;
        const auto& end       = ends->at(i);
        const auto& input_end = input_dims.at(*axis).sym_expr;
        if(sym::strict_less(end, zero).value_or(false))
            return std::nullopt;
        if(not sym::find_variables(end).empty() and not(end == input_end))
        {
            auto input_less_end = sym::strict_less(input_end, end);
            if(not input_less_end.has_value() or *input_less_end)
                return std::nullopt;
        }
    }
    return dyn_slice_bounds{std::move(*starts), std::move(*ends)};
}

std::vector<int64_t>
evaluate_slice_expressions(const std::vector<sym::expr>& expressions,
                           const std::unordered_map<sym::expr, std::size_t>& values)
{
    std::vector<int64_t> result(expressions.size());
    std::transform(expressions.begin(), expressions.end(), result.begin(), [&](const auto& e) {
        return static_cast<int64_t>(e.eval_uint(values));
    });
    return result;
}

struct analyze_slice : analyzer<analyze_slice>
{
    bool matches(const operation& op) const
    {
        return op.name() == "slice" or op.name() == "dyn_slice";
    }

    symbolic_op_info analyze(instruction_ref ins) const
    {
        const auto& op = ins->get_operator();
        auto inputs    = to_shapes(ins->inputs());
        if(op.name() == "slice")
        {
            if(inputs.size() != 1)
                return symbolic_op_info{ins};
            const auto& input = inputs.front();
            auto axes         = op.to_value().at("axes").to_vector<int64_t>();
            if(any_of(axes, [&](auto axis) {
                   auto normalized = normalize_axis(axis, input.ndim());
                   return not normalized.has_value() or
                          is_variable_axis(input.dyn_dims().at(*normalized));
               }))
                return symbolic_op_info{ins};
            auto result                    = analyze_axes(ins);
            result.force_static_parameters = true;
            return result;
        }

        auto attributes = op.to_value();
        auto bounds     = prefix_stable_dyn_slice_bounds(ins, attributes);
        if(not bounds.has_value())
            return symbolic_op_info{ins};
        const auto& args = ins->inputs();
        bool has_shape_metadata =
            is_shape_metadata_source(args.at(1)) and is_shape_metadata_source(args.at(2));
        auto result = has_shape_metadata ? analyze_axes(ins, {1, 2}) : analyze_axes(ins);
        result.force_static_parameters = true;
        result.freezer                 = [bounds = std::move(*bounds),
                                          attributes](module& m,
                                                      instruction_ref /* source */,
                                                      const std::vector<instruction_ref>& args,
                                                      const freezer_context& context) {
            assert(args.size() == 1 or args.size() == 3);
            return m.add_instruction(
                make_op("slice",
                        {{"axes", attributes.at("axes")},
                         {"starts", evaluate_slice_expressions(bounds.starts, *context.values)},
                         {"ends", evaluate_slice_expressions(bounds.ends, *context.values)}}),
                args.front());
        };
        return result;
    }
};

} // namespace
} // namespace split_sym
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
