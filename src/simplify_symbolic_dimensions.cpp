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
#include <migraphx/simplify_symbolic_dimensions.hpp>
#include <migraphx/dim_like.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/operation.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/functional.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/sat_ops.hpp>

#include <algorithm>
#include <array>
#include <iterator>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

namespace {

using substitutions         = std::unordered_map<sym::expr, sym::expr>;
using operation_replacement = std::optional<operation>;

bool is_literal(const sym::expr& e) { return e.name() == "literal"; }

// Equivalence sets for symbolic expressions. Used to simplify equivalent expressions to one
// canonical form.
struct expression_sets
{
    // disjoint-set structure for creating sets of equivalent instructions
    std::vector<sym::expr> expressions;
    std::vector<std::size_t> parents;
    // map from symbolic expression to index in `expressions`
    std::unordered_map<sym::expr, std::size_t> expression_index_map;

    std::size_t add(const sym::expr& expression)
    {
        auto [it, inserted] = expression_index_map.emplace(expression, expressions.size());
        if(inserted)
        {
            expressions.push_back(expression);
            parents.push_back(parents.size());
        }
        return it->second;
    }

    std::size_t find(std::size_t i)
    {
        if(parents[i] != i)
            parents[i] = find(parents[i]);
        return parents[i];
    }

    void merge(const sym::expr& x, const sym::expr& y)
    {
        auto x_root = find(add(x));
        auto y_root = find(add(y));
        if(x_root == y_root)
            return;
        parents[y_root] = x_root;
    }

    substitutions get_substitutions()
    {
        std::unordered_map<std::size_t, std::vector<std::size_t>> classes;
        for(std::size_t i = 0; i < expressions.size(); ++i)
            classes[find(i)].push_back(i);

        substitutions result;
        for(const auto& [root, members] : classes)
        {
            (void)root;
            auto canonical = members.front();
            auto literal   = std::find_if(
                members.begin(), members.end(), [&](auto i) { return is_literal(expressions[i]); });
            if(literal != members.end())
            {
                canonical = *literal;
                if(std::any_of(std::next(literal), members.end(), [&](auto i) {
                       return is_literal(expressions[i]) and
                              expressions[i] != expressions[canonical];
                   }))
                    MIGRAPHX_THROW("SIMPLIFY_SYMBOLIC_DIMENSIONS: conflicting symbolic literals");
            }
            for(auto i : members)
            {
                if(expressions[i] != expressions[canonical])
                    result.emplace(expressions[i], expressions[canonical]);
            }
        }

        // iterate over substitutions to resolve when there are expressions that can substitute into
        // those of other sets. Example A == B and 2*B == C to get C -> 2*A.
        constexpr int max_iterations = 20;
        for(int i = 0; i < max_iterations; ++i)
        {
            substitutions next;
            std::transform(result.begin(),
                           result.end(),
                           std::inserter(next, next.end()),
                           [&](const auto& item) {
                               const auto& [expression, replacement] = item;
                               return std::make_pair(expression, replacement.subs(result));
                           });
            if(next == result)
                break;
            result = std::move(next);
        }
        return result;
    }
};

shape substitute_shape(const shape& s, const substitutions& values)
{
    if(not s.sub_shapes().empty())
    {
        std::vector<shape> sub_shapes(s.sub_shapes().size());
        std::transform(s.sub_shapes().begin(),
                       s.sub_shapes().end(),
                       sub_shapes.begin(),
                       [&](const auto& sub) { return substitute_shape(sub, values); });
        return shape{sub_shapes};
    }
    if(not s.symbolic())
        return s;

    std::vector<shape::dynamic_dimension> dims(s.ndim());
    std::transform(s.dyn_dims().begin(), s.dyn_dims().end(), dims.begin(), [&](const auto& d) {
        return shape::dynamic_dimension{d.sym_expr.subs(values)};
    });
    std::vector<sym::expr> strides(s.ndim());
    std::transform(s.dyn_strides().begin(),
                   s.dyn_strides().end(),
                   strides.begin(),
                   [&](const auto& stride) { return stride.subs(values); });
    return shape{s.type(), std::move(dims), std::move(strides)};
}

struct dyn_slice_replacement
{
    static bool matches(const operation& op) { return op.name() == "dyn_slice"; }

    static bool substitute(value& attributes, const std::string& key, const substitutions& values)
    {
        if(not attributes.contains(key) or attributes.at(key).is_null())
            return false;
        auto expressions = from_value<std::vector<sym::expr>>(attributes.at(key));
        auto result      = expressions;
        std::transform(expressions.begin(), expressions.end(), result.begin(), [&](const auto& e) {
            return e.subs(values);
        });
        if(result == expressions)
            return false;
        attributes[key] = to_value(result);
        return true;
    }

    // Rewrite symbolic slice bounds while preserving absent optional bounds.
    static operation_replacement replace(const operation& op, const substitutions& values)
    {
        auto attributes = op.to_value();
        bool changed    = substitute(attributes, "starts", values);
        changed         = substitute(attributes, "ends", values) or changed;
        if(not changed)
            return std::nullopt;
        return make_op(op.name(), attributes);
    }
};

struct broadcast_replacement
{
    static bool matches(const operation& op)
    {
        return op.name() == "broadcast" or op.name() == "multibroadcast" or
               op.name() == "broadcast_with_dims";
    }

    // Rewrite the symbolic output dimensions shared by the broadcast operation variants.
    static operation_replacement replace(const operation& op, const substitutions& values)
    {
        auto attributes = op.to_value();
        if(not attributes.contains("out_dyn_dims") or attributes.at("out_dyn_dims").is_null())
            return std::nullopt;
        auto dims =
            from_value<std::vector<shape::dynamic_dimension>>(attributes.at("out_dyn_dims"));
        auto result = dims;
        std::transform(dims.begin(), dims.end(), result.begin(), [&](const auto& d) {
            if(not d.is_symbolic())
                return d;
            return shape::dynamic_dimension{d.sym_expr.subs(values)};
        });
        if(result == dims)
            return std::nullopt;
        attributes["out_dyn_dims"] = to_value(result);
        return make_op(op.name(), attributes);
    }
};

struct shape_operation_replacement
{
    static bool matches(const operation& op)
    {
        return op.name() == "allocate" or op.name() == "as_shape";
    }

    // Rewrite symbolic dimensions and strides stored in an operation's shape attribute.
    static operation_replacement replace(const operation& op, const substitutions& values)
    {
        auto attributes = op.to_value();
        if(not attributes.contains("shape") or attributes.at("shape").is_null())
            return std::nullopt;
        auto s      = from_value<shape>(attributes.at("shape"));
        auto result = substitute_shape(s, values);
        if(result == s)
            return std::nullopt;
        attributes["shape"] = to_value(result);
        return make_op(op.name(), attributes);
    }
};

struct dynamic_range_replacement
{
    static bool matches(const operation& op) { return op.name() == "dynamic_range"; }

    // Rewrite the optional symbolic dimension describing the range output.
    static operation_replacement replace(const operation& op, const substitutions& values)
    {
        auto attributes = op.to_value();
        if(not attributes.contains("output_dim") or attributes.at("output_dim").is_null())
            return std::nullopt;
        auto d      = from_value<shape::dynamic_dimension>(attributes.at("output_dim"));
        auto result = shape::dynamic_dimension{d.sym_expr.subs(values)};
        if(result == d)
            return std::nullopt;
        attributes["output_dim"] = to_value(result);
        return make_op(op.name(), attributes);
    }
};

struct eval_expr_from_shape_replacement
{
    static bool matches(const operation& op) { return op.name() == "eval_expr_from_shape"; }

    // Keep evaluated expressions and their captured input shapes on the same canonical symbols.
    static operation_replacement replace(const operation& op, const substitutions& values)
    {
        auto attributes = op.to_value();
        bool changed    = false;
        if(attributes.contains("expressions") and not attributes.at("expressions").is_null())
        {
            auto expressions = from_value<std::vector<sym::expr>>(attributes.at("expressions"));
            auto result      = expressions;
            std::transform(expressions.begin(),
                           expressions.end(),
                           result.begin(),
                           [&](const auto& e) { return e.subs(values); });
            if(result != expressions)
            {
                attributes["expressions"] = to_value(result);
                changed                   = true;
            }
        }
        if(attributes.contains("input_shapes") and not attributes.at("input_shapes").is_null())
        {
            auto shapes = from_value<std::vector<shape>>(attributes.at("input_shapes"));
            auto result = shapes;
            std::transform(shapes.begin(), shapes.end(), result.begin(), [&](const auto& s) {
                return substitute_shape(s, values);
            });
            if(result != shapes)
            {
                attributes["input_shapes"] = to_value(result);
                changed                    = true;
            }
        }
        if(not changed)
            return std::nullopt;
        return make_op(op.name(), attributes);
    }
};

struct reshape_replacement
{
    static bool matches(const operation& op)
    {
        return op.name() == "reshape" or op.name() == "reshape_lazy";
    }

    // Rewrite symbolic reshape dimensions while leaving concrete dimension entries unchanged.
    static operation_replacement replace(const operation& op, const substitutions& values)
    {
        auto attributes = op.to_value();
        if(not attributes.contains("dims") or attributes.at("dims").is_null())
            return std::nullopt;
        auto dims   = from_value<std::vector<dim_like>>(attributes.at("dims"));
        auto result = dims;
        std::transform(dims.begin(), dims.end(), result.begin(), [&](const auto& d) -> dim_like {
            if(not is_symbolic(d))
                return d;
            const auto& dd = std::get<shape::dynamic_dimension>(d);
            return shape::dynamic_dimension{dd.sym_expr.subs(values)};
        });
        if(result == dims)
            return std::nullopt;
        attributes["dims"] = to_value(result);
        return make_op(op.name(), attributes);
    }
};

const sym::interval& bool_bounds()
{
    static const sym::interval result{int64_t{0}, int64_t{1}};
    return result;
}

sym::interval merge_bounds(const sym::interval& a, const sym::interval& b)
{
    return sym::interval{sym::scalar_min(a.min, b.min), sym::scalar_max(a.max, b.max)};
}

// Whether every value in `bounds` is held by type `t` without wrapping or rounding: within its
// range for an integer type, and within the exact integers for float and double
bool fits_type(shape::type_t t, const sym::interval& bounds)
{
    const double lo = sym::to<double>(bounds.min);
    const double hi = sym::to<double>(bounds.max);
    if(not std::isfinite(lo) or not std::isfinite(hi))
        return false;
    double lowest  = 0;
    double highest = 0;
    if(t == shape::float_type or t == shape::double_type)
    {
        highest = std::ldexp(1.0, t == shape::float_type ? 24 : 53);
        lowest  = -highest;
    }
    else if(shape::is_integral(t))
    {
        shape{t}.visit_type([&](auto as) {
            lowest  = static_cast<double>(as.min());
            highest = static_cast<double>(as.max());
        });
    }
    else
    {
        return false;
    }
    return lowest <= lo and hi <= highest;
}

// The range of a convert to type `t` of values in the range `x`, of type `from`
std::optional<sym::interval>
convert_bounds(shape::type_t from, shape::type_t t, const std::optional<sym::interval>& x)
{
    if(t == shape::bool_type)
        return bool_bounds();
    if(not x.has_value() or not shape::is_integral(t) or shape::is_integral(from))
        return x;
    // A float truncates toward zero, so it stays within the floor and ceil of its range
    const sym::interval truncated{std::floor(sym::to<double>(x->min)),
                                  std::ceil(sym::to<double>(x->max))};
    if(not fits_type(t, truncated))
        return std::nullopt;
    return sym::interval{static_cast<int64_t>(sym::to<double>(truncated.min)),
                         static_cast<int64_t>(sym::to<double>(truncated.max))};
}

// The range of a binary op, or of a where choosing between `x` and `y`
std::optional<sym::interval> binary_bounds(const std::string& name,
                                           const std::optional<sym::interval>& x,
                                           const std::optional<sym::interval>& y)
{
    if(not x.has_value() or not y.has_value())
        return std::nullopt;
    if(name == "add")
        return *x + *y;
    if(name == "sub")
        return *x - *y;
    if(name == "mul")
        return *x * *y;
    if(name == "min")
        return min(*x, *y);
    if(name == "max")
        return max(*x, *y);
    return merge_bounds(*x, *y);
}

std::size_t max_elements(const shape& s)
{
    auto lens = s.max_lens();
    return std::accumulate(
        lens.begin(), lens.end(), std::size_t{1}, [](auto x, auto y) { return mul_sat(x, y); });
}

// The range of a reduce_sum of values in the range `x`: a sum of up to n of them, n the most
// elements reduced into one output
std::optional<sym::interval> reduce_sum_bounds(instruction_ref ins,
                                               const std::optional<sym::interval>& x)
{
    if(not x.has_value())
        return std::nullopt;
    const auto& in_shape = ins->inputs().front()->get_shape();
    if(in_shape.dynamic() and not in_shape.symbolic())
        return std::nullopt;
    auto n = max_elements(in_shape) / std::max<std::size_t>(max_elements(ins->get_shape()), 1);
    return *x * sym::interval{int64_t{0}, static_cast<int64_t>(n)};
}

// The range of values an instruction can hold, inferred from the ranges of its inputs, or nullopt
// when it cannot be bounded. sym_eval only follows values computed from shapes; this also bounds
// values computed from data, such as a count of selected elements.
struct value_bounds
{
    std::unordered_map<instruction_ref, std::optional<sym::interval>> cache;

    std::optional<sym::interval> operator()(instruction_ref ins)
    {
        auto it = cache.find(ins);
        if(it != cache.end())
            return it->second;
        auto result = compute(ins);
        // A value its type cannot hold would wrap or round at run time
        if(result.has_value() and not fits_type(ins->get_shape().type(), *result))
            result = std::nullopt;
        cache.emplace(ins, result);
        return result;
    }

    private:
    std::optional<sym::interval> input(instruction_ref ins, std::size_t i)
    {
        return (*this)(ins->inputs().at(i));
    }

    std::optional<sym::interval> compute(instruction_ref ins)
    {
        const auto& s = ins->get_shape();
        if((s.dynamic() and not s.symbolic()) or s.type() == shape::tuple_type)
            return std::nullopt;
        const auto value = ins->sym_eval();
        if(not value.empty())
        {
            const auto values = value.get().to_vector();
            if(values.empty())
                return std::nullopt;
            return std::accumulate(std::next(values.begin()),
                                   values.end(),
                                   values.front().eval_interval(),
                                   [](const sym::interval& r, const sym::expr& e) {
                                       return merge_bounds(r, e.eval_interval());
                                   });
        }
        if(ins->inputs().empty())
            return std::nullopt;
        const auto& name = ins->name();
        if(contains({"equal", "less", "greater", "not", "logical_and", "logical_or", "logical_xor"},
                    name))
            return bool_bounds();
        if(name == "convert")
            return convert_bounds(ins->inputs().front()->get_shape().type(),
                                  s.type(),
                                  s.type() == shape::bool_type ? std::nullopt : input(ins, 0));
        // Ops that only move or repeat the values of their first input
        if(contains({"identity",
                     "contiguous",
                     "squeeze",
                     "unsqueeze",
                     "reshape",
                     "reshape_lazy",
                     "flatten",
                     "transpose",
                     "slice",
                     "broadcast",
                     "multibroadcast",
                     "gather"},
                    name))
            return input(ins, 0);
        if(contains({"add", "sub", "mul", "min", "max"}, name))
            return binary_bounds(name, input(ins, 0), input(ins, 1));
        if(name == "where")
            return binary_bounds(name, input(ins, 1), input(ins, 2));
        if(name == "reduce_sum")
            return reduce_sum_bounds(ins, input(ins, 0));
        return std::nullopt;
    }
};

std::optional<sym::scalar> single_fixed_value(instruction_ref ins)
{
    auto value = ins->sym_eval();
    if(value.empty() or value.get_shape().elements() != 1)
        return std::nullopt;
    return sym::fixed_value(value.get()[0]);
}

// The most elements a dynamic_range can give: from a whole-number start up to a bounded limit,
// with a delta of 1. Nothing when it cannot be bounded within an int.
std::optional<int64_t> range_length_bound(instruction_ref ins, value_bounds& bounds)
{
    const auto start = single_fixed_value(ins->inputs().at(0));
    const auto delta = single_fixed_value(ins->inputs().at(2));
    if(not start.has_value() or not delta.has_value() or sym::to<double>(*delta) != 1)
        return std::nullopt;
    const auto limit     = bounds(ins->inputs().at(1));
    const double start_d = sym::to<double>(*start);
    const double whole   = std::trunc(start_d);
    if(not limit.has_value() or not std::isfinite(start_d) or whole < start_d or start_d < whole)
        return std::nullopt;
    const double length = std::ceil(sym::to<double>(limit->max) - start_d);
    if(not(length < std::numeric_limits<int>::max()))
        return std::nullopt;
    return std::max<int64_t>(static_cast<int64_t>(length), 0);
}

// The length symbols of dynamic_range instructions narrowed to the bound of their limit
substitutions bounded_range_lengths(const module& m)
{
    substitutions result;
    value_bounds bounds;
    for(auto ins : iterator_for(m))
    {
        if(ins->name() != "dynamic_range")
            continue;
        auto attributes = ins->get_operator().to_value();
        if(attributes.at("output_dim").is_null())
            continue;
        auto length = from_value<shape::dynamic_dimension>(attributes.at("output_dim")).sym_expr;
        if(length.name() != "variable")
            continue;
        auto bound = range_length_bound(ins, bounds);
        if(not bound.has_value() or *bound >= sym::to<int64_t>(length.eval_interval().max))
            continue;
        result.emplace(length, sym::var(sym::as_symbol(length).to_string(), {0, *bound}));
    }
    return result;
}

// Route each supported operation to the handler that owns its complete attribute rewrite.
operation_replacement make_operation_replacement(const operation& op, const substitutions& values)
{
    operation_replacement result = std::nullopt;
    auto find_and_replace        = [&](auto&& handler) {
        if(result)
            return;
        if(not handler.matches(op))
            return;
        result = handler.replace(op, values);
    };
    each_args(find_and_replace,
              dyn_slice_replacement{},
              broadcast_replacement{},
              shape_operation_replacement{},
              dynamic_range_replacement{},
              eval_expr_from_shape_replacement{},
              reshape_replacement{});
    return result;
}

} // namespace

// Unify mismatched symbolic dimensions that binary pointwise instructions require to be equal.
void simplify_symbolic_dimensions::apply(module& m) const
{
    // Collect the required dimension relationships into equivalence sets before mutating the
    // module.
    expression_sets sets;
    for(auto ins : iterator_for(m))
    {
        const auto& inputs = ins->inputs();
        if(inputs.size() != 2 or not ins->get_operator().attributes().contains("pointwise"))
            continue;
        const auto& x = inputs.front()->get_shape();
        const auto& y = inputs.back()->get_shape();
        if(not x.symbolic() or not y.symbolic() or x.ndim() != y.ndim())
            continue;
        migraphx::for_each(x.dyn_dims().begin(),
                           x.dyn_dims().end(),
                           y.dyn_dims().begin(),
                           [&](const auto& a, const auto& b) {
                               if(a.sym_expr != b.sym_expr)
                                   sets.merge(a.sym_expr, b.sym_expr);
                           });
    }

    // Choose one canonical expression for each equivalence set and map the other expressions to it.
    // A range whose limit is bounded gets the length bound as well; a length an equivalence set
    // already maps to another expression keeps that expression.
    auto range_lengths = bounded_range_lengths(m);
    substitutions values;
    const auto canonical = sets.get_substitutions();
    std::transform(
        canonical.begin(),
        canonical.end(),
        std::inserter(values, values.end()),
        [&](const auto& p) { return std::make_pair(p.first, p.second.subs(range_lengths)); });
    values.merge(range_lengths);
    if(values.empty())
        return;

    std::vector<instruction_ref> original;
    auto instructions = iterator_for(m);
    std::copy(instructions.begin(), instructions.end(), std::back_inserter(original));

    // Keep externally visible inputs and immutable leaves while rebuilding every computation with
    // canonical attributes and inputs.
    std::unordered_map<instruction_ref, instruction_ref> replacements;
    for(auto ins : original)
    {
        if(contains({"@literal", "@param", "@outline", "@comment"}, ins->name()))
            replacements.emplace(ins, ins);
    }
    auto outputs = m.add_instructions(
        original,
        &replacements,
        [&](module& mm,
            instruction_ref pos,
            const operation& op,
            const std::vector<instruction_ref>& inputs,
            const std::vector<module_ref>& module_inputs) {
            auto replacement = make_operation_replacement(op, values);
            return mm.insert_instruction(
                pos, replacement.has_value() ? *replacement : op, inputs, module_inputs);
        });
    for(const auto& [old_ins, new_ins] : replacements)
    {
        if(old_ins != new_ins)
            m.add_debug_symbols(new_ins, old_ins->get_debug_symbols());
    }
    m.replace_return(outputs);
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
