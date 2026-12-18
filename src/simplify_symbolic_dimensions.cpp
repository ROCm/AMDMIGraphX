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
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/dim_like.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/operation.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/functional.hpp>

#include <algorithm>
#include <array>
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
            // An expression that the ops compute, such as n + 1, is kept over a plain symbol, as
            // the ops recompute it from their inputs; the choice then does not depend on the order
            // of the operands
            auto computed  = std::find_if(members.begin(), members.end(), [&](auto i) {
                return expressions[i].name() != "variable";
            });
            auto canonical = computed != members.end() ? *computed : members.front();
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

// Unify symbolic dimensions that pointwise and multibroadcast instructions require to be equal.
void simplify_symbolic_dimensions::apply(module& m) const
{
    // Collect the required dimension relationships into equivalence sets before mutating the
    // module.
    expression_sets sets;
    for(auto ins : iterator_for(m))
    {
        const auto& inputs = ins->inputs();
        if(inputs.size() < 2)
            continue;
        const bool broadcast = ins->name() == "multibroadcast";
        if(not broadcast and not ins->get_operator().attributes().contains("pointwise"))
            continue;
        const auto& x = broadcast ? ins->get_shape() : inputs.front()->get_shape();
        if(not x.symbolic())
            continue;
        // Broadcast inputs align with the trailing output dimensions. A unit axis may expand.
        auto first = broadcast ? inputs.begin() : std::next(inputs.begin());
        std::for_each(first, inputs.end(), [&](auto input) {
            const auto& y = input->get_shape();
            if(not y.symbolic() or (broadcast ? y.ndim() > x.ndim() : y.ndim() != x.ndim()))
                return;
            migraphx::for_each(x.dyn_dims().end() - y.ndim(),
                               x.dyn_dims().end(),
                               y.dyn_dims().begin(),
                               [&](const auto& a, const auto& b) {
                                   if(a.sym_expr == b.sym_expr or (broadcast and b == 1))
                                       return;
                                   sets.merge(a.sym_expr, b.sym_expr);
                               });
        });
    }

    // Choose one canonical expression for each equivalence set and map the other expressions to it.
    auto values = sets.get_substitutions();
    if(values.empty())
        return;

    std::vector<instruction_ref> original;
    auto instructions = iterator_for(m);
    std::copy(instructions.begin(), instructions.end(), std::back_inserter(original));

    // Keep the immutable leaves while rebuilding every computation with canonical attributes and
    // inputs.
    std::unordered_map<instruction_ref, instruction_ref> replacements;
    bool params_changed = false;
    for(auto ins : original)
    {
        if(not contains({"@literal", "@param", "@outline", "@comment"}, ins->name()))
            continue;
        // A parameter with a replaced symbol takes the canonical one. Its lengths stay the same,
        // since the two symbols are equal at run time.
        const auto& s = ins->get_shape();
        if(ins->name() == "@param" and s.symbolic())
        {
            auto canonical = substitute_shape(s, values);
            if(canonical != s)
            {
                // The strides of a standard shape are recomputed, as a stride may be an
                // expanded form of a replaced expression
                if(s.standard())
                    canonical = shape{s.type(), canonical.dyn_dims()};
                m.set_parameter_shape(ins, canonical);
                params_changed = true;
            }
        }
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
    // The instructions that were rebuilt read the parameters with their old shapes
    if(params_changed)
        dead_code_elimination{}.apply(m);
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
