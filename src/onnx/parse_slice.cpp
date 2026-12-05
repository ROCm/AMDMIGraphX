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
#include <migraphx/onnx/op_parser.hpp>
#include <migraphx/onnx/checks.hpp>
#include <migraphx/op/slice.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/functional.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/tune_axis.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <unordered_map>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace onnx {

// The extent dyn_slice gives for a bound on an axis of length len
static int64_t clipped_bound(int64_t bound, int64_t len)
{
    if(bound < 0)
        bound += len;
    return std::clamp<int64_t>(bound, 0, len);
}

// The comparisons in `e` whose operands have none
static std::vector<sym::expr> innermost_comparisons(const sym::expr& e)
{
    std::vector<sym::expr> result;
    fix<bool>([&](auto self, const sym::expr& x) {
        bool nested = false;
        for(const auto& child : x.children())
            nested = self(child) or nested;
        const bool comparison = contains({"less_than", "equal_to"}, std::string{x.name()});
        if(comparison and not nested and not contains(result, x))
            result.push_back(x);
        return comparison or nested;
    })(e);
    return result;
}

// Whether `len` is the only symbol in `e`
static bool depends_only_on(const sym::expr& len, const sym::expr& e)
{
    const auto allowed = sym::find_variables(len);
    const auto vars    = sym::find_variables(e);
    return std::all_of(
        vars.begin(), vars.end(), [&](const auto& v) { return contains(allowed, v); });
}

// `a * len + b`, for a bound expression affine in the axis length
struct affine_in_length
{
    double a = 0;
    double b = 0;
};

static std::optional<affine_in_length> as_affine(const sym::expr& e, const sym::expr& len)
{
    if(const auto value = sym::fixed_value(e))
        return affine_in_length{0, sym::to<double>(*value)};
    if(sym::same_symbol(e, len))
        return affine_in_length{1, 0};
    const auto& children = e.children();
    if(e.name() == "+")
    {
        affine_in_length result;
        for(const auto& child : children)
        {
            const auto term = as_affine(child, len);
            if(not term.has_value())
                return std::nullopt;
            result.a += term->a;
            result.b += term->b;
        }
        return result;
    }
    if(e.name() == "*")
    {
        affine_in_length result{0, 1};
        for(const auto& child : children)
        {
            const auto factor = as_affine(child, len);
            if(not factor.has_value() or (factor->a != 0 and result.a != 0))
                return std::nullopt;
            result = {result.a * factor->b + factor->a * result.b, result.b * factor->b};
        }
        return result;
    }
    return std::nullopt;
}

// The length where `f` is 0, for a line that is not constant
static std::optional<double> root_of(const affine_in_length& f)
{
    if(f.a == 0)
        return std::nullopt;
    return -f.b / f.a;
}

// With whole-number coefficients the extents are exactly affine between the lengths checked
static bool has_whole_coefficients(const affine_in_length& f)
{
    return std::trunc(f.a) == f.a and std::trunc(f.b) == f.b;
}

static int64_t clamped_length(double x, int64_t lo, int64_t hi)
{
    return static_cast<int64_t>(std::clamp(x, static_cast<double>(lo), static_cast<double>(hi)));
}

// The lengths at which the extent of the bound or of a candidate can change: the ends of the
// range, and the integers around the comparison threshold and around each length where a branch
// value crosses 0, the length or its negative. Nothing when a branch or the comparison is not
// affine in the length with whole-number coefficients.
static std::optional<std::vector<int64_t>> critical_lengths(const sym::expr& len,
                                                            int64_t lo,
                                                            int64_t hi,
                                                            const sym::expr& comparison,
                                                            const std::vector<sym::expr>& branches)
{
    const auto& operands = comparison.children();
    if(operands.size() != 2)
        return std::nullopt;
    const auto left  = as_affine(operands.front(), len);
    const auto right = as_affine(operands.back(), len);
    if(not left.has_value() or not right.has_value())
        return std::nullopt;
    std::vector<affine_in_length> lines = {{left->a - right->a, left->b - right->b}};
    for(const auto& branch : branches)
    {
        const auto f = as_affine(branch, len);
        if(not f.has_value())
            return std::nullopt;
        lines.insert(lines.end(), {*f, {f->a - 1, f->b}, {f->a + 1, f->b}});
    }
    if(not std::all_of(lines.begin(), lines.end(), &has_whole_coefficients))
        return std::nullopt;
    std::vector<int64_t> result = {lo, hi};
    for(const auto& line : lines)
    {
        const auto root = root_of(line);
        if(not root.has_value())
            continue;
        result.push_back(clamped_length(std::floor(*root), lo, hi));
        result.push_back(clamped_length(std::ceil(*root), lo, hi));
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

// The symbolic value of a bound, with a comparison of the axis length resolved: a bound such as
// `n > 100 ? 100 : -1` for a clip to 100, computed with arithmetic as tf2onnx exports TF's
// pad_or_clip, becomes an expression of the length when one candidate gives the same extent as the
// bound for every length the axis can have
static std::optional<sym::expr> resolve_bound(const sym::expr& bound,
                                              const shape::dynamic_dimension& dim)
{
    const auto comparisons = innermost_comparisons(bound);
    if(comparisons.empty())
        return bound;
    if(comparisons.size() != 1 or not dim.is_symbolic() or dim.sym_expr.name() != "variable")
        return std::nullopt;
    const auto& len   = dim.sym_expr;
    const auto bounds = dim.get_interval();
    if(not depends_only_on(len, bound))
        return std::nullopt;

    std::vector<sym::expr> branches;
    for(int64_t outcome : {0, 1})
    {
        auto branch = bound.subs({{comparisons.front(), sym::lit(outcome)}});
        if(not innermost_comparisons(branch).empty())
            return std::nullopt;
        branches.push_back(branch);
    }
    // Only the axis length may vary: check each of its values, or, for a range too large to
    // enumerate, the lengths where the extent can change
    const int64_t lo = sym::to<int64_t>(bounds.min);
    const int64_t hi = sym::to<int64_t>(bounds.max);
    std::vector<int64_t> lengths;
    if(hi - lo <= (int64_t{1} << 16))
    {
        lengths.resize(hi - lo + 1);
        std::iota(lengths.begin(), lengths.end(), lo);
    }
    else
    {
        auto critical = critical_lengths(len, lo, hi, comparisons.front(), branches);
        if(not critical.has_value())
            return std::nullopt;
        lengths = std::move(*critical);
    }
    std::vector<sym::expr> candidates = {
        sym::min(len, branches[0]), sym::min(len, branches[1]), branches[0], branches[1]};
    auto matches = [&](const sym::expr& candidate) {
        return std::all_of(lengths.begin(), lengths.end(), [&](int64_t n) {
            std::unordered_map<sym::expr, sym::scalar> vars = {{len, sym::scalar{n}}};
            return clipped_bound(sym::to<int64_t>(candidate.eval(vars)), n) ==
                   clipped_bound(sym::to<int64_t>(bound.eval(vars)), n);
        });
    };
    auto found = std::find_if(candidates.begin(), candidates.end(), matches);
    if(found == candidates.end())
        return std::nullopt;
    return *found;
}

struct parse_slice : op_parser<parse_slice>
{

    std::vector<op_desc> operators() const { return {{"Slice"}}; }

    struct slice_desc
    {
        op::slice op;
        std::vector<instruction_ref> op_args;
        std::vector<int64_t> steps;
        std::vector<int64_t> raxes;

        void always_insert(instruction_ref arg) { op_args.insert(op_args.begin(), arg); }

        /**
         * Either insert argument into `this->op_args` or return the constant value of the argument
         */
        std::vector<int64_t> insert(instruction_ref arg)
        {
            std::vector<int64_t> result;
            migraphx::argument arg_value = arg->eval();
            if(arg_value.empty())
            {
                op_args.insert(op_args.begin(), arg);
            }
            else
            {
                arg_value.visit([&](auto s) { result.assign(s.begin(), s.end()); });
            }
            return result;
        }
    };

    /**
     * Slice a static or symbolic input by run-time starts and/or ends with dyn_slice. Each run-time
     * bound becomes a symbol bounded by its axis length, so the result has a symbolic shape rather
     * than a range-based one; ops such as TopK with a run-time k need a symbolic input. A static
     * input takes this path only with symbolic shapes enabled. Returns nullopt when this does not
     * apply: constant bounds, run-time axes, or non-unit steps.
     */
    static std::optional<instruction_ref>
    parse_runtime_bounds(onnx_parser& parser,
                         const onnx_parser::node_info& info,
                         const std::vector<instruction_ref>& args)
    {
        const auto& data_shape = args[0]->get_shape();
        if(args.size() < 3 or (data_shape.dynamic() and not data_shape.symbolic()))
            return std::nullopt;
        if(not data_shape.dynamic() and not parser.use_symbolic_shapes)
            return std::nullopt;
        const auto starts_arg = args[1]->eval();
        const auto ends_arg   = args[2]->eval();
        if(not starts_arg.empty() and not ends_arg.empty())
            return std::nullopt;
        const auto& starts_shape = args[1]->get_shape();
        const auto& ends_shape   = args[2]->get_shape();
        if(starts_shape.dynamic() or ends_shape.dynamic() or starts_shape.ndim() != 1 or
           starts_shape.lens() != ends_shape.lens())
            return std::nullopt;
        const auto n = starts_shape.elements();

        std::vector<int64_t> axes(n);
        if(args.size() >= 4)
        {
            const auto axes_arg = args[3]->eval();
            if(axes_arg.empty())
                return std::nullopt;
            axes = axes_arg.to_vector<int64_t>();
        }
        else if(contains(info.attributes, "axes"))
        {
            axes.clear();
            literal s = parser.parse_value(info.attributes.at("axes"));
            s.visit([&](auto v) { copy(v, std::back_inserter(axes)); });
        }
        else
        {
            std::iota(axes.begin(), axes.end(), int64_t{0});
        }
        if(axes.size() != n)
            return std::nullopt;

        if(args.size() >= 5)
        {
            const auto steps_arg = args[4]->eval();
            if(steps_arg.empty())
                return std::nullopt;
            const auto steps = steps_arg.to_vector<int64_t>();
            if(std::any_of(steps.begin(), steps.end(), [](auto s) { return s != 1; }))
                return std::nullopt;
        }

        auto bounds = [&](const argument& arg, const std::string& kind) {
            std::vector<int64_t> values;
            if(not arg.empty())
                values = arg.to_vector<int64_t>();
            std::vector<sym::expr> result;
            for(std::size_t i = 0; i < n; ++i)
            {
                if(not values.empty())
                {
                    result.push_back(sym::lit(values[i]));
                    continue;
                }
                auto axis   = tune_axis(data_shape.ndim(), axes[i], "PARSE_SLICE");
                int64_t len = data_shape.max_lens().at(axis);
                result.push_back(sym::var(
                    parser.symbol_names.allocate(info.name + "_" + kind + std::to_string(i)),
                    {0, len}));
            }
            return result;
        };
        return info.add_instruction(make_op("dyn_slice",
                                            {{"axes", axes},
                                             {"starts", to_value(bounds(starts_arg, "start"))},
                                             {"ends", to_value(bounds(ends_arg, "end"))}}),
                                    args[0],
                                    args[1],
                                    args[2]);
    }

    instruction_ref parse(const op_desc& /*opd*/,
                          onnx_parser& parser,
                          const onnx_parser::node_info& info,
                          const std::vector<instruction_ref>& args) const
    {
        const auto& data_shape = args[0]->get_shape();
        if(args.size() >= 3 and
           (data_shape.symbolic() or
            (not data_shape.dynamic() and (args[1]->eval().empty() or args[2]->eval().empty()))))
        {
            const auto starts = args[1]->sym_eval();
            const auto ends   = args[2]->sym_eval();
            std::optional<std::vector<int64_t>> axes;
            if(args.size() >= 4)
            {
                const auto axes_value = args[3]->sym_eval();
                if(not axes_value.empty())
                    axes = sym::fixed_values<int64_t>(axes_value.get());
            }
            else if(not starts.empty())
            {
                axes.emplace(starts.get_shape().elements());
                std::iota(axes->begin(), axes->end(), int64_t{0});
            }

            std::optional<std::vector<int64_t>> steps;
            if(args.size() >= 5)
            {
                const auto steps_value = args[4]->sym_eval();
                if(not steps_value.empty())
                    steps = sym::fixed_values<int64_t>(steps_value.get());
            }
            else if(axes.has_value())
            {
                steps.emplace(axes->size(), int64_t{1});
            }
            // A bound that depends on a comparison of the axis length is resolved; one that does
            // not resolve is left to parse_runtime_bounds
            if(not starts.empty() and not ends.empty() and axes.has_value() and
               steps.has_value() and starts.get_shape().elements() == axes->size() and
               ends.get_shape().elements() == axes->size() and steps->size() == axes->size() and
               all_of(*steps, [](auto step) { return step == 1; }))
            {
                // A static input has fixed dims, which resolve_bound leaves to the fallback
                const auto dims = args[0]->get_shape().to_symbolic().dyn_dims();
                auto resolve    = [&](const sym_argument& value) {
                    auto values = value.get().to_vector();
                    std::vector<sym::expr> result;
                    for(std::size_t i = 0; i < axes->size(); ++i)
                    {
                        auto axis = axes->at(i);
                        auto bound =
                            resolve_bound(values[i], dims.at(axis < 0 ? axis + dims.size() : axis));
                        if(not bound.has_value())
                            return std::optional<std::vector<sym::expr>>{};
                        result.push_back(*bound);
                    }
                    return std::make_optional(result);
                };
                auto starts_values = resolve(starts);
                auto ends_values   = resolve(ends);
                if(starts_values.has_value() and ends_values.has_value())
                    return info.add_instruction(make_op("dyn_slice",
                                                        {{"axes", *axes},
                                                         {"starts", to_value(*starts_values)},
                                                         {"ends", to_value(*ends_values)}}),
                                                args[0],
                                                args[1],
                                                args[2]);
            }
        }

        if(auto ins = parse_runtime_bounds(parser, info, args))
            return *ins;

        auto sd  = construct_slice_desc(parser, info, args);
        auto ins = info.add_instruction(sd.op, sd.op_args);
        if(not sd.raxes.empty())
        {
            ins = info.add_instruction(make_op("reverse", {{"axes", sd.raxes}}), ins);
        }
        // If any steps are other than default 1, add a "steps" op
        if(std::any_of(sd.steps.begin(), sd.steps.end(), [](auto s) { return std::abs(s) != 1; }))
        {
            std::vector<int64_t> nsteps;
            std::transform(sd.steps.begin(),
                           sd.steps.end(),
                           std::back_inserter(nsteps),
                           [](auto s) { return std::abs(s); });
            return info.add_instruction(make_op("step", {{"axes", sd.op.axes}, {"steps", nsteps}}),
                                        ins);
        }
        else
            return ins;
    }

    slice_desc construct_slice_desc(const onnx_parser& parser,
                                    onnx_parser::node_info info,
                                    std::vector<instruction_ref> args) const
    {
        slice_desc sd;

        // slice can have up to 5 inputs, we first check the 5th one
        // to decide whether MIGRAPHX can handle this slice.
        if(args.size() == 5)
        {
            migraphx::argument step_arg = args.back()->eval();
            check_arg_empty(step_arg, "PARSE_SLICE: cannot handle variable steps for slice");
            step_arg.visit([&](auto s) { sd.steps.assign(s.begin(), s.end()); });
        }

        if(args.size() >= 4)
        {
            sd.op.axes = sd.insert(args.at(3));
        }
        else if(contains(info.attributes, "axes"))
        {
            literal s = parser.parse_value(info.attributes.at("axes"));
            s.visit([&](auto v) { copy(v, std::back_inserter(sd.op.axes)); });
        }

        if(args.size() >= 3)
        {
            sd.op.ends = sd.insert(args.at(2));
        }
        else if(contains(info.attributes, "ends"))
        {
            literal s = parser.parse_value(info.attributes.at("ends"));
            s.visit([&](auto v) { copy(v, std::back_inserter(sd.op.ends)); });
        }

        if(args.size() >= 2)
        {
            sd.op.starts = sd.insert(args.at(1));
        }
        else if(contains(info.attributes, "starts"))
        {
            literal s = parser.parse_value(info.attributes.at("starts"));
            s.visit([&](auto v) { copy(v, std::back_inserter(sd.op.starts)); });
        }

        // data input argument
        sd.always_insert(args.at(0));

        // If axes arg is not given, the default is all of them.
        if(sd.op.axes.empty() and sd.op_args.size() <= 3)
        {
            std::vector<int64_t> axes(args[0]->get_shape().ndim());
            std::iota(axes.begin(), axes.end(), int64_t{0});
            sd.op.axes = axes;
        }

        if(std::any_of(sd.steps.begin(), sd.steps.end(), [](auto s) { return s != 1; }))
        {
            if(sd.op.starts.empty() or sd.op.ends.empty())
                MIGRAPHX_THROW(
                    "PARSE_SLICE: steps and variable starts and/or ends is not supported");
            if(sd.op.axes.empty())
                MIGRAPHX_THROW("PARSE_SLICE: steps and variable axes is not supported");
        }

        // If any axes have negative step, prepare to add a "reverse" op
        for(auto i : range(sd.steps.size()))
        {
            if(sd.steps[i] >= 0)
                continue;
            sd.op.starts[i] += 1;
            if(sd.op.starts[i] == 0)
                sd.op.starts[i] = INT_MAX;
            sd.op.ends[i] += 1;
            sd.raxes.push_back(sd.op.axes[i]);
            std::swap(sd.op.starts[i], sd.op.ends[i]);
        }
        return sd;
    }
};

} // namespace onnx
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
