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
 *
 */
#include <migraphx/gpu/prepare_mlir.hpp>
#include <migraphx/common.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/matcher.hpp>
#include <migraphx/module.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/ranges.hpp>
#include <algorithm>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

namespace {

struct find_reduce
{
    auto matcher() const { return match::name_contains("reduce"); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins            = r.result;
        auto reduce_op      = ins->get_operator().to_value();
        auto reduce_op_name = ins->get_operator().name();
        auto reduce_axes    = reduce_op["axes"].to_vector<size_t>();
        auto reduce_lens    = ins->get_shape().lens();
        auto in_shape       = ins->inputs().front()->get_shape();
        const auto& in_lens = in_shape.lens();
        assert(in_shape.standard());
        assert(reduce_lens.size() == in_lens.size());
        assert(std::adjacent_find(
                   reduce_axes.begin(), reduce_axes.end(), [](auto axis_1, auto axis_2) {
                       return axis_2 - axis_1 > 1;
                   }) == reduce_axes.end());

        std::vector<int64_t> new_rsp_dims;
        std::vector<int64_t> new_reduce_axes;
        for(const auto axis : range(in_shape.ndim()))
        {
            if(reduce_lens[axis] == in_lens[axis])
            {
                new_rsp_dims.push_back(in_lens[axis]);
            }
            else if(new_reduce_axes.empty())
            {
                assert(reduce_lens[axis] == 1);
                new_rsp_dims.push_back(-1);
                new_reduce_axes.push_back(axis);
            }
        }
        auto rsp_ins = m.insert_instruction(
            ins, migraphx::make_op("reshape", {{"dims", new_rsp_dims}}), ins->inputs().front());
        auto collapsed_reduce = m.insert_instruction(
            ins, migraphx::make_op(reduce_op_name, {{"axes", new_reduce_axes}}), rsp_ins);
        auto rsp_back = m.insert_instruction(
            ins, migraphx::make_op("reshape", {{"dims", reduce_lens}}), collapsed_reduce);
        m.replace_instruction(ins, rsp_back);
    }
};

struct find_leaky_relu
{
    auto matcher() const { return match::name("leaky_relu"); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto x_ins = ins->inputs().front();

        float alpha_f = ins->get_operator().to_value()["alpha"].to<float>();
        auto alpha     = m.add_literal(literal{{x_ins->get_shape().type(), {1}}, {alpha_f}});
        auto mul_alpha = insert_common_op(m, ins, make_op("mul"), {x_ins, alpha});
        if(alpha_f >= 0.0f and alpha_f <= 1.0f)
        {
            auto max_ins = insert_common_op(m, ins, make_op("max"), {x_ins, mul_alpha});
            m.replace_instruction(ins, max_ins);
        }
        else
        {
            auto zero    = m.add_literal(literal{{x_ins->get_shape().type(), {1}}, {0.0}});
            auto greater = insert_common_op(m, ins, make_op("greater"), {x_ins, zero});
            m.replace_instruction(ins, make_op("where"), {greater, x_ins, mul_alpha});
        }
    }
};

// mlir has issues sometime when the condition to `where` is not a bool. So this will convert the
// condition to a bool.
struct find_where
{
    auto matcher() const { return match::name("where"); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins      = r.result;
        auto cond_ins = ins->inputs().front();

        if(cond_ins->get_shape().type() == shape::bool_type)
            return;

        auto bool_cond_ins = m.insert_instruction(
            ins, make_op("convert", {{"target_type", shape::bool_type}}), cond_ins);

        m.replace_instruction(
            ins, make_op("where"), {bool_cond_ins, ins->inputs()[1], ins->inputs()[2]});
    }
};

// mlir requires literals to be in a standard shape.
struct find_nonstandard_literal
{
    auto matcher() const
    {
        return match::name("@literal")(match::not_standard_shape(),
                                       match::none_of(match::broadcast_shape()));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;
        auto arg = ins->get_literal().get_argument();
        shape s{arg.get_shape().type(), arg.get_shape().lens()};
        literal result;
        visit_all(arg)([&](auto x) { result = literal{s, x.to_vector()}; });
        m.replace_instruction(ins, m.add_literal(result));
    }
};

// The value of a clip bound that is constant and holds a single value (a scalar or a one-element
// literal, possibly broadcast).
std::optional<double> single_constant_value(instruction_ref ins)
{
    if(not ins->can_eval())
        return std::nullopt;
    auto arg = ins->eval();
    if(arg.empty())
        return std::nullopt;
    const auto& s = arg.get_shape();
    if(not s.scalar() and s.elements() != 1)
        return std::nullopt;
    std::optional<double> result;
    arg.visit([&](auto v) { result = static_cast<double>(v.front()); });
    return result;
}

// Bounds {lo, hi} of a clip whose min and max are both single constant values.
std::optional<std::pair<double, double>> constant_clip_bounds(instruction_ref clip)
{
    if(clip->inputs().size() != 3)
        return std::nullopt;
    auto lo = single_constant_value(clip->inputs()[1]);
    auto hi = single_constant_value(clip->inputs()[2]);
    if(not lo or not hi or *lo > *hi)
        return std::nullopt;
    return std::make_pair(*lo, *hi);
}

instruction_ref
insert_constant_clip(module& m, instruction_ref pos, instruction_ref x, double lo, double hi)
{
    auto t      = x->get_shape().type();
    auto lo_lit = m.add_literal(literal{{t, {1}}, {lo}});
    auto hi_lit = m.add_literal(literal{{t, {1}}, {hi}});
    return insert_common_op(m, pos, make_op("clip"), {x, lo_lit, hi_lit});
}

// clip(clip(x, a, b), c, d) -> clip(x, max(a, c), min(b, d)) when the two ranges overlap.
//
// Two clips in a row lower to an alternating max/min/max/min chain, which rocMLIR's clamp folding
// (RockToTTIR, rocmlirTriton release/rocm-rel-10.1) cannot handle: it aborts with "dialect
// conversion attempted to replace a root operation that has no parent block". Such chains appear
// when simplify_qdq turns quantizelinear/dequantizelinear pairs into clips and a reshape between
// two of them is removed later. One clip with the intersected range computes the same values.
struct find_clip_clip
{
    auto matcher() const
    {
        return match::name("clip")(match::arg(0)(match::name("clip").bind("inner")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins          = r.result;
        auto inner        = r.instructions["inner"];
        auto outer_bounds = constant_clip_bounds(ins);
        auto inner_bounds = constant_clip_bounds(inner);
        if(not outer_bounds or not inner_bounds)
            return;
        auto lo = std::max(inner_bounds->first, outer_bounds->first);
        auto hi = std::min(inner_bounds->second, outer_bounds->second);
        if(lo > hi)
            return;
        auto clip = insert_constant_clip(m, ins, inner->inputs().front(), lo, hi);
        m.replace_instruction(ins, clip);
    }
};

// relu(clip(x, a, b)) -> clip(x, max(a, 0), max(b, 0)), for the same reason as find_clip_clip:
// relu lowers to a max, so a clip followed by relu is also an alternating max/min/max chain.
struct find_relu_clip
{
    auto matcher() const
    {
        return match::name("relu")(match::arg(0)(match::name("clip").bind("inner")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins    = r.result;
        auto inner  = r.instructions["inner"];
        auto bounds = constant_clip_bounds(inner);
        if(not bounds)
            return;
        auto clip = insert_constant_clip(m,
                                         ins,
                                         inner->inputs().front(),
                                         std::max(bounds->first, 0.0),
                                         std::max(bounds->second, 0.0));
        m.replace_instruction(ins, clip);
    }
};

} // namespace

void prepare_mlir::apply(module& m) const
{
    match::find_matches(m, find_clip_clip{}, find_relu_clip{});
    match::find_matches(m, find_reduce{}, find_leaky_relu{});
    match::find_matches(m, find_where{}, find_nonstandard_literal{});
    run_passes(m, {dead_code_elimination{}});
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
