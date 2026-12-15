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
#include <migraphx/rewrite_reduce.hpp>
#include <migraphx/fp8_types.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/simplify_reshapes.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/module.hpp>
#include <migraphx/match/softmax.hpp>
#include <migraphx/matcher.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/common.hpp>
#include <migraphx/eliminate_common_subexpression.hpp>
#include <migraphx/eliminate_convert.hpp>
#include <migraphx/instruction_traversal.hpp>
#include <migraphx/shape_transform_descriptor.hpp>
#include <migraphx/unfold.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/functional.hpp>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_DISABLE_FP32_SOFTMAX);

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

namespace {

// Walk forward through single-consumer ops looking for an instruction with
// the given name. Returns start itself if it already matches.
std::optional<instruction_ref> find_downstream_named(instruction_ref start,
                                                     const std::string& target)
{
    auto path = get_output_path(start);
    auto it   = std::find_if(
        path.begin(), path.end(), [&](instruction_ref ins) { return ins->name() == target; });
    if(it == path.end())
        return std::nullopt;
    return *it;
}

// Walk backward through the data-flow chain looking for an instruction with
// the given name. Returns start itself if it already matches. Single-input ops
// are followed directly; multi-input ops follow the first non-constant,
// non-bool input.
std::optional<instruction_ref> find_upstream_named(instruction_ref start, const std::string& target)
{
    auto path = unfold(start, [](instruction_ref current) -> std::optional<instruction_ref> {
        const auto& inputs = current->inputs();
        if(inputs.empty())
            return std::nullopt;
        if(inputs.size() == 1)
            return inputs.front();
        auto it = std::find_if(inputs.begin(), inputs.end(), [](instruction_ref i) {
            return not i->can_eval() and i->get_shape().type() != shape::bool_type;
        });
        if(it == inputs.end())
            return std::nullopt;
        return *it;
    });
    auto it   = std::find_if(
        path.begin(), path.end(), [&](instruction_ref ins) { return ins->name() == target; });
    if(it == path.end())
        return std::nullopt;
    return *it;
}

// Scan the module for attention dots by matching the decomposed softmax
// pattern (match::softmax matches the final div). A softmax whose input
// reaches a dot upstream and whose output reaches another dot downstream
// identifies the Q*K^T and softmax*V dots of attention; both are marked so
// find_dot leaves them alone.
std::unordered_set<instruction_ref> collect_attention_dots(module& m)
{
    std::unordered_set<instruction_ref> result;
    for(auto ins : iterator_for(m))
    {
        auto r = match::match_instruction(m, ins, match::softmax());
        if(r.result == m.end())
            continue;
        auto x     = r.instructions["x"];
        auto q_dot = find_upstream_named(x, "dot");
        auto v_dot = find_downstream_named(ins, "dot");
        if(q_dot.has_value() and v_dot.has_value())
        {
            result.insert(*q_dot);
            result.insert(*v_dot);
        }
    }
    return result;
}

struct find_dot
{
    std::unordered_set<instruction_ref> attention_dots;

    auto matcher() const { return match::name("dot"); }

    // The rows multiplied by one b matrix: a b matrix broadcast along a batch
    // axis is shared by every a matrix on that axis, so the dot is a gemm with
    // that many more rows
    static std::size_t effective_rows(const shape& a_shape, const shape& b_shape)
    {
        auto nbatch = a_shape.ndim() - 2;
        return std::inner_product(
            a_shape.lens().begin(),
            a_shape.lens().begin() + nbatch,
            b_shape.strides().begin(),
            a_shape.lens().at(nbatch),
            std::multiplies<>{},
            [](std::size_t len, std::size_t stride) { return stride == 0 ? len : std::size_t{1}; });
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;
        if(attention_dots.count(ins) != 0)
            return;
        auto a_mat   = ins->inputs().front();
        auto b_mat   = ins->inputs().back();
        auto a_shape = a_mat->get_shape();
        auto b_shape = b_mat->get_shape();
        auto ndim    = a_shape.ndim();
        if(effective_rows(a_shape, b_shape) > 2)
            return;

        std::vector<int64_t> permutation(ndim);
        std::iota(permutation.begin(), permutation.end(), 0);
        std::swap(permutation.back(), permutation.at(ndim - 2));

        // If the b matrix is const foldable then make sure its a transposed layout unless its
        // broadcasting
        if(b_mat->can_eval() and not b_shape.transposed())
        {
            b_mat =
                m.insert_instruction(ins, make_op("layout", {{"permutation", permutation}}), b_mat);
        }

        auto a_unsqueeze =
            m.insert_instruction(ins, make_op("unsqueeze", {{"axes", {ndim - 1}}}), a_mat);
        auto b_transpose =
            m.insert_instruction(ins, make_op("transpose", {{"permutation", permutation}}), b_mat);
        auto b_unsqueeze =
            m.insert_instruction(ins, make_op("unsqueeze", {{"axes", {ndim - 2}}}), b_transpose);
        auto mul    = insert_common_op(m, ins, make_op("mul"), {a_unsqueeze, b_unsqueeze});
        auto reduce = m.insert_instruction(ins, make_op("reduce_sum", {{"axes", {ndim}}}), mul);
        m.replace_instruction(ins, make_op("squeeze", {{"axes", {ndim}}}), reduce);
    }
};

// Fold a small reduction of an affine function of another reduction into one
// reduction over both sets of axes, so the combining sum runs in the kernel
// of the first one: sum_j w_j (sum_i x_ij + b_j) = sum_ij w_j x_ij + sum_j w_j b_j,
// eg the weighted sum over the selected experts of a MoE layer.
struct find_reduce_affine_reduce
{
    /// A larger outer reduction would collapse the parallelism of the inner one
    static constexpr std::size_t max_outer_elements = 64;

    bool fast_math = false;

    auto matcher() const { return match::name("reduce_sum")(match::used_once()); }

    static std::vector<std::size_t> reduce_axes(instruction_ref reduce)
    {
        return reduce->get_operator().to_value().at("axes").to_vector<std::size_t>();
    }

    static bool is_view(instruction_ref ins)
    {
        return contains({"reshape", "squeeze", "unsqueeze"}, ins->name());
    }

    /// The ops from the inner reduce up to the outer reduce_sum reading the
    /// chain: pointwise ops affine in the chain value and views keeping its
    /// elements in order
    static optional<std::pair<std::vector<instruction_ref>, instruction_ref>>
    find_chain(instruction_ref inner)
    {
        const std::size_t max_length = 8;
        std::vector<instruction_ref> chain;
        auto cur = inner;
        while(chain.size() <= max_length)
        {
            if(cur->outputs().size() != 1)
                return nullopt;
            auto out = cur->outputs().front();
            if(out->name() == "reduce_sum")
                return std::make_pair(chain, out);
            if(not contains({"add", "sub", "mul", "neg"}, out->name()) and not is_view(out))
                return nullopt;
            // Both operands reading the chain is not affine
            if(out->inputs().size() == 2 and out->inputs().front() == out->inputs().back())
                return nullopt;
            chain.push_back(out);
            cur = out;
        }
        return nullopt;
    }

    /// The axes of the outer reduce on the inner reduce output: the views
    /// between them must keep each reduced axis a whole axis
    static optional<std::vector<std::size_t>> map_outer_axes(
        const std::vector<instruction_ref>& chain, instruction_ref inner, instruction_ref outer)
    {
        std::vector<operation> views;
        transform_if(
            chain.begin(),
            chain.end(),
            std::back_inserter(views),
            [](instruction_ref ins) { return is_view(ins); },
            [](instruction_ref ins) { return ins->get_operator(); });
        const auto& ilens = inner->get_shape().lens();
        const auto& olens = outer->inputs().front()->get_shape().lens();
        auto desc         = shape_transform_descriptor::create(ilens, views);
        if(desc.empty())
            return nullopt;
        // The unit dims of the views are attributed to the axes next to them
        auto dst_axes = [&](std::size_t i) {
            auto dst = desc.get_dst_axes_from_src(i);
            dst.erase(std::remove_if(dst.begin(), dst.end(), [&](auto a) { return olens[a] == 1; }),
                      dst.end());
            return dst;
        };
        std::vector<std::size_t> result;
        for(auto axis : reduce_axes(outer))
        {
            if(olens[axis] == 1)
                continue;
            auto is = range(ilens.size());
            auto it = std::find_if(is.begin(), is.end(), [&](auto i) {
                return dst_axes(i) == std::vector<std::size_t>{axis};
            });
            if(it == is.end())
                return nullopt;
            result.push_back(*it);
        }
        // Nothing left to fold when the outer reduce only covers unit dims
        if(result.empty())
            return nullopt;
        return result;
    }

    /// The scale and shift of the affine chain, absent when 1 and 0
    struct affine
    {
        optional<instruction_ref> scale = nullopt;
        optional<instruction_ref> shift = nullopt;
    };

    struct affine_builder
    {
        module* m;
        instruction_ref pos;

        instruction_ref insert(const operation& op,
                               const std::vector<instruction_ref>& inputs) const
        {
            return m->insert_instruction(pos, op, inputs);
        }

        /// The negated scale, a literal when the scale is one
        instruction_ref negate(const optional<instruction_ref>& x, const shape& s) const
        {
            if(x.has_value())
                return insert(make_op("neg"), {*x});
            auto one = m->add_literal(literal{shape{s.type(), {1}}, {-1}});
            return insert(make_op("multibroadcast", {{"out_lens", s.lens()}}), {one});
        }

        /// The affine value after the op reading cur
        optional<affine> apply(const affine& a, instruction_ref ins, instruction_ref cur) const
        {
            affine r = a;
            if(is_view(ins))
            {
                if(a.scale.has_value())
                    r.scale = insert(ins->get_operator(), {*a.scale});
                if(a.shift.has_value())
                    r.shift = insert(ins->get_operator(), {*a.shift});
                return r;
            }
            if(ins->name() == "neg")
            {
                r.scale = negate(a.scale, cur->get_shape());
                if(a.shift.has_value())
                    r.shift = insert(make_op("neg"), {*a.shift});
                return r;
            }
            bool cur_first = ins->inputs().front() == cur;
            auto c         = cur_first ? ins->inputs().back() : ins->inputs().front();
            if(ins->name() == "add")
            {
                r.shift = a.shift.has_value() ? insert(make_op("add"), {*a.shift, c}) : c;
            }
            else if(ins->name() == "mul")
            {
                r.scale = a.scale.has_value() ? insert(make_op("mul"), {*a.scale, c}) : c;
                if(a.shift.has_value())
                    r.shift = insert(make_op("mul"), {*a.shift, c});
            }
            else if(ins->name() == "sub" and cur_first)
            {
                r.shift = a.shift.has_value() ? insert(make_op("sub"), {*a.shift, c})
                                              : insert(make_op("neg"), {c});
            }
            else if(ins->name() == "sub")
            {
                r.shift = a.shift.has_value() ? insert(make_op("sub"), {c, *a.shift}) : c;
                r.scale = negate(a.scale, cur->get_shape());
            }
            else
            {
                return nullopt;
            }
            return r;
        }
    };

    void apply(module& m, const match::matcher_result& r) const
    {
        auto inner = r.result;
        auto chain = find_chain(inner);
        if(not chain.has_value())
            return;
        auto [ops, outer] = *chain;
        auto inner_axes   = reduce_axes(inner);
        auto outer_elements =
            outer->inputs().front()->get_shape().elements() / outer->get_shape().elements();
        if(outer_elements > max_outer_elements)
            return;
        auto outer_axes = map_outer_axes(ops, inner, outer);
        if(not outer_axes.has_value())
            return;
        if(any_of(*outer_axes, [&](auto axis) { return contains(inner_axes, axis); }))
            return;
        // Scaling the terms before the inner sum can overflow where the sum
        // itself cancels, so it needs relaxed math; negation is exact
        if(not fast_math and any_of(ops, [](instruction_ref ins) { return ins->name() == "mul"; }))
            return;
        affine_builder builder{&m, outer};
        affine a;
        auto cur = inner;
        for(auto ins : ops)
        {
            auto next = builder.apply(a, ins, cur);
            if(not next.has_value())
                return;
            a   = *next;
            cur = ins;
        }
        auto x = inner->inputs().front();
        if(a.scale.has_value())
        {
            // The scale is at the shape of the outer input, which only
            // differs from the inner reduce output by unit dims
            auto scale = m.insert_instruction(
                outer, make_op("reshape", {{"dims", inner->get_shape().lens()}}), *a.scale);
            scale = m.insert_instruction(
                outer, make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), scale);
            x = m.insert_instruction(outer, make_op("mul"), x, scale);
        }
        auto axes = inner_axes;
        axes.insert(axes.end(), outer_axes->begin(), outer_axes->end());
        std::sort(axes.begin(), axes.end());
        auto result = m.insert_instruction(outer, make_op("reduce_sum", {{"axes", axes}}), x);
        if(a.shift.has_value())
        {
            // The shift is summed over the outer axes in the space of the
            // inner reduce as well, so the two reductions share their layout
            // and the reduce fusion can place them in one kernel
            auto shift = m.insert_instruction(
                outer, make_op("reshape", {{"dims", inner->get_shape().lens()}}), *a.shift);
            shift =
                m.insert_instruction(outer, make_op("reduce_sum", {{"axes", *outer_axes}}), shift);

            result = m.insert_instruction(outer, make_op("add"), result, shift);
        }
        const auto& lens = outer->get_shape().lens();
        if(result->get_shape().lens() != lens)
            result = m.insert_instruction(outer, make_op("reshape", {{"dims", lens}}), result);
        m.replace_instruction(outer, result);
    }
};

struct find_logsoftmax
{
    auto matcher() const { return match::name("logsoftmax"); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins  = r.result;
        auto op   = ins->get_operator().to_value();
        auto axis = op["axis"].to<std::int64_t>();

        auto input   = ins->inputs().front();
        auto softmax = m.insert_instruction(ins, make_op("softmax", {{"axis", axis}}), input);
        m.replace_instruction(ins, make_op("log"), softmax);
    }
};

struct find_softmax
{
    auto matcher() const { return match::name("softmax"); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins  = r.result;
        auto op   = ins->get_operator().to_value();
        auto axis = op["axis"].to<std::int64_t>();

        auto input = ins->inputs().front();
        auto max   = m.insert_instruction(ins, make_op("reduce_max", {{"axes", {axis}}}), input);
        auto maxb  = m.insert_instruction(
            ins, make_op("multibroadcast", {{"out_lens", input->get_shape().lens()}}), max);
        auto sub  = m.insert_instruction(ins, make_op("sub"), input, maxb);
        auto exp  = m.insert_instruction(ins, make_op("exp"), sub);
        auto sum  = m.insert_instruction(ins, make_op("reduce_sum", {{"axes", {axis}}}), exp);
        auto sumb = m.insert_instruction(
            ins, make_op("multibroadcast", {{"out_lens", input->get_shape().lens()}}), sum);
        m.replace_instruction(ins, make_op("div"), exp, sumb);
    }
};

// Extend the FP32 upcast range from the dot output through mul/where to
// softmax. Prevents FP16 overflow in Q*K attention dot products for models
// with large k_proj.bias values (e.g. Qwen, DeepSeek).
//
// The dot stays as dot(f16,f16)->f16. A convert(f16->f32) is inserted on
// its output, and the intermediate ops (mul, where) are upcasted to f32.
// MFMA/WMMA accumulates in f32 internally; when fused into an attention
// kernel, rocMLIR's RemoveRedundantCasts pass preserves the f32 accumulator.
//
// Runs before find_softmax_base_ops so that the softmax internals
// (reduce_max through div) are still in f16 when find_softmax_base_ops
// processes them.
struct find_dot_softmax_fp32
{
    auto matcher() const { return match::softmax(); }

    // Walk backwards from the softmax input through the attention chain
    // to find an upstream dot. At each step, follows the non-constant,
    // non-bool input (the attention data path), skipping constants (scale,
    // -inf literals) and bool inputs (where conditions/masks).
    static std::optional<instruction_ref> find_upstream_dot(instruction_ref inp)
    {
        auto step = [](instruction_ref current) -> std::optional<instruction_ref> {
            if(current->name() == "dot")
                return std::nullopt;
            if(current->inputs().size() == 1)
                return current->inputs().front();
            auto it = std::find_if(
                current->inputs().begin(), current->inputs().end(), [](instruction_ref input) {
                    return not input->can_eval() and input->get_shape().type() != shape::bool_type;
                });
            if(it == current->inputs().end())
                return std::nullopt;
            return *it;
        };
        auto chain = unfold(inp, step);
        auto it    = std::find_if(
            chain.begin(), chain.end(), [](instruction_ref ins) { return ins->name() == "dot"; });
        if(it != chain.end())
            return *it;
        return std::nullopt;
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto inp      = r.instructions["x"];
        auto inp_type = inp->get_shape().type();

        if(contains({shape::float_type, shape::double_type}, inp_type))
            return;

        auto dot_opt = find_upstream_dot(inp);
        if(not dot_opt.has_value())
            return;

        // Upcast ops between dot (exclusive) and inp (inclusive)
        auto dot_ins  = *dot_opt;
        auto pre_inss = find_instructions_between(dot_ins, inp, &m);

        for(const auto& ins : pre_inss)
        {
            if(ins == dot_ins)
                continue;

            std::vector<instruction_ref> ins_inputs_up;
            std::transform(
                ins->inputs().begin(),
                ins->inputs().end(),
                std::back_inserter(ins_inputs_up),
                [&](auto i) {
                    if(i->get_shape().type() == shape::bool_type or
                       i->get_shape().type() == shape::float_type)
                        return i;
                    return m.insert_instruction(
                        ins, make_op("convert", {{"target_type", shape::float_type}}), i);
                });

            auto ins_up = m.insert_instruction(ins, ins->get_operator(), ins_inputs_up);
            m.replace_instruction(
                ins, make_op("convert", {{"target_type", ins->get_shape().type()}}), ins_up);
        }
    }
};

struct find_softmax_base_ops
{
    bool full_precision;

    auto matcher() const { return match::softmax(); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto div             = r.result;
        auto inp             = r.instructions["x"];
        auto inp_type        = inp->get_shape().type();
        auto requires_upcast = not contains({shape::float_type, shape::double_type}, inp_type);

        if(not requires_upcast)
            return;

        auto softmax_inss = find_instructions_between(inp, div, &m);

        for(const auto& ins : softmax_inss)
        {
            if(ins == inp)
                continue;

            // Upcast inputs
            std::vector<instruction_ref> ins_inputs_up;
            std::transform(
                ins->inputs().begin(),
                ins->inputs().end(),
                std::back_inserter(ins_inputs_up),
                [&](auto i) {
                    return m.insert_instruction(
                        ins, make_op("convert", {{"target_type", shape::float_type}}), i);
                });

            // Duplicate instruction to perform op in higher precision
            auto ins_up = m.insert_instruction(ins, ins->get_operator(), ins_inputs_up);

            // replace original ins with downcast to preserve graph validity
            m.replace_instruction(
                ins, make_op("convert", {{"target_type", ins->get_shape().type()}}), ins_up);
        }
    }
};

struct find_reduce_mean_variance
{
    // Shape transforms that preserve the linear element order, so equal-shaped
    // reductions through them group the elements identically on both sides of
    // the pattern.
    static const auto& reshaper_names()
    {
        static const std::unordered_set<std::string> names = {
            "reshape", "squeeze", "unsqueeze", "flatten", "contiguous"};
        return names;
    }

    static const auto& broadcast_names()
    {
        static const std::unordered_set<std::string> names = {
            "broadcast", "multibroadcast", "contiguous"};
        return names;
    }

    static const auto& broadcaster_names()
    {
        static const auto names = [] {
            auto ns = reshaper_names();
            ns.insert(broadcast_names().begin(), broadcast_names().end());
            return ns;
        }();
        return names;
    }

    auto matcher() const
    {
        auto reduce_mean  = match::name("reduce_mean");
        auto mean         = match::skip(match::name(broadcaster_names()))(reduce_mean.bind("mean"));
        auto mean_operand = match::all_of(match::any().bind("mean_head"), mean);
        auto x_minus_mean =
            match::name("sub")(match::arg(0)(match::any().bind("x")), match::arg(1)(mean_operand));
        auto pow_x_minus_mean =
            match::name("pow")(match::arg(0)(x_minus_mean), match::arg(1)(match::has_value(2.0f)))
                .bind("sq");
        auto mul_x_minus_mean =
            match::name("mul")(match::same_inputs(), match::arg(0)(x_minus_mean)).bind("sq");
        auto sqdiff =
            match::name("sqdiff")(match::either_arg(0, 1)(match::any().bind("x"), mean_operand))
                .bind("sq");
        auto squared_diff  = match::any_of(pow_x_minus_mean, mul_x_minus_mean, sqdiff);
        auto skip_reshapes = match::skip(match::name(reshaper_names()));
        return reduce_mean(match::arg(0)(skip_reshapes(squared_diff)));
    }

    // The ops that transform last into start, found by walking the
    // single-input chain upstream from start and returned in application
    // order; nullopt if an op is not in allowed or last is never reached.
    static std::optional<std::vector<operation>> chain_transform_ops(
        instruction_ref start, instruction_ref last, const std::unordered_set<std::string>& allowed)
    {
        auto path = get_input_path(start);
        auto it   = std::find_if(path.begin(), path.end(), [&](instruction_ref ins) {
            return ins == last or not contains(allowed, ins->name());
        });
        if(it == path.end() or *it != last)
            return std::nullopt;
        std::vector<operation> ops;
        std::transform(path.begin(), it, std::back_inserter(ops), [](instruction_ref ins) {
            return ins->get_operator();
        });
        std::reverse(ops.begin(), ops.end());
        return ops;
    }

    // The mean must be broadcast back so that every element of x is paired
    // with the mean of its own reduction group: the broadcast chain must be
    // equivalent to broadcasting in the reduction space and reshaping to x.
    static bool
    aligned_mean_broadcast(instruction_ref mean_head, instruction_ref x_ins, instruction_ref mean)
    {
        auto bcast_ops = chain_transform_ops(mean_head, mean, broadcaster_names());
        if(not bcast_ops.has_value())
            return false;
        const auto& reduce_lens         = mean->inputs().front()->get_shape().lens();
        std::vector<operation> expected = {
            make_op("multibroadcast", {{"out_lens", reduce_lens}}),
            make_op("reshape", {{"dims", x_ins->get_shape().lens()}})};
        const auto& mean_lens = mean->get_shape().lens();
        return optimize_shape_transforms(mean_lens, *bcast_ops) ==
               optimize_shape_transforms(mean_lens, expected);
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins       = r.result;
        auto x_ins     = r.instructions["x"];
        auto mean      = r.instructions["mean"];
        auto sq        = r.instructions["sq"];
        auto mean_head = r.instructions["mean_head"];

        if(ins->get_operator() != mean->get_operator())
            return;

        auto reduce_input = ins->inputs().front();
        auto mean_input   = mean->inputs().front();

        // A plain broadcast back onto x itself is aligned by construction and
        // needs no shape queries, so it also works for dynamic shapes
        bool direct = reduce_input == sq and mean_input == x_ins and
                      chain_transform_ops(mean_head, mean, broadcast_names()).has_value();
        if(not direct)
        {
            if(ins->get_shape().dynamic() or x_ins->get_shape().dynamic())
                return;
            // Both reductions must group elements identically: same input dims,
            // reached only through order-preserving reshapes
            if(reduce_input->get_shape().lens() != mean_input->get_shape().lens())
                return;
            if(x_ins->get_shape().lens() != sq->get_shape().lens())
                return;
            if(not chain_transform_ops(mean_input, x_ins, reshaper_names()).has_value())
                return;
            if(not aligned_mean_broadcast(mean_head, x_ins, mean))
                return;
        }

        auto x2 = m.insert_instruction(ins, make_op("mul"), x_ins, x_ins);
        if(not direct)
        {
            const auto& rlens = reduce_input->get_shape().lens();
            if(x2->get_shape().lens() != rlens)
                x2 = m.insert_instruction(ins, make_op("reshape", {{"dims", rlens}}), x2);
        }
        auto mean_x2  = m.insert_instruction(ins, mean->get_operator(), x2);
        auto mean_x_2 = m.insert_instruction(ins, make_op("mul"), mean, mean);
        auto variance = m.insert_instruction(ins, make_op("sub"), mean_x2, mean_x_2);
        // mean(x^2) - mean(x)^2 is a single-pass variance formula, so it can round
        // slightly negative from cancellation even though the true variance can't be
        // negative; clamp before any downstream rsqrt(variance + eps) sees it.
        auto zero             = m.add_literal(literal{shape{variance->get_shape().type()}, {0}});
        auto variance_clamped = insert_common_op(m, ins, make_op("max"), {variance, zero});
        m.replace_instruction(ins, variance_clamped);
    }
};

// Figure out if a wider accumulator type is needed based on `reduce`, `type` and number of reduced
// elements `n`. All fp8 types need a wider accumulator. fp16 reduce_prod needs wider accumulator
// because it has a smaller exponent range than fp32. True for fp16 or bf16 reduce_sum if `n` >
// wide_reduce_elements_threshold
bool needs_wide_accumulator(const std::string& reduce, shape::type_t type, std::size_t n)
{
    constexpr std::size_t wide_reduce_elements_threshold = 16384;
    if(contains(fp8_types{}.get(), type))
    {
        return true;
    }
    if(reduce == "reduce_prod" and type == shape::half_type)
        return true;
    if(type == shape::half_type or type == shape::bf16_type)
    {
        return n > wide_reduce_elements_threshold;
    }
    return false;
}

// Change the accumulator type to float for reductions over low precision floating point types when
// needed.
struct find_low_precision_reduce
{
    auto matcher() const { return match::name("reduce_sum", "reduce_prod"); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto input = ins->inputs().front();
        auto type  = input->get_shape().type();
        auto n     = input->get_shape().elements() / ins->get_shape().elements();
        bool widen = needs_wide_accumulator(ins->name(), type, n);
        if(not widen)
            return;

        auto wide = m.insert_instruction(
            ins, make_op("convert", {{"target_type", shape::float_type}}), input);
        auto reduce = m.insert_instruction(ins, ins->get_operator(), wide);
        m.replace_instruction(
            ins, make_op("convert", {{"target_type", ins->get_shape().type()}}), reduce);
    }
};

// Replace `reduce_mean` with `reduce_sum` and change the accumulator type when needed.
struct find_reduce_mean
{
    auto matcher() const { return match::name("reduce_mean"); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto op    = ins->get_operator().to_value();
        auto axes  = op["axes"].to_vector<std::int64_t>();
        auto input = ins->inputs().front();

        bool is_integral = false;
        double max_n     = 0;
        std::size_t size = 0;
        input->get_shape().visit_type([&](auto t) {
            is_integral = t.is_integral();
            max_n       = t.max();
            size        = t.size();
        });

        auto n = input->get_shape().elements() / ins->get_shape().elements();

        // Integral types widen for an 8 bit type, or for a 16 bit one once the count is a large
        // enough fraction of what the type can hold.
        // A mean is a sum, so floating point follows needs_wide_accumulator.
        bool widen = is_integral
                         ? (size == 1 or (n >= max_n / 4 and size < 3))
                         : needs_wide_accumulator(ins->name(), input->get_shape().type(), n);
        if(widen)
        {
            shape::type_t t = is_integral ? shape::int32_type : shape::float_type;
            input = m.insert_instruction(ins, make_op("convert", {{"target_type", t}}), input);
        }

        auto n_literal = m.add_literal(literal{{input->get_shape().type(), {1}}, {n}});
        if(is_integral)
        {
            auto reduce_sum =
                m.insert_instruction(ins, make_op("reduce_sum", {{"axes", axes}}), input);
            auto div = insert_common_op(m, ins, make_op("div"), {reduce_sum, n_literal});
            m.replace_instruction(
                ins, make_op("convert", {{"target_type", ins->get_shape().type()}}), div);
        }
        else
        {
            auto new_input = insert_common_op(m, ins, make_op("div"), {input, n_literal});
            auto reduce_sum =
                m.insert_instruction(ins, make_op("reduce_sum", {{"axes", axes}}), new_input);
            m.replace_instruction(
                ins, make_op("convert", {{"target_type", ins->get_shape().type()}}), reduce_sum);
        }
    }
};

// In a low precision type, sum(a) - sum(b)^2 (for example the variance mean(x*x) - mean(x)^2)
// can overflow, and loses precision when the two terms are close, so calculate it in float:
// convert(sum(float(a)) - sum(float(b))^2). When a sum is not already float, the pointwise
// instructions that only calculate its input are done in float, and sum(b) is replaced with
// convert(sum(float(b))).
struct find_low_precision_sum_sub_square
{
    auto matcher() const
    {
        auto sum = [](const std::string& name) {
            return match::skip(match::name("convert"))(match::name("reduce_sum").bind(name));
        };
        auto sum_b  = match::arg(0)(sum("sum_b"));
        auto two    = match::arg(1)(match::has_value(2.0f));
        auto square = match::any_of(match::name("mul")(match::same_inputs(), sum_b),
                                    match::name("pow")(sum_b, two));
        return match::name("sub")(match::arg(0)(sum("sum_a")), match::arg(1)(square));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto type  = ins->get_shape().type();
        auto sum_a = r.instructions["sum_a"];
        auto sum_b = r.instructions["sum_b"];
        // sum_a is replaced in place by float_sum, and skip(convert) can match an integral
        // reduce_sum
        if(contains({shape::float_type, shape::double_type}, type) or shape::is_integral(type) or
           sum_a == sum_b or shape::is_integral(sum_a->get_shape().type()) or
           shape::is_integral(sum_b->get_shape().type()))
            return;
        // Each float instruction is inserted after the instruction that it replaces
        std::unordered_map<instruction_ref, instruction_ref> floats;
        auto to_float  = fix<instruction_ref>([&](auto self, instruction_ref i) -> instruction_ref {
            auto t = i->get_shape().type();
            // Bool and integral inputs (for example the condition of where) do not change
            if(t == shape::float_type or shape::is_integral(t))
                return i;
            if(contains(floats, i))
                return floats.at(i);
            if(contains({"convert", "bit_cast"}, i->name()) or i->outputs().size() != 1 or
               not i->get_operator().attributes().get("pointwise", false))
                return floats[i] = m.insert_instruction(
                           std::next(i),
                           make_op("convert", {{"target_type", shape::float_type}}),
                           i);
            auto inputs = i->inputs();
            std::transform(
                inputs.begin(), inputs.end(), inputs.begin(), [&](auto in) { return self(in); });
            return floats[i] = m.insert_instruction(std::next(i), i->get_operator(), inputs);
        });
        auto float_sum = [&](instruction_ref sum) {
            if(sum->get_shape().type() == shape::float_type)
                return sum;
            auto sumf =
                m.insert_instruction(sum, sum->get_operator(), to_float(sum->inputs().front()));
            m.replace_instruction(
                sum, make_op("convert", {{"target_type", sum->get_shape().type()}}), sumf);
            return sumf;
        };
        auto sum_af   = float_sum(sum_a);
        auto sum_bf   = float_sum(sum_b);
        auto sum_b2   = m.insert_instruction(ins, make_op("mul"), sum_bf, sum_bf);
        auto variance = m.insert_instruction(ins, make_op("sub"), sum_af, sum_b2);
        m.replace_instruction(ins, make_op("convert", {{"target_type", type}}), variance);
    }
};

} // namespace

void rewrite_reduce::apply(module& m) const
{
    match::find_matches(m, find_logsoftmax{});
    match::find_matches(m, find_softmax{}, find_reduce_mean_variance{});
    // Match the decomposed softmax pattern to identify dots participating in
    // attention (Q*K^T and softmax*V) so find_dot can skip them.
    if(enable_skinny_dot)
        match::find_matches(m, find_dot{collect_attention_dots(m)});
    match::find_matches(m, find_reduce_affine_reduce{.fast_math = fast_math});

    if(not enabled(MIGRAPHX_DISABLE_FP32_SOFTMAX{}))
    {
        match::find_matches(m, find_dot_softmax_fp32{});
        match::find_matches(m, find_softmax_base_ops{});
        migraphx::run_passes(m,
                             {migraphx::eliminate_convert{},
                              migraphx::dead_code_elimination{},
                              migraphx::eliminate_common_subexpression{}});
    }

    match::find_matches(m, find_low_precision_reduce{});
    match::find_matches(m, find_reduce_mean{});
    match::find_matches(m, find_low_precision_sum_sub_square{});
    migraphx::run_passes(m, {simplify_reshapes{}});
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
