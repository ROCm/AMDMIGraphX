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
#include <migraphx/simplify_algebra.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/program.hpp>
#include <migraphx/op/concat.hpp>
#include <migraphx/op/slice.hpp>
#include <migraphx/op/pad.hpp>
#include <migraphx/op/convolution.hpp>
#include <migraphx/op/broadcast.hpp>
#include <migraphx/op/reshape.hpp>
#include <migraphx/op/transpose.hpp>
#include <migraphx/matcher.hpp>
#include <migraphx/common.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/shape_transform_descriptor.hpp>
#include <migraphx/unfold.hpp>
#include <migraphx/optional.hpp>
#include <migraphx/float_equal.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/permutation.hpp>

#include <migraphx/algorithm.hpp>
#include <migraphx/output_iterator.hpp>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

static auto lit_broadcast()
{
    return match::opaque(match::any_of(match::is_constant(), match::name("broadcast")));
}
static auto not_lit_broadcast()
{
    return match::opaque(match::none_of(match::is_constant(), match::name("broadcast")));
}
static auto op_lit_broadcast(std::string op, std::string x, std::string y)
{
    return match::opaque(match::name(std::move(op))(match::either_arg(0, 1)(
        lit_broadcast().bind(std::move(x)), not_lit_broadcast().bind(std::move(y)))));
}

static auto conv_const_weights()
{
    return match::opaque(match::name("convolution")(
        match::used_once(),
        match::args(match::none_of(match::is_constant()), match::is_constant().bind("w"))));
}

static bool is_from_int4(instruction_ref start)
{
    return fix<bool>([&](auto self, instruction_ref ins) {
        auto aliases = instruction::get_output_alias(ins);
        return std::any_of(aliases.begin(), aliases.end(), [&](instruction_ref alias) {
            if(contains({"reshape", "dequantizelinear"}, alias->name()))
                return self(alias->inputs().front());
            if(alias->name() == "concat")
                return all_of(alias->inputs(), self);
            return alias->name() == "unpack_int4";
        });
    })(start);
}

static auto from_int4()
{
    return match::make_predicate_matcher([](instruction_ref ins) { return is_from_int4(ins); });
}

static auto not_from_int4() { return match::opaque(match::none_of(from_int4())); }

static auto reduction() { return match::name_contains("reduce"); }

// Check that we wont concat constants across a broadcasted axis, since this leads to bad const
// folding
static bool concat_args_foldable(const std::vector<instruction_ref>& args, std::size_t axis)
{
    // Its ok if they are all scalars, TODO: Check if the axis is the same dim
    if(std::all_of(
           args.begin(), args.end(), [](instruction_ref x) { return x->get_shape().scalar(); }))
        return true;
    // Its also ok if no broadcast expands the data, i.e. every zero stride is on a length 1 axis
    if(std::all_of(args.begin(), args.end(), [](instruction_ref x) {
           const auto& s = x->get_shape();
           return std::equal(
               s.lens().begin(),
               s.lens().end(),
               s.strides().begin(),
               [](std::size_t len, std::size_t stride) { return stride != 0 or len == 1; });
       }))
        return true;
    // TODO: Allow concat across broadcasted axis if all them are the same size
    return std::none_of(args.begin(), args.end(), [&](instruction_ref x) {
        return x->get_shape().strides()[axis] == 0;
    });
}

template <class Iterator>
static bool concat_const_foldable(Iterator start, Iterator last, std::size_t iaxis)
{
    auto n = (*start)->inputs().size();
    return all_of(range(n), [&](auto i) {
        std::vector<instruction_ref> args;
        std::transform(start, last, std::back_inserter(args), [&](instruction_ref x) {
            return x->inputs().at(i);
        });
        if(not std::all_of(
               args.begin(), args.end(), [](instruction_ref x) { return x->can_eval(); }))
            return true;
        return concat_args_foldable(args, iaxis);
    });
}

// conv(x, w) * a => conv(x, a * w)
struct find_mul_conv
{
    auto matcher() const
    {
        return match::name("mul")(
            match::either_arg(0, 1)(conv_const_weights().bind("conv"),
                                    match::name("broadcast", "multibroadcast").bind("a")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins      = r.result;
        auto conv_ins = r.instructions["conv"];
        auto a_ins    = r.instructions["a"];
        auto w_ins    = r.instructions["w"];

        const auto& a_input_lens = a_ins->inputs().front()->get_shape().lens();

        std::size_t num_not_one_dims = std::count_if(
            a_input_lens.cbegin(), a_input_lens.cend(), [](auto dim) { return dim != 1; });
        if(num_not_one_dims > 1)
            return;

        // check broadcasted along channels
        const auto& a_lens    = a_ins->get_shape().lens();
        const auto& a_strides = a_ins->get_shape().strides();

        auto is_broadcasted_axis = [](auto len, auto stride) { return len == 1 or stride == 0; };

        if(a_strides.at(1) != 1)
            return;

        if(not is_broadcasted_axis(a_lens.front(), a_strides.front()))
            return;

        if(not std::equal(a_lens.begin() + 2,
                          a_lens.end(),
                          a_strides.begin() + 2,
                          a_strides.end(),
                          is_broadcasted_axis))
            return;

        auto sq    = m.insert_instruction(ins, make_op("squeeze"), a_ins->inputs().front());
        auto new_a = m.insert_instruction(
            ins, make_op("broadcast", {{"axis", 0}, {"out_lens", w_ins->get_shape().lens()}}), sq);
        auto new_mul  = m.insert_instruction(ins, make_op("mul"), new_a, w_ins);
        auto new_conv = m.insert_instruction(
            ins, conv_ins->get_operator(), conv_ins->inputs().front(), new_mul);
        m.replace_instruction(ins, new_conv);
    }
};

struct find_mul_slice_conv
{
    static auto conv()
    {
        return match::opaque(
            match::name("convolution")(match::all_of[match::outputs()](match::name("slice")),
                                       match::args(match::any(), match::is_constant().bind("w"))));
    }
    auto matcher() const
    {
        auto slice = match::opaque(
            match::name("slice")(match::used_once(), match::arg(0)(conv().bind("conv")))
                .bind("slice"));
        auto a = match::opaque(match::name("broadcast")(match::is_constant()).bind("a"));
        return match::name("mul")(match::either_arg(0, 1)(slice, a));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins       = r.result;
        auto slice_ins = r.instructions["slice"];
        auto conv_ins  = r.instructions["conv"];
        auto a_ins     = r.instructions["a"];
        auto w_ins     = r.instructions["w"];

        auto broadcast_op = any_cast<op::broadcast>(a_ins->get_operator());
        if(broadcast_op.axis != 1)
            return;

        auto slice_op = any_cast<op::slice>(slice_ins->get_operator());
        if(slice_op.axes.size() != 1)
            return;
        if(slice_op.axes.front() != 1)
            return;

        auto slice_idx = std::distance(conv_ins, slice_ins);
        if(std::any_of(conv_ins->outputs().begin(), conv_ins->outputs().end(), [&](auto i) {
               if(i == slice_ins)
                   return false;
               if(std::distance(conv_ins, i) < slice_idx)
                   return true;
               auto sop = any_cast<op::slice>(i->get_operator());
               if(sop.axes != slice_op.axes)
                   return true;
               if(std::max(sop.starts.front(), slice_op.starts.front()) <
                  std::min(sop.ends.front(), slice_op.ends.front()))
                   return true;
               return false;
           }))
            return;

        auto w_slice_op  = slice_op;
        w_slice_op.axes  = {0};
        auto slice_w_ins = m.insert_instruction(ins, w_slice_op, w_ins);

        auto new_a = m.insert_instruction(
            ins,
            make_op("broadcast", {{"axis", 0}, {"out_lens", slice_w_ins->get_shape().lens()}}),
            a_ins->inputs().front());
        auto new_mul = m.insert_instruction(ins, make_op("mul"), new_a, slice_w_ins);

        std::vector<instruction_ref> sliced_weights;
        if(slice_op.starts.front() != 0)
            sliced_weights.push_back(m.insert_instruction(
                ins,
                make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", slice_op.starts}}),
                w_ins));
        sliced_weights.push_back(new_mul);
        int64_t end_axis = w_ins->get_shape().lens().at(0);
        if(slice_op.ends.front() != end_axis)
            sliced_weights.push_back(m.insert_instruction(
                ins,
                make_op("slice", {{"axes", {0}}, {"starts", slice_op.ends}, {"ends", {end_axis}}}),
                w_ins));

        auto new_weights =
            m.insert_instruction(ins, make_op("concat", {{"axis", 0}}), sliced_weights);

        auto new_conv = m.insert_instruction(
            ins, conv_ins->get_operator(), conv_ins->inputs().front(), new_weights);
        assert(conv_ins->get_shape() == new_conv->get_shape());

        auto slice1 = m.insert_instruction(ins, slice_op, new_conv);
        assert(ins->get_shape().lens() == slice1->get_shape().lens());
        m.replace_instruction(ins, slice1);
        // TODO: Check each slice doesn't overlap and that it occurs after slice_ins
        auto outputs = conv_ins->outputs();
        for(auto output : outputs)
            if(output != slice_ins)
                instruction::replace_argument(output, conv_ins, new_conv);
    }
};

struct find_mul_dot
{
    auto matcher() const
    {
        auto constant            = match::opaque(match::is_constant(not_from_int4()));
        auto is_dot_const_inputs = match::opaque(
            match::name("dot")(match::any_of[match::inputs()](constant), match::used_once())
                .bind("dot"));
        auto c = match::opaque(match::name("broadcast", "multibroadcast").bind("c"));
        return match::name("mul")(match::either_arg(0, 1)(is_dot_const_inputs, c));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins     = r.result;
        auto dot_ins = r.instructions["dot"];
        auto a_ins   = dot_ins->inputs()[0];
        auto b_ins   = dot_ins->inputs()[1];
        auto c_ins   = r.instructions["c"];

        const auto& c_strides = c_ins->get_shape().strides();

        // There should only be one stride that is not zero
        if(std::count_if(c_strides.begin(), c_strides.end(), [](auto s) { return s != 0; }) > 1)
            return;

        auto add_mul_const = [&](instruction_ref x_ins) {
            if(not x_ins->can_eval())
                return m.end();
            auto broadcast_v        = c_ins->get_operator().to_value();
            broadcast_v["out_lens"] = x_ins->get_shape().lens();

            auto cb_ins =
                m.insert_instruction(ins, make_op(c_ins->name(), broadcast_v), c_ins->inputs());
            return m.insert_instruction(ins, make_op("mul"), x_ins, cb_ins);
        };

        if(c_strides.back() == 1)
        {
            b_ins = add_mul_const(b_ins);
        }
        else if(c_strides[c_strides.size() - 2] == 1)
        {
            a_ins = add_mul_const(a_ins);
        }
        else if(c_ins->get_shape().scalar())
        {
            if(a_ins->can_eval())
                a_ins = add_mul_const(a_ins);
            else
                b_ins = add_mul_const(b_ins);
        }
        else
        {
            return;
        }

        if(contains({a_ins, b_ins}, m.end()))
            return;

        m.replace_instruction(ins, make_op("dot"), a_ins, b_ins);
    }
};

/*
Moves the slice on the output of the Dot operation to slices on the inputs of the Dot operation to
avoid computing redundant values.
e.g. slice(gemm(a, b)) --> gemm(slice(a), slice(b))
*/
struct find_dot_slice
{
    auto matcher() const
    {
        auto dot_ins =
            match::opaque(match::name("dot", "quant_dot")(match::used_once()).bind("dot_ins"));
        return match::name("slice")(match::args(dot_ins));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto slice_ins = r.result;
        auto dot_ins   = r.instructions["dot_ins"];
        auto slice_op  = slice_ins->normalized_operator().to_value();
        auto axes      = slice_op["axes"].to_vector<int64_t>();
        auto starts    = slice_op["starts"].to_vector<int64_t>();
        auto ends      = slice_op["ends"].to_vector<int64_t>();
        assert(starts.size() == ends.size() and starts.size() == axes.size());
        auto has_neg_vals = [](auto vec) {
            return std::any_of(vec.begin(), vec.end(), [](auto i) { return i < 0; });
        };
        if(has_neg_vals(starts) or has_neg_vals(ends) or has_neg_vals(axes))
        {
            MIGRAPHX_THROW("FIND_DOT_SLICE: slice is not normalized.");
        }
        const auto& dot_inputs = dot_ins->inputs();
        auto num_batch_dims    = dot_ins->get_shape().lens().size() - 2;
        std::vector<int64_t> slice_axes_1, starts_1, ends_1; // NOLINT
        std::vector<int64_t> slice_axes_2, starts_2, ends_2; // NOLINT
        for(auto i : range(axes.size()))
        {
            if(axes[i] < num_batch_dims)
            {
                slice_axes_1.push_back(axes[i]);
                starts_1.push_back(starts[i]);
                ends_1.push_back(ends[i]);
                slice_axes_2.push_back(axes[i]);
                starts_2.push_back(starts[i]);
                ends_2.push_back(ends[i]);
            }
            else if(axes[i] == num_batch_dims)
            {
                slice_axes_1.push_back(axes[i]);
                starts_1.push_back(starts[i]);
                ends_1.push_back(ends[i]);
            }
            else if(axes[i] == num_batch_dims + 1)
            {
                slice_axes_2.push_back(axes[i]);
                starts_2.push_back(starts[i]);
                ends_2.push_back(ends[i]);
            }
            else
            {
                MIGRAPHX_THROW("FIND_DOT_SLICE: invalid case");
            }
        }
        auto slice_1 = dot_inputs.at(0);
        if(not slice_axes_1.empty())
        {
            slice_1 = m.insert_instruction(
                slice_ins,
                migraphx::make_op("slice",
                                  {{"axes", slice_axes_1}, {"starts", starts_1}, {"ends", ends_1}}),
                dot_inputs.at(0));
        }
        auto slice_2 = dot_inputs.at(1);
        if(not slice_axes_2.empty())
        {
            slice_2 = m.insert_instruction(
                slice_ins,
                migraphx::make_op("slice",
                                  {{"axes", slice_axes_2}, {"starts", starts_2}, {"ends", ends_2}}),
                dot_inputs.at(1));
        }
        m.replace_instruction(slice_ins, dot_ins->get_operator(), {slice_1, slice_2});
    }
};

// ******************************
//  a * (x + b) => a * x + a * b
// ******************************
// When a * (x + b) is followed by another add of constant, then the
// additional add can be const folded. Also, better fusions can be applied
// when the add comes after.
struct find_mul_add
{
    auto matcher() const
    {
        auto b = match::opaque(match::any_of(conv_const_weights(), match::is_constant()).bind("b"));
        auto add = match::opaque(match::name("add")(
            match::either_arg(0, 1)(match::any().bind("x"), b),
            match::none_of(match::args(match::is_constant(), match::is_constant())),
            match::used_once()));
        auto a   = match::opaque(match::is_constant().bind("a"));
        return match::name("mul")(match::either_arg(0, 1)(add, a));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto a_ins = r.instructions["a"];
        auto b_ins = r.instructions["b"];
        auto x_ins = r.instructions["x"];
        assert(x_ins != b_ins);

        auto ax_ins = m.insert_instruction(ins, make_op("mul"), a_ins, x_ins);
        auto ab_ins = m.insert_instruction(ins, make_op("mul"), a_ins, b_ins);
        m.replace_instruction(ins, make_op("add"), ax_ins, ab_ins);
    }
};

struct find_dot_add
{
    auto matcher() const
    {
        auto b   = match::opaque(match::any_of(match::is_constant()).bind("b"));
        auto add = match::opaque(match::name("add")(
            match::either_arg(0, 1)(match::any().bind("x"), b),
            match::none_of(match::args(match::is_constant(), match::is_constant())),
            match::used_once()));
        auto a   = match::opaque(match::is_constant().bind("a"));
        return match::name("dot")(match::either_arg(0, 1)(add, a));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto a_ins = r.instructions["a"];
        auto b_ins = r.instructions["b"];
        auto x_ins = r.instructions["x"];
        assert(x_ins != b_ins);

        const bool flipped = a_ins == ins->inputs().back();

        auto insert_dot = [&](auto x, auto y) {
            if(flipped)
                return m.insert_instruction(ins, make_op("dot"), y, x);
            else
                return m.insert_instruction(ins, make_op("dot"), x, y);
        };

        auto ax_ins = insert_dot(a_ins, x_ins);
        auto ab_ins = insert_dot(a_ins, b_ins);
        m.replace_instruction(ins, make_op("add"), ax_ins, ab_ins);
    }
};

// dot(a, b) + dot(a, c) -> dot(a, b + c) when b and c are constant, so b + c
// folds and one dot remains. `shared_arg` is the position of a in both dots.
struct find_add_dot_common
{
    std::size_t shared_arg = 0;

    auto shared_operand_dot(const std::string& a, const std::string& b) const
    {
        return match::name("dot")(match::used_once(),
                                  match::arg(shared_arg)(match::any().bind(a)),
                                  match::arg(1 - shared_arg)(match::is_constant().bind(b)));
    }

    auto matcher() const
    {
        return match::name("add")(
            match::args(shared_operand_dot("a1", "b"), shared_operand_dot("a2", "c")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;
        auto a   = r.instructions["a1"];
        auto b   = r.instructions["b"];
        auto c   = r.instructions["c"];
        if(a != r.instructions["a2"] or not shape::same_lens(b->get_shape(), c->get_shape()))
            return;
        auto op = ins->inputs().front()->get_operator();
        if(op != ins->inputs().back()->get_operator())
            return;
        auto sum = m.insert_instruction(ins, make_op("add"), b, c);
        auto dot = shared_arg == 0 ? m.insert_instruction(ins, op, a, sum)
                                   : m.insert_instruction(ins, op, sum, a);
        m.replace_instruction(ins, dot);
    }
};

struct find_dot_axis_linear_ops
{
    // dot(c, x) with c constant and x a linear recombination of one tensor y
    // along the contracted axis: concat, slice, pad, reverse, neg, add, sub,
    // a dot whose constant owns the contracted axis and mul by a constant that
    // varies only along that axis or the batch axes, with shape transforms
    // anywhere between that keep the axis whole. Mirroring the recombination
    // onto the contracted axis of c folds it into a constant, so the dot reads
    // y directly with a contraction no longer than before.
    struct linear_fold
    {
        static const std::unordered_set<std::string>& layout_ops()
        {
            static const std::unordered_set<std::string> names = {
                "reshape", "squeeze", "unsqueeze", "flatten", "transpose", "contiguous", "layout"};
            return names;
        }

        // Where each axis of a chain node lands in the dot operand x, when it
        // lands whole on one axis of it
        struct axes
        {
            std::vector<optional<std::size_t>> to_x;
            // Contracted axis of x
            std::size_t k      = 0;
            std::size_t x_ndim = 0;

            std::size_t tracked() const
            {
                auto it = std::find(to_x.begin(), to_x.end(), k);
                assert(it != to_x.end());
                return std::distance(to_x.begin(), it);
            }

            bool is_batch(std::size_t i) const
            {
                return to_x[i].has_value() and *to_x[i] < x_ndim - 2;
            }

            // The axes of the input of layout op `ins`
            optional<axes> through(instruction_ref ins) const
            {
                if(contains({"contiguous", "layout"}, ins->name()))
                    return *this;
                const auto& in_lens  = ins->inputs().front()->get_shape().lens();
                const auto& out_lens = ins->get_shape().lens();
                auto desc = shape_transform_descriptor::create(in_lens, {ins->get_operator()});
                if(desc.empty())
                    return nullopt;
                auto src_map = desc.axes_map_from_src();
                axes result{std::vector<optional<std::size_t>>(in_lens.size()), k, x_ndim};
                auto idx = range(in_lens.size());
                std::transform(idx.begin(),
                               idx.end(),
                               result.to_x.begin(),
                               [&](auto i) -> optional<std::size_t> {
                                   // A unit output dim split off an axis holds none of its elements
                                   const auto& dst = src_map[i];
                                   auto non_unit   = [&](auto d) { return out_lens[d] != 1; };
                                   auto it         = std::find_if(dst.begin(), dst.end(), non_unit);
                                   if(it == dst.end() or
                                      std::any_of(std::next(it), dst.end(), non_unit) or
                                      in_lens[i] != out_lens[*it])
                                       return nullopt;
                                   return to_x[*it];
                               });
                // The contracted axis must still land whole on one input axis
                if(std::count(result.to_x.begin(), result.to_x.end(), k) != 1)
                    return nullopt;
                return result;
            }
        };

        // A value for each node of the chain and the axes it is reached with.
        // Paths that share a node with the same axes then visit it once
        template <class T>
        struct node_map
        {
            using key = std::vector<optional<std::size_t>>;
            std::unordered_map<instruction_ref, std::vector<std::pair<key, T>>> values;

            optional<T> find(instruction_ref ins, const axes& a) const
            {
                auto it = values.find(ins);
                if(it == values.end())
                    return nullopt;
                auto entry = std::find_if(it->second.begin(), it->second.end(), [&](const auto& p) {
                    return p.first == a.to_x;
                });
                if(entry == it->second.end())
                    return nullopt;
                return entry->second;
            }

            void insert(instruction_ref ins, const axes& a, T value)
            {
                values[ins].emplace_back(a.to_x, std::move(value));
            }
        };

        // The layout ops of a path rebased onto its leaf, and the shape they
        // then produce
        struct rebased_layouts
        {
            std::vector<operation> ops;
            std::vector<std::size_t> lens;

            friend bool operator==(const rebased_layouts& lhs, const rebased_layouts& rhs)
            {
                return std::tie(lhs.ops, lhs.lens) == std::tie(rhs.ops, rhs.lens);
            }
        };

        // A leaf of the chain with the layout ops from x down to it, those
        // ops rebased onto it, and whether a linear op folds into it
        struct leaf_path
        {
            instruction_ref ins;
            axes a;
            std::vector<instruction_ref> layouts;
            optional<rebased_layouts> rebased;
            bool linear = false;
        };

        // The inputs an op recombines along the tracked axis and the
        // constant it folds
        struct linear_op
        {
            std::vector<instruction_ref> inputs;
            optional<instruction_ref> constant;
        };

        instruction_ref dot;
        instruction_ref c;
        instruction_ref x;
        instruction_ref y;
        std::size_t c_axis = 0;
        axes x_axes;
        // Layout ops from y to x rebased onto the contracted length of y
        std::vector<operation> layouts;

        // The constant operand of a mul that scales only along the tracked or
        // batch axes, if it has one
        static optional<instruction_ref>
        axis_scale(instruction_ref ins, const axes& a, std::size_t tracked)
        {
            const auto& inputs = ins->inputs();
            auto it = std::find_if(inputs.begin(), inputs.end(), [&](instruction_ref input) {
                if(not input->can_eval() or is_from_int4(input))
                    return false;
                const auto& s = input->get_shape();
                return all_of(range(s.ndim()), [&](auto i) {
                    return s.strides()[i] == 0 or s.lens()[i] == 1 or i == tracked or a.is_batch(i);
                });
            });
            if(it == inputs.end())
                return nullopt;
            return *it;
        }

        // The constant operand of a dot that recombines the tracked axis: the
        // left one for the rows of its output, the right one for its columns
        static optional<instruction_ref>
        axis_matrix(instruction_ref ins, const axes& a, std::size_t tracked)
        {
            auto ndim = ins->get_shape().ndim();
            if(tracked + 2 < ndim)
                return nullopt;
            auto w = ins->inputs()[tracked + 2 - ndim];
            auto z = ins->inputs()[ndim - 1 - tracked];
            if(not w->can_eval() or is_from_int4(w) or z->can_eval())
                return nullopt;
            // Each matrix of w has to stay with one batch of x
            const auto& s = w->get_shape();
            if(not all_of(range(ndim - 2), [&](auto i) {
                   return s.strides()[i] == 0 or s.lens()[i] == 1 or a.is_batch(i);
               }))
                return nullopt;
            return w;
        }

        // A zero pad that only extends the tracked axis
        static bool is_axis_pad(instruction_ref ins, std::size_t axis)
        {
            auto v = ins->get_operator().to_value();
            if(v.at("mode").to<op::pad::pad_op_mode_t>() != op::pad::constant_pad or
               not float_equal(v.at("value").to<float>(), 0.0f))
                return false;
            auto pads = v.at("pads").to_vector<int64_t>();
            auto ndim = pads.size() / 2;
            return all_of(range(pads.size()), [&](auto i) {
                return pads[i] >= 0 and (pads[i] == 0 or i == axis or i == axis + ndim);
            });
        }

        // Whether a concat, slice or reverse acts on `axis` alone
        static bool on_axis(instruction_ref ins, std::size_t axis)
        {
            auto v = ins->normalized_operator().to_value();
            if(ins->name() == "concat")
                return v.at("axis").to<std::size_t>() == axis;
            return v.at("axes").to_vector<std::size_t>() == std::vector<std::size_t>{axis};
        }

        // The inputs and constant of `ins` when each of its output rows along
        // the tracked axis is a linear combination of input rows
        static optional<linear_op> as_linear_op(instruction_ref ins, const axes& a)
        {
            const auto& name = ins->name();
            auto tracked     = a.tracked();
            linear_op result{ins->inputs(), nullopt};
            if(name == "mul")
                result.constant = axis_scale(ins, a, tracked);
            else if(name == "dot")
                result.constant = axis_matrix(ins, a, tracked);
            if(contains({"mul", "dot"}, name))
            {
                if(not result.constant.has_value())
                    return nullopt;
                auto it = std::find(result.inputs.begin(), result.inputs.end(), *result.constant);
                assert(it != result.inputs.end());
                result.inputs.erase(it);
                return result;
            }
            if(name == "pad" and not is_axis_pad(ins, tracked))
                return nullopt;
            if(contains({"concat", "slice", "reverse"}, name) and not on_axis(ins, tracked))
                return nullopt;
            if(not contains({"pad", "concat", "slice", "reverse", "neg", "add", "sub"}, name))
                return nullopt;
            return result;
        }

        // The layout ops on the path to `leaf` rebased onto its shape, whose
        // contracted axis may be shorter than where they were applied. Each
        // run of adjacent ops is one shape transform
        static optional<rebased_layouts> rebase_layouts(const leaf_path& leaf)
        {
            rebased_layouts result{{}, leaf.ins->get_shape().lens()};
            std::vector<std::vector<instruction_ref>> runs;
            group_adjacent(
                leaf.layouts.rbegin(),
                leaf.layouts.rend(),
                [&](auto first, auto last) { runs.emplace_back(first, last); },
                [](instruction_ref below, instruction_ref above) {
                    return above->inputs().front() == below;
                });
            auto ok = all_of(runs, [&](const std::vector<instruction_ref>& run) {
                std::vector<operation> ops;
                std::transform(run.begin(), run.end(), std::back_inserter(ops), [](auto ins) {
                    return ins->get_operator();
                });
                auto desc = shape_transform_descriptor::create(
                    run.front()->inputs().front()->get_shape().lens(), ops);
                if(desc.empty())
                    return false;
                auto rebased = desc.rebase(result.lens);
                if(rebased.empty())
                    return false;
                auto generated = rebased.generate(result.lens);
                result.ops.insert(result.ops.end(), generated.begin(), generated.end());
                result.lens = rebased.lens();
                return true;
            });
            if(not ok)
                return nullopt;
            return result;
        }

        // The path through `layouts` to a node and on to the leaf `below` it.
        // Only the rebase depends on the layouts above the node
        static leaf_path extend(std::vector<instruction_ref> layouts, const leaf_path& below)
        {
            leaf_path leaf{below.ins, below.a, std::move(layouts), nullopt, below.linear};
            leaf.layouts.insert(leaf.layouts.end(), below.layouts.begin(), below.layouts.end());
            leaf.rebased = rebase_layouts(leaf);
            return leaf;
        }

        static leaf_path
        make_leaf(instruction_ref ins, const axes& a, std::vector<instruction_ref> layouts)
        {
            return extend(std::move(layouts), leaf_path{ins, a, {}, nullopt, false});
        }

        static optional<linear_fold> find(instruction_ref dot)
        {
            assert(dot->name() == "dot");
            if(dot->get_shape().dynamic())
                return nullopt;
            auto lhs             = dot->inputs().front();
            auto rhs             = dot->inputs().back();
            const bool lhs_const = lhs->can_eval();
            const bool rhs_const = rhs->can_eval();
            if(lhs_const == rhs_const)
                return nullopt;
            auto ndim = lhs->get_shape().ndim();
            assert(ndim >= 2);
            linear_fold result{};
            result.dot           = dot;
            result.c             = lhs_const ? lhs : rhs;
            result.x             = lhs_const ? rhs : lhs;
            result.c_axis        = lhs_const ? ndim - 1 : ndim - 2;
            result.x_axes.k      = lhs_const ? ndim - 2 : ndim - 1;
            result.x_axes.x_ndim = ndim;
            auto idx             = range(ndim);
            result.x_axes.to_x.assign(idx.begin(), idx.end());
            // The deepest tensor the chain below a node is linear in. That is
            // the node itself when its inputs reach different tensors or the
            // contracted axis cannot pass through it
            auto descend = [](auto self,
                              instruction_ref ins,
                              const axes& a,
                              const std::vector<instruction_ref>& layouts) {
                assert(a.to_x.size() == ins->get_shape().ndim());
                if(contains(layout_ops(), ins->name()))
                {
                    auto in_axes = a.through(ins);
                    if(not in_axes.has_value())
                        return make_leaf(ins, a, layouts);
                    auto below = layouts;
                    below.push_back(ins);
                    auto child = self(ins->inputs().front(), *in_axes, below);
                    if(not child.rebased.has_value())
                        return make_leaf(ins, a, layouts);
                    return child;
                }
                auto lin = as_linear_op(ins, a);
                if(not lin.has_value())
                    return make_leaf(ins, a, layouts);
                std::vector<leaf_path> children;
                std::transform(lin->inputs.begin(),
                               lin->inputs.end(),
                               std::back_inserter(children),
                               [&](instruction_ref input) { return self(input, a, layouts); });
                auto& first = children.front();
                // The inputs must reach one tensor through the same transforms
                // for those to hoist above the recombination
                if(not first.rebased.has_value() or
                   not std::all_of(
                       std::next(children.begin()), children.end(), [&](const leaf_path& path) {
                           return path.ins == first.ins and path.a.to_x == first.a.to_x and
                                  path.rebased == first.rebased;
                       }))
                    return make_leaf(ins, a, layouts);
                first.linear = true;
                return std::move(first);
            };
            // The leaf below each node, without the layouts above the node
            node_map<leaf_path> below;
            auto leaf = fix<leaf_path>([&](auto self,
                                           instruction_ref ins,
                                           const axes& a,
                                           const std::vector<instruction_ref>& layouts) {
                auto found = below.find(ins, a);
                if(found.has_value())
                    return extend(layouts, *found);
                auto path = descend(self, ins, a, layouts);
                assert(std::equal(layouts.begin(), layouts.end(), path.layouts.begin()));
                below.insert(ins,
                             a,
                             leaf_path{path.ins,
                                       path.a,
                                       {path.layouts.begin() + layouts.size(), path.layouts.end()},
                                       nullopt,
                                       path.linear});
                return path;
            })(result.x, result.x_axes, std::vector<instruction_ref>{});
            if(not leaf.linear or leaf.ins->can_eval())
                return nullopt;
            result.y = leaf.ins;
            auto k   = result.y->get_shape().lens()[leaf.a.tracked()];
            if(k < 2 or k > result.x->get_shape().lens()[result.x_axes.k])
                return nullopt;
            // The rebased layouts must bring y to the shape of x up to the
            // contracted length
            assert(leaf.rebased.has_value());
            auto expected             = result.x->get_shape().lens();
            expected[result.x_axes.k] = k;
            if(leaf.rebased->lens != expected)
                return nullopt;
            result.layouts = std::move(leaf.rebased->ops);
            return result;
        }

        // Slice `axes` of `v` down to their first element
        instruction_ref
        slice_front(module& m, instruction_ref v, const std::vector<int64_t>& axes) const
        {
            if(axes.empty())
                return v;
            return m.insert_instruction(dot,
                                        make_op("slice",
                                                {{"axes", axes},
                                                 {"starts", std::vector<int64_t>(axes.size(), 0)},
                                                 {"ends", std::vector<int64_t>(axes.size(), 1)}}),
                                        v);
        }

        // Slice the contracted axis of `cin`
        instruction_ref slice_c(module& m, instruction_ref cin, int64_t start, int64_t end) const
        {
            return m.insert_instruction(
                dot,
                make_op("slice", {{"axes", {c_axis}}, {"starts", {start}}, {"ends", {end}}}),
                cin);
        }

        // Lay the scale `s` of a mul along the matching axes of `cin`, which
        // has the same batch lengths since the dots pin them, and scale it
        instruction_ref
        scale(module& m, instruction_ref cin, instruction_ref s, const axes& a) const
        {
            const auto& lens     = s->get_shape().lens();
            const auto& strides  = s->get_shape().strides();
            const auto& out_lens = cin->get_shape().lens();
            auto tracked         = a.tracked();
            auto idx             = range(lens.size());
            auto varying = find_all(idx, [&](auto i) { return lens[i] > 1 and strides[i] != 0; });
            std::vector<std::size_t> targets;
            std::transform(
                varying.begin(), varying.end(), std::back_inserter(targets), [&](auto i) {
                    if(i == tracked)
                        return c_axis;
                    assert(a.is_batch(i));
                    return *a.to_x[i];
                });
            // Slice away the other non-unit axes, which are broadcast
            auto v = slice_front(
                m, s, find_all(idx, [&](auto i) { return lens[i] > 1 and strides[i] == 0; }));
            if(not varying.empty())
            {
                // Keep only the varying axes, ordered as in cin, and unsqueeze the rest
                auto unit = find_all(idx, [&](auto i) { return lens[i] == 1 or strides[i] == 0; });
                if(not unit.empty())
                    v = m.insert_instruction(dot, make_op("squeeze", {{"axes", unit}}), v);
                if(not std::is_sorted(targets.begin(), targets.end()))
                {
                    auto perm = sort_permutation(targets, std::less<>{});
                    v = m.insert_instruction(dot, make_op("transpose", {{"permutation", perm}}), v);
                    targets = reorder_dims(targets, perm);
                }
                auto missing = find_all(range(out_lens.size()),
                                        [&](auto i) { return not contains(targets, i); });
                if(not missing.empty())
                    v = m.insert_instruction(dot, make_op("unsqueeze", {{"axes", missing}}), v);
            }
            v = m.insert_instruction(dot, make_op("multibroadcast", {{"out_lens", out_lens}}), v);
            return m.insert_instruction(dot, make_op("mul"), cin, v);
        }

        // Fold the constant `w` of a dot that recombines the tracked axis into
        // `cin`: w maps rows when it is the left operand and columns when it
        // is the right one, and cin takes it on the side its contracted axis
        // is on. The batch axes of w follow `a` to those of cin
        instruction_ref
        matrix(module& m, instruction_ref cin, instruction_ref w, bool columns, const axes& a) const
        {
            const auto& wlens    = w->get_shape().lens();
            const auto& wstrides = w->get_shape().strides();
            auto ndim            = wlens.size();
            assert(ndim >= 2);
            auto batch = range(ndim - 2);
            // Broadcast batch axes of w carry one matrix, so keep just that
            w = slice_front(
                m, w, find_all(batch, [&](auto i) { return wlens[i] > 1 and wstrides[i] == 0; }));
            auto varying =
                find_all(batch, [&](auto i) { return wlens[i] > 1 and wstrides[i] != 0; });
            std::vector<std::size_t> targets;
            std::transform(
                varying.begin(), varying.end(), std::back_inserter(targets), [&](auto i) {
                    assert(a.is_batch(i));
                    return *a.to_x[i];
                });
            const auto& clens = cin->get_shape().lens();
            auto cndim        = clens.size();
            const bool rows   = c_axis == cndim - 2;
            // Order the varying batch axes as in cin, leaving the others in place
            std::vector<int64_t> perm(ndim);
            std::iota(perm.begin(), perm.end(), 0);
            auto ordered = reorder_dims(varying, sort_permutation(targets, std::less<>{}));
            for_each(varying.begin(), varying.end(), ordered.begin(), [&](auto i, auto j) {
                perm[i] = j;
            });
            if(columns != rows)
                std::swap(perm[ndim - 1], perm[ndim - 2]);
            if(not std::is_sorted(perm.begin(), perm.end()))
                w = m.insert_instruction(dot, make_op("transpose", {{"permutation", perm}}), w);
            // The dots pin the batch lengths of w to those of cin
            auto lens = clens;
            std::copy(w->get_shape().lens().end() - 2, w->get_shape().lens().end(), lens.end() - 2);
            // Only unit axes move to bring the varying ones onto their axes of cin
            auto dims   = lens;
            auto cbatch = range(cndim - 2);
            std::transform(cbatch.begin(), cbatch.end(), dims.begin(), [&](auto i) -> std::size_t {
                return contains(targets, i) ? lens[i] : 1;
            });
            if(dims != w->get_shape().lens())
                w = m.insert_instruction(dot, make_op("reshape", {{"dims", dims}}), w);
            if(lens != dims)
                w = m.insert_instruction(dot, make_op("multibroadcast", {{"out_lens", lens}}), w);
            if(rows)
                return m.insert_instruction(dot, make_op("dot"), w, cin);
            return m.insert_instruction(dot, make_op("dot"), cin, w);
        }

        // A node of the chain with where its axes land in x
        struct node
        {
            instruction_ref ins;
            axes a;
        };

        // The nodes that the op of `n` recombines
        std::vector<node> operands(const node& n) const
        {
            if(n.ins == y)
                return {};
            assert(n.a.to_x.size() == n.ins->get_shape().ndim());
            if(contains(layout_ops(), n.ins->name()))
            {
                auto in_axes = n.a.through(n.ins);
                assert(in_axes.has_value());
                return {{n.ins->inputs().front(), *in_axes}};
            }
            auto lin = as_linear_op(n.ins, n.a);
            assert(lin.has_value());
            std::vector<node> result;
            std::transform(lin->inputs.begin(),
                           lin->inputs.end(),
                           std::back_inserter(result),
                           [&](instruction_ref input) { return node{input, n.a}; });
            return result;
        }

        // Mirror the op of `n` onto the contracted axis of `cin`, which gives
        // the constant for each of its operands
        std::vector<instruction_ref> mirror(module& m, const node& n, instruction_ref cin) const
        {
            const auto& name = n.ins->name();
            if(contains(layout_ops(), name))
                return {cin};
            auto lin = as_linear_op(n.ins, n.a);
            assert(lin.has_value());
            auto axis  = n.a.tracked();
            auto input = lin->inputs.front();
            if(name == "neg")
                return {m.insert_instruction(dot, make_op("neg"), cin)};
            if(name == "add")
                return {cin, cin};
            if(name == "sub")
                return {cin, m.insert_instruction(dot, make_op("neg"), cin)};
            if(name == "mul")
                return {scale(m, cin, *lin->constant, n.a)};
            if(name == "dot")
            {
                auto columns = axis == n.ins->get_shape().ndim() - 1;
                return {matrix(m, cin, *lin->constant, columns, n.a)};
            }
            if(name == "reverse")
                return {m.insert_instruction(dot, make_op("reverse", {{"axes", {c_axis}}}), cin)};
            if(name == "slice")
            {
                auto v      = n.ins->normalized_operator().to_value();
                auto starts = v.at("starts").to_vector<int64_t>();
                auto ends   = v.at("ends").to_vector<int64_t>();
                assert(starts.size() == 1 and ends.size() == 1);
                std::int64_t len = input->get_shape().lens()[axis];
                auto ndim        = cin->get_shape().ndim();
                std::vector<int64_t> pads(2 * ndim, 0);
                pads[c_axis]        = starts.front();
                pads[c_axis + ndim] = len - ends.front();
                return {m.insert_instruction(dot, make_op("pad", {{"pads", pads}}), cin)};
            }
            if(name == "pad")
            {
                auto pads = n.ins->get_operator().to_value().at("pads").to_vector<int64_t>();
                assert(axis < pads.size() / 2);
                std::int64_t start = pads[axis];
                std::int64_t len   = input->get_shape().lens()[axis];
                return {slice_c(m, cin, start, start + len)};
            }
            assert(name == "concat");
            const auto& inputs = lin->inputs;
            std::vector<int64_t> starts(inputs.size());
            // Qualified since ADL also finds std::transform_exclusive_scan where it exists
            migraphx::transform_exclusive_scan(
                inputs.begin(),
                inputs.end(),
                starts.begin(),
                std::int64_t{0},
                std::plus<>{},
                [&](instruction_ref z) { return z->get_shape().lens()[axis]; });
            std::vector<instruction_ref> parts;
            std::transform(inputs.begin(),
                           inputs.end(),
                           starts.begin(),
                           std::back_inserter(parts),
                           [&](instruction_ref z, std::int64_t start) {
                               std::int64_t len = z->get_shape().lens()[axis];
                               return slice_c(m, cin, start, start + len);
                           });
            return parts;
        }

        instruction_ref sum(module& m, const std::vector<instruction_ref>& parts) const
        {
            assert(not parts.empty());
            return std::accumulate(std::next(parts.begin()),
                                   parts.end(),
                                   parts.front(),
                                   [&](instruction_ref total, instruction_ref part) {
                                       return m.insert_instruction(
                                           dot, make_op("add"), total, part);
                                   });
        }

        // Mirror the recombination from x down to y onto the contracted axis
        // of c. A node sums the constants of all the ops that read it before
        // its own op is mirrored, so a node shared between paths is mirrored once
        instruction_ref fold(module& m) const
        {
            struct step
            {
                node n;
                // Positions of its operands in the steps
                std::vector<std::size_t> operands;
                // The constants of the ops that read it
                std::vector<instruction_ref> parts;
            };
            // Each node comes after its operands, so y is first and x is last
            std::vector<step> steps;
            node_map<std::size_t> visited;
            fix<std::size_t>([&](auto self, const node& n) {
                auto found = visited.find(n.ins, n.a);
                if(found.has_value())
                    return *found;
                auto inputs = operands(n);
                std::vector<std::size_t> ids(inputs.size());
                // In reverse, so the steps of the first operand are mirrored first
                std::transform(inputs.rbegin(),
                               inputs.rend(),
                               ids.rbegin(),
                               [&](const node& input) { return self(input); });
                auto id = steps.size();
                visited.insert(n.ins, n.a, id);
                steps.push_back({n, std::move(ids), {}});
                return id;
            })(node{x, x_axes});
            assert(steps.front().n.ins == y);
            steps.back().parts = {c};
            for(const auto& s : reverse(range(std::next(steps.begin()), steps.end())))
            {
                auto parts = mirror(m, s.n, sum(m, s.parts));
                assert(parts.size() == s.operands.size());
                for_each(s.operands.begin(),
                         s.operands.end(),
                         parts.begin(),
                         [&](auto i, instruction_ref part) { steps[i].parts.push_back(part); });
            }
            return sum(m, steps.front().parts);
        }

        void apply(module& m) const
        {
            auto folded = fold(m);
            auto input  = insert_ops(m, dot, layouts, y);
            if(c == dot->inputs().front())
                m.replace_instruction(dot, make_op("dot"), folded, input);
            else
                m.replace_instruction(dot, make_op("dot"), input, folded);
        }
    };

    auto matcher() const
    {
        auto foldable = match::make_basic_pred_matcher(
            [](instruction_ref ins) { return linear_fold::find(ins).has_value(); });
        return match::name("dot")(
            match::any_of[match::inputs()](match::is_constant(not_from_int4())), foldable);
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto fold = linear_fold::find(r.result);
        assert(fold.has_value());
        fold->apply(m);
    }
};

static bool is_spatially_broadcast(const shape& s)
{
    auto dims = range(2, s.ndim());
    return std::all_of(
        dims.begin(), dims.end(), [&](auto i) { return s.strides()[i] == 0 or s.lens()[i] == 1; });
}

// Rows of the dot that replaces a channelwise conv: one shared row when the
// batch dim is broadcast, otherwise one row per batch
static std::size_t broadcast_dot_rows(const shape& s)
{
    if(s.strides()[0] == 0)
        return 1;
    return s.lens()[0];
}

// conv(bcast(x), w) with no padding is channelwise: every output position reads
// the same input, so it reduces to a dot that is broadcast back. With padding
// the border differs from the interior and the full output is materialized.
static bool is_channelwise_broadcast_conv(const operation& conv, instruction_ref bcast)
{
    if(not contains({"broadcast", "multibroadcast"}, bcast->name()))
        return false;
    auto v = conv.to_value();
    if(v["group"].to<int>() != 1 or v["padding_mode"].to<int>() != 0)
        return false;
    auto padding = v["padding"].to_vector<std::size_t>();
    if(std::any_of(padding.begin(), padding.end(), [](auto p) { return p != 0; }))
        return false;
    const auto& s = bcast->get_shape();
    if(not is_spatially_broadcast(s))
        return false;
    auto ic = s.lens()[1];
    return bcast->inputs().front()->get_shape().elements() == broadcast_dot_rows(s) * ic;
}

struct find_conv_add
{
    auto matcher() const
    {
        auto add = match::name("add")(
            match::either_arg(0, 1)(match::any().bind("x"),
                                    match::any_of(match::is_constant()).bind("a")),
            match::used_once());
        return match::name("convolution")(match::used_once(),
                                          match::args(add, match::is_constant().bind("w")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto a_ins = r.instructions["a"];
        auto x_ins = r.instructions["x"];
        auto w_ins = r.instructions["w"];

        // Splitting a broadcast constant only pays off when conv(a, w) stays a
        // broadcast; otherwise constant folding materializes the full conv output
        const auto& a_shape = a_ins->get_shape();
        if(a_shape.element_space() < a_shape.elements() and
           not is_channelwise_broadcast_conv(ins->get_operator(), a_ins))
            return;

        auto conv1 = m.insert_instruction(ins, ins->get_operator(), a_ins, w_ins);
        auto conv2 = m.insert_instruction(ins, ins->get_operator(), x_ins, w_ins);

        m.replace_instruction(ins, make_op("add"), conv1, conv2);
    }
};

struct find_add_lit_broadcast
{
    auto matcher() const
    {
        return match::name("add")(
            match::either_arg(0, 1)(op_lit_broadcast("add", "a", "x"), lit_broadcast().bind("b")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto x_ins = r.instructions["x"];
        auto a_ins = r.instructions["a"];
        auto b_ins = r.instructions["b"];

        auto sumab = m.insert_instruction(ins, make_op("add"), a_ins, b_ins);
        m.replace_instruction(ins, make_op("add"), x_ins, sumab);
    }
};

struct find_double_add_lit_broadcast
{
    auto matcher() const
    {
        return match::name("add")(
            match::args(op_lit_broadcast("add", "a", "x"), op_lit_broadcast("add", "b", "y")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto x_ins = r.instructions["x"];
        auto y_ins = r.instructions["y"];
        auto a_ins = r.instructions["a"];
        auto b_ins = r.instructions["b"];

        instruction_ref sumab;

        if(a_ins->name() == "broadcast" and b_ins->name() == "broadcast")
        {
            if(a_ins->inputs().at(0)->get_shape() != b_ins->inputs().at(0)->get_shape())
                return;
            auto op     = a_ins->get_operator();
            auto presum = m.insert_instruction(
                ins, make_op("add"), a_ins->inputs().at(0), b_ins->inputs().at(0));
            sumab = m.insert_instruction(ins, op, presum);
        }
        else
        {
            sumab = m.insert_instruction(ins, make_op("add"), a_ins, b_ins);
        }

        auto sumxy = m.insert_instruction(ins, make_op("add"), x_ins, y_ins);
        m.replace_instruction(ins, make_op("add"), sumxy, sumab);
    }
};

/// Find elementswise operators that have all broadcast inputs. It then
/// rewrites the elementwise to do the computation on the non-broadcasted
/// axes, and then broadcast that result.
struct find_inner_broadcast
{
    auto matcher() const { return pointwise(match::all_of[match::inputs()](match::broadcast())); }

    static auto get_non_broadcast_input(instruction_ref ins)
    {
        if(ins->inputs().size() != 1)
            return ins;
        auto input = ins->inputs().front();
        if(contains(input->name(), "broadcast"))
            return get_non_broadcast_input(input);
        return input;
    }

    static bool is_unsqueeze_needed_for_multibroadcast(const shape& input, const shape& output)
    {
        if(input.elements() == 1)
            return false;
        // Extra input axes are dropped rather than unsqueezed
        if(input.ndim() >= output.ndim())
            return false;
        auto shift = output.ndim() - input.ndim();
        if(std::equal(input.lens().begin(),
                      input.lens().end(),
                      output.lens().begin() + shift,
                      output.lens().end()))
        {
            return std::all_of(output.lens().begin(), output.lens().begin() + shift, [](auto x) {
                return x == 1;
            });
        }
        return true;
    }
    // Simple case
    void apply_same_broadcasts(module& m, instruction_ref ins) const
    {
        const auto& broadcasts = ins->inputs();
        // Scalars can have different ndim, so find the largest ndim input
        auto max_broadcast = *std::max_element(
            broadcasts.begin(), broadcasts.end(), by(std::less<>{}, [](instruction_ref broadcast) {
                return get_non_broadcast_input(broadcast)->get_shape().ndim();
            }));
        auto max_ndim = max_broadcast->get_shape().ndim();
        std::vector<instruction_ref> inputs;
        std::transform(broadcasts.begin(),
                       broadcasts.end(),
                       std::back_inserter(inputs),
                       [&](instruction_ref broadcast) {
                           auto input = get_non_broadcast_input(broadcast);
                           auto s     = input->get_shape();
                           // If scalar doesnt match the other input dims then add a squeeze
                           if(s.elements() == 1 and s.ndim() > 1 and s.ndim() != max_ndim)
                               return m.insert_instruction(broadcast, make_op("squeeze"), input);
                           return input;
                       });
        auto op = insert_common_op(m, ins, ins->get_operator(), inputs);
        // Find broadcast op on a non-scalar instruction if it exists
        auto first =
            std::find_if(broadcasts.begin(), broadcasts.end(), [&](instruction_ref broadcast) {
                return not broadcast->get_shape().scalar();
            });
        if(first != broadcasts.end())
        {
            m.replace_instruction(ins, (*first)->get_operator(), op);
        }
        else
        {
            m.replace_instruction(ins, broadcasts.front()->get_operator(), op);
        }
    }

    void apply_diff_broadcasts(module& m, instruction_ref ins) const
    {
        const auto& broadcasts = ins->inputs();
        auto ndim              = ins->get_shape().ndim();
        // Compute the inner dimensions and axes that the computation will
        // use. Also compute the axes that will be broadcasted
        std::vector<std::size_t> idims;
        std::vector<std::int64_t> iaxes;
        std::vector<std::int64_t> axes;
        for(auto axis : range(ndim))
        {
            if(std::all_of(broadcasts.begin(), broadcasts.end(), [&](instruction_ref i) {
                   auto s = i->get_shape();
                   return s.lens()[axis] == 1 or s.strides()[axis] == 0;
               }))
            {
                axes.push_back(axis);
            }
            else
            {
                iaxes.push_back(axis);
                idims.push_back(ins->get_shape().lens()[axis]);
            }
        }
        // If the inner axes are the same as the original operator then
        // there is no reason to do this transformation.
        if(iaxes.size() == ndim)
            return;
        std::vector<instruction_ref> inputs;
        std::transform(
            broadcasts.begin(),
            broadcasts.end(),
            std::back_inserter(inputs),
            [&](instruction_ref broadcast) {
                auto input = broadcast->inputs().front();
                auto s     = input->get_shape();

                // If its a single element then just return that as an input
                if(s.elements() == 1)
                {
                    if(s.lens().size() > 1)
                        return m.insert_instruction(broadcast, make_op("squeeze"), input);
                    return input;
                }

                // Find how the axes are shifted from the broadcast
                std::int64_t shift = ndim - s.ndim();
                if(broadcast->name() == "broadcast")
                    shift = broadcast->get_operator().to_value()["axis"].to<int64_t>();
                // Compute the squeeze axes to be used by taking the inner
                // axes and shifting to what the axes will be on the
                // input
                std::vector<std::int64_t> sq_axes;
                for(auto axis : axes)
                {
                    auto iaxis = axis - shift;
                    if(iaxis < 0)
                        continue;
                    if(iaxis >= s.ndim())
                        continue;
                    sq_axes.push_back(iaxis);
                }
                instruction_ref result = input;
                if(not sq_axes.empty())
                    result = m.insert_instruction(
                        broadcast, make_op("squeeze", {{"axes", sq_axes}}), result);
                // If the number of dimension are still smaller than the
                // number of inner axes, then we need to insert a
                // broadcast to have the same dimensions for all inputs.
                if(result->get_shape().ndim() < iaxes.size())
                {
                    // We find the first inner axis that can be mapped to the input
                    auto start_axis = std::find_if(iaxes.begin(),
                                                   iaxes.end(),
                                                   [&](auto x) { return x >= shift; }) -
                                      iaxes.begin();
                    result          = m.insert_instruction(
                        broadcast,
                        make_op("broadcast", {{"axis", start_axis}, {"out_lens", idims}}),
                        result);
                }
                return result;
            });
        auto op = insert_common_op(m, ins, ins->get_operator(), inputs);
        if(iaxes.size() == 1)
        {
            m.replace_instruction(
                ins,
                make_op("broadcast",
                        {{"axis", iaxes.front()}, {"out_lens", ins->get_shape().lens()}}),
                op);
        }
        else
        {
            auto unsqueeze =
                is_unsqueeze_needed_for_multibroadcast(op->get_shape(), ins->get_shape())
                    ? m.insert_instruction(ins, make_op("unsqueeze", {{"axes", axes}}), op)
                    : op;
            m.replace_instruction(
                ins, make_op("multibroadcast", {{"out_lens", ins->get_shape().lens()}}), unsqueeze);
        }
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;
        if(ins->get_operator().name() == "layout")
            return;
        const auto& broadcasts = ins->inputs();
        if(broadcasts.empty())
            return;
        // Skip if different data types are used
        if(any_of(broadcasts, [&](auto i) {
               return i->get_shape().type() != broadcasts.front()->get_shape().type();
           }))
            return;

        // All inputs should have less elements
        if(not all_of(broadcasts, [&](instruction_ref broadcast) {
               auto input = broadcast->inputs().front();
               return input->get_shape().elements() < ins->get_shape().elements();
           }))
            return;
        // Find first broadcast that is not a scalar
        auto first =
            std::find_if(broadcasts.begin(), broadcasts.end(), [&](instruction_ref broadcast) {
                return not broadcast->get_shape().scalar();
            });
        // Try to see if we can do a simple case that just applies the op to
        // the inputs of the broadcasts, and then just put that same
        // broadcast after the op. For this case we need each of the
        // broadcasts to be the same and the inputs to have the same dimesion
        // (or be scalar).
        const bool same_broadcasts =
            std::all_of(first, broadcasts.end(), [&](instruction_ref broadcast) {
                if(broadcast->get_operator() != (*first)->get_operator())
                    return false;
                auto s1 = get_non_broadcast_input(broadcast)->get_shape();
                auto s2 = get_non_broadcast_input(*first)->get_shape();
                if(s1.elements() == 1)
                    return true;
                return s1.lens() == s2.lens();
            });
        if(same_broadcasts)
        {
            apply_same_broadcasts(m, ins);
        }
        // Skip if any input to the broadcasted inputs is already broadcasted
        // as the below algorithm may not be able to handle such case.
        else if(std::none_of(broadcasts.begin(), broadcasts.end(), [](instruction_ref broadcast) {
                    return broadcast->inputs().front()->get_shape().broadcasted();
                }))
        {
            apply_diff_broadcasts(m, ins);
        }
    }
};

struct find_dot_broadcast
{
    auto matcher() const
    {
        return match::name("dot")(match::all_of[match::inputs()](match::broadcast()));
    }

    // Whether the broadcast can be redone without its first naxes output axes.
    // The leading input axes that no longer fit are squeezed, and a zero stride
    // view can be non-unit there
    static bool can_drop_broadcast_axes(instruction_ref bcast, std::size_t naxes)
    {
        const auto& input_lens = bcast->inputs().front()->get_shape().lens();
        auto ndim              = bcast->get_shape().ndim() - naxes;
        if(input_lens.size() <= ndim)
            return true;
        return std::all_of(
            input_lens.begin(), input_lens.end() - ndim, [](auto len) { return len == 1; });
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;
        auto a   = ins->inputs()[0];
        auto b   = ins->inputs()[1];
        if(ins->get_shape().lens().size() < 3)
            return;
        auto nbatch_axes      = ins->get_shape().lens().size() - 2;
        const auto& a_strides = a->get_shape().strides();
        const auto& b_strides = b->get_shape().strides();
        // Find leading batch axes that are broadcasted
        auto p =
            std::mismatch(a_strides.begin(),
                          a_strides.begin() + nbatch_axes,
                          b_strides.begin(),
                          b_strides.begin() + nbatch_axes,
                          [](auto astride, auto bstride) { return astride == 0 and bstride == 0; });
        auto naxes = p.first - a_strides.begin();
        assert(naxes <= nbatch_axes);
        std::vector<std::size_t> axes(naxes);
        std::iota(axes.begin(), axes.end(), 0);

        if(not can_drop_broadcast_axes(a, naxes) or not can_drop_broadcast_axes(b, naxes))
            return;

        auto insert_broadcast = [&](instruction_ref x_ins) -> instruction_ref {
            auto input = x_ins->inputs()[0];
            std::vector<std::size_t> lens(x_ins->get_shape().lens().begin() + naxes,
                                          x_ins->get_shape().lens().end());

            if(input->get_shape().lens() == lens)
                return input;

            auto input_naxis  = input->get_shape().lens().size();
            auto new_bc_naxis = lens.size();
            if(input_naxis > new_bc_naxis)
            {
                std::vector<std::size_t> axes_to_sq(input_naxis - new_bc_naxis);
                std::iota(axes_to_sq.begin(), axes_to_sq.end(), 0);
                input =
                    m.insert_instruction(ins, make_op("squeeze", {{"axes", axes_to_sq}}), input);
            }

            if(x_ins->name() == "multibroadcast")
            {
                return m.insert_instruction(
                    ins, make_op("multibroadcast", {{"out_lens", lens}}), input);
            }
            else if(x_ins->name() == "broadcast")
            {
                auto v    = x_ins->get_operator().to_value();
                auto axis = v.at("axis").to<std::size_t>() - naxes;
                return m.insert_instruction(
                    ins, make_op("broadcast", {{"axis", axis}, {"out_lens", lens}}), input);
            }
            assert(false);
            return m.end();
        };
        auto a1        = insert_broadcast(a);
        auto b1        = insert_broadcast(b);
        auto dot       = m.insert_instruction(ins, make_op("dot"), a1, b1);
        auto broadcast = m.insert_instruction(
            ins, make_op("multibroadcast", {{"out_lens", ins->get_shape().lens()}}), dot);
        m.replace_instruction(ins, broadcast);
    }
};

struct find_dot_broadcast_rows
{
    auto matcher() const
    {
        auto repeated_rows = match::make_basic_pred_matcher([](instruction_ref ins) {
            const auto& s       = ins->get_shape();
            const auto& input_s = ins->inputs().front()->get_shape();
            return s.ndim() == 2 and input_s.ndim() == 1 and s.lens().front() > 1 and
                   s.strides().front() == 0 and input_s.lens().back() == s.lens().back();
        });
        auto rows =
            match::all_of(match::broadcast(), match::arg(0)(match::any().bind("x")), repeated_rows);
        return match::name("dot")(match::args(rows, match::any().bind("b")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;
        auto row =
            m.insert_instruction(ins, make_op("unsqueeze", {{"axes", {0}}}), r.instructions["x"]);
        auto dot = m.insert_instruction(ins, make_op("dot"), row, r.instructions["b"]);
        m.replace_instruction(
            ins, make_op("multibroadcast", {{"out_lens", ins->get_shape().lens()}}), dot);
    }
};

struct find_concat_op
{
    auto matcher() const
    {
        auto fusable_input =
            match::any_of(match::pointwise(),
                          match::name("broadcast", "multibroadcast", "unpack_int4", "unsqueeze"));
        return match::name("concat")(match::any_of[match::inputs()](fusable_input));
    }

    template <class Iterator>
    static std::vector<std::size_t> get_output_lens(Iterator start, Iterator last, std::size_t axis)
    {
        assert(start != last);
        std::size_t dim = 0;
        for(auto ins : range(start, last))
        {
            dim += ins->get_shape().lens().at(axis);
        }
        auto lens  = (*start)->get_shape().lens();
        lens[axis] = dim;
        return lens;
    }

    static bool is_valid_op(const operation& op)
    {
        return contains({"broadcast", "multibroadcast", "unpack_int4", "unsqueeze"}, op.name()) or
               (op.attributes().contains("pointwise") and op.name() != "quantizelinear");
    }

    static bool is_valid_concat(std::vector<instruction_ref> ins, size_t axis)
    {
        auto concat_lens = ins.front()->get_shape().lens();
        concat_lens.erase(concat_lens.begin() + axis);
        auto front_type = ins.front()->get_shape().type();

        return std::all_of(ins.begin(), ins.end(), [&](auto i) {
            auto lens = i->get_shape().lens();
            lens.erase(lens.begin() + axis);
            return lens == concat_lens and i->get_shape().type() == front_type;
        });
    }

    static bool rejected_inputs(const std::vector<instruction_ref>& inputs)
    {
        if(inputs.empty())
            return true;
        if(inputs.size() < 3)
            return false;
        auto nonconst = std::count_if(
            inputs.begin(), inputs.end(), [](instruction_ref ins) { return not ins->can_eval(); });
        return nonconst > 2;
    }

    // Fuse a group of equivalent concat inputs [start, last) into a single
    // operation applied to concatenated arguments. Multi-use inputs are recorded
    // in `replacements` so they can be rewired to slices of the fused result.
    template <class Iterator>
    static std::vector<instruction_ref>
    fuse_group(module& m,
               instruction_ref ins,
               int64_t axis,
               std::vector<std::pair<instruction_ref, instruction_ref>>& replacements,
               Iterator start,
               Iterator last)
    {
        if(std::distance(start, last) < 2)
            return {start, last};
        auto x = *start;
        if(std::any_of(start, last, [](instruction_ref i) { return rejected_inputs(i->inputs()); }))
            return {start, last};
        // Skip if any multi-use input feeds into another group member,
        // since the fused result would redundantly recompute the dominated
        // input without being able to eliminate the original.
        if(std::any_of(start, last, [&](instruction_ref orig) {
               return orig->outputs().size() > 1 and
                      std::any_of(start, last, [&](instruction_ref g) {
                          return g != orig and reaches(orig, g);
                      });
           }))
            return {start, last};
        auto op = x->get_operator();
        if(not is_valid_op(op))
            return {start, last};
        auto iaxis = axis;
        // Adjust broadcast lens
        if(op.name() == "broadcast")
        {
            auto b = any_cast<op::broadcast>(op);
            if(b.axis != iaxis)
                return {start, last};
            b.broadcast_lens = get_output_lens(start, last, iaxis);
            op               = b;
            iaxis            = 0;
        }
        else if(op.name() == "multibroadcast")
        {
            auto input_rank = (*start)->inputs().front()->get_shape().ndim();
            // The inputs are concatenated, so the axis cant be broadcasted and
            // the inputs need the same rank for it to map to the same input axis
            if(std::any_of(start, last, [&](instruction_ref i) {
                   const auto& s = i->get_shape();
                   return iaxis >= s.ndim() or s.strides()[iaxis] == 0 or
                          i->inputs().front()->get_shape().ndim() != input_rank;
               }))
                return {start, last};
            op.from_value({{"out_lens", get_output_lens(start, last, iaxis)}});
            iaxis -= (*start)->get_shape().ndim() - input_rank;
        }
        else if(op.name() == "unsqueeze")
        {
            value v   = op.to_value();
            auto axes = v["axes"].to_vector<std::int64_t>();
            // Cant concat along an inserted unit axis, and steps split dims;
            // unsqueeze ignores axes for scalar inputs, so the axis remap doesnt apply
            if(not v["steps"].empty() or contains(axes, iaxis) or
               any_of(axes, [](auto a) { return a < 0; }) or
               x->inputs().front()->get_shape().scalar())
                return {start, last};
            iaxis -= std::count_if(axes.begin(), axes.end(), [&](auto a) { return a < iaxis; });
        }
        if(not concat_const_foldable(start, last, iaxis))
            return {start, last};

        std::vector<instruction_ref> concats;
        for(std::size_t i = 0; i < x->inputs().size(); i++)
        {
            std::vector<instruction_ref> inputs;
            std::transform(
                start, last, std::back_inserter(inputs), [&](auto j) { return j->inputs().at(i); });
            if(not is_valid_concat(inputs, iaxis))
                return {start, last};
            auto concat = m.insert_instruction(ins, make_op("concat", {{"axis", iaxis}}), inputs);
            concats.push_back(concat);
        }
        auto y = m.insert_instruction(ins, op, concats);

        // Replace multi-use inputs with slices of the fused result
        std::size_t offset = 0;
        for(auto it = start; it != last; ++it)
        {
            auto orig = *it;
            auto len  = orig->get_shape().lens()[axis];
            if(orig->outputs().size() > 1)
            {
                auto slice_ins = m.insert_instruction(
                    ins,
                    make_op("slice",
                            {{"axes", {axis}}, {"starts", {offset}}, {"ends", {offset + len}}}),
                    y);
                replacements.emplace_back(orig, slice_ins);
            }
            offset += len;
        }

        return {y};
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins  = r.result;
        auto axis = any_cast<op::concat>(ins->get_operator()).axis;

        std::vector<std::pair<instruction_ref, instruction_ref>> replacements;

        std::vector<instruction_ref> args;
        auto update_args = [&](auto start, auto last) {
            auto x = fuse_group(m, ins, axis, replacements, start, last);
            args.insert(args.end(), x.begin(), x.end());
        };
        auto pred = [](auto i, auto j) {
            return i->get_operator() == j->get_operator() and
                   i->inputs().size() == j->inputs().size();
        };
        group_unique(ins->inputs().begin(), ins->inputs().end(), update_args, pred);

        // A matcher can select a concat even when none of its input groups are eligible for
        // fusion. Avoid replacing it with an equivalent concat, which would report a change and
        // keep the surrounding fixed-point passes running.
        if(args == ins->inputs())
            return;

        for(const auto& p : replacements)
        {
            m.move_output_instructions_after(p.first, ins);
        }

        if(args.size() == 1)
            m.replace_instruction(ins, args.front());
        else
            m.replace_instruction(ins, make_op("concat", {{"axis", axis}}), args);

        for(const auto& p : replacements)
        {
            m.replace_instruction(p.first, p.second);
        }
    }
};

// Rewrite `concat(x, x, ..., x)` (N copies of the same instruction) as a
// broadcast-based tiling of x. This pattern shows up in MoE / KV-cache /
// RoPE expansion code where a tensor is replicated N times along an axis.
struct find_concat_same_input
{
    auto matcher() const { return match::name("concat")(match::same_inputs()); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins           = r.result;
        const auto& inputs = ins->inputs();
        auto x             = inputs.front();

        if(inputs.size() < 2)
            return;

        auto axis        = ins->get_operator().to_value()["axis"].to<int64_t>();
        const auto& lens = x->get_shape().lens();

        if(axis < 0 or axis >= lens.size())
            return;

        const auto& out_lens = ins->get_shape().lens();

        // The concat axis is size 1 in the source, so replicating it is a
        // strided view with no data movement.
        if(lens[axis] == 1)
        {
            m.replace_instruction(ins, make_op("multibroadcast", {{"out_lens", out_lens}}), x);
            return;
        }

        // General case: tile the axis by unsqueezing a unit dim before it,
        // broadcasting that dim to N, then folding it back into the axis.
        auto unsqueezed = m.insert_instruction(ins, make_op("unsqueeze", {{"axes", {axis}}}), x);
        auto bcast_lens = unsqueezed->get_shape().lens();
        assert(bcast_lens[axis] == 1);
        bcast_lens[axis] = inputs.size();
        auto bcast       = m.insert_instruction(
            ins, make_op("multibroadcast", {{"out_lens", bcast_lens}}), unsqueezed);
        m.replace_instruction(ins, make_op("reshape", {{"dims", out_lens}}), bcast);
    }
};

// Matches `concat` of multibroadcasts along a broadcasted (stride-0) axis
// where all inputs broadcast the same value. All conditions live in the
// matcher so declining does not shadow later concat matchers.
MIGRAPHX_PRED_MATCHER(concat_of_same_broadcast, instruction_ref ins)
{
    if(ins->name() != "concat")
        return false;
    if(ins->get_shape().dynamic())
        return false;
    const auto& inputs = ins->inputs();
    if(inputs.empty())
        return false;
    if(not all_of(inputs, [](instruction_ref i) {
           return i->name() == "multibroadcast" and i->inputs().size() == 1;
       }))
        return false;
    auto axis        = any_cast<op::concat>(ins->normalized_operator()).axis;
    const auto& lens = inputs.front()->get_shape().lens();
    if(not all_of(inputs, [&](instruction_ref i) { return i->get_shape().strides()[axis] == 0; }))
        return false;
    auto x = inputs.front()->inputs().front();
    // The concat axis must not map to a non-unit dimension of x
    auto offset = lens.size() - x->get_shape().ndim();
    if(axis >= offset and x->get_shape().lens()[axis - offset] != 1)
        return false;
    return all_of(inputs, [&](instruction_ref i) {
        auto y = i->inputs().front();
        return y == x or *y == *x;
    });
}

// Replace `concat` of multibroadcasts along a broadcasted (stride-0) axis with
// a single multibroadcast when all inputs broadcast the same value. This avoids
// materializing a large literal when the concat gets constant folded.
struct find_concat_same_broadcast
{
    auto matcher() const { return concat_of_same_broadcast(); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;
        auto x   = ins->inputs().front()->inputs().front();
        m.replace_instruction(
            ins, make_op("multibroadcast", {{"out_lens", ins->get_shape().lens()}}), x);
    }
};

// Matches a concat of the two equal halves of one tensor in swapped order
// along the concat axis (a rotate-half), with both slices identical on
// every other axis.
MIGRAPHX_PRED_MATCHER(concat_of_swapped_halves, instruction_ref ins)
{
    if(ins->name() != "concat" or ins->get_shape().dynamic())
        return false;
    const auto& inputs = ins->inputs();
    if(inputs.size() != 2)
        return false;
    if(not all_of(inputs, [](instruction_ref i) { return i->name() == "slice"; }))
        return false;
    if(inputs[0]->inputs().front() != inputs[1]->inputs().front())
        return false;
    auto axis = any_cast<op::concat>(ins->normalized_operator()).axis;
    auto hi   = any_cast<op::slice>(inputs[0]->normalized_operator());
    auto lo   = any_cast<op::slice>(inputs[1]->normalized_operator());
    if(hi.axes != lo.axes)
        return false;
    auto it = std::find(hi.axes.begin(), hi.axes.end(), axis);
    if(it == hi.axes.end())
        return false;
    auto i = std::distance(hi.axes.begin(), it);
    if(hi.starts[i] != lo.ends[i] or hi.ends[i] - hi.starts[i] != lo.ends[i] - lo.starts[i])
        return false;
    // The other axes must slice the same range
    auto starts = lo.starts;
    auto ends   = lo.ends;
    starts[i]   = hi.starts[i];
    ends[i]     = hi.ends[i];
    return std::tie(hi.starts, hi.ends) == std::tie(starts, ends);
}

// Replace a swapped-halves concat with a `where` over the split axis, so the
// data movement becomes a pointwise op over views that can fuse into its
// consumers (such as the rotary prologue of attention), with no copy kernel.
struct find_concat_swapped_halves
{
    auto matcher() const { return concat_of_swapped_halves(); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins             = r.result;
        auto axis            = any_cast<op::concat>(ins->normalized_operator()).axis;
        const auto& out_lens = ins->get_shape().lens();
        // Split the concat axis into {2, half}
        auto lens = out_lens;
        lens.insert(lens.begin() + axis, 2);
        lens[axis + 1] /= 2;
        std::vector<std::size_t> mask_lens(lens.size(), 1);
        mask_lens[axis] = 2;
        auto mask       = m.add_literal(literal{shape{shape::bool_type, mask_lens}, {true, false}});
        std::vector<instruction_ref> inputs = {
            m.insert_instruction(ins, make_op("multibroadcast", {{"out_lens", lens}}), mask)};
        std::transform(ins->inputs().begin(),
                       ins->inputs().end(),
                       std::back_inserter(inputs),
                       [&](instruction_ref half) {
                           auto unsqueezed = m.insert_instruction(
                               ins, make_op("unsqueeze", {{"axes", {axis}}}), half);
                           return m.insert_instruction(
                               ins, make_op("multibroadcast", {{"out_lens", lens}}), unsqueezed);
                       });
        auto w = m.insert_instruction(ins, make_op("where"), inputs);
        m.replace_instruction(ins, make_op("reshape", {{"dims", out_lens}}), w);
    }
};

struct find_concat_conv
{
    auto matcher() const
    {
        return match::name("concat")(
            match::all_of[match::inputs()](match::used_once(), match::name("convolution")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins  = r.result;
        auto axis = ins->get_operator().to_value()["axis"].to<int>();
        if(axis != 1)
            return;
        if(ins->inputs().empty())
            return;
        auto conv = ins->inputs().front()->get_operator();
        if(std::any_of(ins->inputs().begin(), ins->inputs().end(), [&](auto conv_ins) {
               return conv_ins->get_operator() != conv;
           }))
            return;
        std::vector<instruction_ref> inputs;
        std::transform(ins->inputs().begin(),
                       ins->inputs().end(),
                       std::back_inserter(inputs),
                       [](auto conv_ins) { return conv_ins->inputs()[0]; });
        if(std::any_of(inputs.begin(), inputs.end(), [&](auto input) {
               return input->get_shape() != inputs.front()->get_shape();
           }))
            return;

        std::vector<instruction_ref> weights;
        std::transform(ins->inputs().begin(),
                       ins->inputs().end(),
                       std::back_inserter(weights),
                       [](auto conv_ins) { return conv_ins->inputs()[1]; });
        if(std::any_of(weights.begin(), weights.end(), [&](auto w) {
               return w->get_shape() != weights.front()->get_shape();
           }))
            return;

        auto original_group = from_value<int>(conv.to_value()["group"]);
        auto x              = m.insert_instruction(ins, make_op("concat", {{"axis", 1}}), inputs);
        auto w              = m.insert_instruction(ins, make_op("concat", {{"axis", 0}}), weights);
        conv.from_value({{"group", original_group * inputs.size()}});
        m.replace_instruction(ins, conv, x, w);
    }
};

static bool
axis_equal(const std::vector<std::size_t>& x, const std::vector<std::size_t>& y, std::size_t axis)
{
    return x.size() == y.size() and x.size() > axis and
           std::equal(x.begin(), x.begin() + axis, y.begin()) and
           std::equal(x.begin() + axis + 1, x.end(), y.begin() + axis + 1);
}

static bool axis_shape_equal(const shape& x, const shape& y, std::size_t axis)
{
    // TODO: Check strides
    return axis_equal(x.lens(), y.lens(), axis);
}

// Horizontal fusion for convolutions through concat decomposition.
// When conv_b operates on concat(A, extra) and conv_a operates on A,
// we can decompose conv_b = conv(A, w_prefix) + conv(extra, w_suffix)
// and fuse conv_a with the prefix part into a single convolution.
struct find_conv_concat_split_fuse
{
    auto matcher() const
    {
        auto input_feeds_conv = match::any_of[match::inputs()](
            match::any_of[match::outputs()](match::name("convolution")));
        auto concat_input = match::arg(0)(match::name("concat")(input_feeds_conv));
        return match::name("convolution")(concat_input, match::arg(1)(match::is_constant()));
    }

    static bool is_fusable_conv(instruction_ref output,
                                instruction_ref prefix_input,
                                instruction_ref conv_b,
                                const value& conv_b_val)
    {
        if(output->name() != "convolution" or output == conv_b)
            return false;
        auto ca_val = output->get_operator().to_value();
        if(ca_val["padding"] != conv_b_val.at("padding") or
           ca_val["stride"] != conv_b_val.at("stride") or
           ca_val["dilation"] != conv_b_val.at("dilation") or ca_val["group"].to<int>() != 1)
            return false;
        if(output->inputs()[0] != prefix_input)
            return false;
        // Only fuse with original convolutions (not derived from prior fusion)
        if(not output->inputs()[1]->inputs().empty())
            return false;
        return reaches(output, conv_b);
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto conv_b     = r.result;
        auto concat_ins = conv_b->inputs()[0];
        auto weight_b   = conv_b->inputs()[1];
        auto conv_b_val = conv_b->get_operator().to_value();

        if(conv_b_val.at("group").to<int>() != 1)
            return;

        auto concat_axis = concat_ins->get_operator().to_value()["axis"].to<std::size_t>();
        if(concat_axis != 1)
            return;

        const auto& concat_inputs = concat_ins->inputs();
        if(concat_inputs.size() < 2)
            return;

        // Collect (conv_a, prefix_len) candidates: prefix concats and direct single-element
        auto front_outputs = concat_inputs.front()->outputs();
        using conv_prefix  = std::pair<instruction_ref, std::size_t>;
        std::vector<conv_prefix> candidates;
        transform_if(
            front_outputs.begin(),
            front_outputs.end(),
            join_back_inserter(candidates),
            [&](instruction_ref output) {
                // Direct convolution on first input (single-element prefix)
                if(is_fusable_conv(output, concat_inputs.front(), conv_b, conv_b_val))
                    return true;
                // Prefix concat whose inputs match a prefix of concat_ins
                if(output->name() != "concat" or output == concat_ins)
                    return false;
                const auto& out_inputs = output->inputs();
                return out_inputs.size() < concat_inputs.size() and
                       std::equal(out_inputs.begin(), out_inputs.end(), concat_inputs.begin());
            },
            [&](instruction_ref output) -> std::vector<conv_prefix> {
                if(output->name() != "concat")
                    return {{output, 1}};
                auto fi = std::find_if(
                    output->outputs().begin(), output->outputs().end(), [&](instruction_ref o) {
                        return is_fusable_conv(o, output, conv_b, conv_b_val);
                    });
                if(fi == output->outputs().end())
                    return {};
                return {{*fi, output->inputs().size()}};
            });

        // Pick the longest prefix
        auto it = std::max_element(
            candidates.begin(), candidates.end(), [](const conv_prefix& a, const conv_prefix& b) {
                return a.second < b.second;
            });

        if(it == candidates.end())
            return;

        auto conv_a       = it->first;
        auto prefix_len   = it->second;
        auto input_a      = conv_a->inputs()[0];
        auto weight_a     = conv_a->inputs()[1];
        auto prefix_chans = input_a->get_shape().lens()[1];
        auto total_chans  = concat_ins->get_shape().lens()[1];

        if(prefix_chans >= total_chans)
            return;

        if(not std::all_of(concat_inputs.begin(), concat_inputs.end(), [&](auto inp) {
               return axis_shape_equal(input_a->get_shape(), inp->get_shape(), concat_axis);
           }))
            return;

        auto weight_b_prefix_lens = weight_b->get_shape().lens();
        if(weight_b_prefix_lens.size() < 2 or weight_b_prefix_lens[1] < prefix_chans)
            return;
        weight_b_prefix_lens[1] = prefix_chans;
        if(not axis_equal(weight_a->get_shape().lens(), weight_b_prefix_lens, 0))
            return;

        auto out_a = weight_a->get_shape().lens()[0];
        auto out_b = weight_b->get_shape().lens()[0];

        // --- Insert fused conv and slices at conv_a's position ---
        auto w_b_prefix = m.insert_instruction(
            conv_a,
            make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {prefix_chans}}}),
            weight_b);

        auto w_fused =
            m.insert_instruction(conv_a, make_op("concat", {{"axis", 0}}), weight_a, w_b_prefix);
        w_fused = m.insert_instruction(conv_a, make_op("contiguous"), w_fused);

        auto fused_conv = m.insert_instruction(conv_a, conv_a->get_operator(), input_a, w_fused);

        auto conv_a_result = m.insert_instruction(
            conv_a,
            make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {out_a}}}),
            fused_conv);
        auto conv_b_prefix_result = m.insert_instruction(
            conv_a,
            make_op("slice", {{"axes", {1}}, {"starts", {out_a}}, {"ends", {out_a + out_b}}}),
            fused_conv);

        // --- Insert residual conv at conv_b's position ---
        auto w_b_suffix = m.insert_instruction(
            conv_b,
            make_op("slice", {{"axes", {1}}, {"starts", {prefix_chans}}, {"ends", {total_chans}}}),
            weight_b);
        w_b_suffix = m.insert_instruction(conv_b, make_op("contiguous"), w_b_suffix);

        std::vector<instruction_ref> remaining(concat_inputs.begin() + prefix_len,
                                               concat_inputs.end());
        instruction_ref extra;
        if(remaining.size() == 1)
        {
            extra = remaining.front();
        }
        else
        {
            extra = m.insert_instruction(conv_b, make_op("concat", {{"axis", 1}}), remaining);
        }

        auto conv_b_suffix_result =
            m.insert_instruction(conv_b, conv_b->get_operator(), extra, w_b_suffix);

        auto conv_b_result = m.insert_instruction(
            conv_b, make_op("add"), conv_b_prefix_result, conv_b_suffix_result);

        m.replace_instruction(conv_a, conv_a_result);
        m.replace_instruction(conv_b, conv_b_result);
    }
};

static void
move_instructions_back(module& m, instruction_ref pos, std::vector<instruction_ref> inss)
{
    auto start = range(m.begin(), pos);
    for(auto ins : iterator_for(start))
    {
        auto it = std::find(inss.begin(), inss.end(), ins);
        if(it != inss.end())
            inss.erase(it);
    }
    for(auto ins : inss)
    {
        if(not m.has_instruction(ins))
            continue;
        move_instructions_back(m, pos, ins->inputs());
        m.move_instruction(ins, pos);
    }
}

/** Collect the "slice" instructions in an instruction's outputs that are in module m. A slice in
 *  a submodule, such as a branch of an `if` reading a value of m, is not a split of m. */
static std::vector<instruction_ref> get_slice_outputs(const module& m, instruction_ref ins)
{
    std::vector<instruction_ref> result;
    std::copy_if(ins->outputs().begin(),
                 ins->outputs().end(),
                 std::back_inserter(result),
                 [&](auto i) { return i->name() == "slice" and m.has_instruction(i); });
    return result;
}

/** Search for multiple "slice" instructions in an instruction's outputs
 *  which are contiguous slices of the same tensor.
 *
 *  With `partial == false` the slices must tile the whole tensor (start at 0 and
 *  the last slice must reach the axis length).  With `partial == true` those two
 *  checks are skipped, so a contiguous run of slices covering only a sub-range is
 *  also accepted (the gap-free adjacency check still applies).
 */
static std::vector<instruction_ref>
get_splits(const module& m, instruction_ref ins, bool partial = false)
{
    // The rewrites insert after ins, so a value of an enclosing module, sliced in a submodule
    // such as a branch of an `if`, is not split here
    if(not m.has_instruction(ins))
        return {};
    auto result = get_slice_outputs(m, ins);
    if(result.size() < 2)
        return {};
    auto get_slice = [](auto& i) -> auto& { return any_cast<op::slice>(i->get_operator()); };
    auto&& axes    = get_slice(result.front()).axes;

    auto is_static_slice = [&](auto i) {
        const auto& s = get_slice(i);
        return not s.axes.empty() and s.starts.size() == s.axes.size() and
               s.ends.size() == s.axes.size();
    };
    if(not std::all_of(result.begin(), result.end(), is_static_slice))
        return {};

    // "slice" instructions must all have the same axes
    if(std::any_of(result.begin(), result.end(), [&](auto i) { return get_slice(i).axes != axes; }))
        return {};
    auto get_start = [&](auto& i) -> auto& { return get_slice(i).starts; };
    auto get_end   = [&](auto& i) -> auto& { return get_slice(i).ends; };

    // Sort the "slice" instructions in order of starts
    std::sort(
        result.begin(), result.end(), [&](auto x, auto y) { return get_start(x) < get_start(y); });
    if(not partial and std::any_of(get_start(result.front()).begin(),
                                   get_start(result.front()).end(),
                                   [&](auto i) { return i != 0; }))
        return {};

    // one slice must "start" where the last slice "end"
    auto it = std::adjacent_find(
        result.begin(), result.end(), [&](auto x, auto y) { return get_end(x) != get_start(y); });
    if(it != result.end())
        return {};
    if(not partial)
    {
        for(std::size_t i = 0; i < axes.size(); i++)
        {
            auto axis = axes[i];
            if(ins->get_shape().lens()[axis] != get_slice(result.back()).ends[i])
                return {};
        }
    }
    return result;
}

struct find_splits
{
    auto matcher() const
    {
        // match instruction with outputs of pointwise fusion, pointwise op with 1 or 2 args, or
        // reduction op
        auto pointwise_reduction = match::any_of[match::outputs()](
            match::name("pointwise"),
            match::pointwise(match::any_of(match::nargs(1), match::nargs(2))),
            reduction());
        // match instruction with slice output to pointwise_reduction
        return match::any(
            match::any_of[match::outputs()](match::name("slice")(pointwise_reduction)));
    }

    /**
     * Check if we can reach start from end by going through inputs of end.
     * `root` is the instruction before the slice instructions (what find_splits matcher matches).
     * This function is called by split_groups_are_dependent() many times depending on the size
     * of the split groups.
     */
    static bool
    is_dependent(const module& m, instruction_ref root, instruction_ref start, instruction_ref end)
    {
        if(std::distance(root, end) < std::distance(root, start))
        {
            return false;
        }
        return reaches(start, end, &m);
    }

    static auto get_matching_ins(instruction_ref split, instruction_ref out)
    {
        return std::find_if(split->outputs().begin(), split->outputs().end(), [&](auto i) {
            if(i->get_operator() == out->get_operator())
            {
                if(i->name() == "pointwise")
                {
                    return (*(i->module_inputs().front()) == *(out->module_inputs().front()));
                }
                return true;
            }
            return false;
        });
    }

    /**
     * Returns empty vector if split group not found
     */
    static std::vector<instruction_ref> make_group(const module& m,
                                                   instruction_ref root,
                                                   instruction_ref out,
                                                   const std::vector<instruction_ref>& splits,
                                                   instruction_ref start_split)
    {
        std::vector<instruction_ref> group;
        for(auto split : range(splits.cbegin(), splits.cend()))
        {
            if(split == start_split)
            {
                group.push_back(out);
            }
            else
            {
                auto it = get_matching_ins(split, out);
                if(it == split->outputs().end())
                    return {};
                // Bail if there is a duplicate
                if(contains(group, *it))
                    return {};
                assert((*it)->name() != "slice");
                group.push_back(*it);
            }
        }
        // There should be no dependency between instructions in the group
        if(is_interdependent(group, &m, root))
            return {};
        return group;
    }

    /// Find groups of the same operator after the splits (slice instructions)
    static std::vector<std::vector<instruction_ref>> get_split_groups(
        const module& m, instruction_ref root, const std::vector<instruction_ref>& splits)
    {
        std::vector<std::vector<instruction_ref>> groups;
        auto split_with_least_outputs =
            *std::min_element(splits.cbegin(), splits.cend(), [](auto x, auto y) {
                return x->outputs().size() < y->outputs().size();
            });
        // Operator must be repeated over all splits, so better to start with split with least
        // outputs Preserving the order of the groups wrt. the splits
        for(auto out : split_with_least_outputs->outputs())
        {
            if(out->name() == "slice")
                continue;
            std::vector<instruction_ref> group =
                make_group(m, root, out, splits, split_with_least_outputs);
            if(group.size() != splits.size())
                continue;
            groups.push_back(group);
        }
        return groups;
    }

    /**
     * If instruction is fusable
     * start: instruction to check
     * split_front: slice operator input to start instruction
     */
    bool is_fusable(instruction_ref start, instruction_ref split_front) const
    {
        auto op = start->get_operator();
        if(contains(op.name(), "reduce"))
        {
            auto slc         = any_cast<op::slice>(split_front->get_operator());
            auto slc_axes    = slc.axes;
            auto reduce_axes = start->get_operator().to_value()["axes"].to_vector<int64_t>();
            // axes of slice and reduce op cannot have overlap
            return std::any_of(slc_axes.begin(), slc_axes.end(), [&](auto axis) {
                return (std::find(reduce_axes.begin(), reduce_axes.end(), axis) ==
                        reduce_axes.end());
            });
        }
        else if(op.name() == "pointwise" or op.attributes().contains("pointwise"))
        {
            return true;
        }
        return false;
    }

    /** Get argument index that has the split instruction for a group of instructions
     * If instructions in a group have different split indexes, return -1.
     */
    int get_binary_op_split_idx(std::vector<instruction_ref> group,
                                std::vector<instruction_ref> splits) const
    {
        auto first_group_inputs = group.front()->inputs();
        auto arg_it =
            std::find_if(first_group_inputs.begin(), first_group_inputs.end(), [&](auto i) {
                return std::find(splits.begin(), splits.end(), i) != splits.end();
            });
        auto split_idx = arg_it - first_group_inputs.begin();

        // All splits are at the same input index
        if(std::all_of(group.begin() + 1, group.end(), [&](auto i) {
               auto split_idx_input = i->inputs().at(split_idx);
               return std::find(splits.begin(), splits.end(), split_idx_input) != splits.end();
           }))
            return split_idx;

        return -1;
    }

    /**
     * Align the arguments of binary commutative instructions so they
     * have the same operator on the same argument indexes.
     */
    void align_commutative_op_args(module& m,
                                   std::vector<instruction_ref> group,
                                   std::vector<instruction_ref> splits,
                                   size_t split_idx) const
    {
        auto group_op = group.front()->get_operator();
        assert(std::all_of(
            group.begin(), group.end(), [&](auto i) { return i->get_operator() == group_op; }));

        for(auto i : group)
        {
            if(std::find(splits.begin(), splits.end(), i->inputs().at(split_idx)) == splits.end())
            {
                auto args = i->inputs();
                assert(args.size() == 2);
                std::reverse(args.begin(), args.end());
                m.replace_instruction(i, i->get_operator(), std::move(args));
            }
        }
    }

    /**
     * Check if any split group depends on instructions from another split group, or a member of a
     * group on another member of the same group. Fusing such a group would make the fused
     * instruction read a slice of its own result.
     * m : module containing instructions
     * root : "root" instruction that has contiguous slice instructions as outputs
     * groups : split groups from get_split_groups
     */
    bool split_groups_are_dependent(const module& m,
                                    instruction_ref root,
                                    std::vector<std::vector<instruction_ref>> groups) const
    {
        for(int i = 0; i < groups.size(); ++i)
        {
            const auto& group_i = groups.at(i);
            const std::unordered_set<instruction_ref> members(group_i.begin(), group_i.end());
            if(std::any_of(group_i.begin(), group_i.end(), [&](auto ins) {
                   std::unordered_set<instruction_ref> visited;
                   return std::any_of(ins->inputs().begin(),
                                      ins->inputs().end(),
                                      fix<bool>([&](auto self, instruction_ref input) -> bool {
                                          if(not m.has_instruction(input))
                                              return false;
                                          if(contains(members, input))
                                              return true;
                                          if(input == root or not visited.insert(input).second)
                                              return false;
                                          return std::any_of(
                                              input->inputs().begin(), input->inputs().end(), self);
                                      }));
               }))
            {
                return true;
            }
            std::vector<std::vector<instruction_ref>> groups_less_i(groups.size() - 1);
            std::copy(groups.cbegin(), groups.cbegin() + i, groups_less_i.begin());
            std::copy(groups.cbegin() + i + 1, groups.cend(), groups_less_i.begin() + i);
            if(std::any_of(groups_less_i.begin(), groups_less_i.end(), [&](auto group_j) {
                   return std::any_of(group_i.begin(), group_i.end(), [&](auto ins_i) {
                       return std::any_of(group_j.begin(), group_j.end(), [&](auto ins_j) {
                           return is_dependent(m, root, ins_i, ins_j);
                       });
                   });
               }))
            {
                return true;
            }
        }
        return false;
    }

    // Fuse a binary group whose non-split argument is a foldable constant by
    // concatenating the constants and computing `op` over the whole tensor.
    // Returns the fused instruction and its slice-argument index, or a fused
    // instruction of m.end() if the group cannot be fused (in which case the
    // caller aborts, matching the original semantics).
    //
    // When the bias expands, the compact inputs are concatenated and broadcast once:
    //
    // before                                         after
    //
    // x {4,2,3}                                      b0 {3} -- unsqueeze -> {1,1,3}
    //   | slice row i                                b1 {3} -- unsqueeze -> {1,1,3}
    //   |        \                                   b2 {3} -- unsqueeze -> {1,1,3}
    //   |         add <-- broadcast {1,2,3} <-- bi   b3 {3} -- unsqueeze -> {1,1,3}
    //   |         (one add per row)                            \ concat axis 0
    //   v                                                      v
    // out_i {1,2,3}                                      {4,1,3}
    //                                                    multibroadcast {4,2,3}
    //                                                           |
    // x {4,2,3} ------------------------------------------ add
    //                                                           |
    //                                                           | slice row i
    //                                                           v
    //                                                      out_i {1,2,3}
    //
    // When every zero stride is on a length-1 axis, nothing expanded, so the
    // broadcasts are concatenated as they are:
    //
    // x {4,3}
    //   | slice row i
    //   v
    //   add <-- multibroadcast {1,3} <-- bi {3}
    //
    // becomes
    //
    // concat(multibroadcast {1,3} of each bi)  ->  {4,3}
    //                     |
    // x {4,3} ----------- add
    //                     | slice row i
    //                     v
    std::tuple<instruction_ref, int>
    fuse_binary_const_concat(module& m,
                             instruction_ref ins,
                             const std::vector<instruction_ref>& group,
                             const std::vector<instruction_ref>& splits,
                             const operation& op) const
    {
        auto start = group.front();
        assert(not std::none_of(start->inputs().begin(), start->inputs().end(), [](auto i) {
            return i->name() == "slice";
        }) and "one argument must be a split");

        auto slice_op = any_cast<op::slice>(splits.front()->get_operator());
        assert(not slice_op.axes.empty());
        if(slice_op.axes.size() > 1)
            return {m.end(), 0};
        auto concat_axis = slice_op.axes.front();

        int split_idx = get_binary_op_split_idx(group, splits);
        assert(split_idx < 2);
        size_t data_idx  = 0;
        bool needs_align = false;
        if(split_idx < 0 and op.attributes().contains("commutative"))
        {
            split_idx   = 0;
            data_idx    = 1;
            needs_align = true;
        }
        else if(split_idx < 0)
        {
            return {m.end(), 0};
        }
        else
        {
            data_idx = split_idx == 0 ? 1 : 0;
        }

        // The non-split argument of each member, as it will be after aligning
        // commutative args
        std::vector<instruction_ref> data_args;
        std::transform(group.begin(), group.end(), std::back_inserter(data_args), [&](auto i) {
            const auto& args = i->inputs();
            if(contains(splits, args[split_idx]))
                return args[data_idx];
            return args[split_idx];
        });

        // Data arguments must be a constant
        if(std::any_of(
               data_args.begin(), data_args.end(), [](auto i) { return not i->can_eval(); }))
            return {m.end(), 0};

        // Concatenating along a broadcast axis would be materialized by
        // propagate_constant, so concat the un-broadcast constants instead
        bool foldable = concat_args_foldable(data_args, concat_axis);
        if(not foldable and std::any_of(data_args.begin(), data_args.end(), [&](instruction_ref x) {
               return x->get_shape().lens()[concat_axis] != 1;
           }))
            return {m.end(), 0};

        move_instructions_back(m, ins, data_args);
        instruction_ref concat;
        if(foldable)
        {
            // TODO: Check if axes match
            concat =
                m.insert_instruction(ins, make_op("concat", {{"axis", concat_axis}}), data_args);
        }
        else
        {
            auto bcast = insert_concat_broadcasts(m, ins, data_args, concat_axis);
            if(not bcast.has_value())
                return {m.end(), 0};
            concat = *bcast;
        }

        if(needs_align)
            align_commutative_op_args(m, group, splits, split_idx);

        std::vector<instruction_ref> args(2);
        args[split_idx] = ins;
        args[data_idx]  = concat;
        return {m.insert_instruction(std::next(ins), op, {args}, start->module_inputs()),
                split_idx};
    }

    // Fuse a group of reductions whose reduce axes include the slice axis.  When
    // the slices tile the root in equal chunks, split the slice axis into
    // {count, chunk} and reduce the chunk axis instead, e.g.
    //     reduce_sum[axes={1}](slice[axes={1}](x{4, 1024}, k*128, (k+1)*128))
    // becomes squeeze(slice k of reduce_sum[axes={2}](reshape(x, {4, 8, 128}))).
    // The splits must be a full cover, which get_splits checks.
    //
    // x {4, 1024}
    //   | slice axis 1, chunk k of 128          k = 0..7
    //   | reduce_sum axes {1}
    //   v
    // one reduce per chunk
    //
    // becomes
    //
    // x {4, 1024}
    //   | reshape {4, 8, 128}
    //   | reduce_sum axes {2}          the old axis 1 is now axis 2
    //   | slice axis 1, length 1       pick chunk k
    //   | squeeze axis 2
    //   v
    void fuse_overlapping_reduce(module& m,
                                 instruction_ref ins,
                                 const std::vector<instruction_ref>& group,
                                 const std::vector<instruction_ref>& splits) const
    {
        assert(group.size() == splits.size());
        const auto& s = ins->get_shape();
        if(s.dynamic())
            return;
        auto front = any_cast<op::slice>(splits.front()->get_operator());
        if(front.axes.size() != 1)
            return;
        int64_t axis  = front.axes.front();
        int64_t chunk = front.ends.front() - front.starts.front();
        int64_t n     = splits.size();
        if(chunk <= 1 or std::any_of(splits.begin(), splits.end(), [&](instruction_ref split) {
               auto sop = any_cast<op::slice>(split->get_operator());
               return sop.ends.front() - sop.starts.front() != chunk;
           }))
            return;
        for(int64_t i = 0; i < n; ++i)
        {
            if(group[i]->inputs().size() != 1 or group[i]->inputs().front() != splits[i])
                return;
        }

        auto v           = group.front()->normalized_operator().to_value();
        auto reduce_axes = v["axes"].to_vector<int64_t>();
        if(not contains(reduce_axes, axis))
            return;
        std::transform(reduce_axes.begin(), reduce_axes.end(), reduce_axes.begin(), [&](auto a) {
            return a < axis ? a : a + 1;
        });

        auto rlens  = s.lens();
        rlens[axis] = chunk;
        rlens.insert(rlens.begin() + axis, n);
        v["axes"] = reduce_axes;
        auto r = m.insert_instruction(std::next(ins), make_op("reshape", {{"dims", rlens}}), ins);
        auto reduced = m.insert_instruction(std::next(r), make_op(group.front()->name(), v), r);

        for(int64_t i = 0; i < n; ++i)
        {
            auto sl = m.insert_instruction(
                group[i],
                make_op("slice", {{"axes", {axis}}, {"starts", {i}}, {"ends", {i + 1}}}),
                reduced);
            m.replace_instruction(group[i], make_op("squeeze", {{"axes", {axis + 1}}}), sl);
        }
    }

    // Point each group member at the fused result `c`.  For a full cover the
    // original slice operator is reused; for a partial cover each consumer's
    // re-slice is shifted back by the bounding slice's start.
    void rewrite_group_consumers(module& m,
                                 const std::vector<instruction_ref>& group,
                                 instruction_ref c,
                                 int split_idx,
                                 bool partial,
                                 const op::slice& front_slice) const
    {
        for(auto i : group)
        {
            auto split = i->inputs()[split_idx];
            assert(split->name() == "slice");
            if(not partial)
            {
                m.replace_instruction(i, split->get_operator(), c);
                continue;
            }
            // Re-slice the wide result relative to the bounding slice.
            auto s     = any_cast<op::slice>(split->get_operator());
            auto shift = [&](const std::vector<int64_t>& v) {
                std::vector<int64_t> out(v.size());
                std::transform(v.begin(),
                               v.end(),
                               front_slice.starts.begin(),
                               out.begin(),
                               [](int64_t a, int64_t b) { return a - b; });
                return out;
            };
            m.replace_instruction(
                i,
                make_op("slice",
                        {{"axes", s.axes}, {"starts", shift(s.starts)}, {"ends", shift(s.ends)}}),
                c);
        }
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins     = r.result;
        bool partial = false;
        auto splits  = get_splits(m, ins);
        if(splits.empty())
        {
            // The sibling slices only partially tile their tensor, e.g.
            //     slice{0,1} -> pw, slice{1,2} -> pw   (over a length-3 tensor)
            // Rewrite this as one wide op on the bounding slice with each
            // consumer reading its sub-range back out:
            //     slice{0,2} -> pw -> (slice{0,1}, slice{1,2})
            splits  = get_splits(m, ins, /*partial=*/true);
            partial = true;
        }
        if(splits.empty())
            return;
        auto split_groups = get_split_groups(m, ins, splits);
        if(split_groups_are_dependent(m, ins, split_groups))
            return;

        // A full cover computes the op on the whole tensor; a partial cover
        // computes it on a bounding slice spanning [lo, hi) of the shared axis
        // and shifts each consumer's re-slice by lo.  The bounding slice is
        // created lazily (get_base) so nothing is inserted when no group fuses.
        auto front_slice = any_cast<op::slice>(splits.front()->get_operator());
        auto back_slice  = any_cast<op::slice>(splits.back()->get_operator());
        // Restrict the partial hoist to a single axis.
        if(partial and front_slice.axes.size() != 1)
            return;
        instruction_ref base = ins;
        bool base_inserted   = false;
        auto get_base        = [&] {
            if(partial and not base_inserted)
            {
                base          = m.insert_instruction(std::next(ins),
                                                     make_op("slice",
                                                             {{"axes", front_slice.axes},
                                                              {"starts", front_slice.starts},
                                                              {"ends", back_slice.ends}}),
                                                     ins);
                base_inserted = true;
            }
            return base;
        };

        for(const auto& group : split_groups)
        {
            auto start = group.front();
            auto op    = start->get_operator();
            if(not is_fusable(start, splits.front()))
            {
                if(not partial and contains(op.name(), "reduce"))
                    fuse_overlapping_reduce(m, ins, group, splits);
                continue;
            }

            // Make sure there are no duplicates
            assert(std::none_of(
                std::next(group.begin()), group.end(), [&](auto i) { return i == start; }));

            int split_idx     = 0;
            instruction_ref c = m.end();
            // Every argument is the same split, e.g. relu(x_i) or mul(x_i, x_i).
            // The op moves onto the whole tensor and the slices move after it.
            // before                         after
            //
            // x {2,4}                        x {2,4}
            //   | slice [0:2]                  |
            //   | slice [2:4]                  mul
            //   |     \      /                  |
            //   mul(a,a)  mul(b,b)             | slice [0:2]
            //                                  | slice [2:4]
            if(std::all_of(group.begin(), group.end(), [](instruction_ref i) {
                   const auto& inputs = i->inputs();
                   return std::all_of(inputs.begin(), inputs.end(), [&](instruction_ref x) {
                       return x == inputs.front();
                   });
               }))
            {
                auto b = get_base();
                std::vector<instruction_ref> args(start->inputs().size(), b);
                c = m.insert_instruction(std::next(b), op, args, start->module_inputs());
            }
            else if(start->inputs().size() == 2)
            {
                // The constant-concat fusion rewrites the op on the whole tensor,
                // so it only applies to a full cover.
                if(partial)
                    continue;
                std::tie(c, split_idx) = fuse_binary_const_concat(m, ins, group, splits, op);
                if(c == m.end())
                    return;
            }

            if(c != m.end())
                rewrite_group_consumers(m, group, c, split_idx, partial, front_slice);
        }
    }
};

/**
 * Matcher for a sequence of "slice" operations whose outputs are put back
 * together by a "concat".
 */
struct find_split_concat
{
    auto matcher() const
    {
        auto concat = match::all_of[match::outputs()](match::name("concat"));
        return match::any(match::any_of[match::outputs()](match::name("slice")(concat)));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        // Verifies that the slices meet several conditions: they must all output to the same
        // concat instruction, slice on the same (1 only) axis, and the end of one slice
        // must match the start of the next.
        auto ins = r.result;

        auto splits = get_splits(m, ins);
        if(splits.empty())
            return;
        // Each slice must output to only one instruction
        if(std::any_of(
               splits.begin(), splits.end(), [](auto i) { return i->outputs().size() != 1; }))
            return;
        // The single output instruction for all items in the list must be the same one
        auto concat = splits.front()->outputs().front();
        if(std::any_of(splits.begin(), splits.end(), [&](auto i) {
               return i->outputs().front() != concat;
           }))
            return;

        // The axis for the common output instruction must be the same as for the split ops
        auto concat_op = any_cast<op::concat>(concat->get_operator());
        auto split_op  = any_cast<op::slice>(splits.front()->get_operator());
        if(split_op.axes.size() != 1)
            return;
        if(split_op.axes.front() != concat_op.axis)
            return;

        // Find where the slices are in the concat instruction's inputs (concat can have
        // any number of inputs)
        auto args = concat->inputs(); // copy: edited in place below into concat's new inputs
        auto it =
            std::find_if(args.begin(), args.end(), [&](auto i) { return i == splits.front(); });
        // Verify the slices were found, and the list is long enough
        if(std::distance(it, args.end()) < splits.size())
            return;
        // Don't do anything if the "slice" inputs to the concat op have other operations mixed in
        // among them
        if(std::any_of(it, it + splits.size(), [](instruction_ref x) {
               return x->get_operator().name() != "slice";
           }))
            return;
        // Make sure that the splits match with the inputs into concat.
        // This is to reject a case where x0 and y0 have identical slice ranges:
        //  splits        : [x0, x1]
        //  concat inputs : [x0, y0, x1, y1]
        //                  └ mismatch ┘
        if(not std::equal(splits.begin(), splits.end(), it))
            return;

        // Perform the substitution
        *it = splits.front()->inputs().front();
        args.erase(std::next(it), it + splits.size());

        if(args.size() == 1)
            m.replace_instruction(concat, args.front());
        else
            m.replace_instruction(concat, concat->get_operator(), std::move(args));
    }
};

struct find_add_convs
{
    auto matcher() const
    {
        return match::name("add")(
            match::args(conv_const_weights().bind("a"), conv_const_weights().bind("b")));
    }

    static bool symmetrical_strides(const op::convolution& op)
    {
        return op.stride[0] == op.stride[1];
    }

    static std::size_t compute_stride_factor(const op::convolution& x, const op::convolution& y)
    {
        if(not symmetrical_strides(x))
            return 0;
        if(not symmetrical_strides(y))
            return 0;
        if((x.stride[0] % y.stride[0]) != 0)
            return 0;
        return x.stride[0] / y.stride[0];
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins       = r.result;
        auto a_conv    = r.instructions["a"];
        auto a_input   = a_conv->inputs().at(0);
        auto a_weights = a_conv->inputs().at(1);
        auto b_conv    = r.instructions["b"];
        auto b_input   = b_conv->inputs().at(0);
        auto b_weights = b_conv->inputs().at(1);

        if(not axis_shape_equal(a_weights->get_shape(), b_weights->get_shape(), 1))
            return;

        auto a_op   = any_cast<op::convolution>(a_conv->get_operator());
        auto b_op   = any_cast<op::convolution>(b_conv->get_operator());
        auto new_op = a_op;

        if(a_op != b_op)
        {
            if(std::tie(a_op.padding, a_op.dilation, a_op.group) ==
                   std::tie(b_op.padding, b_op.dilation, b_op.group) and
               a_weights->get_shape().lens()[2] == 1 and a_weights->get_shape().lens()[3] == 1)
            {
                if(a_op.stride < b_op.stride)
                {
                    auto n = compute_stride_factor(b_op, a_op);
                    if(n == 0)
                        return;
                    new_op  = a_op;
                    b_input = m.insert_instruction(
                        ins, make_op("step", {{"axes", {2, 3}}, {"steps", {n, n}}}), b_input);
                }
                else if(b_op.stride < a_op.stride)
                {
                    auto n = compute_stride_factor(a_op, b_op);
                    if(n == 0)
                        return;
                    new_op  = b_op;
                    a_input = m.insert_instruction(
                        ins, make_op("step", {{"axes", {2, 3}}, {"steps", {n, n}}}), a_input);
                }
                else
                    return;
            }
            else
                return;
        }

        if(not axis_shape_equal(a_input->get_shape(), b_input->get_shape(), 1))
            return;

        auto concat_input =
            m.insert_instruction(ins, make_op("concat", {{"axis", 1}}), a_input, b_input);
        auto concat_weights =
            m.insert_instruction(ins, make_op("concat", {{"axis", 1}}), a_weights, b_weights);
        m.replace_instruction(ins, new_op, concat_input, concat_weights);
    }
};

MIGRAPHX_PRED_MATCHER(horiz_conv_dot, instruction_ref ins)
{
    // early return if there are less than 2 outputs
    if(ins->outputs().size() < 2)
    {
        return false;
    }

    // checking size to prevent matching block quantized quant_dot for now
    auto pred = [&](auto name) {
        return [=](auto i) {
            return i->name() == name and i->inputs().front() == ins and
                   i->inputs().at(1)->can_eval() and i->inputs().size() == 2;
        };
    };
    auto dots  = std::count_if(ins->outputs().begin(), ins->outputs().end(), pred("dot"));
    auto qdots = std::count_if(ins->outputs().begin(), ins->outputs().end(), pred("quant_dot"));
    auto convs = std::count_if(ins->outputs().begin(), ins->outputs().end(), pred("convolution"));
    return (dots >= 2 or convs >= 2 or qdots >= 2);
}

struct find_conv_dot_horiz_fusion
{
    auto matcher() const { return horiz_conv_dot(); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;

        auto pred = [](auto i, auto j) {
            if(i->get_operator() != j->get_operator())
                return false;
            if(not contains({"quant_dot", "dot", "convolution"}, i->name()))
                return true;
            auto x = i->inputs()[1]->get_shape().lens();
            auto y = j->inputs()[1]->get_shape().lens();
            if(x.size() != y.size())
                return false;
            // Check that non-axes match
            int axis = 1;
            if(i->name() == "dot" or i->name() == "quant_dot")
            {
                axis = x.size() - 1;
            }
            return axis_equal(x, y, axis);
        };

        auto each = [&](auto start, auto last) {
            if(std::distance(start, last) < 2)
                return;
            auto&& name = (*start)->name();
            if(not contains({"quant_dot", "dot", "convolution"}, name))
                return;
            auto op   = (*start)->get_operator();
            int group = 1;
            if(name == "convolution")
                group = any_cast<op::convolution>(op).group;
            // Skip group convolution
            if(group != 1)
                return;
            auto input = (*start)->inputs().front();
            std::vector<instruction_ref> args;
            std::transform(
                start, last, std::back_inserter(args), [&](auto x) { return x->inputs().at(1); });
            int axis        = 1;
            int concat_axis = 0;
            if(name == "dot" or name == "quant_dot")
            {
                axis        = int(args.front()->get_shape().lens().size() - 1);
                concat_axis = axis;
            }

            move_instructions_back(m, input, args);
            // TODO: Check if axes match
            auto concat =
                m.insert_instruction(input, make_op("concat", {{"axis", concat_axis}}), args);
            auto fused = m.insert_instruction(std::next(input), op, input, concat);
            std::vector<module::instruction_replacement> replacers;
            int64_t offset = 0;
            for(auto arg : range(start, last))
            {
                int64_t len   = arg->get_shape().lens()[axis];
                auto slice_op = make_op(
                    "slice", {{"axes", {axis}}, {"starts", {offset}}, {"ends", {offset + len}}});
                replacers.push_back(module::instruction_replacement{arg, slice_op, {fused}, {}});
                offset += len;
            }
            m.batch_replace_instruction(replacers);
        };

        // Only the users in this module are fused: a user in a submodule, such as both branches
        // of an `if` reading the same input, cannot read a slice of an instruction computed here
        std::vector<instruction_ref> outputs;
        std::copy_if(ins->outputs().begin(),
                     ins->outputs().end(),
                     std::back_inserter(outputs),
                     [&](instruction_ref i) { return m.has_instruction(i); });
        group_by(outputs.begin(), outputs.end(), each, pred);
    }
};

struct find_div_const
{
    auto matcher() const
    {
        return match::name("div")(match::arg(1)(match::is_constant().bind("c")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto c_ins = r.instructions["c"];

        if(shape::is_integral(ins->get_shape().type()))
            return;

        auto recip = m.insert_instruction(std::next(c_ins), make_op("recip"), c_ins);

        m.replace_instruction(ins, make_op("mul"), ins->inputs().front(), recip);
    }
};

struct find_unit_ops : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        auto mul_1 = match::name("mul")(
            match::either_arg(0, 1)(match::has_value(1.0f), match::any().bind("x")));
        auto div_1 =
            match::name("div")(match::args(match::any().bind("x"), match::has_value(1.0f)));
        auto add_0 = match::name("add")(match::either_arg(0, 1)(
            match::has_value(0.0f, {.atol = 0, .rtol = 0}), match::any().bind("x")));
        auto sub_0 = match::name("sub")(
            match::args(match::any().bind("x"), match::has_value(0.0f, {.atol = 0, .rtol = 0})));
        return match::any_of(mul_1, div_1, add_0, sub_0);
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins  = r.result;
        auto c_in = r.instructions["x"];
        if(ins->get_shape().dynamic() and c_in->get_shape() != ins->get_shape())
            return;
        m.replace_instruction(ins, c_in);
    }
};

struct find_neg_unit_ops
{
    auto matcher() const
    {
        auto mul_neg_1 = match::name("mul")(
            match::either_arg(0, 1)(match::has_value(-1.0f), match::any().bind("x")));
        auto div_neg_1 =
            match::name("div")(match::args(match::any().bind("x"), match::has_value(-1.0f)));
        auto sub_0 = match::name("sub")(
            match::args(match::has_value(0.0f, {.atol = 0, .rtol = 0}), match::any().bind("x")));
        return match::any_of(mul_neg_1, div_neg_1, sub_0);
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins  = r.result;
        auto c_in = r.instructions["x"];

        auto neg = m.insert_instruction(ins, make_op("neg"), c_in);
        m.replace_instruction(ins, neg);
    }
};

struct eliminate_zero_point
{
    auto get_qlinear_ops_names() const
    {
        static std::unordered_set<std::string> qdq_names = {"quantizelinear", "dequantizelinear"};
        return qdq_names;
    }
    auto matcher() const
    {
        return match::name(get_qlinear_ops_names())(
            match::arg(0)(match::any().bind("x")),
            match::arg(1)(match::any().bind("scale")),
            match::arg(2)(match::has_value(0.0f, {.atol = 0, .rtol = 0})));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto x     = r.instructions["x"];
        auto scale = r.instructions["scale"];

        auto op = ins->get_operator().to_value();
        if(ins->get_operator().name() == "quantizelinear")
        {
            op["out_type"] = to_value(ins->get_shape().type());
        }
        auto qdq_ins = m.insert_instruction(ins, migraphx::make_op(ins->name(), op), {x, scale});
        m.replace_instruction(ins, qdq_ins);
    }
};

struct find_zero_ops : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        auto mul_zero = match::name("mul")(match::either_arg(0, 1)(
            match::has_value(0.0f, {.atol = 0, .rtol = 0}).bind("x"), match::any()));
        auto div_zero = match::name("div")(
            match::args(match::has_value(0.0f, {.atol = 0, .rtol = 0}).bind("x"), match::any()));
        return match::any_of(mul_zero, div_zero);
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins      = r.result;
        auto zero_ins = r.instructions["x"];
        if(ins->get_shape().dynamic())
        {
            // The zero can be narrower than the output (a broadcast was skipped); broadcast it
            // again against the other operand, which has the output's dynamic shape.
            const auto& zs = zero_ins->get_shape();
            const auto& is = ins->get_shape();
            if(not zs.dynamic() or zs.type() != is.type() or zs.dyn_dims() != is.dyn_dims())
            {
                if(zero_ins->get_shape().type() != ins->get_shape().type())
                    return;
                auto other = ins->inputs().front() == zero_ins ? ins->inputs().back()
                                                               : ins->inputs().front();
                if(other->get_shape().type() != is.type() or
                   other->get_shape().dyn_dims() != is.dyn_dims())
                    return;
                zero_ins = m.insert_instruction(ins, make_op("multibroadcast"), zero_ins, other);
            }
            m.replace_instruction(ins, zero_ins);
            return;
        }
        if(zero_ins->get_shape().scalar())
            zero_ins = m.insert_instruction(
                ins, make_op("reshape", {{"dims", ins->get_shape().lens()}}), zero_ins);
        m.replace_instruction(ins, zero_ins);
    }
};

// A sum of zeros is zero. Only rewrites a reduction with a fixed output shape: the input may still
// be dynamic, which leaves the sum unknown to constant propagation.
struct find_reduce_sum_zero : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        return match::name("reduce_sum")(
            match::arg(0)(match::has_value(0.0f, {.atol = 0, .rtol = 0})));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;
        auto s   = ins->get_shape();
        std::vector<std::size_t> lens;
        if(s.dynamic())
        {
            // A symbolic shape whose dimensions are all fixed is still a known size
            if(not std::all_of(s.dyn_dims().begin(), s.dyn_dims().end(), [](const auto& d) {
                   return d.is_fixed();
               }))
                return;
            std::transform(s.dyn_dims().begin(),
                           s.dyn_dims().end(),
                           std::back_inserter(lens),
                           [](const auto& d) { return d.get_interval().min; });
        }
        else
        {
            lens = s.lens();
        }
        auto zero = m.add_literal(literal{shape{s.type(), {1}}, {0}});
        m.replace_instruction(ins, make_op("multibroadcast", {{"out_lens", lens}}), zero);
    }
};

struct find_sub_const
{
    auto matcher() const
    {
        return match::name("sub")(match::arg(1)(match::is_constant().bind("c")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto c_ins = r.instructions["c"];

        auto neg = m.insert_instruction(std::next(c_ins), make_op("neg"), c_ins);

        m.replace_instruction(ins, make_op("add"), ins->inputs().front(), neg);
    }
};

struct find_rsqrt
{
    auto matcher() const
    {
        auto bind_x = match::args(match::any().bind("x"));
        return match::name("recip")(match::args(match::name("sqrt")(match::used_once(), bind_x)));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto x_ins = r.instructions["x"];

        m.replace_instruction(ins, make_op("rsqrt"), x_ins);
    }
};

// log(exp(x)) -> x
struct find_log_exp
{
    auto matcher() const
    {
        auto bind_x = match::args(match::any().bind("x"));
        return match::name("log")(match::arg(0)(match::name("exp")(bind_x)));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto x_ins = r.instructions["x"];

        m.replace_instruction(ins, x_ins);
    }
};

// log(x / y) -> log(x) - log(y)
struct find_log_div
{
    auto matcher() const
    {
        auto exp            = match::name("exp");
        auto reduce_sum_exp = match::name("reduce_sum")(match::arg(0)(exp));
        auto broadcast_reduce_sum_exp =
            match::name("multibroadcast")(match::arg(0)(reduce_sum_exp));
        auto positive = match::any_of(exp, reduce_sum_exp, broadcast_reduce_sum_exp);

        auto div_args = match::args(positive.bind("x"), positive.bind("y"));
        auto div_op   = match::name("div")(match::used_once(), div_args);
        return match::name("log")(match::args(div_op));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto x_ins = r.instructions["x"];
        auto y_ins = r.instructions["y"];

        auto logx = m.insert_instruction(ins, make_op("log"), x_ins);
        auto logy = m.insert_instruction(ins, make_op("log"), y_ins);
        m.replace_instruction(ins, make_op("sub"), logx, logy);
    }
};

static bool same_ops(const std::vector<instruction_ref>& vec_ins)
{
    return std::all_of(vec_ins.begin(), vec_ins.end(), [&](auto i) {
        return i->get_operator() == vec_ins.front()->get_operator();
    });
}

struct find_split_reshape
{
    static const auto& reshape_ops()
    {
        static const std::unordered_set<std::string> names = {
            "flatten",
            "reshape",
            "reshape_lazy",
            "squeeze",
            "unsqueeze",
        };
        return names;
    }
    auto matcher() const
    {
        auto slice_bind_slice = match::name("slice").bind("slice");
        auto reshape          = match::name(reshape_ops());
        auto cont_reshape     = match::any_of(match::name("contiguous"), reshape);
        return reshape(match::arg(0)(match::skip(cont_reshape)(slice_bind_slice)),
                       match::none_of[match::outputs()](reshape()))
            .bind("reshape");
    }

    struct linear_map
    {
        std::size_t src = 0;
        std::size_t dst = 0;

        bool is_valid() const
        {
            if(src == dst)
                return true;
            if(dst > src)
                return (dst % src) == 0;
            return (src % dst) == 0;
        }

        bool is_valid_index(std::size_t i) const
        {
            if(src > dst)
                return i % (src / dst) == 0;
            return true;
        }

        std::size_t operator()(std::size_t i) const
        {
            if(src == dst)
                return i;
            if(dst > src)
                return i * (dst / src);
            return i / (src / dst);
        };

        friend std::ostream& operator<<(std::ostream& s, const linear_map& lm)
        {
            s << "src: " << lm.src << ", dst: " << lm.dst;
            return s;
        }
    };

    static bool is_reshape(instruction_ref ins)
    {
        return contains(reshape_ops(), ins->name()) or ins->name() == "contiguous";
    }

    static auto get_reshapes(instruction_ref ins)
    {
        return unfold(ins, [](instruction_ref out) -> std::optional<instruction_ref> {
            if(out->outputs().size() != 1)
                return std::nullopt;
            auto next = out->outputs().front();
            if(not contains(reshape_ops(), next->name()) or next->name() == "contiguous")
                return std::nullopt;
            return next;
        });
    }

    // Collect the reshape descriptor for each split whose reshaped output
    // targets the same shape as the matched reshape. Returns false if any
    // candidate cannot be described as a shape transform.
    static bool collect_descriptors(instruction_ref slc,
                                    instruction_ref rsp,
                                    const std::vector<instruction_ref>& splits,
                                    std::vector<shape_transform_descriptor>& descs,
                                    std::vector<instruction_ref>& slices,
                                    std::vector<instruction_ref>& terminals)
    {
        for(auto split : splits)
        {
            if(split->get_shape().lens() != slc->get_shape().lens())
                continue;
            auto it = find_if(split->outputs(), [&](instruction_ref out) {
                if(not is_reshape(out))
                    return false;
                auto last = find_last(get_reshapes(out));
                if((*last)->outputs().empty())
                    return false;
                return (*last)->get_shape().lens() == rsp->get_shape().lens();
            });
            if(it == split->outputs().end())
                continue;

            auto inss  = get_reshapes(*it);
            auto idims = split->get_shape().lens();
            std::vector<operation> ops;
            std::transform(inss.begin(), inss.end(), std::back_inserter(ops), [](auto i) {
                return i->get_operator();
            });
            auto desc = shape_transform_descriptor::create(idims, ops);
            if(desc.empty())
                return false;
            descs.push_back(desc);
            slices.push_back(split);
            terminals.push_back(*std::next(inss.begin(), ops.size() - 1));
        }
        return true;
    }

    // Map each sliced axis onto the merged destination axis and its linear
    // scaling, growing dims accordingly. Returns false for any layout that
    // cannot be expressed as a single reshape of the sliced input.
    static bool compute_slice_axes(const shape_transform_descriptor& desc,
                                   const std::vector<std::size_t>& op_axes,
                                   const std::vector<std::size_t>& input_lens,
                                   const std::vector<std::size_t>& slc_lens,
                                   std::vector<std::size_t>& dims,
                                   std::vector<std::size_t>& axes,
                                   std::vector<linear_map>& linears)
    {
        auto am = desc.axes_map_from_src(true);
        for(auto op_axis : op_axes)
        {
            auto mapped = am[op_axis];
            if(mapped.empty())
                return false;
            auto axis = *std::min_element(mapped.begin(), mapped.end());
            if(contains(axes, axis))
                return false;
            // The sliced axis must be the outermost subdimension in the
            // destination dimension. If a subdimension from a different
            // axis with len > 1 precedes it, slicing would produce a
            // strided (non-contiguous) access pattern in the merged
            // dimension.
            const auto& subs = desc.dimensions[axis].subdimensions;
            for(const auto& s : subs)
            {
                if(s.origin_axis().empty())
                    continue;
                if(s.origin_axis().front() == op_axis)
                    break;
                if(s.len > 1)
                    return false;
            }
            auto per_axis_nslices = input_lens.at(op_axis) / slc_lens.at(op_axis);
            dims[axis] *= per_axis_nslices;
            linear_map linear{.src = input_lens.at(op_axis), .dst = dims[axis]};
            if(not linear.is_valid())
                return false;
            axes.push_back(axis);
            linears.push_back(linear);
        }
        return true;
    }

    // Translate each per-split slice into an equivalent slice on the merged
    // axes. Returns false if a slice boundary does not align with the merge.
    static bool build_new_slices(const std::vector<instruction_ref>& slices,
                                 const std::vector<std::size_t>& axes,
                                 const std::vector<linear_map>& linears,
                                 std::vector<operation>& new_slices)
    {
        for(auto slice : slices)
        {
            auto v         = slice->get_operator().to_value();
            auto op_starts = v.at("starts").to_vector<std::size_t>();
            auto op_ends   = v.at("ends").to_vector<std::size_t>();

            auto is_invalid_index = [&](auto i) {
                return not linears[i].is_valid_index(op_starts[i]) or
                       not linears[i].is_valid_index(op_ends[i]);
            };
            if(any_of(range(linears.size()), is_invalid_index))
                return false;
            std::vector<std::size_t> new_starts(linears.size());
            std::vector<std::size_t> new_ends(linears.size());
            std::transform(linears.begin(),
                           linears.end(),
                           op_starts.begin(),
                           new_starts.begin(),
                           [](const auto& lm, auto s) { return lm(s); });
            std::transform(linears.begin(),
                           linears.end(),
                           op_ends.begin(),
                           new_ends.begin(),
                           [](const auto& lm, auto e) { return lm(e); });

            new_slices.push_back(
                make_op("slice", {{"axes", axes}, {"starts", new_starts}, {"ends", new_ends}}));
        }
        return true;
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto slc   = r.instructions["slice"];
        auto rsp   = r.instructions["reshape"];
        auto input = slc->inputs().front();

        auto splits = get_splits(m, input);
        if(splits.size() < 2)
            return;

        std::vector<shape_transform_descriptor> descs;
        std::vector<instruction_ref> terminals;
        std::vector<instruction_ref> slices;
        if(not collect_descriptors(slc, rsp, splits, descs, slices, terminals))
            return;

        if(slices.size() < 2)
            return;

        // Check if all the reshape descriptors are the same
        if(not std::all_of(
               descs.begin() + 1, descs.end(), [&](auto i) { return i == descs.front(); }))
            return;

        auto desc = descs.front();

        auto slc_val = slc->get_operator().to_value();
        auto op_axes = slc_val.at("axes").to_vector<std::size_t>();
        std::vector<std::size_t> axes;
        std::vector<linear_map> linears;
        auto dims       = desc.lens();
        auto input_lens = input->get_shape().lens();
        auto slc_lens   = slc->get_shape().lens();
        if(not compute_slice_axes(desc, op_axes, input_lens, slc_lens, dims, axes, linears))
            return;

        std::vector<operation> new_slices;
        if(not build_new_slices(slices, axes, linears, new_slices))
            return;

        auto reshape =
            m.insert_instruction(std::next(input), make_op("reshape", {{"dims", dims}}), input);

        for_each(terminals.begin(),
                 terminals.end(),
                 new_slices.begin(),
                 new_slices.end(),
                 [&](auto terminal, auto op) { m.replace_instruction(terminal, op, reshape); });
    }
};

struct find_split_transpose
{
    auto matcher() const
    {
        return match::name("transpose")(match::arg(0)(match::name("slice").bind("slice")))
            .bind("trans");
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto slc   = r.instructions["slice"];
        auto trans = r.instructions["trans"];

        auto input         = slc->inputs().front();
        auto split_outputs = get_splits(m, input);
        if(split_outputs.empty())
        {
            return;
        }
        if(std::any_of(split_outputs.begin(), split_outputs.end(), [](auto i) {
               return i->outputs().size() != 1;
           }))
            return;

        std::vector<instruction_ref> vec_trans(split_outputs.size());
        std::transform(split_outputs.begin(), split_outputs.end(), vec_trans.begin(), [](auto i) {
            return i->outputs().front();
        });

        // all transpose are the same
        auto perm = any_cast<op::transpose>(trans->get_operator()).dims;
        if(not same_ops(vec_trans))
        {
            return;
        }

        // insert an transpose instruction
        auto tr = m.insert_instruction(
            std::next(input), make_op("transpose", {{"permutation", perm}}), input);

        // compute the axis in the slice
        auto axis = any_cast<op::slice>(slc->get_operator()).axes.front();
        auto it   = std::find(perm.begin(), perm.end(), axis);
        assert(it != perm.end());
        int64_t axis_new = std::distance(perm.begin(), it);

        for(auto in : split_outputs)
        {
            auto oper    = any_cast<op::slice>(in->get_operator());
            auto starts  = oper.starts;
            auto ends    = oper.ends;
            auto tr_orig = in->outputs().front();
            m.replace_instruction(
                tr_orig,
                make_op("slice", {{"axes", {axis_new}}, {"starts", starts}, {"ends", ends}}),
                tr);
        }
    }
};

// When a convolution's input is a spatially-broadcast tensor (e.g. a bias
// vector broadcast to [N, IC, H, W] with stride-0 spatial dims), the full
// spatial convolution is redundant.
//
// Zero padding: reduce_sum + dot + broadcast.
//
// Non-zero padding (stride=1, dilation=1): run a minimal kernel-sized convolution,
// then reconstruct the full output.
struct find_conv_broadcast_input
{
    auto matcher() const
    {
        return match::name("convolution")(match::args(
            match::name("broadcast", "multibroadcast")(match::args(match::any().bind("x")))
                .bind("bcast"),
            match::is_constant().bind("w")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins       = r.result;
        auto x_ins     = r.instructions["x"];
        auto w_ins     = r.instructions["w"];
        auto bcast_ins = r.instructions["bcast"];

        if(is_channelwise_broadcast_conv(ins->get_operator(), bcast_ins))
        {
            apply_dot_broadcast(m, ins, x_ins, w_ins, bcast_ins);
            return;
        }

        auto conv_val = ins->get_operator().to_value();
        if(conv_val["group"].to<int>() != 1)
            return;
        if(conv_val["padding_mode"].to<int>() != 0)
            return;
        if(not is_spatially_broadcast(bcast_ins->get_shape()))
            return;

        auto padding = conv_val["padding"].to_vector<std::size_t>();
        if(std::all_of(padding.begin(), padding.end(), [](auto p) { return p == 0; }))
            return;
        auto stride = conv_val["stride"].to_vector<std::size_t>();
        if(std::any_of(stride.begin(), stride.end(), [](auto s) { return s != 1; }))
            return;
        auto dilation = conv_val["dilation"].to_vector<std::size_t>();
        if(std::any_of(dilation.begin(), dilation.end(), [](auto d) { return d != 1; }))
            return;

        const auto& w_shape = w_ins->get_shape();
        auto num_spatial    = w_shape.ndim() - 2;
        auto out_lens       = ins->get_shape().lens();
        if(padding.size() == num_spatial)
        {
            std::vector<std::size_t> asym = padding;
            asym.insert(asym.end(), padding.begin(), padding.end());
            padding = std::move(asym);
        }

        if(std::any_of(range(num_spatial).begin(), range(num_spatial).end(), [&](auto i) {
               return out_lens[i + 2] <= (padding[i] + padding[i + num_spatial]);
           }))
            return;

        apply_small_conv(m, ins, x_ins, w_ins, bcast_ins, out_lens, w_shape, padding, num_spatial);
    }

    static void apply_dot_broadcast(module& m,
                                    instruction_ref ins,
                                    instruction_ref x_ins,
                                    instruction_ref w_ins,
                                    instruction_ref bcast_ins)
    {
        const auto& w_shape = w_ins->get_shape();
        auto oc             = w_shape.lens()[0];
        auto ic             = w_shape.lens()[1];
        auto rows           = broadcast_dot_rows(bcast_ins->get_shape());
        auto out_lens       = ins->get_shape().lens();
        std::vector<int64_t> spatial_axes(w_shape.ndim() - 2);
        std::iota(spatial_axes.begin(), spatial_axes.end(), 2);

        auto w_reduced =
            m.insert_instruction(ins, make_op("reduce_sum", {{"axes", spatial_axes}}), w_ins);
        auto w_2d = m.insert_instruction(
            ins, make_op("reshape", {{"dims", std::vector<std::size_t>{oc, ic}}}), w_reduced);
        auto w_t = m.insert_instruction(
            ins, make_op("transpose", {{"permutation", std::vector<int64_t>{1, 0}}}), w_2d);

        instruction_ref x_2d;
        if(x_ins->get_shape().ndim() == 1 and rows == 1)
            x_2d = m.insert_instruction(
                ins, make_op("unsqueeze", {{"axes", std::vector<int64_t>{0}}}), x_ins);
        else
            x_2d = m.insert_instruction(
                ins, make_op("reshape", {{"dims", std::vector<std::size_t>{rows, ic}}}), x_ins);
        auto dot_result = m.insert_instruction(ins, make_op("dot"), x_2d, w_t);
        auto dot_unsqueezed =
            m.insert_instruction(ins, make_op("unsqueeze", {{"axes", spatial_axes}}), dot_result);
        m.replace_instruction(
            ins, make_op("multibroadcast", {{"out_lens", out_lens}}), dot_unsqueezed);
    }

    static void apply_small_conv(module& m,
                                 instruction_ref ins,
                                 instruction_ref x_ins,
                                 instruction_ref w_ins,
                                 instruction_ref bcast_ins,
                                 const std::vector<std::size_t>& out_lens,
                                 const shape& w_shape,
                                 const std::vector<std::size_t>& padding,
                                 std::size_t num_spatial)
    {
        auto small_lens = w_shape.lens();
        auto bcast_lens = bcast_ins->get_shape().lens();
        small_lens[0]   = bcast_lens[0];
        small_lens[1]   = bcast_lens[1];

        auto bcast_val        = bcast_ins->get_operator().to_value();
        bcast_val["out_lens"] = small_lens;
        auto small_bcast = m.insert_instruction(ins, make_op(bcast_ins->name(), bcast_val), x_ins);

        auto small_conv = m.insert_instruction(ins, ins->get_operator(), small_bcast, w_ins);

        instruction_ref current = small_conv;
        for(std::size_t i = 0; i < num_spatial; i++)
        {
            auto p_start      = padding[i];
            auto p_end        = padding[i + num_spatial];
            auto full_dim     = out_lens[i + 2];
            auto axis         = i + 2;
            auto interior_len = full_dim - p_start - p_end;
            if(interior_len == 1)
                continue;

            std::vector<instruction_ref> pieces;

            if(p_start > 0)
            {
                pieces.push_back(m.insert_instruction(
                    ins,
                    make_op("slice", {{"axes", {axis}}, {"starts", {0}}, {"ends", {p_start}}}),
                    current));
            }

            auto center = m.insert_instruction(
                ins,
                make_op("slice",
                        {{"axes", {axis}}, {"starts", {p_start}}, {"ends", {p_start + 1}}}),
                current);
            auto center_lens  = center->get_shape().lens();
            center_lens[axis] = interior_len;
            pieces.push_back(m.insert_instruction(
                ins, make_op("multibroadcast", {{"out_lens", center_lens}}), center));

            if(p_end > 0)
            {
                pieces.push_back(m.insert_instruction(ins,
                                                      make_op("slice",
                                                              {{"axes", {axis}},
                                                               {"starts", {p_start + 1}},
                                                               {"ends", {p_start + 1 + p_end}}}),
                                                      current));
            }

            current = m.insert_instruction(ins, make_op("concat", {{"axis", axis}}), pieces);
        }

        m.replace_instruction(ins, current);
    }
};

struct find_pow2
{
    auto matcher() const
    {
        return match::name("pow")(match::arg(0)(match::any().bind("x")),
                                  match::arg(1)(match::has_value(2.0f, {.atol = 0, .rtol = 1})));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto x_ins = r.instructions["x"];
        auto mul   = m.insert_instruction(ins, make_op("mul"), x_ins, x_ins);
        m.replace_instruction(ins, mul);
    }
};

void simplify_algebra::apply(module& m) const
{
    // Run simplifications multiple times
    m.repeat_while_changes(8, [&] {
        // Before horizontal fusion, which would merge the dots that share an input
        auto n = m.size();
        match::find_matches(m, find_add_dot_common{0}, find_add_dot_common{1});
        // The replaced dots would still look like siblings to horizontal fusion
        if(m.size() != n)
            dead_code_elimination{}.apply(m);
        match::find_matches(m,
                            find_conv_broadcast_input{},
                            find_inner_broadcast{},
                            find_dot_broadcast{},
                            find_dot_broadcast_rows{},
                            find_double_add_lit_broadcast{},
                            find_add_lit_broadcast{},
                            find_add_convs{},
                            find_conv_dot_horiz_fusion{},
                            find_mul_conv{},
                            find_mul_slice_conv{},
                            find_mul_dot{},
                            find_dot_slice{},
                            find_dot_axis_linear_ops{},
                            find_mul_add{},
                            find_unit_ops{},
                            find_neg_unit_ops{},
                            eliminate_zero_point{},
                            find_zero_ops{},
                            find_reduce_sum_zero{},
                            find_dot_add{},
                            find_conv_add{},
                            find_div_const{},
                            find_sub_const{},
                            find_rsqrt{},
                            find_log_exp{},
                            find_log_div{},
                            find_concat_conv{},
                            find_conv_concat_split_fuse{},
                            find_concat_same_input{},
                            find_concat_same_broadcast{},
                            find_concat_swapped_halves{},
                            find_concat_op{},
                            find_split_concat{},
                            find_splits{},
                            find_split_reshape{},
                            find_split_transpose{},
                            find_pow2{});

        dead_code_elimination{}.apply(m);
    });
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
