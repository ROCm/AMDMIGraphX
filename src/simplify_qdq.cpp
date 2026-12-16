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
#include <migraphx/simplify_qdq.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/shape.hpp>
#include <migraphx/matcher.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/op/convolution.hpp>
#include <migraphx/op/quant_convolution.hpp>
#include <migraphx/op/dot.hpp>
#include <migraphx/op/quant_dot.hpp>
#include <migraphx/op/concat.hpp>
#include <migraphx/register_op.hpp>
#include <migraphx/fp8_types.hpp>
#include <migraphx/match/dq_helpers.hpp>
#include <migraphx/ranges.hpp>
#include <optional>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace {

std::unordered_set<std::string> get_quantizable_op_names()
{
    static std::unordered_set<std::string> s = {"convolution", "dot"};
    return s;
}

std::vector<instruction_ref> get_between_ins(const instruction_ref dqins,
                                             const instruction_ref qop_arg)
{
    auto prev_ins = qop_arg;
    std::vector<instruction_ref> ins_between;
    while(prev_ins != dqins)
    {
        ins_between.push_back(prev_ins);
        prev_ins = prev_ins->inputs().front();
    }
    return ins_between;
}

// Helper function to insert quantized versions of any broadcasts and transpose ops that
// occur between dequantizelinear and the quantized op
auto propagate_quantized_ins(module& m,
                             const instruction_ref dqins,
                             instruction_ref input_ins,
                             std::vector<instruction_ref> ins_between,
                             bool is_fp16_model = false)
{
    for(auto ins : reverse_iterator_for(ins_between))
    {
        if((*ins)->name() == "convert" and is_fp16_model)
        {
            continue;
        }
        input_ins = m.insert_instruction(dqins, (*ins)->get_operator(), {input_ins});
    }
    return input_ins;
}

struct match_find_quantizable_ops
{
    static bool
    is_valid_qparam(instruction_ref qparam, std::vector<std::size_t> lens, std::size_t axis)
    {
        return qparam->get_shape().elements() == 1 or
               qparam->get_shape().elements() == lens.at(axis);
    }

    static bool is_symmetric_zero_point(instruction_ref zp)
    {
        if(not zp->can_eval())
            return false;

        bool all_zeros = false;
        zp->eval().visit([&](auto z) {
            all_zeros =
                std::all_of(z.begin(), z.end(), [&](auto val) { return float_equal(val, 0); });
        });
        return all_zeros;
    }

    static auto
    qparam_broadcast_op(instruction_ref qparam, std::vector<std::size_t> lens, std::size_t axis)
    {
        if(qparam->get_shape().scalar())
        {
            return migraphx::make_op("multibroadcast", {{"out_lens", lens}});
        }
        else
        {
            return migraphx::make_op("broadcast", {{"out_lens", lens}, {"axis", axis}});
        }
    }

    auto matcher() const
    {
        auto dq1 = match::arg(0)(
            skip_post_dq_ops(match::dequantizelinear_op("scale1", "zp1").bind("dq1")));
        auto dq2 = match::arg(1)(
            skip_post_dq_ops(match::dequantizelinear_op("scale2", "zp2").bind("dq2")));
        return match::name(get_quantizable_op_names())(dq1, dq2);
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto qop    = r.result;
        auto dq1    = r.instructions["dq1"];
        auto dq2    = r.instructions["dq2"];
        auto scale1 = r.instructions["scale1"];
        auto scale2 = r.instructions["scale2"];
        auto zp1    = r.instructions["zp1"];
        auto zp2    = r.instructions["zp2"];

        // Propagate q1 and q2 through any broadcasts and transposes before qop
        auto qop_args      = qop->inputs();
        bool is_fp16_model = false;
        if(dq1->get_shape().type() != qop->get_shape().type() and
           qop->get_shape().type() == migraphx::shape::half_type)
        {
            assert(dq1->get_shape().type() == migraphx::shape::float_type);
            is_fp16_model = true;
        }

        auto qop_between_arg0 = get_between_ins(dq1, qop_args[0]);
        auto qop_between_arg1 = get_between_ins(dq2, qop_args[1]);
        qop_args.at(0) =
            propagate_quantized_ins(m, dq1, dq1->inputs().front(), qop_between_arg0, is_fp16_model);
        qop_args.at(1) =
            propagate_quantized_ins(m, dq2, dq2->inputs().front(), qop_between_arg1, is_fp16_model);
        auto arg1_lens = qop_args[0]->get_shape().lens();
        auto arg2_lens = qop_args[1]->get_shape().lens();

        std::set<migraphx::shape::type_t> supported_types = fp8_types{}.get();
        supported_types.insert(migraphx::shape::int8_type);
        auto in1 = dq1->inputs().front();
        auto in2 = dq2->inputs().front();
        if(not contains(supported_types, in1->get_shape().type()) or
           not contains(supported_types, in2->get_shape().type()))
        {
            return;
        }

        instruction_ref dq;
        instruction_ref out_scale;
        instruction_ref out_zp;

        if(qop->name() == "convolution")
        {
            auto conv_val = qop->get_operator().to_value();
            dq            = m.insert_instruction(
                qop, migraphx::make_op("quant_convolution", conv_val), qop_args);
            auto out_lens = dq->get_shape().lens();

            // Ensure input and weight quantization parameters are of a proper form
            // Input is of shape [n, c, x1, ..., xn]. Only scalar quantization allowed
            // Weight is of shape [k, c, y1, ... , yn]. Valid quantization axis is k

            if(not(scale1->get_shape().elements() == 1 and zp1->get_shape().elements() == 1 and
                   is_valid_qparam(scale2, arg2_lens, 0) and is_valid_qparam(zp2, arg2_lens, 0)))
                return;

            // This implementation supports affine quantization for both input and weight
            // In practice, weight is quantized symmetrically

            auto s1_bcast =
                m.insert_instruction(qop, qparam_broadcast_op(scale1, out_lens, 1), scale1);
            auto s2_bcast =
                m.insert_instruction(qop, qparam_broadcast_op(scale2, out_lens, 1), scale2);

            out_scale = m.insert_instruction(qop, migraphx::make_op("mul"), s1_bcast, s2_bcast);

            // Compute the zero-point terms; initialize as 0 and add relevant terms
            auto zero_lit = m.add_literal(literal{shape{dq->get_shape().type()}, {0}});
            out_zp        = m.insert_instruction(
                qop, make_op("multibroadcast", {{"out_lens", dq->get_shape().lens()}}), zero_lit);

            auto inp_zp_bc = m.insert_instruction(qop, qparam_broadcast_op(zp1, arg1_lens, 1), zp1);
            auto w_zp_bc   = m.insert_instruction(qop, qparam_broadcast_op(zp2, arg2_lens, 0), zp2);

            if(not is_symmetric_zero_point(zp1))
            {
                auto out_zp_1 = m.insert_instruction(
                    qop, migraphx::make_op("quant_convolution", conv_val), inp_zp_bc, qop_args[1]);
                out_zp = m.insert_instruction(qop, migraphx::make_op("add"), out_zp, out_zp_1);
            }

            if(not is_symmetric_zero_point(zp2))
            {
                auto out_zp_2 = m.insert_instruction(
                    qop, migraphx::make_op("quant_convolution", conv_val), qop_args[0], w_zp_bc);
                out_zp = m.insert_instruction(qop, migraphx::make_op("add"), out_zp, out_zp_2);
            }

            if(not is_symmetric_zero_point(zp1) and not is_symmetric_zero_point(zp2))
            {
                auto out_zp_3 = m.insert_instruction(
                    qop, migraphx::make_op("quant_convolution", conv_val), inp_zp_bc, w_zp_bc);
                out_zp = m.insert_instruction(qop, migraphx::make_op("sub"), out_zp, out_zp_3);
            }
        }
        else if(qop->name() == "dot")
        {
            dq            = m.insert_instruction(qop, migraphx::make_op("quant_dot"), qop_args);
            auto out_lens = dq->get_shape().lens();

            // For (..., M, N) x (..., N, K) dot, valid quantization axes are M for input1 and K for
            // input 2
            if(not(is_valid_qparam(scale1, out_lens, out_lens.size() - 2) and
                   is_valid_qparam(zp1, out_lens, out_lens.size() - 2) and
                   is_valid_qparam(scale2, out_lens, out_lens.size() - 1) and
                   is_valid_qparam(zp2, out_lens, out_lens.size() - 1)))
            {
                return;
            }

            // This implementation supports both arguments being per-axis affine quantized
            // In practice, inputs are per-tensor affine and weights are per-axis symmetric

            auto s1_bcast = m.insert_instruction(
                qop, qparam_broadcast_op(scale1, out_lens, out_lens.size() - 2), scale1);
            auto s2_bcast = m.insert_instruction(
                qop, qparam_broadcast_op(scale2, out_lens, out_lens.size() - 1), scale2);

            out_scale = m.insert_instruction(qop, migraphx::make_op("mul"), s1_bcast, s2_bcast);

            // Compute the zero-point terms; initialize as 0 and add relevant terms
            auto zero_lit = m.add_literal(literal{shape{dq->get_shape().type()}, {0}});
            out_zp        = m.insert_instruction(
                qop, make_op("multibroadcast", {{"out_lens", dq->get_shape().lens()}}), zero_lit);

            auto zp1_bc = m.insert_instruction(
                qop, qparam_broadcast_op(zp1, arg1_lens, arg1_lens.size() - 2), zp1);
            auto zp2_bc = m.insert_instruction(
                qop, qparam_broadcast_op(zp2, arg2_lens, arg2_lens.size() - 1), zp2);

            if(not is_symmetric_zero_point(zp1))
            {
                auto out_zp_1 =
                    m.insert_instruction(qop, migraphx::make_op("quant_dot"), zp1_bc, qop_args[1]);
                out_zp = m.insert_instruction(qop, migraphx::make_op("add"), out_zp, out_zp_1);
            }

            if(not is_symmetric_zero_point(zp2))
            {
                auto out_zp_2 =
                    m.insert_instruction(qop, migraphx::make_op("quant_dot"), qop_args[0], zp2_bc);
                out_zp = m.insert_instruction(qop, migraphx::make_op("add"), out_zp, out_zp_2);
            }

            if(not is_symmetric_zero_point(zp1) and not is_symmetric_zero_point(zp2))
            {
                auto out_zp_3 =
                    m.insert_instruction(qop, migraphx::make_op("quant_dot"), zp1_bc, zp2_bc);
                out_zp = m.insert_instruction(qop, migraphx::make_op("sub"), out_zp, out_zp_3);
            }
        }

        dq = m.insert_instruction(qop, make_op("dequantizelinear"), dq, out_scale, out_zp);
        if(is_fp16_model)
        {
            dq = m.insert_instruction(
                qop, make_op("convert", {{"target_type", migraphx::shape::half_type}}), dq);
        }
        m.replace_instruction(qop, dq);
    }
};

// Checks for block quantized scales by checking scales are not scalar or 1D.
inline auto block_dq(const std::string& scale)
{
    // clang-format off
    return match::name("dequantizelinear")(
        match::nargs(2),
        match::arg(1)(match::skip_broadcasts(match::none_of(
            match::scalar_shape,
            match::ndim(1)
        ).bind(scale))));
    // clang-format on
}

/**
 * Handles block quantization for MX types.
 * Matcher checks that dequantizelinear has no zero point and that
 * the scales are block quantized.
 * TODO: quant_convolution disabled until rocMLIR support
 */
struct match_find_mx_quantizable_ops
{
    auto matcher() const
    {
        auto dq1 = match::arg(0)(skip_post_dq_ops(block_dq("scale1").bind("dq1")));
        auto dq2 = match::arg(1)(skip_post_dq_ops(block_dq("scale2").bind("dq2")));
        return match::name("dot")(dq1, dq2);
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto qop    = r.result;
        auto dq1    = r.instructions["dq1"];
        auto dq2    = r.instructions["dq2"];
        auto scale1 = r.instructions["scale1"];
        auto scale2 = r.instructions["scale2"];

        // Propagate q1 and q2 through any broadcasts and transposes before qop
        // Construct 4 arguments for block quantized op
        auto qop_args      = qop->inputs();
        bool is_fp16_model = false;
        if(dq1->get_shape().type() != qop->get_shape().type() and
           qop->get_shape().type() == migraphx::shape::half_type)
        {
            assert(dq1->get_shape().type() == migraphx::shape::float_type);
            is_fp16_model = true;
        }
        auto qop_between_arg0 = get_between_ins(dq1, qop_args[0]);
        qop_args.at(0) =
            propagate_quantized_ins(m, dq1, dq1->inputs().front(), qop_between_arg0, is_fp16_model);
        auto qop_between_arg1 = get_between_ins(dq2, qop_args[1]);
        qop_args.at(1) =
            propagate_quantized_ins(m, dq2, dq2->inputs().front(), qop_between_arg1, is_fp16_model);
        qop_args.push_back(
            propagate_quantized_ins(m, dq1, scale1, qop_between_arg0, is_fp16_model));
        qop_args.push_back(
            propagate_quantized_ins(m, dq2, scale2, qop_between_arg1, is_fp16_model));

        if(qop->name() == "convolution")
        {
            auto conv_val = qop->get_operator().to_value();
            m.replace_instruction(qop, migraphx::make_op("quant_convolution", conv_val), qop_args);
        }
        else if(qop->name() == "dot")
        {
            m.replace_instruction(qop, migraphx::make_op("quant_dot"), qop_args);
        }
    }
};

bool compare_literals(instruction_ref ins1, instruction_ref ins2)
{
    if(ins1->name() == "broadcast" or ins1->name() == "multibroadcast")
        ins1 = ins1->inputs().front();
    auto x = ins1->eval();
    if(x.empty())
        return false;
    if(ins2->name() == "broadcast" or ins2->name() == "multibroadcast")
        ins2 = ins2->inputs().front();
    auto y = ins2->eval();
    if(y.empty())
        return false;

    bool diff_shapes_equal_vals = false;
    visit_all(x, y)([&](const auto l1, const auto l2) {
        diff_shapes_equal_vals =
            std::all_of(l1.begin() + 1,
                        l1.end(),
                        [&](auto v) {
                            return ((float_equal(v, l1.front())) or
                                    (std::isinf(static_cast<double>(l1.front())) and
                                     std::isinf(static_cast<double>(v))));
                        }) and
            std::all_of(l2.begin(), l2.end(), [&](auto v) {
                return ((float_equal(v, l1.front())) or
                        (std::isinf(static_cast<double>(l1.front())) and
                         std::isinf(static_cast<double>(v))));
            });
    });

    return (x == y) or diff_shapes_equal_vals;
}

template <class Iterator>
bool precedes(Iterator x, Iterator y, Iterator last)
{
    auto r = range(std::next(x), last);
    return any_of(iterator_for(r), [&](auto it) { return it == y; });
}

struct match_qlinear_reused
{
    auto matcher() const
    {
        return match::name("quantizelinear")(
            match::used_once(), match::arg(0)(match::none_of(match::used_once()).bind("x")));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins   = r.result;
        auto x_ins = r.instructions["x"];
        assert(ins != x_ins);

        auto dq_inputs = ins->inputs();
        dq_inputs[0]   = ins;
        auto outputs   = x_ins->outputs();
        if(outputs.size() != 2)
            return;
        for(auto output : outputs)
        {
            if(output->name() == "quantizelinear")
                continue;
            if(not output->get_operator().attributes().contains("pointwise"))
                continue;
            if(not precedes(ins, output, m.end()))
                continue;
            auto dq = m.insert_instruction(std::next(ins), make_op("dequantizelinear"), dq_inputs);
            instruction::replace_argument(output, x_ins, dq);
        }
    }
};

struct match_concat_qlinear
{
    auto matcher() const
    {
        auto any_pointwise_input = match::any_of[match::inputs()](match::pointwise());
        return match::name("quantizelinear")(match::arg(0)(
            match::name("concat")(match::used_once(), any_pointwise_input).bind("cat")));
    }
    auto get_slices(instruction_ref cat_ins) const
    {
        std::vector<std::vector<std::pair<std::string, value>>> slices;
        auto axis    = any_cast<op::concat>(cat_ins->get_operator()).axis;
        size_t start = 0;
        for(auto cat_inp : cat_ins->inputs())
        {
            auto end = start + cat_inp->get_shape().lens()[axis];
            slices.push_back({{"axes", {axis}}, {"starts", {start}}, {"ends", {end}}});
            start = end;
        }
        return slices;
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins     = r.result;
        auto cat_ins = r.instructions["cat"];

        assert(ins->inputs().size() == 3);
        auto scale = ins->inputs()[1];
        auto zp    = ins->inputs()[2];

        auto slices = get_slices(cat_ins);
        std::vector<instruction_ref> new_cat_inputs;
        std::transform(
            cat_ins->inputs().begin(),
            cat_ins->inputs().end(),
            slices.begin(),
            std::back_inserter(new_cat_inputs),
            [&](auto i, const auto& slc) {
                auto scale_slc = m.insert_instruction(ins, make_op("slice", slc), {scale});
                auto zp_slc    = m.insert_instruction(ins, make_op("slice", slc), {zp});
                return m.insert_instruction(ins, ins->get_operator(), {i, scale_slc, zp_slc});
            });

        m.replace_instruction(ins, cat_ins->get_operator(), new_cat_inputs);
    }
};

bool is_same_value(instruction_ref a, instruction_ref b)
{
    if(a == b)
        return true;
    return compare_literals(a, b);
}

bool is_same_scale_zero(instruction_ref a, instruction_ref b)
{
    if(a->inputs().size() != b->inputs().size())
        return false;
    if(not is_same_value(a->inputs().at(1), b->inputs().at(1)))
        return false;
    if(a->inputs().size() == 2)
        return true;
    return is_same_value(a->inputs().at(2), b->inputs().at(2));
}

// When an unpack instruction is inserted, its original input must be an int4/uint4.
// Therefore check for an unpack_int4 operator -- while ignoring out shape related ops.
bool is_any_input_int4(instruction_ref a)
{
    static std::set<std::string> ign = {"unsqueeze",
                                        "broadcast",
                                        "multibroadcast",
                                        "contiguous",
                                        "transpose",
                                        "reshape",
                                        "convert"};
    return std::any_of(a->inputs().begin(), a->inputs().end(), [](auto i) {
        while(ign.find(i->name()) != ign.end())
            i = i->inputs()[0];
        return i->name() == "unpack_int4";
    });
}

/** Used to remove fake quantization pairs quantizelinear -> dequantizelinear.
 *
 * Extended to remove the fake quantization pattern for MXFP4:
 *      quantizelinear
 *              ▼
 *       pad (optional)
 *              ▼
 *          pack_fp4
 *              ▼
 *           unpack_fp4
 *              ▼
 *        slice (optional)
 *              ▼
 *      dequantizelinear
 *
 *  Doesn't match the pack/unpack and reshapes explicitly, instead skips instructions
 *  that match the name with one input recursively.
 *  Use this after selected quantizations have been made into real quantized instructions.
 *
 *  A quantizelinear -> dequantizelinear pair is not an identity: quantizelinear saturates to the
 *  range of the quantized type. Calibrated models can rely on that saturation (e.g. A16W8 models
 *  whose activation ranges clip), so for integral quantized types the pair is replaced by a clip
 *  of the input to the dequantized range of the quantized type instead of being dropped. The
 *  rounding to the quantization grid is still dropped. If the scale or zero point is not a
 *  constant the clip bounds can be computed from, the pair is kept.
 */
struct remove_qdq_pairs
{
    // A constant scale or zero point, split into the evaluable constant before broadcasting and
    // the (optional) single-input broadcast that expands it to the quantized tensor's shape.
    struct constant_operand
    {
        instruction_ref base;
        std::optional<operation> bcast;
    };

    static std::optional<constant_operand> get_constant_operand(instruction_ref ins)
    {
        if(contains({"broadcast", "multibroadcast"}, ins->name()) and ins->inputs().size() == 1 and
           ins->inputs().front()->can_eval())
            return constant_operand{ins->inputs().front(), ins->get_operator()};
        if(ins->can_eval())
            return constant_operand{ins, std::nullopt};
        return std::nullopt;
    }

    // Clip `x` (the quantizelinear input) to [(qmin - zp) * scale, (qmax - zp) * scale], which is
    // the range quantizelinear saturates to. The bounds are computed here from the constant scale
    // and zero point, at the scale's pre-broadcast size (one value per tensor or per channel), and
    // broadcast like the scale, so no large literal and no runtime op is added. Returns nullopt
    // when the scale or zero point is not a constant this can handle.
    static std::optional<instruction_ref> saturate(module& m, instruction_ref q_ins)
    {
        auto scale = get_constant_operand(q_ins->inputs().at(1));
        if(not scale)
            return std::nullopt;
        auto s = scale->base->eval();
        std::vector<double> zps(s.get_shape().elements(), 0.0);
        if(q_ins->inputs().size() == 3)
        {
            auto zp = get_constant_operand(q_ins->inputs().at(2));
            if(not zp)
                return std::nullopt;
            std::vector<double> z;
            zp->base->eval().visit([&](auto v) { z.assign(v.begin(), v.end()); });
            // Same pre-broadcast lens and same broadcast strides: element i of the zero point
            // pairs with element i of the scale, however each was broadcast.
            const bool aligned = zp->base->get_shape().lens() == scale->base->get_shape().lens() and
                                 q_ins->inputs().at(2)->get_shape().strides() ==
                                     q_ins->inputs().at(1)->get_shape().strides();
            if(z.size() == 1)
                std::fill(zps.begin(), zps.end(), z.front());
            else if(aligned)
                zps = std::move(z);
            else
                return std::nullopt;
        }
        double qmin = 0;
        double qmax = 0;
        q_ins->get_shape().visit_type([&](auto as) {
            qmin = as.min();
            qmax = as.max();
        });
        auto bounds_for = [&](double q) {
            std::vector<double> values;
            s.visit([&](auto sv) {
                std::transform(sv.begin(),
                               sv.end(),
                               zps.begin(),
                               std::back_inserter(values),
                               [&](double sc, double zp) { return (q - zp) * sc; });
            });
            return values;
        };
        auto lo_values = bounds_for(qmin);
        auto hi_values = bounds_for(qmax);

        // Back-to-back pairs (e.g. requantization) would give clip(clip(x)). For per-tensor bounds
        // fold them into one clip with the intersected range, when that range is not empty.
        auto x = q_ins->inputs().front();
        if(x->name() == "clip" and lo_values.size() == 1)
        {
            auto prev_lo = scalar_constant(x->inputs().at(1));
            auto prev_hi = scalar_constant(x->inputs().at(2));
            if(prev_lo and prev_hi and
               std::max(*prev_lo, lo_values.front()) <= std::min(*prev_hi, hi_values.front()))
            {
                lo_values.front() = std::max(*prev_lo, lo_values.front());
                hi_values.front() = std::min(*prev_hi, hi_values.front());
                x                 = x->inputs().front();
            }
        }

        const shape bound_shape = s.get_shape().scalar()
                                      ? shape{s.get_shape().type()}
                                      : shape{s.get_shape().type(), s.get_shape().lens()};
        auto add_bound          = [&](const std::vector<double>& values) {
            auto bound = m.add_literal(literal{bound_shape, values});
            return scale->bcast ? m.insert_instruction(q_ins, *scale->bcast, bound) : bound;
        };
        auto lo = add_bound(lo_values);
        auto hi = add_bound(hi_values);
        return m.insert_instruction(q_ins, make_op("clip"), x, lo, hi);
    }

    // The value of a single-element constant, possibly broadcast (e.g. a per-tensor clip bound).
    static std::optional<double> scalar_constant(instruction_ref ins)
    {
        if(contains({"broadcast", "multibroadcast"}, ins->name()) and ins->inputs().size() == 1)
            ins = ins->inputs().front();
        if(not ins->can_eval() or ins->get_shape().elements() != 1)
            return std::nullopt;
        double value = 0;
        ins->eval().visit([&](auto v) { value = v.front(); });
        return value;
    }

    auto matcher() const
    {
        // clang-format off
        static const std::unordered_set<std::string> skip_set = {
            "pack_fp4",
            "unpack_fp4",
            "broadcast",
            "slice",
            "reshape",
            "reshape_lazy",
            "pad",
        };
        // clang-format on
        auto q_ins =
            match::skip(match::name(skip_set))(match::name("quantizelinear").bind("q_ins"));
        return match::name("dequantizelinear")(match::arg(0)(q_ins));
    }

    auto apply(module& m, const match::matcher_result& r) const
    {
        auto dq_ins = r.result;
        auto q_ins  = r.instructions["q_ins"];
        if(not is_same_scale_zero(dq_ins, q_ins))
        {
            return;
        }
        auto replacement = q_ins->inputs().front();
        if(shape::is_integral(q_ins->get_shape().type()))
        {
            auto saturated = saturate(m, q_ins);
            // Keep the pair if its saturation cannot be expressed as a constant clip.
            if(not saturated)
                return;
            replacement = *saturated;
        }
        // Need to copy outputs since will be modifying dq_ins outputs
        std::vector<instruction_ref> dq_outputs = dq_ins->outputs();
        for(auto out : dq_outputs)
        {
            instruction::replace_argument(out, dq_ins, replacement);
        }
    }
};

void remove_zero_point(module& m)
{
    for(auto ins : iterator_for(m))
    {
        if(ins->name() != "dequantizelinear")
            continue;
        if(ins->inputs().size() != 3)
            continue;
        auto zp = ins->inputs().at(2);
        if(not zp->can_eval())
            continue;
        auto a       = zp->eval();
        bool is_zero = false;
        a.visit([&](auto t) {
            is_zero = std::all_of(t.begin(), t.end(), [](auto x) { return float_equal(x, 0); });
        });
        if(not is_zero)
            continue;
        m.replace_instruction(ins, ins->get_operator(), ins->inputs().at(0), ins->inputs().at(1));
    }
}

void remove_zero_scales(module& m)
{
    for(auto ins : iterator_for(m))
    {
        if(ins->name() != "dequantizelinear")
            continue;
        if(ins->inputs().size() < 2)
            continue;
        auto scale = ins->inputs().at(1);
        if(not scale->can_eval())
            continue;
        auto a         = scale->eval();
        bool all_zeros = false;
        a.visit([&](auto t) {
            all_zeros = std::all_of(t.begin(), t.end(), [](auto x) { return float_equal(x, 0); });
        });
        if(not all_zeros)
            continue;

        // Replace entire dequantizelinear with zero literal
        auto zero_lit       = m.add_literal(literal{shape{ins->get_shape().type()}, {0}});
        auto zero_broadcast = m.insert_instruction(
            ins, make_op("multibroadcast", {{"out_lens", ins->get_shape().lens()}}), zero_lit);
        m.replace_instruction(ins, zero_broadcast);
    }
}

void add_int4_pack_unpack_pair(module& m)
{
    for(auto ins : iterator_for(m))
    {
        if(ins->name() != "dequantizelinear")
            continue;

        for(auto&& inp : ins->inputs())
        {
            if((inp->name() == "quantizelinear") and is_any_input_int4(inp))
            {
                auto pk   = m.insert_instruction(ins, make_op("pack_int4"), inp);
                auto unpk = m.insert_instruction(ins, make_op("unpack_int4"), pk);
                instruction::replace_argument(ins, inp, unpk);
            }
        }
    }
}

} // namespace

void simplify_qdq::apply(module& m) const
{
    remove_zero_scales(m);
    if(remove_qdq_only)
    {
        match::find_matches(m, remove_qdq_pairs{});
    }
    else
    {
        // first step: add pack/unpack pair between qdq for int4 weights
        add_int4_pack_unpack_pair(m);
        match::find_matches(m, match_find_quantizable_ops{});
        migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        if(use_mx_quant)
        {
            match::find_matches(m, match_find_mx_quantizable_ops{});
            migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        }
        match::find_matches(m, remove_qdq_pairs{});
        migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        match::find_matches(m, match_qlinear_reused{});
        migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        match::find_matches(m, match_concat_qlinear{});
        migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        remove_zero_point(m);
    }
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
