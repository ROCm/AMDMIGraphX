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
#include <migraphx/common.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/instruction_traversal.hpp>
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
#include <migraphx/op/common.hpp>
#include <migraphx/op/concat.hpp>
#include <migraphx/register_op.hpp>
#include <migraphx/fp8_types.hpp>
#include <migraphx/functional.hpp>
#include <migraphx/match/dq_helpers.hpp>
#include <migraphx/match/unit_ops.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/reshape_dims.hpp>
#include <migraphx/shape_transform_descriptor.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_set>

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
                             bool skip_converts = false)
{
    for(auto ins : reverse_iterator_for(ins_between))
    {
        if((*ins)->name() == "convert" and skip_converts)
        {
            continue;
        }
        input_ins = m.insert_instruction(dqins, (*ins)->get_operator(), {input_ins});
    }
    return input_ins;
}

// helper function to subtract 128 from a uint8 or int8 operand
instruction_ref subtract_128(module& m, instruction_ref pos, instruction_ref x)
{
    auto x_i32 = m.insert_instruction(
        pos, make_op("convert", {{"target_type", migraphx::shape::int32_type}}), x);
    auto lit   = m.add_literal(literal{shape{migraphx::shape::int32_type}, {128}});
    auto lit_b = m.insert_instruction(
        pos, make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), lit);
    auto diff = m.insert_instruction(pos, make_op("sub"), x_i32, lit_b);
    return m.insert_instruction(
        pos, make_op("convert", {{"target_type", migraphx::shape::int8_type}}), diff);
}

// Rebias a uint8 operand and its zero point to int8 by subtracting 128 from both: (q - 128) -
// (zp - 128) == q - zp, so the dequantized value is unchanged. Done via int32 to avoid wrap-around.
instruction_ref
rebias_uint8_to_int8(module& m, instruction_ref pos, instruction_ref qdata, instruction_ref& zp)
{
    if(qdata->get_shape().type() != migraphx::shape::uint8_type)
        return qdata;
    zp = subtract_128(m, pos, zp);
    return subtract_128(m, pos, qdata);
}

// Remove mul/div by 1 and add/sub of 0 on a dq, which hide it from the matchers below
struct match_dq_unit_ops
{
    auto matcher() const { return match::unit_op(match::name("dequantizelinear").bind("x")); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins = r.result;
        auto x   = r.instructions["x"];
        if(ins->get_shape() != x->get_shape())
            return;
        m.replace_instruction(ins, x);
    }
};

struct match_find_quantizable_ops
{
    static optional<shape> reshape_qparam(const shape& input, const std::vector<std::size_t>& lens)
    {
        // Singleton strides do not constrain the logical layout of a quantization parameter.
        auto squeezed = make_op("squeeze").compute_shape({input});
        std::vector<std::size_t> dims;
        std::copy_if(
            lens.begin(), lens.end(), std::back_inserter(dims), [](auto n) { return n != 1; });
        auto layout = reshape_dims(squeezed, dims, {.lazy = true});
        if(not layout.has_value())
            return nullopt;
        auto result = layout->symbolic() ? layout->to_static() : *layout;
        std::vector<std::size_t> strides(lens.size());
        std::transform(
            lens.begin(),
            lens.end(),
            strides.begin(),
            [stride = result.strides().begin()](auto n) mutable { return n == 1 ? 0 : *stride++; });
        return shape{input.type(), lens, strides};
    }

    static bool is_valid_qparam(instruction_ref qparam,
                                instruction_ref dq,
                                std::size_t index,
                                instruction_ref operand,
                                std::size_t axis)
    {
        const auto& lens = qparam->get_shape().lens();
        if(qparam->get_shape().elements() == 1)
            return true;
        if(std::count_if(lens.begin(), lens.end(), [](auto n) { return n != 1; }) != 1 or
           qparam->get_shape().elements() != operand->get_shape().lens().at(axis))
            return false;
        auto expanded          = qparam->get_shape();
        auto between           = get_between_ins(dq, operand);
        auto parameter_between = get_between_ins(qparam, dq->inputs().at(index));
        between.insert(between.end(), parameter_between.begin(), parameter_between.end());
        for(auto ins : reverse_iterator_for(between))
        {
            // Materialization changes storage strides, but not which parameter values repeat.
            if((*ins)->name() == "contiguous")
                continue;
            auto output = (*ins)->get_operator().compute_shape({expanded});
            if((*ins)->name() == "reshape")
            {
                auto layout = reshape_qparam(expanded, output.lens());
                if(not layout.has_value())
                    return false;
                expanded = *layout;
            }
            else
                expanded = output;
        }
        if(expanded.lens() != operand->get_shape().lens())
            return false;
        for(std::size_t i = 0; i < expanded.ndim(); ++i)
        {
            if(expanded.lens()[i] != 1 and i != axis and expanded.strides()[i] != 0)
                return false;
        }
        return expanded.strides()[axis] != 0;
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

    static instruction_ref insert_qparam_broadcast(module& m,
                                                   instruction_ref pos,
                                                   instruction_ref qparam,
                                                   const std::vector<std::size_t>& lens,
                                                   std::size_t axis)
    {
        // Per-axis ONNX parameters carry singleton dimensions belonging to the operand rank.
        if(qparam->get_shape().ndim() > 1)
            qparam = m.insert_instruction(pos, make_op("squeeze"), qparam);
        auto op = qparam->get_shape().elements() == 1
                      ? make_op("multibroadcast", {{"out_lens", lens}})
                      : make_op("broadcast", {{"out_lens", lens}, {"axis", axis}});
        return m.insert_instruction(pos, op, qparam);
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

        auto qop_args = qop->inputs();
        if(qop->name() == "convolution")
        {
            if(scale1->get_shape().elements() != 1 or zp1->get_shape().elements() != 1 or
               not is_valid_qparam(scale2, dq2, 1, qop_args[1], 0) or
               not is_valid_qparam(zp2, dq2, 2, qop_args[1], 0))
                return;
        }
        else
        {
            if(qop_args[0]->get_shape().ndim() < 2 or qop_args[1]->get_shape().ndim() < 2)
                return;
            auto axis1 = qop_args[0]->get_shape().ndim() - 2;
            auto axis2 = qop_args[1]->get_shape().ndim() - 1;
            if(not is_valid_qparam(scale1, dq1, 1, qop_args[0], axis1) or
               not is_valid_qparam(zp1, dq1, 2, qop_args[0], axis1) or
               not is_valid_qparam(scale2, dq2, 1, qop_args[1], axis2) or
               not is_valid_qparam(zp2, dq2, 2, qop_args[1], axis2))
                return;
        }
        const bool is_fp16_model = dq1->get_shape().type() != qop->get_shape().type() and
                                   qop->get_shape().type() == migraphx::shape::half_type;
        assert(not is_fp16_model or dq1->get_shape().type() == migraphx::shape::float_type);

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
        supported_types.insert(migraphx::shape::uint8_type);
        auto in1 = dq1->inputs().front();
        auto in2 = dq2->inputs().front();
        if(not contains(supported_types, in1->get_shape().type()) or
           not contains(supported_types, in2->get_shape().type()))
        {
            return;
        }

        // quant_convolution/quant_dot need both operands to share a type, so rebias uint8 to int8.
        qop_args.at(0) = rebias_uint8_to_int8(m, qop, qop_args.at(0), zp1);
        qop_args.at(1) = rebias_uint8_to_int8(m, qop, qop_args.at(1), zp2);

        if(qop_args.at(0)->get_shape().type() != qop_args.at(1)->get_shape().type())
            return;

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

            // This implementation supports affine quantization for both input and weight
            // In practice, weight is quantized symmetrically

            auto s1_bcast = insert_qparam_broadcast(m, qop, scale1, out_lens, 1);
            auto s2_bcast = insert_qparam_broadcast(m, qop, scale2, out_lens, 1);

            out_scale = m.insert_instruction(qop, migraphx::make_op("mul"), s1_bcast, s2_bcast);

            // Compute the zero-point terms; initialize as 0 and add relevant terms
            auto zero_lit = m.add_literal(literal{shape{dq->get_shape().type()}, {0}});
            out_zp        = m.insert_instruction(
                qop, make_op("multibroadcast", {{"out_lens", dq->get_shape().lens()}}), zero_lit);

            auto inp_zp_bc = insert_qparam_broadcast(m, qop, zp1, arg1_lens, 1);
            auto w_zp_bc   = insert_qparam_broadcast(m, qop, zp2, arg2_lens, 0);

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
            // This implementation supports both arguments being per-axis affine quantized
            // In practice, inputs are per-tensor affine and weights are per-axis symmetric

            auto s1_bcast = insert_qparam_broadcast(m, qop, scale1, out_lens, out_lens.size() - 2);
            auto s2_bcast = insert_qparam_broadcast(m, qop, scale2, out_lens, out_lens.size() - 1);

            out_scale = m.insert_instruction(qop, migraphx::make_op("mul"), s1_bcast, s2_bcast);

            // Compute the zero-point terms; initialize as 0 and add relevant terms
            auto zero_lit = m.add_literal(literal{shape{dq->get_shape().type()}, {0}});
            out_zp        = m.insert_instruction(
                qop, make_op("multibroadcast", {{"out_lens", dq->get_shape().lens()}}), zero_lit);

            auto zp1_bc = insert_qparam_broadcast(m, qop, zp1, arg1_lens, arg1_lens.size() - 2);
            auto zp2_bc = insert_qparam_broadcast(m, qop, zp2, arg2_lens, arg2_lens.size() - 1);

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

bool is_int8(shape::type_t t) { return t == shape::int8_type or t == shape::uint8_type; }

bool is_unit_scale(instruction_ref scale)
{
    bool result = false;
    scale->eval().visit([&](auto v) {
        result = std::all_of(v.begin(), v.end(), [](auto x) { return float_equal(x, 1); });
    });
    return result;
}

instruction_ref convert_to(module& m, instruction_ref pos, instruction_ref x, shape::type_t type)
{
    if(x->get_shape().type() == type)
        return x;
    return m.insert_instruction(pos, make_op("convert", {{"target_type", type}}), x);
}

// A constant scale can be computed after the branches, where the folded scales are inserted, so
// use its value as a literal.
instruction_ref materialize_constant(module& m, instruction_ref ins)
{
    if(ins->name() == "@literal")
        return ins;
    // Only used for single-element scales, so the literal is a scalar of the same rank.
    const auto& lens = ins->get_shape().lens();
    auto result      = ins;
    ins->eval().visit([&](auto v) {
        result = m.add_literal(
            literal{shape{ins->get_shape().type(), lens, std::vector<std::size_t>(lens.size(), 0)},
                    v.begin(),
                    v.begin() + 1});
    });
    return result;
}

instruction_ref strip_scale_views(instruction_ref ins)
{
    while(
        contains({"broadcast", "multibroadcast", "contiguous", "squeeze", "unsqueeze", "transpose"},
                 ins->name()))
        ins = ins->inputs().front();
    return ins;
}

argument eval_collapsed_scale(instruction_ref ins)
{
    ins = strip_scale_views(ins);
    std::optional<shape::type_t> convert_to_type;
    if(ins->name() == "convert")
    {
        convert_to_type = ins->get_shape().type();
        ins             = strip_scale_views(ins->inputs().front());
    }
    auto data     = ins->eval();
    const auto& s = data.get_shape();
    if(s.broadcasted())
    {
        auto lens           = s.lens();
        const auto& strides = s.strides();
        for(std::size_t i = 0; i < lens.size(); ++i)
        {
            if(strides[i] == 0)
                lens[i] = 1;
        }
        data = data.reshape(shape{s.type(), lens, strides});
    }
    if(convert_to_type.has_value() and data.get_shape().type() != *convert_to_type)
        data = data.convert(*convert_to_type);
    return data;
}

bool folded_scale_overflows(const std::vector<instruction_ref>& scales, instruction_ref out_scale)
{
    // For 8-bit inputs |x - zero_point| can reach 255. Even a finite half ratio
    // can then produce infinities that cancel to NaN in add.
    const auto divisor = eval_collapsed_scale(out_scale).at<half>();
    return std::any_of(scales.begin(), scales.end(), [=](instruction_ref scale) {
        const auto data   = eval_collapsed_scale(scale);
        const auto values = data.get<half>();
        std::unordered_set<float> seen;
        return std::any_of(values.begin(), values.end(), [&](half x) {
            if(not seen.insert(static_cast<float>(x)).second)
                return false;
            const float ratio = x / divisor;
            return std::abs(ratio) * 255 > std::numeric_limits<half>::max();
        });
    });
}

// Copy dq with its scale divided by out_scale and replay the ops between dq and op_arg in
// `type`. Skip all converts between dq and op_arg so the replayed math stays in `type`
// (avoiding narrowing back to fp16 or mixing precision when folding into float).
instruction_ref requantize_input(module& m,
                                 instruction_ref dq,
                                 instruction_ref scale,
                                 instruction_ref out_scale,
                                 instruction_ref op_arg,
                                 shape::type_t type)
{
    const auto& scale_lens = scale->get_shape().lens();
    auto scale_t           = convert_to(m, dq, scale, type);
    auto out_t             = convert_to(m, dq, out_scale, type);
    if(out_t->get_shape().lens() != scale_lens)
        out_t =
            m.insert_instruction(dq, make_op("multibroadcast", {{"out_lens", scale_lens}}), out_t);
    auto ratio  = m.insert_instruction(dq, make_op("div"), scale_t, out_t);
    auto inputs = dq->inputs();
    inputs[1]   = propagate_quantized_ins(m, dq, ratio, get_between_ins(scale, inputs[1]));
    auto new_dq = m.insert_instruction(dq, dq->get_operator(), inputs);
    return propagate_quantized_ins(m, dq, new_dq, get_between_ins(dq, op_arg), true);
}

// Matches a constant scale argument through its broadcasts
auto constant_scale_arg(const std::string& name)
{
    return match::arg(1)(match::skip_broadcasts(match::is_constant().bind(name)));
}

// Replace q's input with x and its scale with 1, keeping the zero point.
void replace_with_unit_scale(module& m, instruction_ref q, instruction_ref x)
{
    auto one    = m.add_literal(literal{shape{x->get_shape().type()}, {1}});
    auto inputs = q->inputs();
    inputs[0]   = x;
    inputs[1]   = m.insert_instruction(
        q, make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), one);
    m.replace_instruction(q, q->get_operator(), inputs);
}

// Rescale an already-dequantized branch in float without folding out_scale into dq, so dq keeps
// its original fp16 rounding while avoiding overflow in the folded scale ratio or intermediates.
instruction_ref rescale_fp16_overflow_input(module& m,
                                            instruction_ref pos,
                                            instruction_ref op_arg,
                                            instruction_ref out_scale)
{
    auto val         = convert_to(m, pos, op_arg, shape::float_type);
    auto out_f       = convert_to(m, pos, out_scale, shape::float_type);
    const auto& lens = val->get_shape().lens();
    if(out_f->get_shape().lens() != lens)
        out_f = m.insert_instruction(pos, make_op("multibroadcast", {{"out_lens", lens}}), out_f);
    return m.insert_instruction(pos, make_op("div"), val, out_f);
}

// Rewrites the QLinearAdd/QLinearConcat pattern quantizelinear(op(dq(xi, si, zi)...), s, z) to
// quantizelinear(op(dq(xi, si/s, zi)...), 1, z), the onnxruntime kernel form, which also keeps
// remove_qdq_pairs from dropping each branch's rounding. Needs op(s * x...) == s * op(x...).
struct match_find_quantizable_add_concat
{
    static auto dq_branch()
    {
        return skip_post_dq_ops(
            match::name("dequantizelinear")(constant_scale_arg("scale")).bind("dq"));
    }

    auto matcher() const
    {
        auto op = match::name("add", "concat")(match::all_of[match::inputs()](dq_branch()));
        return match::name("quantizelinear")(match::arg(0)(op.bind("op")),
                                             constant_scale_arg("out_scale"));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto q         = r.result;
        auto op        = r.instructions["op"];
        auto out_scale = r.instructions["out_scale"];

        if(out_scale->get_shape().elements() != 1 or is_unit_scale(out_scale))
            return;

        // Each input matched dq_branch above, so this only recovers its bindings
        auto branch = dq_branch();
        std::vector<match::matcher_result> branches;
        std::transform(op->inputs().begin(),
                       op->inputs().end(),
                       std::back_inserter(branches),
                       [&](auto arg) { return match::match_instruction(m, arg, branch); });
        if(not std::all_of(branches.begin(), branches.end(), [](const auto& b) {
               return is_int8(b.instructions["dq"]->inputs().front()->get_shape().type());
           }))
            return;
        if(not std::equal(
               branches.begin(), branches.end(), op->inputs().begin(), [](const auto& b, auto arg) {
                   auto between = get_between_ins(b.instructions["dq"], arg);
                   return std::none_of(between.begin(), between.end(), [](auto ins) {
                       return ins->name() == "convert" and
                              shape::is_integral(ins->get_shape().type());
                   });
               }))
            return;

        std::vector<instruction_ref> scales;
        std::transform(branches.begin(),
                       branches.end(),
                       std::back_inserter(scales),
                       [](const auto& b) { return b.instructions["scale"]; });
        out_scale   = materialize_constant(m, out_scale);
        auto shapes = to_shapes(scales);
        shapes.push_back(out_scale->get_shape());
        auto type      = compute_common_types(shapes);
        bool overflows = type == shape::half_type and folded_scale_overflows(scales, out_scale);
        std::vector<instruction_ref> inputs;
        std::transform(
            branches.begin(),
            branches.end(),
            op->inputs().begin(),
            std::back_inserter(inputs),
            [&](const auto& b, auto arg) {
                if(overflows)
                    return rescale_fp16_overflow_input(m, q, arg, out_scale);
                return requantize_input(
                    m, b.instructions["dq"], b.instructions["scale"], out_scale, arg, type);
            });
        auto new_op = m.insert_instruction(q, op->get_operator(), inputs);
        replace_with_unit_scale(m, q, new_op);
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

// Ops that only reshape, broadcast, transpose or convert what they are given
bool is_view_or_convert(instruction_ref ins)
{
    return contains({"broadcast",
                     "multibroadcast",
                     "unsqueeze",
                     "squeeze",
                     "reshape",
                     "reshape_lazy",
                     "transpose",
                     "contiguous",
                     "convert"},
                    ins->name());
}

// The number of consecutive values along `axis` that share one scale, or 0 when the scales do
// not repeat in blocks along it. `ins_between` are the instructions between the
// dequantizelinear and the quantized op, which are replayed on the scale.
std::size_t get_scale_block_size(instruction_ref scale,
                                 const std::vector<instruction_ref>& ins_between,
                                 std::size_t axis)
{
    auto [root, ops] = get_input_ops_if(scale, &is_view_or_convert);
    std::transform(ins_between.rbegin(),
                   ins_between.rend(),
                   std::back_inserter(ops),
                   [](instruction_ref ins) { return ins->get_operator(); });
    // shape_transform_descriptor rejects convert, which keeps the lens and strides. Keep
    // contiguous, since a later reshape_lazy relies on the layout it makes.
    ops.erase(std::remove_if(ops.begin(),
                             ops.end(),
                             [](const operation& op) { return op.name() == "convert"; }),
              ops.end());
    if(root->get_shape().dynamic())
        return 0;
    auto desc = shape_transform_descriptor::create(root->get_shape().lens(), ops);
    if(desc.empty() or axis >= desc.dimensions.size())
        return 0;
    // A block is a run of broadcasted subdimensions at the end of the axis, so each scale covers
    // consecutive values. A broadcast before a source subdimension interleaves the scales.
    const auto& subs  = desc.dimensions[axis].subdimensions;
    auto is_broadcast = [](const auto& sub) { return sub.axis.empty(); };
    auto block_start  = std::find_if_not(subs.rbegin(), subs.rend(), is_broadcast).base();
    if(std::any_of(subs.begin(), block_start, is_broadcast))
        return 0;
    return std::accumulate(block_start, subs.end(), std::size_t{1}, [](auto n, const auto& sub) {
        return n * sub.len;
    });
}

// An operand made of unpack_fp4 values: whether it is one, and the axis of the unpacked tensor
// that holds the two values of each packed byte, when that axis can be followed through the views.
struct fp4_operand
{
    bool is_fp4 = false;
    std::optional<std::size_t> packed_axis;
};

// `x` is the input of a dequantizelinear and `after` the instructions between it and the operand
fp4_operand get_fp4_operand(instruction_ref x, const std::vector<instruction_ref>& after)
{
    auto [root, ops] = get_input_ops_if(x, &is_view_or_convert);
    if(root->name() != "unpack_fp4")
        return {};
    std::transform(after.rbegin(), after.rend(), std::back_inserter(ops), [](instruction_ref ins) {
        return ins->get_operator();
    });
    auto axis = root->get_operator().to_value()["axis"].to<int64_t>();
    if(axis < 0)
        axis += root->get_shape().ndim();
    std::optional<std::size_t> packed = axis;
    for(const auto& op : ops)
    {
        if(not packed.has_value() or contains({"contiguous", "convert"}, op.name()))
            continue;
        if(op.name() == "transpose")
        {
            auto perm = op.to_value()["permutation"].to_vector<int64_t>();
            auto it   = std::find(perm.begin(), perm.end(), *packed);
            packed =
                it == perm.end() ? std::nullopt : std::optional<std::size_t>(it - perm.begin());
        }
        else
        {
            packed = std::nullopt;
        }
    }
    return {true, packed};
}

// The fp4 values x with the same contents but packed along k_axis: moved to the last axis, packed
// there, unpacked and moved back. mlir tells rocMLIR the axis with stride 1 is the packed one.
instruction_ref
pack_fp4_along_k(module& m, instruction_ref pos, instruction_ref x, std::size_t k_axis)
{
    const auto& s = x->get_shape();
    std::vector<int64_t> perm(s.ndim());
    std::iota(perm.begin(), perm.end(), 0);
    std::rotate(perm.begin() + k_axis, perm.begin() + k_axis + 1, perm.end());
    const bool k_moved = k_axis + 1 != s.ndim();
    if(k_moved)
        x = m.insert_instruction(pos, make_op("transpose", {{"permutation", perm}}), x);
    x               = m.insert_instruction(pos, make_op("contiguous"), x);
    const auto last = s.ndim() - 1;
    x               = m.insert_instruction(pos, make_op("pack_fp4", {{"axis", last}}), x);
    x               = m.insert_instruction(pos, make_op("unpack_fp4", {{"axis", last}}), x);
    if(k_moved)
        x = m.insert_instruction(
            pos, make_op("transpose", {{"permutation", invert_permutation(perm)}}), x);
    return x;
}

bool is_constant_of(instruction_ref ins, float v)
{
    auto l = ins->eval();
    if(l.empty())
        return false;
    bool result = false;
    l.visit([&](auto t) {
        result = std::all_of(t.begin(), t.end(), [&](auto x) { return float_equal(x, v); });
    });
    return result;
}

// ONNX has no E4M3 scale type, so a block scale is fp8e4m3fn `values` dequantized by a per-tensor
// `global_scale`, and viewed by `ops`. `global_scale` is empty when it can't be factored out.
struct e4m3_block_scale
{
    instruction_ref values;
    std::vector<operation> ops;
    std::optional<instruction_ref> global_scale;
};

std::optional<e4m3_block_scale> get_e4m3_block_scale(instruction_ref scale)
{
    auto [root, ops] = get_input_ops_if(scale, &is_view_or_convert);
    if(root->name() != "dequantizelinear" or
       root->inputs().front()->get_shape().type() != shape::fp8e4m3fn_type)
        return std::nullopt;
    ops.erase(std::remove_if(ops.begin(),
                             ops.end(),
                             [](const operation& op) { return op.name() == "convert"; }),
              ops.end());
    e4m3_block_scale result{root->inputs().front(), std::move(ops), std::nullopt};
    if(root->inputs().size() == 3 and not is_constant_of(root->inputs().back(), 0))
        return result;
    auto global_scale = get_input_ops_if(root->inputs().at(1), [](instruction_ref ins) {
                            return contains({"broadcast", "multibroadcast"}, ins->name());
                        }).first;
    if(not global_scale->get_shape().dynamic() and global_scale->get_shape().elements() == 1)
        result.global_scale = global_scale;
    return result;
}

/**
 * Handles block quantization for MX types.
 * Matcher checks that dequantizelinear has no zero point and that
 * the scales are block quantized.
 * TODO: quant_convolution disabled until rocMLIR support
 */
struct match_find_mx_quantizable_ops
{
    std::set<std::size_t> block_sizes;
    // The scaled GEMM can only read fp4 packed along K, as on gfx1250
    bool pack_along_k = false;
    bool fp8_and_e4m3 = false;

    enum class mx_data
    {
        fp4,
        fp8,
        other
    };

    static mx_data get_mx_data(instruction_ref dq, const fp4_operand& fp4)
    {
        if(fp4.is_fp4)
            return mx_data::fp4;
        if(contains({shape::fp8e4m3fn_type, shape::fp8e5m2_type},
                    dq->inputs().front()->get_shape().type()))
            return mx_data::fp8;
        return mx_data::other;
    }

    // E4M3 scales go only with fp4 data; other scales are passed as float and become E8M0
    bool is_supported_pair(mx_data a, bool a_e4m3, mx_data b, bool b_e4m3) const
    {
        if(not fp8_and_e4m3)
            return a == mx_data::fp4 and b == mx_data::fp4 and not a_e4m3 and not b_e4m3;
        if(a == mx_data::other or b == mx_data::other)
            return false;
        if((a_e4m3 and a != mx_data::fp4) or (b_e4m3 and b != mx_data::fp4))
            return false;
        return a != mx_data::fp4 or b != mx_data::fp4 or a_e4m3 == b_e4m3;
    }

    static instruction_ref get_gemm_scale(module& m,
                                          instruction_ref dq,
                                          instruction_ref scale,
                                          const std::optional<e4m3_block_scale>& e4m3)
    {
        if(not e4m3.has_value())
            return scale;
        return insert_ops(m, dq, e4m3->ops, e4m3->values);
    }

    // The per-tensor scale factors out of the GEMM, so it multiplies the output
    static instruction_ref apply_global_scale(module& m,
                                              instruction_ref pos,
                                              instruction_ref gemm,
                                              const std::optional<e4m3_block_scale>& e4m3)
    {
        if(not e4m3.has_value() or is_constant_of(*e4m3->global_scale, 1))
            return gemm;
        auto g = *e4m3->global_scale;
        if(g->get_shape().type() != gemm->get_shape().type())
            g = m.insert_instruction(
                pos, make_op("convert", {{"target_type", gemm->get_shape().type()}}), g);
        g = m.insert_instruction(
            pos, make_op("multibroadcast", {{"out_lens", gemm->get_shape().lens()}}), g);
        return m.insert_instruction(pos, make_op("mul"), gemm, g);
    }

    // The largest supported block that both scales repeat over
    std::optional<std::size_t> get_gemm_block_size(std::size_t n1, std::size_t n2) const
    {
        if(n1 < 2 or n2 < 2)
            return std::nullopt;
        auto it = std::find_if(block_sizes.rbegin(), block_sizes.rend(), [&](auto block_size) {
            return n1 % block_size == 0 and n2 % block_size == 0;
        });
        if(it == block_sizes.rend())
            return std::nullopt;
        return *it;
    }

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
        // The scale the dequantizelinear reads, with the broadcasts the matcher skipped
        auto scale1 = dq1->inputs().at(1);
        auto scale2 = dq2->inputs().at(1);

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
        auto qop_between_arg1 = get_between_ins(dq2, qop_args[1]);
        // K is the last axis of A and the second to last axis of B
        auto ndim = qop->get_shape().ndim();
        auto block_size =
            get_gemm_block_size(get_scale_block_size(scale1, qop_between_arg0, ndim - 1),
                                get_scale_block_size(scale2, qop_between_arg1, ndim - 2));
        if(not block_size.has_value())
            return;
        auto e4m3_1 = get_e4m3_block_scale(scale1);
        auto e4m3_2 = get_e4m3_block_scale(scale2);
        if((e4m3_1.has_value() and not e4m3_1->global_scale.has_value()) or
           (e4m3_2.has_value() and not e4m3_2->global_scale.has_value()))
            return;
        auto fp4_1 = get_fp4_operand(dq1->inputs().front(), qop_between_arg0);
        auto fp4_2 = get_fp4_operand(dq2->inputs().front(), qop_between_arg1);
        if(not is_supported_pair(get_mx_data(dq1, fp4_1),
                                 e4m3_1.has_value(),
                                 get_mx_data(dq2, fp4_2),
                                 e4m3_2.has_value()))
            return;

        // quant_dot needs both scales of one type, so an e8m0 scale next to a float one is
        // converted after the checks above, so a gemm that is left alone gets no new instructions
        if(scale1->get_shape().type() != scale2->get_shape().type())
        {
            auto to_float = make_op("convert", {{"target_type", shape::float_type}});
            if(scale1->get_shape().type() == shape::fp8e8m0fnu_type)
                scale1 = m.insert_instruction(dq1, to_float, scale1);
            else if(scale2->get_shape().type() == shape::fp8e8m0fnu_type)
                scale2 = m.insert_instruction(dq2, to_float, scale2);
        }

        qop_args.at(0) =
            propagate_quantized_ins(m, dq1, dq1->inputs().front(), qop_between_arg0, is_fp16_model);
        qop_args.at(1) =
            propagate_quantized_ins(m, dq2, dq2->inputs().front(), qop_between_arg1, is_fp16_model);
        qop_args.push_back(propagate_quantized_ins(
            m, dq1, get_gemm_scale(m, dq1, scale1, e4m3_1), qop_between_arg0, is_fp16_model));
        qop_args.push_back(propagate_quantized_ins(
            m, dq2, get_gemm_scale(m, dq2, scale2, e4m3_2), qop_between_arg1, is_fp16_model));

        if(qop->name() == "convolution")
        {
            auto conv_val = qop->get_operator().to_value();
            m.replace_instruction(qop, migraphx::make_op("quant_convolution", conv_val), qop_args);
        }
        else if(qop->name() == "dot")
        {
            // For constant operands the repack is folded at compile time. An operand is repacked
            // unless its packed axis is K and K is the axis with stride 1, which is the axis mlir
            // tells rocMLIR is packed.
            auto needs_repack = [&](const fp4_operand& fp4, instruction_ref arg, std::size_t k) {
                return fp4.is_fp4 and (fp4.packed_axis != k or arg->get_shape().strides()[k] != 1);
            };
            if(pack_along_k)
            {
                if(needs_repack(fp4_1, qop_args[0], ndim - 1))
                    qop_args[0] = pack_fp4_along_k(m, qop, qop_args[0], ndim - 1);
                if(needs_repack(fp4_2, qop_args[1], ndim - 2))
                    qop_args[1] = pack_fp4_along_k(m, qop, qop_args[1], ndim - 2);
            }
            auto gemm = m.insert_instruction(qop, migraphx::make_op("quant_dot"), qop_args);
            gemm      = apply_global_scale(m, qop, gemm, e4m3_1);
            gemm      = apply_global_scale(m, qop, gemm, e4m3_2);
            m.replace_instruction(qop, gemm);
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
    // For example an fp16 quantize scale and the float scale of a rewritten dequantize
    if(x.get_shape().type() != y.get_shape().type())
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

struct match_concat_qlinear
{
    auto matcher() const
    {
        auto any_pointwise_input = match::any_of[match::inputs()](match::pointwise());
        return match::name("quantizelinear")(
            match::nargs(3),
            match::arg(0)(
                match::name("concat")(match::used_once(), any_pointwise_input).bind("cat")));
    }
    auto get_slices(instruction_ref cat_ins) const
    {
        std::vector<std::vector<std::pair<std::string, value>>> slices;
        auto axis    = cat_ins->normalized_operator().to_value().at("axis").to<std::size_t>();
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

        if(not shape::same_lens(scale->get_shape(), ins->get_shape()) or
           not shape::same_lens(zp->get_shape(), ins->get_shape()))
        {
            return;
        }

        auto slices     = get_slices(cat_ins);
        auto cat_inputs = cat_ins->inputs();
        // Each sliced scale and zero point must match the concat input it quantizes, so
        // check the shapes before inserting anything.
        auto slice_matches = [&](instruction_ref cat_inp, const auto& slc) {
            auto slice_op = make_op("slice", slc);
            return shape::same_lens(slice_op.compute_shape({scale->get_shape()}),
                                    cat_inp->get_shape()) and
                   shape::same_lens(slice_op.compute_shape({zp->get_shape()}),
                                    cat_inp->get_shape());
        };
        if(not std::equal(cat_inputs.begin(), cat_inputs.end(), slices.begin(), slice_matches))
        {
            return;
        }

        std::vector<instruction_ref> new_cat_inputs;
        std::transform(
            cat_inputs.begin(),
            cat_inputs.end(),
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
 *  With only_exact, a pair is removed only when a quantizelinear downstream applies the same
 *  rounding and clipping again, so the removal does not change any value. MXFP4 pairs are
 *  always removed, as a kept pair would be fused into an fp4 dot that needs MX support.
 */
struct remove_qdq_pairs
{
    bool only_exact = false;

    struct qdq_replacement
    {
        instruction_ref input;
        std::vector<operation> ops;
        bool pack_fp4 = false;
    };

    static bool is_pack_unpack_op(instruction_ref ins)
    {
        return contains({"pack_fp4", "unpack_fp4"}, ins->name());
    }

    static bool is_replay_op(instruction_ref ins)
    {
        return contains({"broadcast", "slice", "reshape", "reshape_lazy"}, ins->name());
    }

    static bool is_skip_op(instruction_ref ins)
    {
        return is_pack_unpack_op(ins) or is_replay_op(ins) or ins->name() == "pad";
    }

    // pad is only skipped as part of an MXFP4 pack/unpack path.
    static bool is_supported_qdq_path_op(instruction_ref ins, bool has_pack_unpack)
    {
        return is_pack_unpack_op(ins) or is_replay_op(ins) or
               (has_pack_unpack and ins->name() == "pad");
    }

    static std::optional<qdq_replacement> find_replacement(instruction_ref dq_ins,
                                                           instruction_ref q_ins)
    {
        qdq_replacement replacement{q_ins->inputs().front(), {}, false};
        auto input_path = get_input_path(dq_ins->inputs().front());
        auto q_pos      = std::find(input_path.begin(), input_path.end(), q_ins);
        if(q_pos == input_path.end())
            return std::nullopt;

        auto path_to_q           = range(input_path.begin(), q_pos);
        const bool pack_fp4_path = std::any_of(input_path.begin(), q_pos, &is_pack_unpack_op);
        if(not std::all_of(path_to_q.begin(), path_to_q.end(), [&](auto x) {
               return is_supported_qdq_path_op(x, pack_fp4_path);
           }))
        {
            return std::nullopt;
        }

        replacement.pack_fp4 = pack_fp4_path;
        if(not pack_fp4_path)
        {
            std::vector<instruction_ref> replay_instructions;
            std::copy_if(
                input_path.begin(), q_pos, std::back_inserter(replay_instructions), is_replay_op);
            // The input path runs from DQ to Q, so replay it from Q to DQ.
            std::transform(replay_instructions.rbegin(),
                           replay_instructions.rend(),
                           std::back_inserter(replacement.ops),
                           [](auto ins) { return ins->get_operator(); });
        }

        auto replacement_shape =
            std::accumulate(replacement.ops.begin(),
                            replacement.ops.end(),
                            replacement.input->get_shape(),
                            [](const auto& s, const auto& op) { return op.compute_shape({s}); });
        // Only the type and lengths have to match. The replacement can have different strides
        // than the dequantizelinear output, such as a broadcast or slice of the float input.
        const auto& dq_shape = dq_ins->get_shape();
        if(replacement_shape.type() != dq_shape.type() or
           replacement_shape.lens() != dq_shape.lens())
            return std::nullopt;
        return replacement;
    }

    // Every use of dq_ins reaches a quantizelinear like q_ins through ops that only move data.
    // A per-channel scale or zero point must reach it directly, on the same axis:
    // is_same_scale_zero compares values only. An instruction without uses is a module output.
    static bool is_requantized_on_all_uses(instruction_ref dq_ins, instruction_ref q_ins)
    {
        const bool per_tensor = std::all_of(dq_ins->inputs().begin() + 1,
                                            dq_ins->inputs().end(),
                                            [](auto x) { return x->get_shape().scalar(); });
        std::unordered_set<instruction_ref> visited;
        return fix<bool>([&](auto self, instruction_ref ins) -> bool {
            // A failure anywhere fails the whole walk, so a revisit can pass
            if(not visited.insert(ins).second)
                return true;
            if(ins->outputs().empty())
                return false;
            return std::all_of(ins->outputs().begin(), ins->outputs().end(), [&](auto out) {
                if(out->name() == "quantizelinear")
                    return out->inputs().front() == ins and
                           out->get_shape().type() == q_ins->get_shape().type() and
                           (per_tensor or std::equal(out->inputs().begin() + 1,
                                                     out->inputs().end(),
                                                     dq_ins->inputs().begin() + 1,
                                                     dq_ins->inputs().end(),
                                                     [](auto a, auto b) {
                                                         return a->get_shape() == b->get_shape();
                                                     })) and
                           is_same_scale_zero(dq_ins, out);
                return per_tensor and moves_data(out, ins) and self(out);
            });
        })(dq_ins);
    }

    // The data is input 0, or any input of a concat. Other inputs can be indices, a condition or an
    // output buffer, and a pointwise op (where) selects with any of its inputs.
    static bool moves_data(instruction_ref ins, instruction_ref input)
    {
        const auto& inputs    = ins->inputs();
        const auto attributes = ins->get_operator().attributes();
        if(attributes.contains("pointwise"))
            return false;
        if(ins->name() != "concat" and
           (inputs.front() != input or std::count(inputs.begin(), inputs.end(), input) != 1))
            return false;
        return attributes.get("moves_data", false) or
               contains(instruction::get_output_alias(ins, true), input);
    }

    auto matcher() const
    {
        auto q_ins = match::skip(match::make_basic_pred_matcher(&is_skip_op))(
            match::name("quantizelinear").bind("q_ins"));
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
        auto replacement = find_replacement(dq_ins, q_ins);
        if(not replacement.has_value())
        {
            return;
        }
        if(only_exact and not replacement->pack_fp4 and
           not is_requantized_on_all_uses(dq_ins, q_ins))
        {
            return;
        }
        auto replacement_ins = replacement->input;
        for(const auto& op : replacement->ops)
        {
            replacement_ins = m.insert_instruction(dq_ins, op, replacement_ins);
        }
        // Need to copy outputs since will be modifying dq_ins outputs
        std::vector<instruction_ref> dq_outputs = dq_ins->outputs();
        for(auto out : dq_outputs)
        {
            instruction::replace_argument(out, dq_ins, replacement_ins);
        }
    }
};

// Rewrites the QLinearAveragePool pattern quantizelinear(pooling(dq(q(y, s1, z1), s1, z1)), s, z)
// to quantizelinear(pooling(dq(q(y, s1, z1), s1/s, z1)), 1, z), as
// match_find_quantizable_add_concat does for add and concat. Average pooling is not quantized, so
// remove_qdq_pairs would drop the rounding and the clamping of the pooling input. The clamp
// matters: a uint8 quantize with zero point 0 is often the model's relu.
struct match_find_quantizable_pooling
{
    auto matcher() const
    {
        auto q_in = match::skip(match::make_basic_pred_matcher(&remove_qdq_pairs::is_skip_op))(
            match::name("quantizelinear").bind("q_in"));
        auto dq   = match::arg(0)(skip_post_dq_ops(
            match::name("dequantizelinear")(constant_scale_arg("scale"), match::arg(0)(q_in))
                .bind("dq")));
        auto pool = match::name("pooling")(dq).bind("pool");
        return match::name("quantizelinear")(match::arg(0)(pool), constant_scale_arg("out_scale"));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto q         = r.result;
        auto pool      = r.instructions["pool"];
        auto dq        = r.instructions["dq"];
        auto q_in      = r.instructions["q_in"];
        auto scale     = r.instructions["scale"];
        auto out_scale = r.instructions["out_scale"];

        // Only average pooling is linear in its input. Only a pair remove_qdq_pairs would remove
        // needs the rewrite; a pair already rewritten to scale 1 (two pools in a row) must stay.
        if(pool->get_operator().to_value().at("mode").to<op::pooling_mode>() !=
               op::pooling_mode::average or
           not is_int8(dq->inputs().front()->get_shape().type()) or
           not is_same_scale_zero(dq, q_in) or out_scale->get_shape().elements() != 1 or
           is_unit_scale(out_scale))
            return;

        // Fold in at least float: s1/s can overflow fp16 inputs before the averaging.
        out_scale = materialize_constant(m, out_scale);
        auto type = compute_common_types(
            {scale->get_shape(), out_scale->get_shape(), shape{shape::float_type}});
        auto x        = requantize_input(m, dq, scale, out_scale, pool->inputs().front(), type);
        auto new_pool = m.insert_instruction(q, pool->get_operator(), x);
        auto one      = m.add_literal(literal{shape{new_pool->get_shape().type()}, {1}});
        auto inputs   = q->inputs();
        inputs[0]     = new_pool;
        inputs[1]     = m.insert_instruction(
            q, make_op("multibroadcast", {{"out_lens", new_pool->get_shape().lens()}}), one);
        m.replace_instruction(q, m.insert_instruction(q, q->get_operator(), inputs));
    }
};

struct match_qlinear_reused
{
    // Any use of ins reaches a dequantizelinear through skip ops
    static bool feeds_dequantize(instruction_ref ins)
    {
        std::unordered_set<instruction_ref> visited;
        return fix<bool>([&](auto self, instruction_ref i) -> bool {
            if(not visited.insert(i).second)
                return false;
            return std::any_of(i->outputs().begin(), i->outputs().end(), [&](auto out) {
                return out->name() == "dequantizelinear" or
                       (remove_qdq_pairs::is_skip_op(out) and self(out));
            });
        })(ins);
    }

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
        // A pair kept by remove_qdq_pairs rounds only its own uses
        if(feeds_dequantize(ins))
            return;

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
        migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
    }
    else
    {
        // first step: add pack/unpack pair between qdq for int4 weights
        add_int4_pack_unpack_pair(m);
        match::find_matches(m, match_dq_unit_ops{});
        migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        match::find_matches(m, match_find_quantizable_ops{});
        migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        match::find_matches(m, match_find_quantizable_add_concat{});
        migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        match::find_matches(m, match_find_quantizable_pooling{});
        migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        if(use_mx_quant)
        {
            match::find_matches(m,
                                match_find_mx_quantizable_ops{.block_sizes  = mx_block_sizes,
                                                              .pack_along_k = mx_pack_along_k,
                                                              .fp8_and_e4m3 = mx_fp8_and_e4m3});
            migraphx::run_passes(m, {migraphx::dead_code_elimination{}});
        }
        // A pair before an op that was not quantized rounds and clips that op's input
        match::find_matches(m, remove_qdq_pairs{.only_exact = true});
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
