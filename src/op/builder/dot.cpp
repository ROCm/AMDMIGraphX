/* The MIT License (MIT)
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

#include <migraphx/op/builder/op_builder.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/op/builder/broadcast_dimensions.hpp>
#include <migraphx/op/builder/insert.hpp>
#include <migraphx/float_equal.hpp>
#include <migraphx/stringutils.hpp>
#include <algorithm>
#include <optional>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace op {
namespace builder {

namespace detail {
static std::vector<instruction_ref>
insert(module& m, const std::string& name, const std::vector<instruction_ref>& args)
{
    auto a0  = args[0];
    auto a1  = args[1];
    auto ba0 = args.size() > 2 ? args[2] : a0;
    auto ba1 = args.size() > 3 ? args[3] : a1;

    op::builder::broadcast_dimensions(m, a0, a1, ba0, ba1);
    return {m.add_instruction(make_op(name), ba0, ba1)};
}
} // namespace detail

struct dot : op_builder<dot>
{
    std::vector<instruction_ref>
    insert(module& m, instruction_ref /*ins*/, const std::vector<instruction_ref>& args) const
    {
        return detail::insert(m, name(), args);
    }
};

// Inputs are {a, b, a_zero_point, b_zero_point}, where the zero points are optional and default to
// zero. A uint8 or int8 value minus its zero point needs 9 bits, so the zero points are applied to
// the int32 result instead of the operands:
//     dot(a - za, b - zb) = dot(a, b) - za * sum(b) - sum(a - za) * zb
struct quant_dot : op_builder<quant_dot>
{
    // broadcast_dimensions appends with add_instruction, so redirect that to ins
    struct insert_before
    {
        module* m;
        instruction_ref ins;

        template <class... Ts>
        instruction_ref add_instruction(const operation& op, const Ts&... xs)
        {
            return m->insert_instruction(ins, op, xs...);
        }
    };

    static instruction_ref
    convert_to(module& m, instruction_ref ins, instruction_ref x, shape::type_t type)
    {
        return m.insert_instruction(ins, make_op("convert", {{"target_type", type}}), x);
    }

    // Widen to int32, moving uint8 to the range of int8. Shifting an operand and its zero point
    // together leaves their difference unchanged.
    static instruction_ref rebias(module& m, instruction_ref ins, instruction_ref x)
    {
        auto wide = convert_to(m, ins, x, shape::int32_type);
        if(x->get_shape().type() != shape::uint8_type)
            return wide;
        auto offset = m.add_literal(literal{shape{shape::int32_type}, {128}});
        return insert_common_op(m, ins, "sub", wide, offset);
    }

    static bool is_constant_value(instruction_ref x, int value)
    {
        if(not x->can_eval())
            return false;
        bool result = false;
        x->eval().visit([&](auto v) {
            result = std::all_of(v.begin(), v.end(), [&](auto i) { return float_equal(i, value); });
        });
        return result;
    }

    // Returns the rebiased zero point, or nullopt when it is zero after rebiasing. The zero point
    // can be a single element or vary along every axis of the input other than the inner axis.
    static std::optional<instruction_ref> get_zero_point(module& m,
                                                         instruction_ref ins,
                                                         const std::vector<instruction_ref>& args,
                                                         std::size_t index,
                                                         std::size_t inner_axis)
    {
        const auto& input = args[index]->get_shape();
        const bool is_u8  = input.type() == shape::uint8_type;
        if(args.size() <= index + 2 or args[index + 2]->name() == "undefined")
        {
            if(not is_u8)
                return std::nullopt;
            return m.add_literal(literal{shape{shape::int32_type}, {-128}});
        }
        auto zp = args[index + 2];
        if(zp->get_shape().type() != input.type())
            MIGRAPHX_THROW("quant_dot: zero point must be the same type as data");
        // Checked before emitting anything so a symmetric zero point leaves no dead instructions
        if(is_constant_value(zp, is_u8 ? 128 : 0))
            return std::nullopt;
        zp = rebias(m, ins, zp);
        if(zp->get_shape().elements() == 1)
            return m.insert_instruction(ins, make_op("reshape", {{"dims", {1}}}), zp);
        // A 1-D zero point is per-row for a and per-column for b
        if(zp->get_shape().ndim() == 1 and inner_axis == input.ndim() - 1)
            zp = m.insert_instruction(ins, make_op("unsqueeze", {{"axes", {1}}}), zp);
        auto expected        = input.lens();
        expected[inner_axis] = 1;
        if(not can_multibroadcast(zp->get_shape().lens(), expected))
            MIGRAPHX_THROW("quant_dot: zero point {" + to_string_range(zp->get_shape().lens()) +
                           "} does not match data {" + to_string_range(input.lens()) + "}");
        return zp;
    }

    std::vector<instruction_ref>
    insert(module& m, instruction_ref ins, const std::vector<instruction_ref>& args) const
    {
        auto a = args[0];
        auto b = args[1];

        const auto a_axis = a->get_shape().ndim() - 1;
        const auto b_axis = b->get_shape().ndim() - 2;

        auto za = get_zero_point(m, ins, args, 0, a_axis);
        auto zb = get_zero_point(m, ins, args, 1, b_axis);
        if(a->get_shape().type() == shape::uint8_type)
            a = convert_to(m, ins, rebias(m, ins, a), shape::int8_type);
        if(b->get_shape().type() == shape::uint8_type)
            b = convert_to(m, ins, rebias(m, ins, b), shape::int8_type);

        auto ba = a;
        auto bb = b;
        insert_before bldr{&m, ins};
        op::builder::broadcast_dimensions(bldr, a, b, ba, bb);
        auto result = m.insert_instruction(ins, make_op(name()), ba, bb);

        if(za.has_value())
        {
            auto sum_b = m.insert_instruction(ins,
                                              make_op("reduce_sum", {{"axes", {b_axis}}}),
                                              convert_to(m, ins, b, shape::int32_type));
            result     = insert_common_op(
                m, ins, "sub", result, insert_common_op(m, ins, "mul", *za, sum_b));
        }
        if(zb.has_value())
        {
            auto wide_a = convert_to(m, ins, a, shape::int32_type);
            if(za.has_value())
                wide_a = insert_common_op(m, ins, "sub", wide_a, *za);
            auto sum_a =
                m.insert_instruction(ins, make_op("reduce_sum", {{"axes", {a_axis}}}), wide_a);
            result = insert_common_op(
                m, ins, "sub", result, insert_common_op(m, ins, "mul", sum_a, *zb));
        }
        return {result};
    }
};

} // namespace builder
} // namespace op
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
