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
#include <migraphx/common.hpp>
#include <migraphx/enum.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/op/builder/op_builder.hpp>
#include <migraphx/op/builder/insert.hpp>
#include <cmath>
#include <limits>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace op {
namespace builder {

// The ONNX Cast and CastLike of x to target_type. A cast to e8m0 ignores the sign and rounds by
// round_mode: the convert to e8m0 rounds to nearest and clamps to [2^-127, 2^127], and its float
// result is a power of two, so up and down are exact corrections of it by one step.
struct cast : op_builder<cast>
{
    MIGRAPHX_NESTED_ENUM_CLASS(round_mode_type, up, down, nearest)

    shape::type_t target_type  = shape::float_type;
    round_mode_type round_mode = round_mode_type::up;
    bool saturate              = true;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.target_type, "target_type"),
                    f(self.round_mode, "round_mode"),
                    f(self.saturate, "saturate"));
    }

    static instruction_ref float_literal(module& m, float v)
    {
        return m.add_literal(literal{shape{shape::float_type}, {v}});
    }

    instruction_ref cast_to_e8m0(module& m, instruction_ref ins, instruction_ref x) const
    {
        if(x->get_shape().type() == shape::fp8e8m0fnu_type)
            return x;
        const auto to_float = make_op("convert", {{"target_type", shape::float_type}});
        const auto to_e8m0  = make_op("convert", {{"target_type", shape::fp8e8m0fnu_type}});
        if(x->get_shape().type() != shape::float_type)
            x = m.insert_instruction(ins, to_float, x);
        auto y = m.insert_instruction(ins, make_op("abs"), x);
        auto e = m.insert_instruction(ins, to_e8m0, y);
        if(round_mode == round_mode_type::nearest and saturate)
            return e;
        auto nearest = m.insert_instruction(ins, to_float, e);
        instruction_ref rounded;
        if(round_mode == round_mode_type::nearest)
        {
            // Without saturation, values that round past 2^127 are NaN
            auto in_range =
                insert_common_op(m, ins, "less", y, float_literal(m, std::ldexp(1.5f, 127)));
            auto nan = float_literal(m, std::numeric_limits<float>::quiet_NaN());
            rounded  = insert_common_op(m, ins, "where", in_range, nearest, nan);
        }
        else if(round_mode == round_mode_type::up)
        {
            auto below   = insert_common_op(m, ins, "less", nearest, y);
            auto stepped = insert_common_op(m, ins, "mul", nearest, float_literal(m, 2.0f));
            // Stepping up from 2^127 gives Inf, which converts to NaN
            if(saturate)
            {
                auto max = float_literal(m, std::ldexp(1.0f, 127));
                stepped  = insert_common_op(m,
                                            ins,
                                            "where",
                                            insert_common_op(m, ins, "less", nearest, max),
                                            stepped,
                                            nearest);
            }
            rounded = insert_common_op(m, ins, "where", below, stepped, nearest);
        }
        else
        {
            auto above   = insert_common_op(m, ins, "greater", nearest, y);
            auto stepped = insert_common_op(m, ins, "mul", nearest, float_literal(m, 0.5f));
            rounded      = insert_common_op(m, ins, "where", above, stepped, nearest);
        }
        return m.insert_instruction(ins, to_e8m0, rounded);
    }

    std::vector<instruction_ref>
    insert(module& m, instruction_ref ins, const std::vector<instruction_ref>& args) const
    {
        auto x = args.front();
        if(target_type == shape::fp8e8m0fnu_type)
            return {cast_to_e8m0(m, ins, x)};
        return {m.insert_instruction(ins, make_op("convert", {{"target_type", target_type}}), x)};
    }
};

} // namespace builder
} // namespace op
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
