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
#include <migraphx/instruction.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/make_op.hpp>
#include <cmath>
#include <limits>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace onnx {

static instruction_ref add_float_literal(const onnx_parser::node_info& info, float v)
{
    return info.add_literal(literal{shape{shape::float_type}, {v}});
}

// ONNX casts to FLOAT8E8M0 ignore the sign and round by round_mode. The convert to e8m0 rounds to
// nearest and clamps to [2^-127, 2^127], and its float result is a power of two, so up and down are
// exact corrections of it by one step.
static instruction_ref add_cast_to_e8m0(const onnx_parser::node_info& info,
                                        instruction_ref x,
                                        const std::string& round_mode,
                                        bool saturate)
{
    if(not contains({"up", "down", "nearest"}, round_mode))
        MIGRAPHX_THROW("PARSE_CAST: unsupported round_mode " + round_mode);
    if(x->get_shape().type() == shape::fp8e8m0fnu_type)
        return x;
    const auto to_float = make_op("convert", {{"target_type", shape::float_type}});
    const auto to_e8m0  = make_op("convert", {{"target_type", shape::fp8e8m0fnu_type}});
    if(x->get_shape().type() != shape::float_type)
        x = info.add_instruction(to_float, x);
    auto y = info.add_instruction(make_op("abs"), x);
    auto e = info.add_instruction(to_e8m0, y);
    if(round_mode == "nearest" and saturate)
        return e;
    auto nearest = info.add_instruction(to_float, e);
    instruction_ref rounded;
    if(round_mode == "nearest")
    {
        // Without saturation, values that round past 2^127 are NaN
        auto in_range =
            info.add_common_op("less", y, add_float_literal(info, std::ldexp(1.5f, 127)));
        auto nan = add_float_literal(info, std::numeric_limits<float>::quiet_NaN());
        rounded  = info.add_common_op("where", in_range, nearest, nan);
    }
    else if(round_mode == "up")
    {
        auto below   = info.add_common_op("less", nearest, y);
        auto stepped = info.add_common_op("mul", nearest, add_float_literal(info, 2.0f));
        // Stepping up from 2^127 gives Inf, which converts to NaN
        if(saturate)
        {
            auto max = add_float_literal(info, std::ldexp(1.0f, 127));
            stepped  = info.add_common_op(
                "where", info.add_common_op("less", nearest, max), stepped, nearest);
        }
        rounded = info.add_common_op("where", below, stepped, nearest);
    }
    else
    {
        auto above   = info.add_common_op("greater", nearest, y);
        auto stepped = info.add_common_op("mul", nearest, add_float_literal(info, 0.5f));
        rounded      = info.add_common_op("where", above, stepped, nearest);
    }
    return info.add_instruction(to_e8m0, rounded);
}

struct parse_cast : op_parser<parse_cast>
{
    std::vector<op_desc> operators() const { return {{"Cast"}}; }

    instruction_ref parse(const op_desc& /*opd*/,
                          const onnx_parser& parser,
                          onnx_parser::node_info info,
                          const std::vector<instruction_ref>& args) const
    {
        if(not contains(info.attributes, "to"))
        {
            MIGRAPHX_THROW("PARSE_CAST: missing to type attribute!");
        }

        const int to_type        = parser.parse_value(info.attributes.at("to")).at<int>();
        const shape::type_t type = get_type(to_type);
        if(type == shape::fp8e8m0fnu_type)
        {
            std::string round_mode = "up";
            if(contains(info.attributes, "round_mode"))
                round_mode = info.attributes.at("round_mode").s();
            bool saturate = true;
            if(contains(info.attributes, "saturate"))
                saturate = parser.parse_value(info.attributes.at("saturate")).at<int>() != 0;
            return add_cast_to_e8m0(info, args.front(), round_mode, saturate);
        }
        return info.add_instruction(make_op("convert", {{"target_type", type}}), args);
    }
};

} // namespace onnx
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
