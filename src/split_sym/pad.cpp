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
#include <migraphx/split_sym/analyzer.hpp>
#include <migraphx/float_equal.hpp>
#include <migraphx/op/pad.hpp>
#include <algorithm>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace split_sym {
namespace {

// A pad with a pads input takes its pads at run time; the pads attribute gives them for the
// values of the symbols, so freezing makes a pad with integer pads, which needs no pads input.
struct analyze_pad : analyzer<analyze_pad>
{
    bool matches(const operation& op) const { return op.name() == "pad"; }

    symbolic_op_info analyze(instruction_ref ins) const
    {
        if(ins->inputs().size() != 2)
            return symbolic_op_info{ins};
        auto pad  = any_cast<op::pad>(ins->get_operator());
        auto ndim = ins->inputs().front()->get_shape().ndim();
        // The input is padded to the specialized extent of its symbolic axes. That only adds the
        // pad itself to an axis padded at its end with the value the input is padded with.
        auto input_rule = [&, ndim](std::size_t, std::size_t axis) {
            bool begin = pad.pads[axis] != int_like{0};
            bool end   = pad.pads[axis + ndim] != int_like{0};
            if(not begin and not end)
                return parallel_axis();
            if(not begin and pad.mode == op::pad::constant_pad and float_equal(pad.value, 0.0f))
                return padded_axis(fill_kind::zero, false);
            return axis_desc{};
        };
        auto result = analyze_axes(
            ins, std::vector<std::size_t>{1}, [](std::size_t) { return true; }, input_rule);
        result.freezer = freeze;
        return result;
    }

    static instruction_ref freeze(module& m,
                                  instruction_ref source,
                                  const std::vector<instruction_ref>& args,
                                  const std::unordered_map<sym::expr, std::size_t>& values)
    {
        auto pad = any_cast<op::pad>(source->get_operator());
        std::transform(pad.pads.begin(), pad.pads.end(), pad.pads.begin(), [&](const auto& x) {
            return visit(
                [&](const auto& v) -> int_like {
                    if constexpr(std::is_same<std::decay_t<decltype(v)>, sym::expr>{})
                        return v.eval_uint(values);
                    else
                        return v;
                },
                x);
        });
        return m.add_instruction(pad, args.front());
    }
};

} // namespace
} // namespace split_sym
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
