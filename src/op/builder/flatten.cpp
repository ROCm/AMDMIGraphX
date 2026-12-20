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

#include <migraphx/op/builder/op_builder.hpp>
#include <migraphx/op/builder/insert.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/runtime_shape.hpp>
#include <migraphx/symbolic_shape_helpers.hpp>
#include <numeric>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace op {
namespace builder {

struct flatten : op_builder<flatten>
{
    int64_t axis = 1;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.axis, "axis"));
    }

    std::vector<instruction_ref>
    insert(module& m, instruction_ref ins, const std::vector<instruction_ref>& args) const
    {
        const auto& s = args.at(0)->get_shape();
        int64_t rank  = s.ndim();
        auto n_axis   = axis < 0 ? axis + rank : axis;
        if(n_axis < 0 or n_axis > rank)
            MIGRAPHX_THROW("flatten op-builder: axis " + std::to_string(axis) +
                           " is out of range for rank " + std::to_string(rank));

        auto add_flatten_op = [&]() -> std::vector<instruction_ref> {
            return {m.insert_instruction(ins, make_op("flatten", {{"axis", n_axis}}), args)};
        };

        if(not s.dynamic())
        {
            // A reshape dim of 0 copies the input dimension, so it cannot describe an empty one
            if(s.elements() == 0)
                return add_flatten_op();
            const auto& lens          = s.lens();
            std::vector<int64_t> dims = {
                std::accumulate(
                    lens.begin(), lens.begin() + n_axis, int64_t{1}, std::multiplies<>{}),
                std::accumulate(
                    lens.begin() + n_axis, lens.end(), int64_t{1}, std::multiplies<>{})};
            return {m.insert_instruction(ins, make_op("reshape", {{"dims", dims}}), args)};
        }

        // A range-based dynamic shape has no expressions to compute the output from
        if(not s.symbolic())
            return add_flatten_op();

        auto dims                        = s.sym_dims();
        std::vector<sym::expr> out_exprs = {
            std::accumulate(dims.begin(), dims.begin() + n_axis, sym::lit(1), std::multiplies<>{}),
            std::accumulate(dims.begin() + n_axis, dims.end(), sym::lit(1), std::multiplies<>{})};
        auto sources = find_expression_sources(m, args, out_exprs);
        if(sources.has_value())
        {
            std::vector<shape::dynamic_dimension> out_dims = {{out_exprs[0]}, {out_exprs[1]}};
            auto result = try_insert_runtime_reshape(m, ins, args.at(0), out_dims, *sources);
            if(result.has_value())
                return {*result};
        }
        // No instruction gives the variables of the output dimensions, so keep the operator
        return add_flatten_op();
    }
};

} // namespace builder
} // namespace op
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
