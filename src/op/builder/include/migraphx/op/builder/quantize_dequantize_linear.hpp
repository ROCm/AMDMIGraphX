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

#ifndef MIGRAPHX_GUARD_AMDMIGRAPHX_QUANTIZE_DEQUANTIZE_LINEAR_HPP
#define MIGRAPHX_GUARD_AMDMIGRAPHX_QUANTIZE_DEQUANTIZE_LINEAR_HPP

#include <migraphx/instruction.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/tune_axis.hpp>
#include <migraphx/common.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace op {
namespace builder {

template <typename Builder>
std::vector<instruction_ref>
transform_quantize_dequantize_linear_inputs(Builder& bldr,
                                            const std::string& op_name,
                                            int block_size,
                                            int axis,
                                            std::vector<instruction_ref> args)
{
    const auto x       = args.at(0);
    const auto x_shape = x->get_shape();
    const auto x_rank  = x_shape.ndim();

    instruction_ref y_scale = args.at(1);
    const auto y_scale_lens = y_scale->get_shape().lens();
    const auto y_scale_rank = y_scale_lens.size();

    // With a dynamic x the lengths are not known, so the scale and zero point are broadcast
    // against x itself instead of an out_lens attribute
    const bool x_dynamic = x_shape.dynamic();
    auto broadcast_to_x  = [&](instruction_ref ins) {
        if(x_dynamic)
            return bldr.add_instruction(make_op("multibroadcast"), ins, x);
        return bldr.add_instruction(make_op("multibroadcast", {{"out_lens", x_shape.lens()}}), ins);
    };

    // Per-tensor (per-layer) granularity
    if(y_scale->get_shape().elements() == 1)
    {
        std::transform(args.begin() + 1, args.end(), args.begin() + 1, broadcast_to_x);
    }
    // Per-axis granularity
    else if(y_scale_rank == 1)
    {
        axis = tune_axis(x_rank, axis, op_name);
        // The length of a dynamic axis is only checked when it is fixed
        const auto x_axis =
            x_dynamic ? x_shape.dyn_dims()[axis] : x_shape.to_dynamic().dyn_dims()[axis];
        if(x_axis.is_fixed() and x_axis.get_interval().min != y_scale_lens[0])
        {
            MIGRAPHX_THROW(op_name + ": For per axis granularity the length of y_scale (actual: " +
                           to_string(y_scale_lens[0]) + ") must be equal to size of x on axis " +
                           to_string(axis) + "(actual: " + to_string(x_axis.get_interval().min) +
                           ")");
        }

        std::vector<int64_t> unsqueeze_axes(x_rank);
        std::iota(unsqueeze_axes.begin(), unsqueeze_axes.end(), 0);
        unsqueeze_axes.erase(unsqueeze_axes.begin() + axis);

        std::transform(args.begin() + 1, args.end(), args.begin() + 1, [&](auto ins) {
            auto unsqueezed =
                bldr.add_instruction(make_op("unsqueeze", {{"axes", unsqueeze_axes}}), ins);
            return broadcast_to_x(unsqueezed);
        });
    }
    // Blocked granularity
    else
    {
        if(x_dynamic)
            MIGRAPHX_THROW(op_name + ": block granularity is not supported for a dynamic x");

        axis = tune_axis(x_rank, axis, op_name);

        if(x_rank != y_scale_rank)
        {
            MIGRAPHX_THROW(op_name + ": x(rank: " + to_string(x_rank) +
                           ") and y_scale(rank: " + to_string(y_scale_rank) +
                           ") must be of same rank for block granularity");
        }

        const auto& x_lens = x_shape.lens();
        for(auto i = 0u; i < x_lens.size(); ++i)
        {
            if(x_lens[i] != y_scale_lens[i] and i != axis)
            {
                MIGRAPHX_THROW(op_name + ": x(shape: " + to_string_range(x_lens) +
                               ") and y_scale(shape: " + to_string_range(y_scale_lens) +
                               ") shapes may only differ along provided axis(" + to_string(axis) +
                               ")");
            }
        }

        // Given x shape (D0, ..., Di, ..., Dn), y_scale shape (S0, ... Si, ...Sn) and
        // axis=i, the accepted range is [ceil(Di/Si), ceil(Di/(Si-1))-1]
        const float di = x_lens[axis];
        const float si = y_scale_lens[axis];

        if(si <= 1.0f)
        {
            MIGRAPHX_THROW(op_name + ": y_scale(shape: " + to_string_range(y_scale_lens) +
                           ") must have size > 1 along provided axis(" + to_string(axis) +
                           ") for block granularity");
        }

        const int block_size_min = std::ceil(di / si);
        const int block_size_max = std::ceil(di / (si - 1)) - 1;
        // default block_size if not given is calculated (to support quark generated models):
        if(block_size == 0)
            block_size = block_size_min;
        if(block_size < block_size_min or block_size > block_size_max)
            MIGRAPHX_THROW(op_name + ": Block size(actual: " + to_string(block_size) +
                           ") must be within range [" + to_string(block_size_min) + ", " +
                           to_string(block_size_max) + "]");

        std::transform(args.begin() + 1, args.end(), args.begin() + 1, [&](auto ins) {
            if(block_size == 1)
                return ins;

            ins = bldr.add_instruction(make_op("unsqueeze", {{"axes", {axis + 1}}}), ins);

            auto bc_lens      = ins->get_shape().lens();
            bc_lens[axis + 1] = block_size;
            ins = bldr.add_instruction(make_op("multibroadcast", {{"out_lens", bc_lens}}), ins);

            auto reshape_lens  = x_lens;
            reshape_lens[axis] = ins->get_shape().lens()[axis] * block_size;
            ins = bldr.add_instruction(make_op("reshape", {{"dims", reshape_lens}}), ins);

            // Detect runt block
            if(x_lens[axis] < reshape_lens[axis])
            {
                ins = bldr.add_instruction(
                    make_op("slice", {{"axes", {axis}}, {"starts", {0}}, {"ends", {x_lens[axis]}}}),
                    ins);
            }

            return ins;
        });
    }

    return args;
}

} // namespace builder
} // namespace op
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
