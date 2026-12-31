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
#include <migraphx/make_op.hpp>
#include <migraphx/op/builder/insert.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/runtime_shape.hpp>
#include <migraphx/symbolic_shape_helpers.hpp>
#include <numeric>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace op {
namespace builder {

struct tile : op_builder<tile>
{
    std::vector<std::int64_t> repeats;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.repeats, "repeats"));
    }

    // Tiles one axis of a symbolic input:
    // {.., l, ..} -> {.., 1, l, ..} -> {.., r, l, ..} -> {.., r * l, ..}
    instruction_ref tile_symbolic_axis(module& m,
                                       instruction_ref input,
                                       std::size_t axis,
                                       const std::vector<instruction_ref>& sources) const
    {
        const std::size_t repeat = repeats[axis];
        auto tile_dims           = input->get_shape().dyn_dims();
        auto bcast_dims          = tile_dims;
        bcast_dims.insert(bcast_dims.begin() + axis, shape::dynamic_dimension{sym::lit(repeat)});
        tile_dims[axis] = tile_dims[axis] * repeat;
        // The unsqueezed input broadcasts with {1, .., r, .., 1} to bcast_dims
        std::vector<std::int64_t> bcast_lens(bcast_dims.size(), 1);
        bcast_lens[axis] = repeats[axis];

        auto unsq = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {axis}}}), input);
        auto dims =
            m.add_literal(literal{shape{shape::int64_type, {bcast_lens.size()}}, bcast_lens});
        auto bcast = m.add_instruction(
            migraphx::make_op("broadcast_with_dims", {{"out_dyn_dims", to_value(bcast_dims)}}),
            unsq,
            dims);
        auto result = try_add_runtime_reshape(m, bcast, tile_dims, sources);
        if(result.has_value())
            return *result;
        MIGRAPHX_THROW("tile op-builder: no instruction gives the variables of the input "
                       "dimensions");
    }

    std::vector<instruction_ref>
    insert(module& m, instruction_ref /*ins*/, const std::vector<instruction_ref>& args) const
    {
        const auto& input_shape = args[0]->get_shape();

        if(repeats.size() != input_shape.ndim())
        {
            MIGRAPHX_THROW("tile op-builder: repeats size mismatch with input shape");
        }

        if(input_shape.dynamic())
        {
            if(not input_shape.symbolic())
                MIGRAPHX_THROW("tile op-builder: a dynamic input needs symbolic dimensions");
            std::vector<sym::expr> tile_exprs(repeats.size());
            std::transform(
                repeats.begin(),
                repeats.end(),
                input_shape.dyn_dims().begin(),
                tile_exprs.begin(),
                [](std::size_t repeat, const auto& dim) { return (dim * repeat).sym_expr; });
            auto sources = find_expression_sources(m, {args[0]}, tile_exprs);
            if(not sources.has_value())
                MIGRAPHX_THROW("tile op-builder: no instruction gives the variables of the input "
                               "dimensions");
            const auto& shape_sources = *sources;
            // One axis at a time, so the broadcast has one dimension more than the input
            auto axes = range(repeats.size());
            return {std::accumulate(
                axes.begin(), axes.end(), args[0], [&](instruction_ref result, auto axis) {
                    if(repeats[axis] == 1)
                        return result;
                    return tile_symbolic_axis(m, result, axis, shape_sources);
                })};
        }

        const auto& input_lens = input_shape.lens();

        /*
        input_lens:           {l0, l1, l2, ..., lN-1} - size: N
        repeats:              {r0, r1, r2, ..., rN-1} - size: N
        after unsqueeze:      {1, l0, 1, l1, 1, l2, ..., 1, lN-1}; - size: 2*N; putting 1 before
        each dimension after multibroadcast: {r0, l0, r1, l1, r2, l2, ..., rN-1, lN-1}; - size: 2*N;
        putting r_i before each dimension after reshape:        {r0*l0, r1*l1, r2*l2, ...,
        rN-1*lN-1}; - size: N again; multiplying each pair of dimensions
        */

        std::vector<int64_t> unsq_axes(input_lens.size());
        std::iota(unsq_axes.begin(), unsq_axes.end(), 0);
        std::transform(
            unsq_axes.begin(), unsq_axes.end(), unsq_axes.begin(), [](auto x) { return 2 * x; });

        auto unsq =
            m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", unsq_axes}}), args[0]);

        std::vector<std::size_t> bcast_shape_lens = unsq->get_shape().lens();
        std::for_each(unsq_axes.begin(), unsq_axes.end(), [&](int64_t axis_idx) {
            bcast_shape_lens[axis_idx] = repeats[axis_idx / 2];
        });
        migraphx::shape bcast_shape{input_shape.type(), bcast_shape_lens};

        auto mbcast = m.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", bcast_shape.lens()}}), unsq);

        std::vector<std::size_t> reshape_dims(bcast_shape_lens.size() / 2);
        for(size_t i = 0; i < reshape_dims.size(); i++)
        {
            reshape_dims[i] = bcast_shape_lens[i * 2] * bcast_shape_lens[i * 2 + 1];
        }

        return {m.add_instruction(migraphx::make_op("reshape", {{"dims", reshape_dims}}), mbcast)};
    }
};

} // namespace builder
} // namespace op
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
