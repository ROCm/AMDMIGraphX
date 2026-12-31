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
#include <migraphx/rewrite_pooling.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/op/pooling.hpp>
#include <migraphx/op/reshape.hpp>
#include <migraphx/op/reduce_mean.hpp>
#include <migraphx/op/reduce_max.hpp>
#include <migraphx/make_op.hpp>

#include <migraphx/op/lrn.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/program.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

static void replace_with_reduce(module& m, instruction_ref ins)
{
    auto&& s  = ins->inputs().front()->get_shape();
    auto&& op = any_cast<op::pooling>(ins->get_operator());
    auto lens = s.lens();
    std::vector<std::int64_t> axes(lens.size() - 2);
    std::iota(axes.begin(), axes.end(), 2);

    // average pooling
    if(op.mode == op::pooling_mode::average)
    {
        m.replace_instruction(ins, make_op("reduce_mean", {{"axes", axes}}), ins->inputs());
    }
    // max pooling
    else
    {
        m.replace_instruction(ins, make_op("reduce_max", {{"axes", axes}}), ins->inputs());
    }
}

static void lower_lrn_to_pooling(module& m, instruction_ref ins)
{
    auto v = ins->get_operator().to_value();

    float alpha = v.at("alpha").to<float>();
    float beta  = v.at("beta").to<float>();
    float k     = v.at("bias").to<float>();
    int size    = v.at("size").to<int>();

    auto x             = ins->inputs().at(0);
    const auto& xshape = x->get_shape();
    const auto& lens   = xshape.lens();

    if(lens.size() != 4 or size <= 0 or size > lens[1])
    {
        return;
    }

    auto x2 = m.insert_instruction(ins, make_op("mul"), x, x);

    std::vector<int64_t> perm = {0, 2, 3, 1};
    auto transpose1 = m.insert_instruction(ins, make_op("transpose", {{"permutation", perm}}), x2);

    auto transposed_shape       = transpose1->get_shape();
    const auto& transposed_lens = transposed_shape.lens();

    int64_t channel_dim = lens[1];
    std::vector<int64_t> calculated_pads(2);
    calculate_padding(0, calculated_pads, channel_dim, 1, 1, size, true);

    auto avg = m.insert_instruction(
        ins,
        make_op("pooling",
                {{"mode", op::pooling_mode::average},
                 {"lengths", std::vector<int64_t>{1, size}},
                 {"stride", std::vector<int64_t>{1, 1}},
                 {"padding", std::vector<int64_t>{0, calculated_pads[0], 0, calculated_pads[1]}},
                 {"dilations", std::vector<int64_t>{1, 1}},
                 {"count_include_pad", true}}),
        transpose1);

    auto avg_shape       = avg->get_shape();
    const auto& avg_lens = avg_shape.lens();

    if(avg_lens.size() != 4 or avg_lens[3] != transposed_lens[3])
    {
        return;
    }

    std::vector<int64_t> inv_perm = {0, 3, 1, 2};
    auto transpose2 =
        m.insert_instruction(ins, make_op("transpose", {{"permutation", inv_perm}}), avg);

    auto final_shape       = transpose2->get_shape();
    const auto& final_lens = final_shape.lens();

    if(final_lens != lens)
        return;

    auto k_lit = m.add_literal(k);
    auto a_lit = m.add_literal(alpha);
    auto b_lit = m.add_literal(beta);

    auto k_mb = m.insert_instruction(ins, make_op("multibroadcast", {{"out_lens", lens}}), k_lit);
    auto a_mb = m.insert_instruction(ins, make_op("multibroadcast", {{"out_lens", lens}}), a_lit);
    auto b_mb = m.insert_instruction(ins, make_op("multibroadcast", {{"out_lens", lens}}), b_lit);

    auto alpha_avg = m.insert_instruction(ins, make_op("mul"), a_mb, transpose2);
    auto den       = m.insert_instruction(ins, make_op("add"), k_mb, alpha_avg);
    auto denpow    = m.insert_instruction(ins, make_op("pow"), den, b_mb);
    auto y         = m.insert_instruction(ins, make_op("div"), x, denpow);

    m.replace_instruction(ins, y);
}

static void replace_dilations_with_gather_pooling(module& m, instruction_ref ins)
{
    // TODO remove this when MIOpen supports dilated pooling
    auto&& s  = ins->inputs().front()->get_shape();
    auto&& op = any_cast<op::pooling>(ins->get_operator());
    // Ignore N, C axes
    std::vector<size_t> dims = {s.lens().cbegin() + 2, s.lens().cend()};

    bool default_padding =
        std::all_of(op.padding.cbegin(), op.padding.cend(), [](auto i) { return i == 0; });

    // op.padding is either one value per spatial dim (symmetric) or all pre values followed by
    // all post values (2 * ndim, as the ONNX parser produces). Indexing it as the former wrote
    // past `dims` and threw "invalid vector subscript" for padded dilated pooling.
    const auto ndim = dims.size();
    std::vector<size_t> pad_pre(ndim, 0);
    std::vector<size_t> pad_post(ndim, 0);
    if(not default_padding)
    {
        for(size_t idx{0}; idx < ndim; ++idx)
        {
            pad_pre.at(idx)  = op.padding.at(idx);
            pad_post.at(idx) = op.padding.size() == 2 * ndim ? op.padding.at(idx + ndim)
                                                             : op.padding.at(idx);
            dims.at(idx) += pad_pre.at(idx) + pad_post.at(idx);
        }
    }
    std::vector<size_t> kernels   = op.lengths;
    std::vector<size_t> strides   = op.stride;
    std::vector<size_t> dilations = op.dilations;

    std::vector<std::vector<int>> axis_indices;
    axis_indices.resize(dims.size());

    for(auto idx{0}; idx < dims.size(); ++idx)
    {
        // Only consider if iw fits into the window (written to avoid size_t underflow)
        for(size_t stride{0}; stride + dilations.at(idx) * (kernels.at(idx) - 1) < dims.at(idx);
            stride += strides.at(idx))
        {
            for(size_t step{0}; step < kernels.at(idx); ++step)
            {
                axis_indices.at(idx).push_back(stride + dilations.at(idx) * step);
            }
        }
    }

    auto elements = ins->inputs().front();
    if(not default_padding)
    {
        // Pad supports asym, we need to provide both ends
        std::vector<size_t> padding(2 * s.lens().size(), 0);
        // Format will be e.g {N, C, P1, P2, N, C, P1, P2}
        for(size_t idx{0}; idx < ndim; ++idx)
        {
            // Ignore N, C axes
            padding.at(2 + idx)                   = pad_pre.at(idx);
            padding.at(2 + idx + s.lens().size()) = pad_post.at(idx);
        }

        // Neutral element of the pooling: lowest for max, 0 for lpnorm (|0|^p adds nothing).
        // (Padded average pooling never gets here, see rewrite_pooling::apply.)
        float pad_value =
            op.mode == op::pooling_mode::max ? std::numeric_limits<float>::lowest() : 0.0f;
        elements = m.insert_instruction(
            ins, make_op("pad", {{"pads", padding}, {"value", pad_value}}), elements);
    }

    for(auto idx{0}; idx < axis_indices.size(); ++idx)
    {
        migraphx::shape s_indices{migraphx::shape::int32_type, {axis_indices.at(idx).size()}};
        auto indices = m.add_literal(migraphx::literal{s_indices, axis_indices.at(idx)});
        elements     = m.insert_instruction(
            ins, make_op("gather", {{"axis", idx + 2 /*ignore N,C*/}}), elements, indices);
    }

    // Copy the op so lp_order, count_include_pad etc. are kept (rebuilding it from a few fields
    // reset lp_order to 2, so dilated LpPool with p != 2 was wrong).
    auto new_op = op;
    // Ignore padding
    new_op.padding = std::vector<size_t>(kernels.size(), 0);
    // The kernel window elements are places next to each other. E.g. {x1, y1, x2, y2, ...}
    // We need to skip them to not overlap
    new_op.stride = kernels;
    // Ignore dilations
    new_op.dilations = std::vector<size_t>(kernels.size(), 1);
    m.replace_instruction(ins, new_op, elements);
}

void rewrite_pooling::apply(module& m) const
{
    for(auto ins : iterator_for(m))
    {
        if(ins->inputs().empty())
            continue;
        if(rewrite_lrn and ins->name() == "lrn")
        {
            lower_lrn_to_pooling(m, ins);
            continue;
        }
        if(ins->name() != "pooling")
            continue;

        auto&& s                  = ins->inputs().front()->get_shape();
        auto&& op                 = any_cast<op::pooling>(ins->get_operator());
        bool same_kernel_as_shape = std::equal(
            s.lens().cbegin() + 2, s.lens().cend(), op.lengths.cbegin(), op.lengths.cend());
        bool default_strides =
            std::all_of(op.stride.cbegin(), op.stride.cend(), [](auto i) { return i == 1; });
        bool strides_equal_lengths = std::equal(
            op.stride.cbegin(), op.stride.cend(), op.lengths.cbegin(), op.lengths.cend());
        bool default_padding =
            std::all_of(op.padding.cbegin(), op.padding.cend(), [](auto i) { return i == 0; });
        bool default_dilations =
            std::all_of(op.dilations.cbegin(), op.dilations.cend(), [](auto i) { return i == 1; });
        // replace_with_reduce only has reduce_mean / reduce_max, so lpnorm (e.g. GlobalLpPool)
        // became reduce_max. Leave lpnorm to the pooling kernel, which implements it.
        bool reducible_mode = op.mode != op::pooling_mode::lpnorm;
        if(reducible_mode and same_kernel_as_shape and
           (default_strides or strides_equal_lengths) and default_padding and default_dilations)
        {
            replace_with_reduce(m, ins);
        }
        else if(not default_dilations)
        {
            // Dilated AvgPool with padding is not supported
            if(not default_padding and op.mode == op::pooling_mode::average)
            {
                continue;
            }
            // The gather rewrite only builds full windows, so it can't express ceil_mode's
            // trailing partial window; with auto padding op.padding isn't the real padding.
            // The pooling kernel handles both (with dilation).
            if(op.ceil_mode or op.padding_mode != op::padding_mode_t::default_)
            {
                continue;
            }
            auto size =
                std::accumulate(s.lens().cbegin(), s.lens().cend(), 1, std::multiplies<size_t>());
            // Can't handle too much size because of literal size
            if(size > 100000)
            {
                continue;
            }

            replace_dilations_with_gather_pooling(m, ins);
        }
    }
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
