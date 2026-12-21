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
 *
 */
#include <migraphx/bit.hpp>
#include <migraphx/check_shapes.hpp>
#include <migraphx/register_op.hpp>

#include <cstdint>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

// Sort boxes per (batch, class) into per-class sorted_scores / sorted_boxes /
// sorted_indices tensors.
// inputs = {boxes, scores} or {boxes, scores, score_threshold}. Without the
// score threshold all the boxes are sorted.
struct nms_sort
{
    bool center_point_box = false;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.center_point_box, "center_point_box"));
    }

    std::string name() const { return "gpu::nms_sort"; }

    shape compute_shape(const std::vector<shape>& inputs) const
    {
        check_shapes{inputs, *this}.has(2, 3);
        const auto& boxes_s  = inputs.at(0);
        const auto& scores_s = inputs.at(1);
        if(boxes_s.lens().size() != 3 or scores_s.lens().size() != 3)
            MIGRAPHX_THROW("gpu::nms_sort: boxes and scores must be 3-D");
        const auto num_batches = boxes_s.lens()[0];
        const auto num_boxes   = boxes_s.lens()[1];
        const auto num_classes = scores_s.lens()[1];
        const auto aligned_b   = bit_ceil(static_cast<std::uint64_t>(num_boxes));
        shape out_scores_shape{scores_s.type(), {num_batches * num_classes, aligned_b}};
        shape out_boxes_shape{boxes_s.type(), {num_batches * num_classes, aligned_b, 4}};
        shape out_box_index_shape{shape::int32_type, {num_batches * num_classes, aligned_b}};
        return shape{{out_scores_shape, out_boxes_shape, out_box_index_shape}};
    }
};
MIGRAPHX_REGISTER_OP(nms_sort);

// Run the greedy filter on the sorted boxes.
// Produces a tuple of (raw_output, bc_counts).
// num_batches/num_classes/num_boxes are kept as op attributes because these can't be recovered
// from the inputs.
// inputs = {sorted, max_output_boxes_per_class, iou_threshold, score_threshold}
// where `sorted` is the (sorted_scores, sorted_boxes, sorted_box_indices) tuple of nms_sort.
struct nms_filter
{
    std::size_t num_batches = 0;
    std::size_t num_classes = 0;
    std::size_t num_boxes   = 0;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.num_batches, "num_batches"),
                    f(self.num_classes, "num_classes"),
                    f(self.num_boxes, "num_boxes"));
    }

    std::string name() const { return "gpu::nms_filter"; }

    shape compute_shape(const std::vector<shape>& inputs) const
    {
        check_shapes{inputs, *this}.has(4);
        shape output_shape{shape::int64_type, {num_batches * num_classes, num_boxes, 3}};
        shape bc_counts_shape{shape::int32_type, {num_batches * num_classes}};
        return shape{{output_shape, bc_counts_shape}};
    }
};
MIGRAPHX_REGISTER_OP(nms_filter);

// TODO: This should work in-place, saving memory. Need to update IR to handle it.
//  Needs a make_tuple type of operator that reuses the indices input.
// Prefix-scan the per-block counts and compact the selections into
// the final selected_indices. Output as selected_indices and num_selected tuple.
// inputs = {output_bc_counts, output_indices}
struct nms_compact
{
    std::string name() const { return "gpu::nms_compact"; }

    shape compute_shape(const std::vector<shape>& inputs) const
    {
        check_shapes{inputs, *this}.has(2);
        const auto& raw_out_s    = inputs.at(1);
        const auto max_num_boxes = raw_out_s.elements() / std::size_t{3};
        shape selected_indices_shape{shape::int64_type, {max_num_boxes, 3}};
        shape num_selected_shape{shape::int64_type, {1}};
        return shape{{selected_indices_shape, num_selected_shape}};
    }
};
MIGRAPHX_REGISTER_OP(nms_compact);

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
