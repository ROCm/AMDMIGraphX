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
#ifndef MIGRAPHX_GUARD_KERNELS_NONMAXSUPPRESSION_HPP
#define MIGRAPHX_GUARD_KERNELS_NONMAXSUPPRESSION_HPP

#include <migraphx/kernels/algorithm.hpp>
#include <migraphx/kernels/array.hpp>
#include <migraphx/kernels/bit.hpp>
#include <migraphx/kernels/index.hpp>
#include <migraphx/kernels/math.hpp>
#include <migraphx/kernels/ops.hpp>
#include <migraphx/kernels/scan.hpp>
#include <migraphx/kernels/sort.hpp>
#include <migraphx/kernels/tensor_view.hpp>
#include <migraphx/kernels/types.hpp>
#include <migraphx/kernels/slice.hpp>
#include <migraphx/kernels/type_traits.hpp>

namespace migraphx {

// Decode a single box into (xmin, ymin, xmax, ymax) corners.
// Normalize such that [x1, y1] is the bottom left corner.
template <bool CenterPointBox, class Box>
__device__ inline array<typename Box::type, 4> nms_normalize_box(const Box box)
{
    if constexpr(CenterPointBox)
    {
        const auto xc = box[0];
        const auto yc = box[1];
        const auto hw = box[2] * 0.5f;
        const auto hh = box[3] * 0.5f;
        return {xc - hw, yc - hh, xc + hw, yc + hh};
    }
    else
    {
        // ONNX layout: [y1, x1, y2, x2]; corners may be in either order.
        const auto y1   = box[0];
        const auto x1   = box[1];
        const auto y2   = box[2];
        const auto x2   = box[3];
        const auto xmin = min(x1, x2);
        const auto xmax = max(x1, x2);
        const auto ymin = min(y1, y2);
        const auto ymax = max(y1, y2);
        return {xmin, ymin, xmax, ymax};
    }
}

template <class Box, class Threshold>
__device__ inline bool nms_iou_over_threshold(const Box a, const Box b, const Threshold threshold)
{
    const auto left   = max(a[0], b[0]);
    const auto right  = min(a[2], b[2]);
    const auto top    = max(a[1], b[1]);
    const auto bottom = min(a[3], b[3]);
    const auto w      = max(right - left, 0.f);
    const auto h      = max(bottom - top, 0.f);
    const auto inter  = w * h;
    const auto area_a = max(a[2] - a[0], 0.f) * max(a[3] - a[1], 0.f);
    if(area_a <= 0.f)
        return false;
    const auto area_b = max(b[2] - b[0], 0.f) * max(b[3] - b[1], 0.f);
    if(area_b <= 0.f)
        return false;
    const auto un = area_a + area_b - inter;
    if(un <= 0.f)
        return false;
    return (inter / un) > threshold;
}

constexpr index_int nms_mask_bits = sizeof(uint32_t) * 8;

constexpr index_int nms_mask_col_blocks(index_int size)
{
    return size / nms_mask_bits + static_cast<index_int>(size % nms_mask_bits != 0);
}

// Higher score wins, with lower original box index breaking ties.
// Matches ORT CPU EP behavior.
template <class Scores, class Indices>
__device__ inline bool
nms_sorted_compare(const Scores& scores, const Indices& indices, index_int i, index_int j)
{
    const auto si = scores[i];
    const auto sj = scores[j];
    if(sj > si)
        return true;
    if(si > sj)
        return false;
    return indices[j] < indices[i];
}

// Swap values in scores, indices, and boxes at the given indices.
template <class Scores, class Indices, class Boxes>
__device__ inline void
nms_sorted_swap(Scores& scores, Indices& indices, Boxes& boxes, index_int i, index_int j)
{
    swap(scores[i], scores[j]);
    swap(indices[i], indices[j]);
    for(index_int k = 0; k < 4; ++k)
        swap(boxes[make_array(0, i, k)], boxes[make_array(0, j, k)]);
}

// One block per (batch_idx, class_idx). Initializes the per-block slice of
// sorted_* in place (padding past NumBoxes with score-sentinels) and bitonic
// sorts the three global arrays in lockstep by descending score.
// boxes_tv:       dims([NumBatches, NumBoxes, 4])
// scores_tv:      dims([NumBatches, NumClasses, NumBoxes])
// sorted_scores:  out, dims([B, C, AlignedNumBoxes])
// sorted_boxes:   out, dims([B, C, AlignedNumBoxes, 4])
// sorted_indices: out, dims([B, C, AlignedNumBoxes])
template <bool CenterPointBox,
          index_int NumBatches,
          index_int NumClasses,
          index_int NumBoxes,
          index_int AlignedNumBoxes,
          class Boxes,
          class Scores,
          class SortedScores,
          class SortedBoxes,
          class SortedIndices>
__device__ void nonmaxsuppression_sort(const Boxes boxes_tv,
                                       const Scores scores_tv,
                                       SortedScores sorted_scores,
                                       SortedBoxes sorted_boxes,
                                       SortedIndices sorted_indices)
{
    static_assert(NumBatches > 0);
    static_assert(NumClasses > 0);
    static_assert(NumBoxes > 1);
    static_assert(AlignedNumBoxes > 1);

    auto idx                 = make_index();
    const index_int block_id = idx.group;
    const int batch_idx      = block_id / NumClasses;
    const int class_idx      = block_id % NumClasses;

    // numpy indexing: scores[batch_idx, class_idx, :]
    const auto my_scores =
        slice_tensor(scores_tv, array<index_int, 3>{batch_idx, class_idx, 0}, slice_axes<2>());

    // TODO: make version that uses block shared memory if the data will fit
    slice_schedule<per_block>(idx, slice_axes<1>())(
        sorted_scores, sorted_indices)([&](auto my_sorted_scores, auto my_sorted_indices) {
        slice_schedule<per_block>(idx, slice_axes<1, 2>())(sorted_boxes)([&](auto my_sorted_boxes) {
            // Initialize sorted_* in place. Pad past NumBoxes with sentinels.
            idx.local_stride(AlignedNumBoxes, [&](auto i) {
                if(i < NumBoxes)
                {
                    const auto box      = nms_normalize_box<CenterPointBox>(slice_tensor(
                        boxes_tv, array<index_int, 3>{batch_idx, i, 0}, slice_axes<2>()));
                    my_sorted_scores[i] = my_scores[i];
                    for(index_int k = 0; k < 4; ++k)
                        my_sorted_boxes[array<index_int, 3>{0, i, k}] = box[k];
                    my_sorted_indices[i] = i;
                }
                else
                {
                    using scores_type   = typename SortedScores::type;
                    using boxes_type    = typename SortedBoxes::type;
                    using indices_type  = typename SortedIndices::type;
                    my_sorted_scores[i] = numeric_lowest<scores_type>();
                    for(index_int k = 0; k < 4; ++k)
                        my_sorted_boxes[array<index_int, 3>{0, i, k}] = boxes_type{0};
                    my_sorted_indices[i] = numeric_max<indices_type>();
                }
            });
            __syncthreads();

            // Sort by (score DESC, original-index ASC) -- matches ORT's tie-break.
            // Uses the by-index variant so we can swap all 4 box lanes per pair.
            auto cmp = [&](index_int i, index_int j) {
                return nms_sorted_compare(my_sorted_scores, my_sorted_indices, i, j);
            };
            auto swp = [&](index_int i, index_int j) {
                nms_sorted_swap(my_sorted_scores, my_sorted_indices, my_sorted_boxes, i, j);
            };
            // NOLINTNEXTLINE(clang-diagnostic-error)
            bitonic_sort{cmp}.template block_sort_by_index<AlignedNumBoxes>(idx, swp);
        });
    });
}

// Same as above with the score threshold as an input. With a threshold above
// zero only the boxes that reach it are copied, to the front in any order, and
// only those are sorted. The filter drops the other boxes, so they only get a
// sentinel score.
// score_thr_p:    dims([1])
template <bool CenterPointBox,
          index_int NumBatches,
          index_int NumClasses,
          index_int NumBoxes,
          index_int AlignedNumBoxes,
          class Boxes,
          class Scores,
          class ScoreThr,
          class SortedScores,
          class SortedBoxes,
          class SortedIndices>
__device__ void nonmaxsuppression_sort(const Boxes boxes_tv,
                                       const Scores scores_tv,
                                       const ScoreThr score_thr_p,
                                       SortedScores sorted_scores,
                                       SortedBoxes sorted_boxes,
                                       SortedIndices sorted_indices)
{
    static_assert(NumBatches > 0);
    static_assert(NumClasses > 0);
    static_assert(NumBoxes > 1);
    static_assert(AlignedNumBoxes > 1);

    auto idx                 = make_index();
    const index_int block_id = idx.group;
    const int batch_idx      = block_id / NumClasses;
    const int class_idx      = block_id % NumClasses;
    const float score_thr    = score_thr_p[0];
    const index_int nlocal   = idx.nlocal();

    // numpy indexing: scores[batch_idx, class_idx, :]
    const auto my_scores =
        slice_tensor(scores_tv, array<index_int, 3>{batch_idx, class_idx, 0}, slice_axes<2>());

    slice_schedule<per_block>(idx, slice_axes<1>())(
        sorted_scores, sorted_indices)([&](auto my_sorted_scores, auto my_sorted_indices) {
        slice_schedule<per_block>(idx, slice_axes<1, 2>())(sorted_boxes)([&](auto my_sorted_boxes) {
            // Copy box i to position pos of sorted_*
            auto copy_box = [&](index_int pos, index_int i) {
                const auto box = nms_normalize_box<CenterPointBox>(
                    slice_tensor(boxes_tv, array<index_int, 3>{batch_idx, i, 0}, slice_axes<2>()));
                my_sorted_scores[pos] = my_scores[i];
                for(index_int k = 0; k < 4; ++k)
                    my_sorted_boxes[array<index_int, 3>{0, pos, k}] = box[k];
                my_sorted_indices[pos] = i;
            };
            // Initialize sorted_* in place.
            index_int count = NumBoxes;
            // Match the filter: only filter by score when score_threshold > 0.
            if(score_thr > 0.f)
            {
                // Each thread counts its boxes that reach the threshold. The prefix sum of
                // the counts gives the thread its positions.
                index_int my_count = 0;
                idx.local_stride(NumBoxes, [&](auto i) {
                    if(my_scores[i] >= score_thr)
                        my_count++;
                });
                index_int pos = 0;
                count         = block_scan(
                    idx,
                    op::sum{},
                    0,
                    nlocal,
                    [&](auto) -> index_int { return my_count; },
                    [&](auto, auto value) { pos = value - my_count; });
                idx.local_stride(NumBoxes, [&](auto i) {
                    if(my_scores[i] >= score_thr)
                        copy_box(pos++, i);
                });
            }
            else
            {
                idx.local_stride(NumBoxes, [&](auto i) { copy_box(i, i); });
            }
            // Pad the positions that are sorted with sentinels. The positions after them only
            // need the score.
            const index_int sort_size = bit_ceil(count);
            idx.local_stride(AlignedNumBoxes - count, [&](auto i) {
                using scores_type     = typename SortedScores::type;
                using boxes_type      = typename SortedBoxes::type;
                using indices_type    = typename SortedIndices::type;
                const index_int pos   = count + i;
                my_sorted_scores[pos] = numeric_lowest<scores_type>();
                if(pos >= sort_size)
                    return;
                for(index_int k = 0; k < 4; ++k)
                    my_sorted_boxes[array<index_int, 3>{0, pos, k}] = boxes_type{0};
                my_sorted_indices[pos] = numeric_max<indices_type>();
            });
            __syncthreads();

            // Sort by (score DESC, original-index ASC) -- matches ORT's tie-break.
            auto cmp = [&](index_int i, index_int j) {
                return nms_sorted_compare(my_sorted_scores, my_sorted_indices, i, j);
            };
            auto swp = [&](index_int i, index_int j) {
                nms_sorted_swap(my_sorted_scores, my_sorted_indices, my_sorted_boxes, i, j);
            };
            // With a single block the sort of all the boxes is called with a constant size,
            // which is slightly faster. With several blocks it is slower than the runtime size.
            if(sort_size < AlignedNumBoxes or NumBatches * NumClasses > 1)
                bitonic_sort{cmp}.block_sort_by_index(idx, sort_size, swp);
            else
                bitonic_sort{cmp}.block_sort_by_index(idx, AlignedNumBoxes, swp);
        });
    });
}

template <class Box>
__device__ inline auto load_box(Box sorted_boxes, index_int i)
{
    return make_array(sorted_boxes[make_array(0, i, 0)],
                      sorted_boxes[make_array(0, i, 1)],
                      sorted_boxes[make_array(0, i, 2)],
                      sorted_boxes[make_array(0, i, 3)]);
}

// Several threads can set bits of one word in shared memory at the same time, so the words are
// read and updated atomically.
__device__ inline uint32_t nms_load_bits(const uint32_t& word)
{
    return __scoped_atomic_load_n(&word, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
}

__device__ inline void nms_set_bits(uint32_t& word, uint32_t bits)
{
    __scoped_atomic_fetch_or(&word, bits, __ATOMIC_RELAXED, __MEMORY_SCOPE_WRKGRP);
}

// Index of the sorted box at or after `start` that is not removed and comes after `n` such
// boxes, or NumBoxes when there is no such box. The unused bits of the last word have to be set.
template <index_int NumBoxes, class Removed>
__device__ inline index_int nms_find_kept(const Removed& removed, index_int start, index_int n)
{
    constexpr index_int col_blocks = nms_mask_col_blocks(NumBoxes);
    MIGRAPHX_ASSERT(start < NumBoxes);
    index_int col_block = start / nms_mask_bits;
    // Skip the boxes before `start` in its word
    uint32_t kept = ~nms_load_bits(removed[col_block]) & (~uint32_t{0} << (start % nms_mask_bits));
    while(popcount(kept) <= n)
    {
        n -= popcount(kept);
        ++col_block;
        if(col_block == col_blocks)
            return NumBoxes;
        kept = ~nms_load_bits(removed[col_block]);
    }
    // Clearing the lowest set bit skips a box
    for(; n > 0; --n)
        kept &= kept - 1;
    return col_block * nms_mask_bits + countr_zero(kept);
}

// Number of boxes that the greedy filter resolves at a time
constexpr index_int nms_tile_size = nms_mask_bits;

// The next boxes that are not removed. They are kept in shared memory.
template <class T>
struct nms_tile
{
    // Position of the box in the sorted boxes, or the number of boxes when there is no box
    uninitialized_buffer<index_int, nms_tile_size> indices;
    uninitialized_buffer<array<T, 4>, nms_tile_size> boxes;
    // Bit k is set when box k of the tile comes after the box and overlaps it
    uninitialized_buffer<uint32_t, nms_tile_size> overlaps;
};

// Fill the tile with the first boxes from `start` on that are not removed.
template <index_int NumBoxes, class SortedBoxes, class Removed, class Tile>
__device__ void nms_fill_tile(const index idx,
                              const SortedBoxes sorted_boxes,
                              const Removed& removed,
                              Tile& tile,
                              const index_int start)
{
    idx.local_stride(nms_tile_size, [&](auto k) {
        const index_int i = nms_find_kept<NumBoxes>(removed, start, k);
        if(i < NumBoxes)
            tile.boxes[k] = load_box(sorted_boxes, i);
        tile.indices[k]  = i;
        tile.overlaps[k] = 0;
    });
}

// Set the overlaps between the boxes of the tile.
template <index_int NumBoxes, class Tile>
__device__ void nms_find_tile_overlaps(const index idx, Tile& tile, const float iou_threshold)
{
    idx.local_stride(nms_tile_size * nms_tile_size, [&](auto pair) {
        const index_int k     = pair / nms_tile_size;
        const index_int later = pair % nms_tile_size;
        if(later <= k or tile.indices[later] == NumBoxes)
            return;
        if(nms_iou_over_threshold(tile.boxes[k], tile.boxes[later], iou_threshold))
            nms_set_bits(tile.overlaps[k], uint32_t{1} << later);
    });
}

// Remove the boxes from `start` on that overlap one of the selected boxes of the tile. A box
// that is removed already is skipped. With more threads than boxes, the selected boxes are split
// into groups, so that several threads compare one box.
template <index_int NumBoxes, class SortedBoxes, class Removed, class Tile>
__device__ void nms_remove_overlaps(const index idx,
                                    const SortedBoxes sorted_boxes,
                                    Removed& removed,
                                    const Tile& tile,
                                    const uint32_t selected,
                                    const index_int start,
                                    const float iou_threshold)
{
    const index_int num_boxes = NumBoxes - start;
    const index_int nlocal    = idx.nlocal();
    // The number of groups is a power of two, and this is its exponent
    index_int groups_log2 = 0;
    while((nms_tile_size >> groups_log2) > 1 and (num_boxes << (groups_log2 + 1)) <= nlocal)
        ++groups_log2;
    const index_int group_size = nms_tile_size >> groups_log2;
    const uint32_t group_bits  = ~uint32_t{0} >> (nms_mask_bits - group_size);
    idx.local_stride(num_boxes << groups_log2, [&](auto item) {
        const index_int j     = start + (item >> groups_log2);
        const index_int group = item & ((index_int{1} << groups_log2) - 1);
        const uint32_t bit    = uint32_t{1} << (j % nms_mask_bits);
        auto& word            = removed[j / nms_mask_bits];
        if((nms_load_bits(word) & bit) != 0)
            return;
        const auto box = load_box(sorted_boxes, j);
        // Clearing the lowest set bit goes to the next selected box
        for(uint32_t rest = selected & (group_bits << (group * group_size)); rest != 0;
            rest &= rest - 1)
        {
            if(nms_iou_over_threshold(tile.boxes[countr_zero(rest)], box, iou_threshold))
            {
                nms_set_bits(word, bit);
                break;
            }
        }
    });
}

// Greedy filter that writes selections into a per-batch per-class region of
// output, reading scores, boxes and original-box indices from the sorted_* views.
// `sorted_boxes`: per-block 3D view, dims([1, >=NumBoxes, 4])
// The boxes are resolved a tile at a time. The overlaps between the boxes of the tile give the
// selected boxes of the tile, and then the boxes after the tile are compared with them. So a box
// after the tile is only compared with selected boxes, and the threads synchronize three times
// per tile.
template <index_int NumBoxes,
          index_int NumClasses,
          class SortedScores,
          class SortedBoxes,
          class SortedIndices,
          class Output,
          class Counts>
__device__ void nms_filter_per_block(const index idx,
                                     const SortedScores sorted_scores,
                                     const SortedBoxes sorted_boxes,
                                     const SortedIndices sorted_indices,
                                     const int max_output,
                                     const float iou_threshold,
                                     const float score_thr,
                                     Output block_output,
                                     Counts bc_counts)
{
    static_assert(NumBoxes > 1);
    const index_int block_id       = idx.group;
    const int batch_idx            = block_id / NumClasses;
    const int class_idx            = block_id % NumClasses;
    constexpr index_int col_blocks = nms_mask_col_blocks(NumBoxes);
    __shared__ uninitialized_buffer<uint32_t, col_blocks> removed;
    __shared__ nms_tile<typename SortedBoxes::type> tile;
    // Match the ref op: only filter by score when score_threshold > 0.
    const bool do_score_filter = score_thr > 0.f;
    idx.local_stride(col_blocks, [&](auto col_block) {
        const index_int col_start = col_block * nms_mask_bits;
        uint32_t word             = 0;
        for(index_int bit = 0; bit < nms_mask_bits; ++bit)
        {
            const index_int i = col_start + bit;
            if(i >= NumBoxes or (do_score_filter and sorted_scores[i] < score_thr))
                word |= uint32_t{1} << bit;
        }
        removed[col_block] = word;
    });

    const index_int max_selected = max_output;
    index_int num_selected       = 0;
    index_int start              = 0;
    while(start < NumBoxes and num_selected < max_selected)
    {
        __syncthreads();
        nms_fill_tile<NumBoxes>(idx, sorted_boxes, removed, tile, start);
        __syncthreads();
        nms_find_tile_overlaps<NumBoxes>(idx, tile, iou_threshold);
        __syncthreads();
        // sequential greedy filter in the tile, which every thread does to get the same result
        uint32_t selected   = 0;
        uint32_t overlapped = 0;
        for(index_int k = 0; k < nms_tile_size; ++k)
        {
            const index_int i = tile.indices[k];
            if(i == NumBoxes or num_selected == max_selected)
                break;
            const uint32_t bit = uint32_t{1} << k;
            if((overlapped & bit) != 0)
                continue;
            if(idx.local == 0)
            {
                // copy over box on thread 0
                array<typename Output::type, 3> tmp = {batch_idx, class_idx, sorted_indices[i]};
                auto output_iter = block_output.begin_at(array<index_int, 3>{0, num_selected, 0});
                copy(tmp.begin(), tmp.end(), output_iter);
            }
            selected |= bit;
            overlapped |= tile.overlaps[k];
            ++num_selected;
        }
        // Without a last box in the tile there are no boxes left
        start = min(tile.indices[nms_tile_size - 1] + 1, NumBoxes);
        if(start < NumBoxes and num_selected < max_selected)
            nms_remove_overlaps<NumBoxes>(
                idx, sorted_boxes, removed, tile, selected, start, iou_threshold);
    }

    if(idx.local == 0)
        bc_counts[block_id] = num_selected;
}

// TODO: Merge the nonmaxsuppression_sort and nonmaxsuppression_filter kernels by relaxing
// the AlignedNumBoxes restriction for the sort.
// Per-block filter driver: one block per (batch_idx, class_idx). Slices the
// global sorted_* arrays and passes the views to the greedy filter helper.
// Box coordinates are assumed to already be in corner form.
template <index_int NumBatches,
          index_int NumClasses,
          index_int NumBoxes,
          index_int AlignedNumBoxes,
          class SortedScores,
          class SortedBoxes,
          class SortedIndices,
          class MaxOut,
          class IouThr,
          class ScoreThr,
          class Output,
          class Counts>
__device__ void nonmaxsuppression_filter(const SortedScores sorted_scores,
                                         const SortedBoxes sorted_boxes,
                                         const SortedIndices sorted_indices,
                                         const MaxOut max_out_p,
                                         const IouThr iou_thr_p,
                                         const ScoreThr score_thr_p,
                                         Output output,
                                         Counts bc_counts)
{
    static_assert(NumBatches > 0);
    static_assert(NumClasses > 0);
    static_assert(NumBoxes > 1);

    auto idx = make_index();
    // Read scalar tensor inputs
    const int max_output_boxes_per_class = max_out_p[0];
    const float iou_thr_val              = iou_thr_p[0];
    const float score_thr_val            = score_thr_p[0];

    slice_schedule<per_block>(idx, slice_axes<1>())(sorted_scores, sorted_indices)(
        [&](auto my_sorted_scores, auto my_sorted_indices) {
            slice_schedule<per_block>(idx, slice_axes<1, 2>())(sorted_boxes, output)(
                [&](auto my_sorted_boxes, auto my_output) {
                    nms_filter_per_block<NumBoxes, NumClasses>(idx,
                                                               my_sorted_scores,
                                                               my_sorted_boxes,
                                                               my_sorted_indices,
                                                               max_output_boxes_per_class,
                                                               iou_thr_val,
                                                               score_thr_val,
                                                               my_output,
                                                               bc_counts);
                });
        });
}

// Move batch/class box index entries to the beginning of the output buffer. Runs with 1 block.
// `bc_counts`: Number of selected boxes per batch per class. (read-only)
// `indices`: Box indices, kernel packs selected boxes in-place to the beginning
// of the buffer in (batch, class) iteration order.
// `num_selected`: Total number of selected boxes.
template <index_int NumBatchClass,
          index_int NumBoxes,
          class Counts,
          class Idx,
          class Num,
          class Out>
__device__ void
nonmaxsuppression_compact(const Counts bc_counts, const Idx indices, Out output, Num num_selected)
{
    static_assert(NumBatchClass > 0);
    static_assert(NumBoxes > 1);
    // TODO: get a better bound on this
    static_assert(NumBatchClass <= 8192,
                  "nms_compact: NumBatchClass exceeds the LDS budget for offsets[]");

    auto idx = make_index();
    __shared__ uninitialized_buffer<index_int, NumBatchClass> offsets;
    // Exclusive prefix sum on bc_counts to get offsets
    // TODO: there's probably a better way to get the exclusive prefix sum rather than doing the
    // minus each time.
    block_scan(
        idx,
        op::sum{},
        0,
        NumBatchClass,
        [&](auto i) -> int32_t { return bc_counts[i]; },
        [&](auto i, auto inclusive_value) { offsets[i] = inclusive_value - bc_counts[i]; });
    __syncthreads();

    // Get num_selected_boxes from last value of exclusive scan and add last bc_counts value.
    if(idx.local == 0)
    {
        num_selected[0] = offsets[NumBatchClass - 1] + bc_counts[NumBatchClass - 1];
    }

    // rearrange index values to make the output packed.
    // TODO: this could be done in-place to save memory.
    constexpr index_int index_size  = 3;
    constexpr index_int max_entries = NumBatchClass * NumBoxes;
    idx.local_stride(max_entries, [&](auto i) {
        const index_int batch_class_idx = i / NumBoxes;
        const index_int box_idx         = i % NumBoxes;
        if(box_idx < bc_counts[batch_class_idx])
        {
            for(index_int k = 0; k < 3; ++k)
            {
                output[(offsets[batch_class_idx] + box_idx) * index_size + k] =
                    indices[(batch_class_idx * NumBoxes + box_idx) * index_size + k];
            }
        }
    });
}

} // namespace migraphx

#endif // MIGRAPHX_GUARD_KERNELS_NONMAXSUPPRESSION_HPP
