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
#ifndef MIGRAPHX_GUARD_MIGRAPHX_SHAPE_TRANSFORM_DESCRIPTOR_HPP
#define MIGRAPHX_GUARD_MIGRAPHX_SHAPE_TRANSFORM_DESCRIPTOR_HPP

#include <migraphx/config.hpp>
#include <migraphx/instruction_ref.hpp>
#include <migraphx/optional.hpp>
#include <migraphx/shape.hpp>
#include <cstdint>
#include <iosfwd>
#include <set>
#include <utility>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct operation;
struct module;

// The shape_transform_descriptor class is data structure to simplify shape
// transformations like reshape, transpose, broadcast, etc. This is made up
// of a collection of dimensions which are a collection of subdimensions.
//
// Each subdimension has an axis and a `len`. The `len` is the length of the
// subdimension. The axis represents the axis the dimension originated. It is
// represented as a vector, the first element represents the axis in the
// original dimension and the additional elements are used when such
// dimension is split. The axis is empty when its a broadcasted dimension,
// and a hidden axis can be set if the dimension is associated with a `1`
// dimension in the original shape.
//
// This will first record shape transformations with the `apply` method. This
// will manipulate this data structure to represent how the transformation
// changes the dimensions.
//
// For example, if we start with an initial dimensions as `[x, y, z]` then
// each dimension will have one subdimension that corresponds to each
// original dimension: `[[x:0]], [[y:1]], [[z:2]]`.
//
// When a transpose is applied we would just permutate the dimensions.
//
// When a reshape that would merge dimensions together then the subdimensions
// are copied to the same subdimension. So if we reshape the dimensions as `
// [x*y, z]` then it would become `[[x:0], [y:1]], [[z:2]]`. If the reshape
// splits the dimension then the subdimension is copied to each dimension and
// the axis is updated to maintain the order. So a reshape of `[2, x/2, y,
// z]` would become: `[[2:0,0]], [[x/2:0,1]], [[y:1]], [[z:2]]`.
//
// After recording the operators, `simplify` method is used to simplify the
// data structure such as merging adjacent dimension, etc. The `generate`
// method is called to generate the operators need to do this
// transformation.
struct MIGRAPHX_EXPORT shape_transform_descriptor
{
    shape_transform_descriptor() = default;
    explicit shape_transform_descriptor(const std::vector<std::size_t>& dims);

    static shape_transform_descriptor create(const std::vector<std::size_t>& dims,
                                             const std::vector<operation>& ops);

    // Rebase onto other dims, or return an empty descriptor when that is not possible. The unit
    // dimensions an axis was split into are not told apart, so rebasing such an axis fails unless
    // it is in free_axes, whose unit dimensions are interchangeable and the first takes the length.
    shape_transform_descriptor rebase(const std::vector<std::size_t>& dims,
                                      bool broadcast                            = false,
                                      const std::vector<std::size_t>& free_axes = {}) const;

    bool apply(const std::vector<operation>& ops);
    bool apply_reshape(const std::vector<std::size_t>& rdims);
    bool apply_reshape_impl(const std::vector<std::size_t>& rdims);
    bool apply_transpose(const std::vector<std::int64_t>& permutation);
    bool apply_broadcast(const std::vector<std::size_t>& out_lens,
                         optional<std::size_t> axis = nullopt);
    // Restrict the source axis to the range selected by slicing the output
    // dimensions given by slice_axes/starts/ends. Returns the selected
    // [start, end) range of the source axis, or nullopt when the slice does
    // not select one contiguous range of only this axis.
    optional<std::pair<std::size_t, std::size_t>>
    slice_axis(std::size_t axis,
               const std::vector<std::size_t>& slice_axes,
               const std::vector<std::size_t>& starts,
               const std::vector<std::size_t>& ends);
    // Add a new leading axis of length n to both the source and the destination
    void prepend_axis(std::size_t n);
    void simplify();
    std::size_t elements() const;
    std::vector<operation> generate(const std::vector<std::size_t>& input_dims = {},
                                    bool no_broadcast                          = false) const;

    std::set<std::size_t> find_broadcasted_axes() const;
    // Returns true if a dimension is broadcasted without a source axis, ie a new dimension
    bool has_axisless_broadcast() const;
    bool has_broadcast() const;
    // Returns true if any non-trivial axes are reordered, requiring a transpose
    bool is_transposed() const;
    // Returns true if any dimension merges multiple non-trivial axes together
    bool is_collapsing() const;
    void flatten_broadcast();

    std::vector<std::size_t> common_dims(const std::vector<std::size_t>& input_dims = {}) const;
    std::size_t common_rank() const;

    shape_transform_descriptor to_common_from_src() const;
    shape_transform_descriptor to_common_from_dst() const;
    shape_transform_descriptor to_dst_from_common() const;
    // Transform the common dimensions back into the source dimensions. A dimension broadcasted
    // from no source axis is squeezed away, so it is hidden and must be 1 to rebase.
    shape_transform_descriptor to_src_from_common() const;

    // Transform the destination dimensions back into the original dimensions. This is empty when
    // there is no inverse, such as when a dimension is broadcasted.
    shape_transform_descriptor invert() const;

    std::vector<std::vector<std::size_t>> common_axes_map_from_src() const;
    std::vector<std::vector<std::size_t>> common_axes_map_from_dst() const;

    std::vector<std::size_t> get_dst_axes_from_src(std::size_t axis) const;
    std::vector<std::vector<std::size_t>> axes_map_from_src(bool keep_partial_axes = false) const;

    bool empty() const;
    std::vector<std::size_t> lens() const;

    struct MIGRAPHX_EXPORT dimension
    {
        void simplify();
        std::size_t len() const;
        struct MIGRAPHX_EXPORT sub
        {
            std::size_t len;
            std::vector<std::size_t> axis = {};
            // The hidden axis is used for broadcasted dimensions. The
            // original axis has a length of 1, but this subdimension has a
            // length greater then 1, so it cant be directly associated with
            // the axis. However, it still needs to accounted for. After we
            // generate the broadcast we will set the axis to the hidden
            // axis, and then length to 1.
            std::vector<std::size_t> hidden_axis = {};

            const std::vector<std::size_t>& origin_axis() const;
            bool has_hidden_axis() const;

            void add_split_axis(std::size_t i);

            void expose();
            void hide();

            MIGRAPHX_EXPORT friend bool operator==(const sub& x, const sub& y);
            MIGRAPHX_EXPORT friend bool operator!=(const sub& x, const sub& y);
            MIGRAPHX_EXPORT friend std::ostream& operator<<(std::ostream& os, const sub& x);
        };

        MIGRAPHX_EXPORT friend bool operator==(const dimension& x, const dimension& y);
        MIGRAPHX_EXPORT friend bool operator!=(const dimension& x, const dimension& y);
        MIGRAPHX_EXPORT friend std::ostream& operator<<(std::ostream& os, const dimension& x);

        std::vector<sub> subdimensions;
    };
    MIGRAPHX_EXPORT friend bool operator==(const shape_transform_descriptor& x,
                                           const shape_transform_descriptor& y);
    MIGRAPHX_EXPORT friend bool operator!=(const shape_transform_descriptor& x,
                                           const shape_transform_descriptor& y);
    MIGRAPHX_EXPORT friend std::ostream& operator<<(std::ostream& os,
                                                    const shape_transform_descriptor& x);
    std::vector<dimension> dimensions;
    // Rank of the original dimensions
    std::size_t rank = 0;
};

MIGRAPHX_EXPORT std::vector<operation>
optimize_shape_transforms(const std::vector<std::size_t>& dims, const std::vector<operation>& ops);

// Generate the shape transforms for strided view
MIGRAPHX_EXPORT optional<std::vector<operation>>
generate_shape_transforms_for(shape s, const std::vector<std::size_t>& idims, std::int64_t offset);

// Inserts `ops` before `ins` as a chain starting from `input`, and returns the last one
MIGRAPHX_EXPORT instruction_ref insert_ops(module& m,
                                           instruction_ref ins,
                                           const std::vector<operation>& ops,
                                           instruction_ref input);

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
#endif // MIGRAPHX_GUARD_MIGRAPHX_SHAPE_TRANSFORM_DESCRIPTOR_HPP
