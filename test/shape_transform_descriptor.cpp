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
#include <migraphx/shape_transform_descriptor.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <algorithm>
#include <test.hpp>

using migraphx::make_op;
using migraphx::shape_transform_descriptor;
using all_lens   = std::vector<std::vector<std::size_t>>;
using final_lens = std::vector<std::size_t>;
using all_axes   = std::vector<std::vector<std::vector<std::size_t>>>;
using d_axes     = std::vector<std::vector<std::size_t>>;
using ops        = std::vector<migraphx::operation>;
using dimension  = shape_transform_descriptor::dimension;
using sub        = dimension::sub;
using axes_map   = std::vector<std::vector<std::size_t>>;

static all_lens get_all_lens(const shape_transform_descriptor& d)
{
    all_lens result;
    std::transform(
        d.dimensions.begin(), d.dimensions.end(), std::back_inserter(result), [](const auto& dim) {
            std::vector<std::size_t> sub_lens;
            std::transform(dim.subdimensions.begin(),
                           dim.subdimensions.end(),
                           std::back_inserter(sub_lens),
                           [](const auto& x) { return x.len; });
            return sub_lens;
        });
    return result;
}

static final_lens get_final_lens(const shape_transform_descriptor& d)
{
    final_lens result;
    std::transform(d.dimensions.begin(),
                   d.dimensions.end(),
                   std::back_inserter(result),
                   [](const auto& x) { return x.len(); });
    return result;
}

static all_axes get_all_axes(const shape_transform_descriptor& d)
{
    all_axes result;
    std::transform(
        d.dimensions.begin(), d.dimensions.end(), std::back_inserter(result), [](const auto& dim) {
            std::vector<std::vector<std::size_t>> sub_axis;
            std::transform(dim.subdimensions.begin(),
                           dim.subdimensions.end(),
                           std::back_inserter(sub_axis),
                           [](const auto& x) { return x.axis; });
            return sub_axis;
        });
    return result;
}

static std::vector<int64_t> run_shape_transforms(const std::vector<std::size_t>& dims,
                                                 const std::vector<migraphx::operation>& ops)
{
    migraphx::shape s{migraphx::shape::int64_type, dims};
    std::vector<int64_t> data(s.elements());
    std::iota(data.begin(), data.end(), 0);

    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto start = mm->add_literal(s, data);
    for(const auto& op : ops)
        start = mm->add_instruction(op, start);
    mm->add_return({start});

    auto result = p.eval({}).at(0);
    return result.to_vector<int64_t>();
}

static std::vector<int64_t> run_strided_view(const migraphx::shape& s, std::int64_t offset)
{
    auto n = s.element_space();
    std::vector<int64_t> data(n);
    std::iota(data.begin(), data.end(), offset);
    migraphx::literal l(migraphx::shape{migraphx::shape::int64_type, {n}}, data);
    return l.get_argument().reshape(s).to_vector<int64_t>();
}

static std::vector<std::size_t> compute_dims(const std::vector<std::size_t>& dims,
                                             const std::vector<migraphx::operation>& ops)
{
    migraphx::shape s{migraphx::shape::int64_type, dims};
    for(const auto& op : ops)
        s = op.compute_shape({s});
    return s.lens();
}

// Generate the operators that invert `ops`, and check that applying them afterwards gives back
// the original tensor
static std::vector<migraphx::operation> check_invert(const std::vector<std::size_t>& dims,
                                                     const std::vector<migraphx::operation>& ops)
{
    auto inverse = migraphx::shape_transform_descriptor::create(dims, ops).invert();
    if(inverse.empty())
        return {};
    auto result = inverse.generate();
    auto all    = ops;
    all.insert(all.end(), result.begin(), result.end());
    CHECK(compute_dims(dims, all) == dims);
    CHECK(run_shape_transforms(dims, all) == run_shape_transforms(dims, {}));
    return result;
}

static std::vector<migraphx::operation>
check_optimize_shape_transforms(const std::vector<std::size_t>& dims,
                                const std::vector<migraphx::operation>& ops)
{
    auto result = migraphx::optimize_shape_transforms(dims, ops);
    CHECK(run_shape_transforms(dims, ops) == run_shape_transforms(dims, result));
    CHECK(result == migraphx::optimize_shape_transforms(dims, result));
    return result;
}

template <class... Ts>
static shape_transform_descriptor make_descriptor(const std::vector<std::size_t>& dims,
                                                  const Ts&... xs)
{
    auto desc = shape_transform_descriptor{dims};
    CHECK(desc.apply({xs...}));
    return desc;
}

template <class... Ts>
static shape_transform_descriptor make_simple_descriptor(const std::vector<std::size_t>& dims,
                                                         const Ts&... xs)
{
    auto desc = make_descriptor(dims, xs...);
    desc.simplify();
    return desc;
}

std::optional<std::vector<migraphx::operation>> static generate_for(
    const std::vector<std::size_t>& dims,
    const std::vector<std::size_t>& strides,
    const std::vector<std::size_t>& idims,
    std::int64_t offset = 0)
{
    migraphx::shape s{migraphx::shape::int64_type, dims, strides};
    auto result = migraphx::generate_shape_transforms_for(s, idims, offset);
    if(result)
    {
        CHECK(run_strided_view(s, offset) == run_shape_transforms(idims, result.value()));
    }
    return result;
}

TEST_CASE(dimension_len)
{
    dimension dim;
    dim.subdimensions = std::vector<sub>{sub{4, {1}}, sub{5, {2}}};
    EXPECT(dim.len() == 20);
}

TEST_CASE(record_multibroadcast_lower_rank)
{
    auto desc = make_descriptor({1, 1, 1, 2}, make_op("multibroadcast", {{"out_lens", {1, 3, 2}}}));
    EXPECT(get_final_lens(desc) == final_lens{1, 3, 2});
}

// The unit axis an unsqueeze adds next to a rebased axis does not block it
TEST_CASE(rebase_unsqueeze_next_to_axis)
{
    auto desc    = make_descriptor({1, 2, 3, 6}, make_op("unsqueeze", {{"axes", {3}}}));
    auto rebased = desc.rebase({1, 2, 3, 4});
    EXPECT(not rebased.empty());
    EXPECT(get_final_lens(rebased) == final_lens{1, 2, 3, 1, 4});
}

// An unsqueeze next to a unit axis splits it into two units, and the first
// one takes the length when the axis is rebased
TEST_CASE(rebase_unsqueeze_unit_axis)
{
    auto desc = make_simple_descriptor(
        {2, 1, 32, 1}, make_op("unsqueeze", {{"axes", {4}}}), make_op("squeeze", {{"axes", {1}}}));
    EXPECT(get_final_lens(desc) == final_lens{2, 32, 1, 1});
    EXPECT(desc.common_dims() == final_lens{2, 1, 32, 1, 1});
    EXPECT(desc.common_dims({2, 1, 32, 16}) == final_lens{2, 1, 32, 16, 1});
    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1}, {2}, {3, 4}});

    auto rebased = desc.rebase({2, 1, 32, 16});
    EXPECT(not rebased.empty());
    EXPECT(get_final_lens(rebased) == final_lens{2, 32, 16, 1});

    EXPECT(desc.to_common_from_src().generate({2, 1, 32, 16}) ==
           ops{make_op("unsqueeze", {{"axes", {4}}})});
    EXPECT(desc.to_common_from_src().generate({2, 1, 32, 1}) ==
           ops{make_op("unsqueeze", {{"axes", {4}}})});
    EXPECT(desc.to_common_from_dst().generate() == ops{make_op("unsqueeze", {{"axes", {1}}})});
    EXPECT(desc.to_dst_from_common().generate() == ops{make_op("squeeze", {{"axes", {1}}})});
}

// A broadcast rebase of an axis split into units keeps the units after it,
// so the source is unsqueezed without a transpose
TEST_CASE(rebase_broadcast_unsqueeze_unit_axis)
{
    auto desc = make_simple_descriptor({2, 32, 1}, make_op("unsqueeze", {{"axes", {3, 4}}}))
                    .rebase({2, 32, 40960}, true);
    EXPECT(not desc.empty());
    EXPECT(get_final_lens(desc) == final_lens{2, 32, 40960, 1, 1});
    EXPECT(desc.find_broadcasted_axes() == std::set<std::size_t>{2});
    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1}, {2, 3, 4}});
    EXPECT(desc.to_common_from_src().generate({2, 32, 40960}) ==
           ops{make_op("unsqueeze", {{"axes", {3, 4}}})});
}

// Two split unit axes rebased as broadcasts of the same length each keep
// their own, so the source isnt transposed
TEST_CASE(rebase_broadcast_unsqueeze_two_unit_axes)
{
    auto desc = make_simple_descriptor({2, 1, 1},
                                       make_op("unsqueeze", {{"axes", {3}}}),
                                       make_op("transpose", {{"permutation", {0, 2, 3, 1}}}),
                                       make_op("unsqueeze", {{"axes", {4}}}),
                                       make_op("transpose", {{"permutation", {0, 3, 4, 1, 2}}}))
                    .rebase({2, 4, 4}, true);
    EXPECT(not desc.empty());
    EXPECT(get_final_lens(desc) == final_lens{2, 4, 1, 4, 1});
    EXPECT(desc.find_broadcasted_axes() == std::set<std::size_t>{1, 2});
    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1, 2}, {3, 4}});
    EXPECT(desc.common_dims({2, 4, 4}) == final_lens{2, 4, 1, 4, 1});
    EXPECT(desc.to_common_from_src().generate({2, 4, 4}) ==
           ops{make_op("unsqueeze", {{"axes", {2, 4}}})});
}

// A broadcast of the same length as the rebased axis takes that axis, so the
// common dims follow the rebase instead of lengthening a unit of the axis
TEST_CASE(common_dims_unsqueeze_unit_axis_broadcast)
{
    auto desc = make_simple_descriptor({4, 1},
                                       make_op("unsqueeze", {{"axes", {2}}}),
                                       make_op("multibroadcast", {{"out_lens", {8, 4, 1, 1}}}));
    EXPECT(get_final_lens(desc) == final_lens{8, 4, 1, 1});
    EXPECT(desc.common_dims() == final_lens{8, 4, 1, 1});

    EXPECT(get_final_lens(desc.rebase({4, 8})) == final_lens{8, 4, 1, 1});
    EXPECT(desc.common_dims({4, 8}) == final_lens{8, 4, 1, 1});
    EXPECT(compute_dims({4, 8}, desc.to_common_from_src().generate({4, 8})) ==
           final_lens{8, 4, 1, 1});

    EXPECT(get_final_lens(desc.rebase({4, 5})) == final_lens{8, 4, 5, 1});
    EXPECT(desc.common_dims({4, 5}) == final_lens{8, 4, 5, 1});
    EXPECT(compute_dims({4, 5}, desc.to_common_from_src().generate({4, 5})) ==
           final_lens{8, 4, 5, 1});
}

TEST_CASE(common_dims_unit_axis_broadcast)
{
    auto desc =
        make_simple_descriptor({4, 1}, make_op("multibroadcast", {{"out_lens", {8, 4, 1}}}));
    EXPECT(desc.common_dims() == final_lens{8, 4, 1});
    EXPECT(desc.common_dims({4, 8}) == final_lens{8, 4, 1});
    EXPECT(compute_dims({4, 8}, desc.to_common_from_src().generate({4, 8})) == final_lens{8, 4, 1});
    EXPECT(desc.common_dims({4, 5}) == final_lens{8, 4, 5});
}

// Rebasing gives the broadcast of axis 2 to axis 1, and axis 2 is kept as a
// unit so every source axis still maps to the common dims
TEST_CASE(rebase_broadcast_of_other_axis)
{
    auto desc = make_simple_descriptor({2, 1, 1},
                                       make_op("multibroadcast", {{"out_lens", {2, 1, 8}}}),
                                       make_op("squeeze", {{"axes", {1}}}));
    EXPECT(get_final_lens(desc) == final_lens{2, 8});
    EXPECT(desc.common_dims() == final_lens{2, 1, 8});
    EXPECT(desc.common_dims({2, 8, 1}) == final_lens{2, 1, 8});
    EXPECT(desc.to_common_from_src().generate({2, 8, 1}) ==
           ops{make_op("unsqueeze", {{"axes", {1}}}), make_op("squeeze", {{"axes", {3}}})});

    auto rebased = desc.rebase({2, 8, 1});
    EXPECT(get_final_lens(rebased) == final_lens{2, 8});
    EXPECT(rebased.common_dims() == final_lens{2, 1, 8, 1});
    EXPECT(rebased.common_dims({2, 8, 1}) == final_lens{2, 1, 8, 1});
    EXPECT(rebased.common_axes_map_from_src() == axes_map{{0}, {1, 2}, {3}});
    EXPECT(rebased.generate() ==
           ops{make_op("unsqueeze", {{"axes", {1}}}), make_op("squeeze", {{"axes", {1, 3}}})});
    EXPECT(rebased.to_common_from_src().generate({2, 8, 1}) ==
           ops{make_op("unsqueeze", {{"axes", {1}}})});
    EXPECT(rebased.to_common_from_dst().generate() ==
           ops{make_op("unsqueeze", {{"axes", {1, 3}}})});
    EXPECT(rebased.to_dst_from_common().generate() == ops{make_op("squeeze", {{"axes", {1, 3}}})});
}

TEST_CASE(rebase_broadcast_of_other_axis_transpose)
{
    auto desc = make_simple_descriptor({1, 3, 1},
                                       make_op("multibroadcast", {{"out_lens", {1, 3, 8}}}),
                                       make_op("squeeze", {{"axes", {0}}}));
    EXPECT(desc.common_dims({8, 3, 1}) == final_lens{1, 3, 8});
    EXPECT(desc.to_common_from_src().generate({8, 3, 1}) ==
           ops{make_op("unsqueeze", {{"axes", {0}}}),
               make_op("transpose", {{"permutation", {0, 2, 3, 1}}}),
               make_op("squeeze", {{"axes", {2}}})});

    auto rebased = desc.rebase({8, 3, 1});
    EXPECT(get_final_lens(rebased) == final_lens{3, 8});
    EXPECT(rebased.common_dims() == final_lens{1, 3, 1, 8});
    EXPECT(rebased.common_axes_map_from_src() == axes_map{{0, 3}, {1}, {2}});
    EXPECT(rebased.generate() == ops{make_op("unsqueeze", {{"axes", {0}}}),
                                     make_op("transpose", {{"permutation", {0, 2, 3, 1}}}),
                                     make_op("squeeze", {{"axes", {0, 2}}})});
}

TEST_CASE(common_dims_cant_rebase)
{
    auto desc =
        make_simple_descriptor({2, 32, 4096}, make_op("reshape", {{"dims", {4, 16, 64, 64}}}));
    EXPECT(desc.rebase({2, 64, 4096}).empty());
    EXPECT(desc.common_dims({2, 64, 4096}).empty());
}

TEST_CASE(record_multibroadcast_lower_rank_nonunit)
{
    shape_transform_descriptor desc{std::vector<std::size_t>{2, 1, 1, 2}};
    EXPECT(not desc.apply({make_op("multibroadcast", {{"out_lens", {1, 3, 2}}})}));
}

TEST_CASE(record_reshape)
{
    auto desc = make_descriptor({256, 3, 16, 16}, make_op("reshape", {{"dims", {16, 16, 48, 16}}}));
    EXPECT(get_final_lens(desc) == final_lens{16, 16, 48, 16});
    EXPECT(get_all_lens(desc) == all_lens{{16}, {16}, {3, 16}, {16}});
    EXPECT(get_all_axes(desc) ==
           all_axes{d_axes{{0, 0}}, d_axes{{0, 1}}, d_axes{{1}, {2}}, d_axes{{3}}});
}

TEST_CASE(record_reshape_1s)
{
    auto desc = make_descriptor({3, 4, 4}, make_op("reshape", {{"dims", {3, 1, 4, 1, 4}}}));
    EXPECT(get_final_lens(desc) == final_lens{3, 1, 4, 1, 4});
    EXPECT(get_all_lens(desc) == all_lens{{3}, {1}, {4}, {1}, {4}});
    EXPECT(get_all_axes(desc) ==
           all_axes{d_axes{{0}}, d_axes{{1, 0}}, d_axes{{1, 1}}, d_axes{{2, 0}}, d_axes{{2, 1}}});
}

TEST_CASE(record_reshape_trailing_1s)
{
    auto desc = make_descriptor({3, 4, 4}, make_op("reshape", {{"dims", {3, 4, 4, 1, 1}}}));
    EXPECT(get_final_lens(desc) == final_lens{3, 4, 4, 1, 1});
    EXPECT(get_all_lens(desc) == all_lens{{3}, {4}, {4}, {1}, {1}});
    EXPECT(get_all_axes(desc) ==
           all_axes{d_axes{{0}}, d_axes{{1}}, d_axes{{2, 0}}, d_axes{{2, 1}}, d_axes{{2, 2}}});
}

TEST_CASE(record_reshape_merge)
{
    auto desc = make_descriptor({3, 4, 5}, make_op("reshape", {{"dims", {3, 20}}}));
    EXPECT(get_final_lens(desc) == final_lens{3, 20});
    EXPECT(get_all_lens(desc) == all_lens{{3}, {4, 5}});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{0}}, d_axes{{1}, {2}}});
}

TEST_CASE(record_reshape_split)
{
    auto desc = make_descriptor({3, 20}, make_op("reshape", {{"dims", {3, 4, 5}}}));
    EXPECT(get_final_lens(desc) == final_lens{3, 4, 5});
    EXPECT(get_all_lens(desc) == all_lens{{3}, {4}, {5}});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{0}}, d_axes{{1, 0}}, d_axes{{1, 1}}});
}

TEST_CASE(record_reshape_lazy_split)
{
    auto desc = make_descriptor({3, 20}, make_op("reshape_lazy", {{"dims", {3, 4, 5}}}));
    EXPECT(get_final_lens(desc) == final_lens{3, 4, 5});
    EXPECT(get_all_lens(desc) == all_lens{{3}, {4}, {5}});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{0}}, d_axes{{1, 0}}, d_axes{{1, 1}}});
}

TEST_CASE(slice_axis_outer_split)
{
    auto desc     = make_descriptor({10},
                                    make_op("reshape", {{"dims", {5, 2}}}),
                                    make_op("transpose", {{"permutation", {1, 0}}}));
    auto selected = desc.slice_axis(0, {1}, {0}, {3});
    EXPECT(selected.has_value());
    EXPECT(*selected == std::make_pair(std::size_t{0}, std::size_t{6}));
    EXPECT(get_final_lens(desc) == final_lens{2, 3});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{0, 1}}, d_axes{{0, 0}}});
}

TEST_CASE(slice_axis_single_index)
{
    auto desc     = make_descriptor({10},
                                    make_op("reshape", {{"dims", {5, 2}}}),
                                    make_op("transpose", {{"permutation", {1, 0}}}));
    auto selected = desc.slice_axis(0, {1}, {3}, {4});
    EXPECT(selected.has_value());
    EXPECT(*selected == std::make_pair(std::size_t{6}, std::size_t{8}));
    EXPECT(get_final_lens(desc) == final_lens{2, 1});
    // The unit subdimension is renumbered to output order so no transpose is
    // generated
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{0, 0}}, d_axes{{0, 1}}});
}

TEST_CASE(slice_axis_not_contiguous)
{
    auto desc = make_descriptor({10}, make_op("reshape", {{"dims", {5, 2}}}));
    // Slicing the inner split selects a strided range of the axis
    EXPECT(not desc.slice_axis(0, {1}, {0}, {1}).has_value());
}

TEST_CASE(slice_axis_different_axis)
{
    auto desc = make_descriptor({4, 6}, make_op("transpose", {{"permutation", {1, 0}}}));
    // Output axis 0 comes from axis 1
    EXPECT(not desc.slice_axis(0, {0}, {0}, {2}).has_value());
}

TEST_CASE(slice_axis_merged)
{
    auto desc = make_descriptor({4, 6}, make_op("reshape", {{"dims", {24}}}));
    // The sliced output axis merges axis 1 with axis 0
    EXPECT(not desc.slice_axis(1, {0}, {0}, {6}).has_value());
}

TEST_CASE(record_reshape_merge_split)
{
    auto desc = make_descriptor({3, 10, 16}, make_op("reshape", {{"dims", {3, 40, 2, 2}}}));
    EXPECT(get_final_lens(desc) == final_lens{3, 40, 2, 2});
    EXPECT(get_all_lens(desc) == all_lens{{3}, {10, 4}, {2}, {2}});
    EXPECT(get_all_axes(desc) ==
           all_axes{d_axes{{0}}, d_axes{{1}, {2, 0}}, d_axes{{2, 1}}, d_axes{{2, 2}}});
}

TEST_CASE(record_squeeze_trailing_1s)
{
    auto desc = make_descriptor({3, 4, 4, 1, 1}, make_op("reshape", {{"dims", {3, 4, 4}}}));
    EXPECT(get_final_lens(desc) == final_lens{3, 4, 4});
    EXPECT(get_all_lens(desc) == all_lens{{3}, {4}, {4}});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{0}}, d_axes{{1}}, d_axes{{2}}});
}

TEST_CASE(record_reshape_squeeze_trailing_1s)
{
    auto desc = make_descriptor({3, 4, 4},
                                make_op("reshape", {{"dims", {3, 4, 4, 1, 1}}}),
                                make_op("reshape", {{"dims", {3, 4, 4}}}));
    EXPECT(get_final_lens(desc) == final_lens{3, 4, 4});
    EXPECT(get_all_lens(desc) == all_lens{{3}, {4}, {4}});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{0}}, d_axes{{1}}, d_axes{{2, 0}}});
}

TEST_CASE(record_reshape_non_divisible_fail)
{
    auto desc = shape_transform_descriptor{{2, 3, 5}};
    EXPECT(not desc.apply({make_op("reshape", {{"dims", {10, 3}}})}));
}

TEST_CASE(record_transpose)
{
    auto desc =
        make_descriptor({256, 3, 16, 16}, make_op("transpose", {{"permutation", {0, 2, 3, 1}}}));
    EXPECT(get_final_lens(desc) == final_lens{256, 16, 16, 3});
    EXPECT(get_all_lens(desc) == all_lens{{256}, {16}, {16}, {3}});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{0}}, d_axes{{2}}, d_axes{{3}}, d_axes{{1}}});
}

TEST_CASE(record_multibroadcast)
{
    auto desc =
        make_descriptor({1, 3, 1, 1}, make_op("multibroadcast", {{"out_lens", {256, 3, 16, 16}}}));
    EXPECT(get_final_lens(desc) == final_lens{256, 3, 16, 16});
    EXPECT(get_all_lens(desc) == all_lens{{256}, {3}, {16}, {16}});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{}}, d_axes{{1}}, d_axes{{}}, d_axes{{}}});
}

TEST_CASE(record_broadcast1)
{
    auto desc =
        make_descriptor({3}, make_op("broadcast", {{"axis", 1}, {"out_lens", {256, 3, 16, 16}}}));
    EXPECT(get_final_lens(desc) == final_lens{256, 3, 16, 16});
    EXPECT(get_all_lens(desc) == all_lens{{256}, {3}, {16}, {16}});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{}}, d_axes{{0}}, d_axes{{}}, d_axes{{}}});
}

TEST_CASE(record_broadcast2)
{
    auto desc = make_descriptor(
        {32, 10}, make_op("broadcast", {{"axis", 1}, {"out_lens", {256, 32, 10, 16, 16}}}));
    EXPECT(get_final_lens(desc) == final_lens{256, 32, 10, 16, 16});
    EXPECT(get_all_lens(desc) == all_lens{{256}, {32}, {10}, {16}, {16}});
    EXPECT(get_all_axes(desc) ==
           all_axes{d_axes{{}}, d_axes{{0}}, d_axes{{1}}, d_axes{{}}, d_axes{{}}});
}

TEST_CASE(prepend_axis_transpose)
{
    auto desc = make_descriptor({4, 6}, make_op("transpose", {{"permutation", {1, 0}}}));
    desc.prepend_axis(3);
    EXPECT(desc.rank == 3);
    EXPECT(get_final_lens(desc) == final_lens{3, 6, 4});
    EXPECT(get_all_axes(desc) == all_axes{d_axes{{0}}, d_axes{{2}}, d_axes{{1}}});
    auto expected = ops{make_op("transpose", {{"permutation", {0, 2, 1}}})};
    EXPECT(run_shape_transforms({3, 4, 6}, desc.generate()) ==
           run_shape_transforms({3, 4, 6}, expected));
}

TEST_CASE(prepend_axis_reshape)
{
    auto desc = make_descriptor({4, 6}, make_op("reshape", {{"dims", {2, 2, 6}}}));
    desc.prepend_axis(5);
    EXPECT(get_final_lens(desc) == final_lens{5, 2, 2, 6});
    EXPECT(get_all_axes(desc) ==
           all_axes{d_axes{{0}}, d_axes{{1, 0}}, d_axes{{1, 1}}, d_axes{{2}}});
    auto expected = ops{make_op("reshape", {{"dims", {5, 2, 2, 6}}})};
    EXPECT(run_shape_transforms({5, 4, 6}, desc.generate()) ==
           run_shape_transforms({5, 4, 6}, expected));
}

TEST_CASE(prepend_axis_broadcast)
{
    auto desc = make_descriptor({1, 3}, make_op("multibroadcast", {{"out_lens", {2, 3}}}));
    desc.prepend_axis(4);
    EXPECT(get_final_lens(desc) == final_lens{4, 2, 3});
    EXPECT(desc.find_broadcasted_axes() == std::set<std::size_t>{1});
    auto expected = ops{make_op("multibroadcast", {{"out_lens", {4, 2, 3}}})};
    EXPECT(run_shape_transforms({4, 1, 3}, desc.generate()) ==
           run_shape_transforms({4, 1, 3}, expected));
}

TEST_CASE(simplify_dimension_merge_adjacent)
{
    auto d = dimension{{sub{2, {0, 0}}, sub{3, {0, 1}}}};
    d.simplify();
    EXPECT(d == dimension{{sub{6, {0, 1}}}});
}

TEST_CASE(simplify_dimension_no_merge_adjacent1)
{
    auto d = dimension{{sub{2, {0, 1}}, sub{3, {0, 0}}}};
    d.simplify();
    EXPECT(d == dimension{{sub{2, {0, 1}}, sub{3, {0, 0}}}});
}

TEST_CASE(simplify_dimension_no_merge_adjacent2)
{
    auto d = dimension{{sub{2, {0, 0, 0}}, sub{3, {0, 1, 1}}}};
    d.simplify();
    EXPECT(d == dimension{{sub{2, {0, 0, 0}}, sub{3, {0, 1, 1}}}});
}

TEST_CASE(simplify_dimension_remove_1_dim)
{
    auto d = dimension{{sub{2, {0, 1}}, sub{1, {1}}, sub{3, {0, 0}}}};
    d.simplify();
    EXPECT(d == dimension{{sub{2, {0, 1}}, sub{3, {0, 0}}}});
}

TEST_CASE(optimize_transpose_transpose)
{
    EXPECT(check_optimize_shape_transforms({3, 5, 2},
                                           {
                                               make_op("transpose", {{"permutation", {0, 2, 1}}}),
                                               make_op("transpose", {{"permutation", {1, 0, 2}}}),
                                           }) ==
           ops{
               make_op("transpose", {{"permutation", {2, 0, 1}}}),
           });
}

TEST_CASE(optimize_reshape_reshape1)
{
    EXPECT(check_optimize_shape_transforms({3, 5, 2},
                                           {
                                               make_op("reshape", {{"dims", {30}}}),
                                               make_op("reshape", {{"dims", {3, 10}}}),
                                           }) == ops{
                                                     make_op("reshape", {{"dims", {3, 10}}}),
                                                 });
}

TEST_CASE(optimize_reshape_reshape2)
{
    EXPECT(check_optimize_shape_transforms({15, 4},
                                           {
                                               make_op("reshape", {{"dims", {3, 5, 2, 2}}}),
                                               make_op("reshape", {{"dims", {15, 2, 2}}}),
                                           }) == ops{
                                                     make_op("reshape", {{"dims", {15, 2, 2}}}),
                                                 });
}

TEST_CASE(optimize_reshape_lazy_reshape)
{
    EXPECT(check_optimize_shape_transforms({3, 5, 2},
                                           {
                                               make_op("reshape_lazy", {{"dims", {30}}}),
                                               make_op("reshape", {{"dims", {3, 10}}}),
                                           }) == ops{
                                                     make_op("reshape", {{"dims", {3, 10}}}),
                                                 });
}

TEST_CASE(optimize_reshape_transpose_reshape_to_none)
{
    EXPECT(check_optimize_shape_transforms(
               {6, 5, 2},
               {
                   make_op("reshape", {{"dims", {6, 5, 2, 1, 1}}}),
                   make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}),
                   make_op("reshape", {{"dims", {6, 5, 2}}}),
               }) == ops{});
}

TEST_CASE(optimize_reshape_transpose_reshape_to_same)
{
    EXPECT(check_optimize_shape_transforms(
               {1, 112, 7, 7},
               {
                   make_op("reshape", {{"dims", {1, 4, 28, 7, 7}}}),
                   make_op("transpose", {{"permutation", {0, 2, 1, 3, 4}}}),
                   make_op("reshape", {{"dims", {1, 112, 7, 7}}}),
               }) == ops{
                         make_op("reshape", {{"dims", {1, 4, 28, 7, 7}}}),
                         make_op("transpose", {{"permutation", {0, 2, 1, 3, 4}}}),
                         make_op("reshape", {{"dims", {1, 112, 7, 7}}}),
                     });
}

TEST_CASE(optimize_reshape_transpose_reshape_to_transpose)
{
    EXPECT(check_optimize_shape_transforms(
               {6, 5, 2},
               {
                   make_op("reshape", {{"dims", {2, 3, 5, 2}}}),
                   make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                   make_op("reshape", {{"dims", {6, 2, 5}}}),
               }) == ops{
                         make_op("transpose", {{"permutation", {0, 2, 1}}}),
                     });
}

TEST_CASE(optimize_reshape_transpose_reshape_to_reshape)
{
    EXPECT(
        check_optimize_shape_transforms({6, 5, 2},
                                        {
                                            make_op("reshape", {{"dims", {6, 5, 2, 1}}}),
                                            make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                            make_op("reshape", {{"dims", {6, 10}}}),
                                        }) == ops{
                                                  make_op("reshape", {{"dims", {6, 10}}}),
                                              });
}

TEST_CASE(optimize_multibroadcast_transpose_reshape)
{
    EXPECT(check_optimize_shape_transforms(
               {1, 5, 2},
               {
                   make_op("multibroadcast", {{"out_lens", {20, 5, 2}}}),
                   make_op("transpose", {{"permutation", {0, 2, 1}}}),
                   make_op("reshape", {{"dims", {20, 10}}}),
               }) == ops{
                         make_op("transpose", {{"permutation", {0, 2, 1}}}),
                         make_op("reshape", {{"dims", {1, 10}}}),
                         make_op("multibroadcast", {{"out_lens", {20, 10}}}),
                     });
}

TEST_CASE(optimize_resize1)
{
    EXPECT(check_optimize_shape_transforms(
               {3, 4, 4},
               {
                   make_op("reshape", {{"dims", {3, 1, 4, 1, 4}}}),
                   make_op("multibroadcast", {{"out_lens", {3, 2, 4, 2, 4}}}),
                   make_op("reshape", {{"dims", {3, 8, 8}}}),
               }) == ops{
                         make_op("unsqueeze", {{"axes", {1, 3}}}),
                         make_op("multibroadcast", {{"out_lens", {3, 2, 4, 2, 4}}}),
                         make_op("reshape", {{"dims", {3, 8, 8}}}),
                     });
}

TEST_CASE(optimize_resize2)
{
    EXPECT(check_optimize_shape_transforms(
               {1, 1, 2, 2},
               {
                   make_op("reshape", {{"dims", {1, 1, 2, 1, 2, 1}}}),
                   make_op("multibroadcast", {{"out_lens", {1, 2, 2, 2, 2, 3}}}),
                   make_op("reshape", {{"dims", {1, 2, 4, 6}}}),
               }) == ops{
                         make_op("unsqueeze", {{"axes", {3, 5}}}),
                         make_op("multibroadcast", {{"out_lens", {1, 1, 2, 2, 2, 3}}}),
                         make_op("reshape", {{"dims", {1, 1, 4, 6}}}),
                         make_op("multibroadcast", {{"out_lens", {1, 2, 4, 6}}}),
                     });
}

TEST_CASE(optimize_reshape_2_squeeze)
{
    EXPECT(check_optimize_shape_transforms({3, 1, 5, 1, 2, 1, 1},
                                           {
                                               make_op("reshape", {{"dims", {3, 5, 2}}}),
                                           }) == ops{
                                                     make_op("squeeze", {{"axes", {1, 3, 5, 6}}}),
                                                 });
}

TEST_CASE(optimize_reshape_2_unsqueeze)
{
    EXPECT(
        check_optimize_shape_transforms({3, 5, 2},
                                        {
                                            make_op("reshape", {{"dims", {3, 1, 5, 1, 2, 1, 1}}}),
                                        }) == ops{
                                                  make_op("unsqueeze", {{"axes", {1, 3, 5, 6}}}),
                                              });
}

TEST_CASE(optimize_unsqueeze_multibroadcast)
{
    EXPECT(check_optimize_shape_transforms(
               {32, 10},
               {
                   make_op("unsqueeze", {{"axes", {0, 3, 4}}}),
                   make_op("multibroadcast", {{"out_lens", {4, 32, 10, 16, 16}}}),
               }) == ops{
                         make_op("broadcast", {{"axis", 1}, {"out_lens", {4, 32, 10, 16, 16}}}),
                     });
}

TEST_CASE(optimize_multibroadcast_reshape)
{
    EXPECT(check_optimize_shape_transforms({1, 4, 1},
                                           {
                                               make_op("multibroadcast", {{"out_lens", {2, 4, 6}}}),
                                               make_op("reshape", {{"dims", {2, 2, 2, 6}}}),
                                           }) ==
           ops{
               make_op("reshape", {{"dims", {1, 2, 2, 1}}}),
               make_op("multibroadcast", {{"out_lens", {2, 2, 2, 6}}}),
           });
}

TEST_CASE(optimize_squeeze_broadcast1)
{
    EXPECT(check_optimize_shape_transforms(
               {256, 1, 1},
               {
                   make_op("squeeze"),
                   make_op("broadcast", {{"axis", 0}, {"out_lens", {256, 64, 1, 1}}}),
               }) == ops{
                         make_op("unsqueeze", {{"axes", {3}}}),
                         make_op("multibroadcast", {{"out_lens", {256, 64, 1, 1}}}),
                     });
}

TEST_CASE(optimize_squeeze_broadcast2)
{
    EXPECT(check_optimize_shape_transforms(
               {1, 128, 1},
               {
                   make_op("squeeze", {{"axes", {0}}}),
                   make_op("multibroadcast", {{"out_lens", {128, 768}}}),
               }) == ops{
                         make_op("squeeze", {{"axes", {0}}}),
                         make_op("multibroadcast", {{"out_lens", {128, 768}}}),
                     });
}

TEST_CASE(optimize_squeeze_unsqueeze_broadcast_to_broadcast)
{
    EXPECT(check_optimize_shape_transforms(
               {256},
               {
                   make_op("unsqueeze", {{"axes", {0}}}),
                   make_op("squeeze"),
                   make_op("broadcast", {{"axis", 0}, {"out_lens", {256, 64, 1, 1}}}),
               }) == ops{
                         make_op("broadcast", {{"axis", 0}, {"out_lens", {256, 64, 1, 1}}}),
                     });
}

TEST_CASE(optimize_transpose_reshape_to_transpose)
{
    EXPECT(check_optimize_shape_transforms(
               {3, 3, 3, 1},
               {
                   make_op("transpose", {{"permutation", {3, 2, 0, 1}}}),
                   make_op("reshape", {{"dims", {3, 1, 3, 3}}}),
               }) == ops{
                         make_op("transpose", {{"permutation", {2, 3, 0, 1}}}),
                     });
}

TEST_CASE(optimize_scalar_broadcast_unsqueeze)
{
    EXPECT(check_optimize_shape_transforms({1},
                                           {
                                               make_op("multibroadcast", {{"out_lens", {2}}}),
                                               make_op("unsqueeze", {{"axes", {1}}}),
                                           }) ==
           ops{
               make_op("multibroadcast", {{"out_lens", {2, 1}}}),
           });
}

TEST_CASE(optimize_broadcast_reshape_transpose)
{
    EXPECT(check_optimize_shape_transforms(
               {2, 16, 1},
               {
                   make_op("multibroadcast", {{"out_lens", {2, 16, 10240}}}),
                   make_op("reshape", {{"dims", {2, 160, 32, 32}}}),
                   make_op("transpose", {{"permutation", {0, 2, 3, 1}}}),
               }) == ops{
                         make_op("unsqueeze", {{"axes", {3, 4}}}),
                         make_op("transpose", {{"permutation", {0, 3, 4, 1, 2}}}),
                         make_op("multibroadcast", {{"out_lens", {2, 1, 1, 16, 10}}}),
                         make_op("reshape", {{"dims", {2, 1, 1, 160}}}),
                         make_op("multibroadcast", {{"out_lens", {2, 32, 32, 160}}}),
                     });
}

TEST_CASE(optimize_multibroadcast_transpose)
{
    EXPECT(check_optimize_shape_transforms(
               {320, 1, 1},
               {
                   make_op("multibroadcast", {{"out_lens", {2, 320, 64, 64}}}),
                   make_op("transpose", {{"permutation", {0, 2, 3, 1}}}),
               }) == ops{
                         make_op("transpose", {{"permutation", {1, 2, 0}}}),
                         make_op("multibroadcast", {{"out_lens", {2, 64, 64, 320}}}),
                     });
}

TEST_CASE(optimize_unsqueeze_multibroadcast_after_1s)
{
    // Broadcasting aligns from the right, so an unsqueezed axis that only
    // follows 1s is added by the multibroadcast
    EXPECT(check_optimize_shape_transforms(
               {1, 1, 1, 3},
               {
                   make_op("unsqueeze", {{"axes", {3}}}),
                   make_op("multibroadcast", {{"out_lens", {1, 1, 1, 2, 3}}}),
               }) == ops{make_op("multibroadcast", {{"out_lens", {1, 1, 1, 2, 3}}})});
    // A non-1 axis before the unsqueezed axis still needs the unsqueeze
    EXPECT(check_optimize_shape_transforms(
               {2, 1, 3},
               {
                   make_op("unsqueeze", {{"axes", {2}}}),
                   make_op("multibroadcast", {{"out_lens", {2, 1, 4, 3}}}),
               }) == ops{
                         make_op("unsqueeze", {{"axes", {2}}}),
                         make_op("multibroadcast", {{"out_lens", {2, 1, 4, 3}}}),
                     });
}

TEST_CASE(optimize_unsqueeze_transpose_squeeze_multibroadcast)
{
    EXPECT(check_optimize_shape_transforms(
               {320, 1, 1},
               {
                   make_op("unsqueeze", {{"axes", {0}}}),
                   make_op("transpose", {{"permutation", {0, 2, 1, 3}}}),
                   make_op("squeeze", {{"axes", {0, 1}}}),
                   make_op("multibroadcast", {{"out_lens", {320, 320}}}),
               }) == ops{
                         make_op("multibroadcast", {{"out_lens", {320, 1, 320}}}),
                         make_op("squeeze", {{"axes", {1}}}),
                     });
}

TEST_CASE(optimize_squeeze_multibroadcast_transpose)
{
    EXPECT(check_optimize_shape_transforms(
               {16, 1, 16},
               {
                   make_op("squeeze", {{"axes", {1}}}),
                   make_op("multibroadcast", {{"out_lens", {4, 16, 16}}}),
                   make_op("transpose", {{"permutation", {1, 0, 2}}}),
               }) == ops{
                         make_op("multibroadcast", {{"out_lens", {16, 4, 16}}}),
                     });
}

TEST_CASE(optimize_squeeze_1x1)
{
    EXPECT(check_optimize_shape_transforms({1, 1},
                                           {
                                               make_op("squeeze", {{"axes", {0}}}),
                                           }) == ops{
                                                     make_op("squeeze", {{"axes", {0}}}),
                                                 });
}

TEST_CASE(optimize_broadcast_squeeze_reshape)
{
    EXPECT(check_optimize_shape_transforms(
               {2, 32, 1, 1, 1},
               {
                   make_op("multibroadcast", {{"out_lens", {2, 32, 40960, 1, 1}}}),
                   make_op("squeeze", {{"axes", {3, 4}}}),
                   make_op("reshape", {{"dims", {2, 32, 10, 64, 64}}}),
               }) == ops{
                         make_op("multibroadcast", {{"out_lens", {2, 32, 10, 64, 64}}}),
                     });
}

TEST_CASE(common_dims_reshape_less)
{
    auto desc =
        make_simple_descriptor({2, 32, 40, 8}, make_op("reshape", {{"dims", {2, 1280, 8}}}));
    EXPECT(desc.common_dims() == final_lens{2, 32, 40, 8});
    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1}, {2}, {3}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{0}, {1, 2}, {3}});
    EXPECT(desc.to_common_from_src().generate() == ops{});
    EXPECT(desc.to_common_from_dst().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 40, 8}}})});
    EXPECT(desc.to_dst_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {2, 1280, 8}}})});
    EXPECT(desc.to_src_from_common().generate() == ops{});
}

TEST_CASE(common_dims_reshape1)
{
    auto desc =
        make_simple_descriptor({2, 32, 2560}, make_op("reshape", {{"dims", {2, 1280, 8, 8}}}));
    EXPECT(desc.common_dims() == final_lens{2, 32, 40, 8, 8});
    EXPECT(desc.common_axes_map_from_src() == axes_map{{{0}, {1}, {2, 3, 4}}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{0}, {1, 2}, {3}, {4}});
    EXPECT(desc.to_common_from_src().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 40, 8, 8}}})});
    EXPECT(desc.to_common_from_dst().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 40, 8, 8}}})});
    EXPECT(desc.to_dst_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {2, 1280, 8, 8}}})});
    EXPECT(desc.to_src_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 2560}}})});
}

TEST_CASE(common_dims_reshape2)
{
    auto desc =
        make_simple_descriptor({2, 1280, 8, 8}, make_op("reshape", {{"dims", {2, 32, 2560}}}));
    EXPECT(desc.common_dims() == final_lens{2, 32, 40, 8, 8});
    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1, 2}, {3}, {4}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{{0}, {1}, {2, 3, 4}}});
    EXPECT(desc.to_common_from_src().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 40, 8, 8}}})});
    EXPECT(desc.to_common_from_dst().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 40, 8, 8}}})});
    EXPECT(desc.to_dst_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 2560}}})});
    EXPECT(desc.to_src_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {2, 1280, 8, 8}}})});
}

TEST_CASE(common_dims_reshape3)
{
    auto desc =
        make_simple_descriptor({2, 32, 4096}, make_op("reshape", {{"dims", {4, 16, 64, 64}}}));

    EXPECT(desc.common_dims() == final_lens{2, 2, 16, 64, 64});
    EXPECT(desc.common_dims({2, 1, 4096}) == final_lens{2, 1, 1, 64, 64});
    EXPECT(desc.common_dims({2, 32, 1}) == final_lens{2, 2, 16, 1, 1});

    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1, 2}, {3, 4}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{0, 1}, {2}, {3}, {4}});

    EXPECT(desc.to_common_from_src().generate() ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 64, 64}}})});
    EXPECT(desc.to_common_from_src().generate({2, 32, 1}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 1, 1}}})});
    EXPECT(desc.to_common_from_src().generate({2, 1, 4096}) ==
           ops{make_op("reshape", {{"dims", {2, 1, 1, 64, 64}}})});

    EXPECT(desc.to_common_from_dst().generate() ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 64, 64}}})});
    EXPECT(desc.to_common_from_dst().generate({4, 16, 1, 1}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 1, 1}}})});
    EXPECT(desc.to_common_from_dst().generate({4, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 1, 64, 64}}})});

    EXPECT(desc.to_dst_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {4, 16, 64, 64}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 2, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {4, 1, 64, 64}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 2, 16, 1, 1}) ==
           ops{make_op("reshape", {{"dims", {4, 16, 1, 1}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 1, 16, 64, 64}) ==
           ops{make_op("squeeze", {{"axes", {1}}})});

    EXPECT(desc.to_src_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 4096}}})});
    EXPECT(desc.to_src_from_common().generate({2, 2, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 4096}}})});
    EXPECT(desc.to_src_from_common().generate({2, 2, 16, 1, 1}) ==
           ops{make_op("reshape", {{"dims", {2, 32, 1}}})});
    EXPECT(desc.to_src_from_common().generate({2, 1, 16, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 16, 4096}}})});
}

TEST_CASE(common_dims_reshape4)
{
    auto desc =
        make_simple_descriptor({4, 16, 64, 64}, make_op("reshape", {{"dims", {2, 32, 4096}}}));

    EXPECT(desc.common_dims() == final_lens{2, 2, 16, 64, 64});
    EXPECT(desc.common_dims({4, 16, 1, 1}) == final_lens{2, 2, 16, 1, 1});
    EXPECT(desc.common_dims({4, 1, 64, 64}) == final_lens{2, 2, 1, 64, 64});

    EXPECT(desc.common_axes_map_from_src() == axes_map{{0, 1}, {2}, {3}, {4}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{0}, {1, 2}, {3, 4}});

    EXPECT(desc.to_common_from_dst().generate() ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 64, 64}}})});
    EXPECT(desc.to_common_from_dst().generate({2, 32, 1}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 1, 1}}})});
    EXPECT(desc.to_common_from_dst().generate({2, 1, 4096}) ==
           ops{make_op("reshape", {{"dims", {2, 1, 1, 64, 64}}})});

    EXPECT(desc.to_common_from_src().generate() ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 64, 64}}})});
    EXPECT(desc.to_common_from_src().generate({4, 16, 1, 1}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 1, 1}}})});
    EXPECT(desc.to_common_from_src().generate({4, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 1, 64, 64}}})});

    EXPECT(desc.to_dst_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 4096}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 2, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 4096}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 2, 16, 1, 1}) ==
           ops{make_op("reshape", {{"dims", {2, 32, 1}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 1, 16, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 16, 4096}}})});

    EXPECT(desc.to_src_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {4, 16, 64, 64}}})});
    EXPECT(desc.to_src_from_common().generate({2, 2, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {4, 1, 64, 64}}})});
    EXPECT(desc.to_src_from_common().generate({2, 2, 16, 1, 1}) ==
           ops{make_op("reshape", {{"dims", {4, 16, 1, 1}}})});
    EXPECT(desc.to_src_from_common().generate({2, 1, 16, 64, 64}) ==
           ops{make_op("squeeze", {{"axes", {1}}})});
}

TEST_CASE(common_dims_transpose_reshape)
{
    auto desc = make_simple_descriptor({2, 16, 64, 64},
                                       make_op("transpose", {{"permutation", {0, 2, 3, 1}}}),
                                       make_op("reshape", {{"dims", {2, 32, 2048}}}));
    EXPECT(desc.common_dims() == final_lens{2, 32, 2, 64, 16});

    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {4}, {1, 2}, {3}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{0}, {1}, {2, 3, 4}});

    EXPECT(desc.to_common_from_dst().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 2, 64, 16}}})});
    EXPECT(desc.to_common_from_dst().generate({2, 32, 1}) ==
           ops{make_op("unsqueeze", {{"axes", {3, 4}}})});
    EXPECT(desc.to_common_from_dst().generate({2, 1, 2048}) ==
           ops{make_op("reshape", {{"dims", {2, 1, 2, 64, 16}}})});

    EXPECT(desc.to_common_from_src().generate() ==
           ops{make_op("reshape", {{"dims", {2, 16, 32, 2, 64}}}),
               make_op("transpose", {{"permutation", {0, 2, 3, 4, 1}}})});
    EXPECT(desc.to_common_from_src().generate({2, 16, 1, 1}) ==
           ops{make_op("unsqueeze", {{"axes", {3}}}),
               make_op("transpose", {{"permutation", {0, 2, 3, 4, 1}}})});
    EXPECT(desc.to_common_from_src().generate({2, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 1, 32, 2, 64}}}),
               make_op("transpose", {{"permutation", {0, 2, 3, 4, 1}}})});

    EXPECT(desc.to_dst_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 2048}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 1, 2, 64, 16}) ==
           ops{make_op("reshape", {{"dims", {2, 1, 2048}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 1, 1, 1, 16}) ==
           ops{make_op("squeeze", {{"axes", {2, 3}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 32, 2, 64, 1}) ==
           ops{make_op("reshape", {{"dims", {2, 32, 128}}})});

    // 2, 16, 32, 2, 64
    EXPECT(desc.to_src_from_common().generate() ==
           ops{make_op("transpose", {{"permutation", {0, 4, 1, 2, 3}}}),
               make_op("reshape", {{"dims", {2, 16, 64, 64}}})});
    // 2, 16, 1, 2, 64 => 2, 16, 2, 64
    EXPECT(desc.to_src_from_common().generate({2, 1, 2, 64, 16}) ==
           ops{make_op("transpose", {{"permutation", {0, 4, 1, 2, 3}}}),
               make_op("squeeze", {{"axes", {2}}})});
    // 2, 16, 1, 1, 1 => 2, 16, 1, 1
    EXPECT(desc.to_src_from_common().generate({2, 1, 1, 1, 16}) ==
           ops{make_op("transpose", {{"permutation", {0, 4, 1, 2, 3}}}),
               make_op("squeeze", {{"axes", {2}}})});
    // 2, 1, 32, 2, 64 => 2, 1, 64, 64
    EXPECT(desc.to_src_from_common().generate({2, 32, 2, 64, 1}) ==
           ops{make_op("transpose", {{"permutation", {0, 4, 1, 2, 3}}}),
               make_op("reshape", {{"dims", {2, 1, 64, 64}}})});
}

// The transpose makes common dims visit axis 1's sub-axes (4 then 3) as (3 then 4); the
// inverse must still merge them in source order. Merging in visit order instead yields
// transpose{2,0,1,3}, a {1,12,5} with the two sub-axes interleaved the wrong way round.
TEST_CASE(common_dims_reshape_transpose_split_merge_order)
{
    auto desc = make_simple_descriptor({1, 12, 5},
                                       make_op("reshape", {{"dims", {1, 4, 3, 5}}}),
                                       make_op("transpose", {{"permutation", {2, 1, 0, 3}}}));
    EXPECT(desc.common_dims() == final_lens{3, 4, 1, 5});

    EXPECT(desc.to_common_from_src().generate() ==
           ops{make_op("reshape", {{"dims", {1, 4, 3, 5}}}),
               make_op("transpose", {{"permutation", {2, 1, 0, 3}}})});

    EXPECT(desc.to_src_from_common().generate() ==
           ops{make_op("transpose", {{"permutation", {2, 1, 0, 3}}}),
               make_op("reshape", {{"dims", {1, 12, 5}}})});

    EXPECT(desc.to_common_from_dst().generate() == ops{});
    EXPECT(desc.to_dst_from_common().generate() == ops{});
}

TEST_CASE(common_dims_broadcast_reshape)
{
    auto desc = make_simple_descriptor({2, 32, 1},
                                       make_op("multibroadcast", {{"out_lens", {2, 32, 4096}}}),
                                       make_op("reshape", {{"dims", {4, 16, 64, 64}}}));

    EXPECT(desc.common_dims() == final_lens{2, 2, 16, 64, 64});
    EXPECT(desc.common_dims({2, 1, 1}) == final_lens{2, 1, 1, 64, 64});
    EXPECT(desc.common_dims({2, 1, 4096}) == final_lens{2, 1, 1, 64, 64});
    EXPECT(desc.common_dims({2, 32, 4096}) == final_lens{2, 2, 16, 64, 64});

    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1, 2}, {3, 4}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{0, 1}, {2}, {3}, {4}});

    EXPECT(desc.to_common_from_src().generate() ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 1, 1}}}),
               make_op("multibroadcast", {{"out_lens", {2, 2, 16, 64, 64}}})});
    EXPECT(desc.to_common_from_src().generate({2, 1, 1}) ==
           ops{make_op("unsqueeze", {{"axes", {2, 4}}}),
               make_op("multibroadcast", {{"out_lens", {2, 1, 1, 64, 64}}})});

    CHECK(desc.to_common_from_dst().generate() ==
          ops{make_op("reshape", {{"dims", {2, 2, 16, 64, 64}}})});
    EXPECT(desc.to_common_from_dst().generate({4, 16, 1, 1}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 16, 1, 1}}})});
    EXPECT(desc.to_common_from_dst().generate({4, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 1, 64, 64}}})});

    EXPECT(desc.to_dst_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {4, 16, 64, 64}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 2, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {4, 1, 64, 64}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 2, 16, 1, 1}) ==
           ops{make_op("reshape", {{"dims", {4, 16, 1, 1}}})});
    EXPECT(desc.to_dst_from_common().generate({2, 1, 16, 64, 64}) ==
           ops{make_op("squeeze", {{"axes", {1}}})});

    EXPECT(desc.to_src_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {2, 32, 4096}}})});
    EXPECT(desc.to_src_from_common().generate({2, 2, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 2, 4096}}})});
    EXPECT(desc.to_src_from_common().generate({2, 2, 16, 1, 1}) ==
           ops{make_op("reshape", {{"dims", {2, 32, 1}}})});
    EXPECT(desc.to_src_from_common().generate({2, 1, 16, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {2, 16, 4096}}})});
}

TEST_CASE(common_dims_resize)
{
    auto desc =
        make_simple_descriptor({4, 16, 32, 32},
                               make_op("reshape", {{"dims", {4, 16, 32, 1, 32, 1}}}),
                               make_op("multibroadcast", {{"out_lens", {4, 16, 32, 2, 32, 2}}}),
                               make_op("reshape", {{"dims", {4, 16, 64, 64}}}));

    EXPECT(desc.common_dims() == final_lens{4, 16, 32, 2, 32, 2});
    EXPECT(desc.common_dims({4, 16, 1, 1}) == final_lens{4, 16, 1, 2, 1, 2});
    EXPECT(desc.common_dims({4, 1, 32, 32}) == final_lens{4, 1, 32, 2, 32, 2});

    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1}, {2}, {4}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{0}, {1}, {2, 3}, {4, 5}});

    EXPECT(desc.to_common_from_src().generate() ==
           ops{make_op("unsqueeze", {{"axes", {3, 5}}}),
               make_op("multibroadcast", {{"out_lens", {4, 16, 32, 2, 32, 2}}})});
    EXPECT(desc.to_common_from_src().generate({4, 16, 1, 1}) ==
           ops{make_op("unsqueeze", {{"axes", {3, 5}}}),
               make_op("multibroadcast", {{"out_lens", {4, 16, 1, 2, 1, 2}}})});
    EXPECT(desc.to_common_from_src().generate({4, 1, 32, 32}) ==
           ops{make_op("unsqueeze", {{"axes", {3, 5}}}),
               make_op("multibroadcast", {{"out_lens", {4, 1, 32, 2, 32, 2}}})});

    EXPECT(desc.to_common_from_dst().generate() ==
           ops{make_op("reshape", {{"dims", {4, 16, 32, 2, 32, 2}}})});
    EXPECT(desc.to_common_from_dst().generate({4, 16, 1, 1}) ==
           ops{make_op("unsqueeze", {{"axes", {3, 5}}})});
    EXPECT(desc.to_common_from_dst().generate({4, 1, 64, 64}) ==
           ops{make_op("reshape", {{"dims", {4, 1, 32, 2, 32, 2}}})});

    EXPECT(desc.to_dst_from_common().generate() ==
           ops{make_op("reshape", {{"dims", {4, 16, 64, 64}}})});
    EXPECT(desc.to_dst_from_common().generate({4, 16, 1, 2, 1, 2}) ==
           ops{make_op("squeeze", {{"axes", {2, 4}}})});
    EXPECT(desc.to_dst_from_common().generate({4, 1, 32, 2, 32, 2}) ==
           ops{make_op("reshape", {{"dims", {4, 1, 64, 64}}})});
    EXPECT(desc.to_dst_from_common().generate({4, 16, 32, 1, 32, 1}) ==
           ops{make_op("squeeze", {{"axes", {3, 5}}})});

    EXPECT(desc.to_src_from_common().generate() == ops{make_op("squeeze", {{"axes", {3, 5}}})});
    EXPECT(desc.to_src_from_common().generate({4, 16, 1, 1, 1, 1}) ==
           ops{make_op("squeeze", {{"axes", {3, 4}}})});
    EXPECT(desc.to_src_from_common().generate({4, 1, 32, 1, 32, 1}) ==
           ops{make_op("squeeze", {{"axes", {3, 5}}})});
    EXPECT(desc.to_src_from_common().generate({4, 16, 32, 1, 32, 1}) ==
           ops{make_op("squeeze", {{"axes", {3, 5}}})});
    // The broadcasted common dims have no source axis, so they cant be rebased back
    EXPECT(desc.to_src_from_common().rebase({4, 16, 32, 2, 32, 2}).empty());
}

TEST_CASE(common_dims_reduce_unsqueeze_broadcast)
{
    auto desc = make_simple_descriptor({1, 1, 1, 3},
                                       make_op("unsqueeze", {{"axes", {3}}}),
                                       make_op("multibroadcast", {{"out_lens", {1, 1, 1, 2, 3}}}))
                    .rebase({1, 384, 480, 3}, true);

    EXPECT(desc.common_dims() == final_lens{1, 384, 480, 2, 3});
    EXPECT(desc.find_broadcasted_axes() == std::set<std::size_t>{1, 2});

    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1}, {2}, {4}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{0}, {1}, {2}, {3}, {4}});

    EXPECT(desc.to_common_from_src().generate({1, 384, 480, 3}) ==
           ops{make_op("unsqueeze", {{"axes", {3}}}),
               make_op("multibroadcast", {{"out_lens", {1, 384, 480, 2, 3}}})});
    EXPECT(desc.to_common_from_dst().generate({1, 1, 1, 2, 3}, true) == ops{});
    EXPECT(desc.to_dst_from_common().generate({1, 1, 1, 2, 3}) == ops{});

    EXPECT(desc.to_src_from_common().generate({1, 1, 1, 1, 3}) ==
           ops{make_op("squeeze", {{"axes", {3}}})});
    // The broadcasted common dim has no source axis, so it cant be rebased back
    EXPECT(desc.has_axisless_broadcast());
    EXPECT(desc.to_src_from_common().rebase({1, 1, 1, 2, 3}).empty());
    EXPECT(desc.to_src_from_common().rebase(desc.common_dims()).empty());
}

TEST_CASE(rebase_broadcast_detach_new_axis)
{
    // The broadcast is attributed to source axis 2 while it is 1, but once
    // that axis is rebased to 480 the broadcast becomes a new axis
    auto base_desc = make_simple_descriptor(
        {1, 1, 1, 3}, make_op("multibroadcast", {{"out_lens", {1, 1, 1, 2, 3}}}));
    EXPECT(not base_desc.has_axisless_broadcast());
    EXPECT(base_desc.find_broadcasted_axes() == std::set<std::size_t>{2});

    auto desc = base_desc.rebase({1, 384, 480, 3}, true);
    EXPECT(desc.common_dims() == final_lens{1, 384, 480, 2, 3});
    EXPECT(desc.find_broadcasted_axes() == std::set<std::size_t>{1, 2});
    EXPECT(desc.has_axisless_broadcast());
    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1}, {2}, {4}});
    EXPECT(desc.to_common_from_src().generate({1, 384, 480, 3}) ==
           ops{make_op("unsqueeze", {{"axes", {3}}}),
               make_op("multibroadcast", {{"out_lens", {1, 384, 480, 2, 3}}})});
    EXPECT(desc.to_src_from_common().rebase(desc.common_dims()).empty());
}

TEST_CASE(rebase_broadcast_reduced_axis)
{
    // Broadcasting a reduced axis back to its size stays attached to that axis
    auto desc = make_simple_descriptor({2, 32, 1},
                                       make_op("multibroadcast", {{"out_lens", {2, 32, 40960}}}))
                    .rebase({2, 32, 40960}, true);
    EXPECT(desc.common_dims() == final_lens{2, 32, 40960});
    EXPECT(desc.find_broadcasted_axes() == std::set<std::size_t>{2});
    EXPECT(not desc.has_axisless_broadcast());
    EXPECT(desc.to_src_from_common().generate({2, 32, 1}) == ops{});
}

TEST_CASE(common_dims_squeeze_1x1)
{
    auto desc = make_simple_descriptor({1, 1}, make_op("squeeze", {{"axes", {0}}}));
    desc.simplify();
    EXPECT(desc.common_dims() == final_lens{1, 1});
    EXPECT(desc.common_axes_map_from_src() == axes_map{{0}, {1}});
    EXPECT(desc.common_axes_map_from_dst() == axes_map{{0, 1}});
    EXPECT(desc.to_common_from_src().generate() == ops{});
    EXPECT(desc.to_common_from_dst().generate() == ops{make_op("unsqueeze", {{"axes", {1}}})});
    EXPECT(desc.to_dst_from_common().generate() == ops{make_op("squeeze", {{"axes", {0}}})});
    EXPECT(desc.to_src_from_common().generate() == ops{});
}

TEST_CASE(rebase_reshape_broadcast)
{
    auto base_desc =
        make_simple_descriptor({3, 4, 64, 1},
                               make_op("reshape", {{"dims", {12, 8, 8, 1, 1}}}),
                               make_op("multibroadcast", {{"out_lens", {12, 8, 8, 2, 2}}}));

    {
        auto desc = base_desc.rebase({3, 4, 64, 4});
        EXPECT(get_final_lens(desc) == final_lens{12, 8, 8, 2, 2});
        EXPECT(get_all_lens(desc) == all_lens{{3, 4}, {8}, {8}, {2}, {2}});
        EXPECT(desc.generate() == ops{make_op("reshape", {{"dims", {3, 4, 8, 8, 2, 2}}}),
                                      make_op("reshape", {{"dims", {12, 8, 8, 2, 2}}})});
    }

    {
        auto desc = base_desc.rebase({3, 5, 64, 1});
        EXPECT(get_final_lens(desc) == final_lens{15, 8, 8, 2, 2});
        EXPECT(get_all_lens(desc) == all_lens{{3, 5}, {8}, {8}, {2}, {2}});
        EXPECT(desc.generate() == ops{make_op("reshape", {{"dims", {3, 5, 8, 8, 1, 1}}}),
                                      make_op("reshape", {{"dims", {15, 8, 8, 1, 1}}}),
                                      make_op("multibroadcast", {{"out_lens", {15, 8, 8, 2, 2}}})});
    }

    {
        auto desc = base_desc.rebase({3, 4, 1, 1});
        EXPECT(get_final_lens(desc) == final_lens{12, 1, 1, 2, 2});
        EXPECT(get_all_lens(desc) == all_lens{{3, 4}, {1}, {1}, {2}, {2}});
        EXPECT(desc.generate() == ops{make_op("unsqueeze", {{"axes", {3, 5}}}),
                                      make_op("reshape", {{"dims", {12, 1, 1, 1, 1}}}),
                                      make_op("multibroadcast", {{"out_lens", {12, 1, 1, 2, 2}}})});
    }
}

TEST_CASE(rebase_unsqueeze_broadcast)
{
    auto base_desc =
        make_simple_descriptor({1, 3, 1, 1},
                               make_op("unsqueeze", {{"axes", {3, 5}}}),
                               make_op("multibroadcast", {{"out_lens", {1, 3, 256, 2, 256, 2}}}));

    {
        auto desc = base_desc.rebase({1, 3, 512, 512});
        EXPECT(get_final_lens(desc) == final_lens{1, 3, 256, 2, 256, 2});
        EXPECT(get_all_lens(desc) == all_lens{{1}, {3}, {256}, {2}, {256}, {2}});
        EXPECT(desc.generate() == ops{
                                      make_op("reshape", {{"dims", {1, 3, 256, 2, 256, 2}}}),
                                  });
    }

    {
        auto desc = base_desc.rebase({1, 16, 512, 512});
        EXPECT(get_final_lens(desc) == final_lens{1, 16, 256, 2, 256, 2});
        EXPECT(get_all_lens(desc) == all_lens{{1}, {16}, {256}, {2}, {256}, {2}});
        EXPECT(desc.generate() == ops{
                                      make_op("reshape", {{"dims", {1, 16, 256, 2, 256, 2}}}),
                                  });
    }
}

TEST_CASE(rebase_unsqueeze_broadcast_transpose)
{
    auto base_desc =
        make_simple_descriptor({1, 1, 1, 3},
                               make_op("unsqueeze", {{"axes", {3, 4}}}),
                               make_op("transpose", {{"permutation", {0, 5, 1, 2, 3, 4}}}),
                               make_op("multibroadcast", {{"out_lens", {1, 3, 256, 2, 256, 2}}}));

    {
        auto desc = base_desc.rebase({1, 512, 512, 3});
        EXPECT(get_final_lens(desc) == final_lens{1, 3, 256, 2, 256, 2});
        EXPECT(get_all_lens(desc) == all_lens{{1}, {3}, {256}, {2}, {256}, {2}});
        EXPECT(desc.generate() == ops{
                                      make_op("reshape", {{"dims", {1, 256, 2, 256, 2, 3}}}),
                                      make_op("transpose", {{"permutation", {0, 5, 1, 2, 3, 4}}}),
                                  });
    }
}

TEST_CASE(rebase_squeeze_broadcast_transpose)
{
    auto base_desc =
        make_simple_descriptor({1, 1, 1, 1, 1, 3},
                               make_op("squeeze", {{"axes", {2, 4}}}),
                               make_op("transpose", {{"permutation", {0, 3, 1, 2}}}),
                               make_op("multibroadcast", {{"out_lens", {1, 3, 512, 512}}}));

    {
        auto desc = base_desc.rebase({1, 256, 2, 256, 2, 3});
        EXPECT(get_final_lens(desc) == final_lens{1, 3, 512, 512});
        EXPECT(get_all_lens(desc) == all_lens{{1}, {3}, {256, 2}, {256, 2}});
        EXPECT(desc.generate() == ops{
                                      make_op("transpose", {{"permutation", {0, 5, 1, 2, 3, 4}}}),
                                      make_op("reshape", {{"dims", {1, 3, 512, 512}}}),
                                  });
    }
}

TEST_CASE(rebase_transpose_reshape_1s)
{
    auto base_desc =
        make_simple_descriptor({1, 3, 256, 2, 256, 2},
                               make_op("transpose", {{"permutation", {0, 2, 5, 3, 4, 1}}}),
                               make_op("reshape", {{"dims", {1, 512, 512, 3}}}));

    {
        auto desc = base_desc.rebase({1, 3, 1, 1, 1, 1});
        EXPECT(get_final_lens(desc) == final_lens{1, 1, 1, 3});
        EXPECT(get_all_lens(desc) == all_lens{{1}, {1, 1}, {1, 1}, {3}});
        EXPECT(desc.generate() == ops{
                                      make_op("transpose", {{"permutation", {0, 2, 5, 3, 4, 1}}}),
                                      make_op("squeeze", {{"axes", {1, 3}}}),
                                  });
    }
}

// Test cases specifically targeting different paths in adjust_axes_for_rebase

TEST_CASE(rebase_adjust_axes_basic_shortage)
{
    // Test shortage matching with broadcast excess
    // Original: {1, 16} broadcast to larger, then need to match with {1, 16}
    auto base_desc = make_simple_descriptor({1, 16},
                                            make_op("multibroadcast", {{"out_lens", {16, 16}}}),
                                            make_op("reshape", {{"dims", {2, 8, 16}}}));

    {
        // Rebase back to the original - should work
        auto desc = base_desc.rebase({1, 16});
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{2, 8, 16});
        EXPECT(get_all_lens(desc) == all_lens{{2}, {8}, {16}});
        auto generated = desc.generate();
        EXPECT(generated == ops{
                                make_op("unsqueeze", {{"axes", {1}}}),
                                make_op("multibroadcast", {{"out_lens", {2, 8, 16}}}),
                            });
    }
}

TEST_CASE(rebase_adjust_axes_multiple_groups)
{
    // Test multiple groups in group algorithms
    // Create transformation with multiple broadcast dimensions
    auto base_desc = make_simple_descriptor({1, 1, 32},
                                            make_op("multibroadcast", {{"out_lens", {4, 8, 32}}}),
                                            make_op("reshape", {{"dims", {2, 2, 2, 4, 32}}}));

    {
        // Multiple axes have shortages that need different handling
        auto desc = base_desc.rebase({1, 1, 32}, true); // Force broadcast mode
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{2, 2, 2, 4, 32});
        EXPECT(get_all_lens(desc) == all_lens{{2}, {2}, {2}, {4}, {32}});
        auto generated = desc.generate();
        EXPECT(generated == ops{
                                make_op("unsqueeze", {{"axes", {1, 3}}}),
                                make_op("multibroadcast", {{"out_lens", {2, 2, 2, 4, 32}}}),
                            });
    }
}

TEST_CASE(rebase_adjust_axes_hidden_swap_simple)
{
    // Simple test for hidden axis logic without complex transformations
    auto base_desc =
        make_simple_descriptor({2, 1, 16}, make_op("multibroadcast", {{"out_lens", {2, 8, 16}}}));

    {
        // The broadcast axis becomes hidden when rebasing
        auto desc = base_desc.rebase({2, 1, 16}, true);
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{2, 8, 16});
        EXPECT(get_all_lens(desc) == all_lens{{2}, {8}, {16}});
        EXPECT(desc.find_broadcasted_axes().size() == 1); // Should have hidden axis at 1
        auto generated = desc.generate();
        EXPECT(generated == ops{
                                make_op("multibroadcast", {{"out_lens", {2, 8, 16}}}),
                            });
    }
}

TEST_CASE(rebase_adjust_axes_axis_movement)
{
    // Test axis movement and insertion logic (subs_to_insert path)
    auto base_desc = make_simple_descriptor({8, 1},
                                            make_op("reshape", {{"dims", {2, 4, 1}}}),
                                            make_op("multibroadcast", {{"out_lens", {2, 4, 16}}}));

    {
        // Rebase to something compatible
        auto desc = base_desc.rebase({8, 1});
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{2, 4, 16});
        EXPECT(get_all_lens(desc) == all_lens{{2}, {4}, {16}});
        auto generated = desc.generate();
        EXPECT(generated == ops{
                                make_op("reshape", {{"dims", {2, 4, 1}}}),
                                make_op("multibroadcast", {{"out_lens", {2, 4, 16}}}),
                            });
    }
}

TEST_CASE(rebase_adjust_axes_group_unique_hidden)
{
    // Test group_unique with hidden axis groups
    auto base_desc = make_simple_descriptor(
        {1, 1, 1, 16}, make_op("multibroadcast", {{"out_lens", {2, 4, 8, 16}}}));

    {
        // Multiple hidden axes that need grouping and sorting
        auto desc = base_desc.rebase({1, 1, 1, 16}, true);
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{2, 4, 8, 16});
        EXPECT(get_all_lens(desc) == all_lens{{2}, {4}, {8}, {16}});
        EXPECT(desc.find_broadcasted_axes().size() == 3); // Three broadcast axes
        auto generated = desc.generate();
        EXPECT(generated == ops{
                                make_op("multibroadcast", {{"out_lens", {2, 4, 8, 16}}}),
                            });
    }
}

TEST_CASE(rebase_no_axis_subdimensions)
{
    // Test the logic for subdimensions with no axis (pure broadcasts)
    auto base_desc = make_simple_descriptor({1},
                                            make_op("multibroadcast", {{"out_lens", {16}}}),
                                            make_op("reshape", {{"dims", {2, 8}}}));

    {
        // The no-axis subdimension should be considered for excess
        auto desc = base_desc.rebase({16});
        EXPECT(get_final_lens(desc) == final_lens{2, 8});
        EXPECT(desc.generate() == ops{
                                      make_op("reshape", {{"dims", {2, 8}}}),
                                  });
    }
}

TEST_CASE(rebase_adjust_axes_insert_and_sort)
{
    // Test subs_to_insert path and moved axes sorting
    auto base_desc = make_simple_descriptor({16, 1},
                                            make_op("reshape", {{"dims", {2, 8, 1}}}),
                                            make_op("multibroadcast", {{"out_lens", {2, 8, 32}}}),
                                            make_op("reshape", {{"dims", {2, 256}}}));

    {
        // Use the original shape for rebase
        auto desc = base_desc.rebase({16, 1});
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{2, 256});
        EXPECT(get_all_lens(desc) == all_lens{{2}, {8, 32}});
        auto generated = desc.generate();
        EXPECT(generated == ops{
                                make_op("reshape", {{"dims", {2, 8, 1}}}),
                                make_op("multibroadcast", {{"out_lens", {2, 8, 32}}}),
                                make_op("reshape", {{"dims", {2, 256}}}),
                            });
    }
}

TEST_CASE(rebase_adjust_axes_group_unique_segments)
{
    // Test multiple segments in group_unique with different hidden axis groups
    auto base_desc = make_simple_descriptor({1, 1, 32},
                                            make_op("multibroadcast", {{"out_lens", {8, 4, 32}}}),
                                            make_op("reshape", {{"dims", {2, 4, 4, 32}}}));

    {
        // Multiple groups for group_unique to process
        auto desc = base_desc.rebase({1, 1, 32}, true);
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{2, 4, 4, 32});
        EXPECT(get_all_lens(desc) == all_lens{{2}, {4}, {4}, {32}});
        auto generated = desc.generate();
        EXPECT(generated == ops{
                                make_op("unsqueeze", {{"axes", {1}}}),
                                make_op("multibroadcast", {{"out_lens", {2, 4, 4, 32}}}),
                            });
    }
}

TEST_CASE(rebase_adjust_axes_many_hidden_groups)
{
    // Test with >3 groups of hidden axes to exercise group_unique sorting thoroughly
    auto base_desc =
        make_simple_descriptor({1, 1, 1, 1, 1, 16},
                               make_op("multibroadcast", {{"out_lens", {2, 3, 4, 5, 6, 16}}}),
                               make_op("reshape", {{"dims", {2, 3, 2, 2, 5, 2, 3, 16}}}));

    {
        // 5 broadcast axes that become hidden, creating multiple groups
        auto desc = base_desc.rebase({1, 1, 1, 1, 1, 16}, true);
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{2, 3, 2, 2, 5, 2, 3, 16});
        EXPECT(get_all_lens(desc) == all_lens{{2}, {3}, {2}, {2}, {5}, {2}, {3}, {16}});
        // Should have 5 hidden axes
        EXPECT(desc.find_broadcasted_axes().size() == 5);
        auto generated = desc.generate();
        EXPECT(generated ==
               ops{
                   make_op("unsqueeze", {{"axes", {3, 6}}}),
                   make_op("multibroadcast", {{"out_lens", {2, 3, 2, 2, 5, 2, 3, 16}}}),
               });
    }
}

TEST_CASE(rebase_adjust_axes_many_moved_groups)
{
    // Test with >3 groups where axes need to be moved and sorted
    // This creates a complex scenario with multiple shortage/excess pairs
    auto base_desc =
        make_simple_descriptor({1, 1, 1, 1, 64},
                               make_op("multibroadcast", {{"out_lens", {8, 4, 2, 6, 64}}}),
                               make_op("reshape", {{"dims", {2, 4, 2, 2, 2, 3, 2, 2, 32}}}));

    {
        // Multiple axes with different shortage/excess patterns - use broadcast mode
        auto desc = base_desc.rebase({1, 1, 1, 1, 64}, true);
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{2, 4, 2, 2, 2, 3, 2, 2, 32});
        EXPECT(get_all_lens(desc) == all_lens{{2}, {4}, {2}, {2}, {2}, {3}, {2}, {2}, {32}});
        auto generated = desc.generate();
        EXPECT(generated ==
               ops{
                   make_op("reshape", {{"dims", {1, 1, 1, 1, 1, 1, 1, 2, 32}}}),
                   make_op("multibroadcast", {{"out_lens", {2, 4, 2, 2, 2, 3, 2, 2, 32}}}),
               });
    }
}

TEST_CASE(rebase_adjust_squeeze_unsqueeze_broadcast)
{
    auto base_desc = make_simple_descriptor(
        {1, 1, 1, 1, 1, 1, 32, 1, 1, 1, 1, 1},
        make_op("squeeze", {{"axes", {1, 2, 3, 4, 5, 7, 8, 9, 10}}}),
        make_op("unsqueeze", {{"axes", {1, 2, 3, 4, 5, 7, 8, 10, 11}}}),
        make_op("multibroadcast", {{"out_lens", {1, 1, 1, 1, 1, 1, 32, 10, 16, 1, 90, 160}}}));

    {
        auto desc = base_desc.rebase({1, 1, 1, 1, 1, 1, 32, 10, 16, 1, 90, 160});
        EXPECT(not desc.empty());
        EXPECT(get_final_lens(desc) == final_lens{1, 1, 1, 1, 1, 1, 32, 10, 16, 1, 90, 160});
        EXPECT(get_all_lens(desc) ==
               all_lens{{1}, {1}, {1}, {1}, {1}, {1}, {32}, {10}, {16}, {1}, {90}, {160}});
        EXPECT(desc.generate() == ops{});
    }
}

TEST_CASE(invert_squeeze)
{
    EXPECT(check_invert({2, 8, 1}, {make_op("squeeze", {{"axes", {2}}})}) ==
           ops{make_op("unsqueeze", {{"axes", {2}}})});
    EXPECT(check_invert({1, 2, 8}, {make_op("squeeze", {{"axes", {0}}})}) ==
           ops{make_op("unsqueeze", {{"axes", {0}}})});
    EXPECT(check_invert({2, 8}, {make_op("unsqueeze", {{"axes", {1}}})}) ==
           ops{make_op("squeeze", {{"axes", {1}}})});
}

TEST_CASE(invert_reshape)
{
    EXPECT(check_invert({2, 4, 3}, {make_op("reshape", {{"dims", {8, 3}}})}) ==
           ops{make_op("reshape", {{"dims", {2, 4, 3}}})});
    EXPECT(check_invert({8, 3}, {make_op("reshape", {{"dims", {2, 4, 3}}})}) ==
           ops{make_op("reshape", {{"dims", {8, 3}}})});
    // Splitting an axis and then merging it needs two reshapes
    EXPECT(check_invert({2, 32, 2560}, {make_op("reshape", {{"dims", {2, 1280, 8, 8}}})}) ==
           ops{make_op("reshape", {{"dims", {2, 32, 40, 8, 8}}}),
               make_op("reshape", {{"dims", {2, 32, 2560}}})});
}

TEST_CASE(invert_transpose)
{
    EXPECT(check_invert({2, 4}, {make_op("transpose", {{"permutation", {1, 0}}})}) ==
           ops{make_op("transpose", {{"permutation", {1, 0}}})});
    EXPECT(check_invert({2, 4, 8}, {make_op("transpose", {{"permutation", {1, 2, 0}}})}) ==
           ops{make_op("transpose", {{"permutation", {2, 0, 1}}})});
}

TEST_CASE(invert_multiple)
{
    EXPECT(check_invert({2, 4, 3},
                        {make_op("reshape", {{"dims", {8, 3}}}),
                         make_op("transpose", {{"permutation", {1, 0}}})}) ==
           ops{make_op("reshape", {{"dims", {3, 2, 4}}}),
               make_op("transpose", {{"permutation", {1, 2, 0}}})});
    EXPECT(check_invert({2, 4, 1},
                        {make_op("squeeze", {{"axes", {2}}}),
                         make_op("transpose", {{"permutation", {1, 0}}})}) ==
           ops{make_op("unsqueeze", {{"axes", {1}}}),
               make_op("transpose", {{"permutation", {2, 0, 1}}})});
}

TEST_CASE(invert_contiguous)
{
    // A contiguous does not change the dimensions so it is ignored
    EXPECT(check_invert({2, 8, 1},
                        {make_op("contiguous"),
                         make_op("squeeze", {{"axes", {2}}}),
                         make_op("contiguous")}) == ops{make_op("unsqueeze", {{"axes", {2}}})});
}

TEST_CASE(invert_broadcast)
{
    // A broadcast duplicates elements so it has no inverse
    EXPECT(migraphx::shape_transform_descriptor::create(
               {2, 1}, {make_op("multibroadcast", {{"out_lens", {2, 4}}})})
               .invert()
               .empty());
    EXPECT(migraphx::shape_transform_descriptor::create(
               {2}, {make_op("broadcast", {{"axis", 0}, {"out_lens", {2, 4}}})})
               .invert()
               .empty());
}

TEST_CASE(invert_empty) { EXPECT(migraphx::shape_transform_descriptor{}.invert().empty()); }

TEST_CASE(generate_shape_transforms_for)
{
    EXPECT(generate_for({3}, {1}, {3}) == ops{});
    EXPECT(generate_for({3}, {0}, {1}) == ops{make_op("multibroadcast", {{"out_lens", {3}}})});
    EXPECT(generate_for({3}, {3}, {9}) ==
           ops{
               make_op("reshape", {{"dims", {3, 3}}}),
               make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}),
           });

    EXPECT(generate_for({3, 4, 5, 2}, {2, 0, 0, 1}, {6}) ==
           ops{
               make_op("reshape", {{"dims", {3, 1, 1, 2}}}),
               make_op("multibroadcast", {{"out_lens", {3, 4, 5, 2}}}),
           });
    EXPECT(generate_for({3, 2}, {3, 0}, {9}) ==
           ops{
               make_op("reshape", {{"dims", {3, 1, 3}}}),
               make_op("multibroadcast", {{"out_lens", {3, 2, 3}}}),
               make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {1}}}),
           });

    EXPECT(generate_for({3, 2}, {2, 1}, {6}) == ops{
                                                    make_op("reshape", {{"dims", {3, 2}}}),
                                                });

    EXPECT(generate_for({3, 2}, {1, 3}, {6}) == ops{
                                                    make_op("reshape", {{"dims", {2, 3}}}),
                                                    make_op("transpose", {{"permutation", {1, 0}}}),
                                                });

    EXPECT(generate_for({2, 2, 2, 2, 3}, {0, 2, 0, 1, 0}, {4}) ==
           ops{
               make_op("reshape", {{"dims", {2, 1, 2, 1}}}),
               make_op("multibroadcast", {{"out_lens", {2, 2, 2, 2, 3}}}),
           });

    EXPECT(generate_for({2, 2, 3}, {4, 1, 0}, {8}) ==
           ops{
               make_op("reshape", {{"dims", {2, 4}}}),
               make_op("broadcast", {{"axis", 0}, {"out_lens", {2, 4, 3}}}),
               make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}),
           });

    EXPECT(generate_for({2, 3, 4, 1}, {4, 16, 1, 1}, {48}) ==
           ops{
               make_op("reshape", {{"dims", {3, 4, 4, 1}}}),
               make_op("transpose", {{"permutation", {1, 0, 2, 3}}}),
               make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}),
           });
}

TEST_CASE(generate_shape_transforms_for_overlap)
{
    // TODO: Overlaping strides not supported yet, need to support something like torch.unfold.

    // Case 1: {2, 3} with strides {1, 1} - overlapping rows
    // Row 0 accesses [0, 1, 2], Row 1 accesses [1, 2, 3]
    // Total elements needed: 4 (exactly matches input size)
    EXPECT(generate_for({2, 3}, {1, 1}, {4}) == std::nullopt);
    // EXPECT(generate_for({2, 3}, {1, 1}, {4}) ==
    //        ops{
    //            make_op("broadcast", {{"axis", 0}, {"out_lens", {2, 4}}}),
    //            make_op("reshape", {{"dims", {8}}}),
    //            make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {4}}}),
    //            make_op("reshape", {{"dims", {4}}}),
    //            make_op("reshape", {{"dims", {2, 2}}}),
    //            make_op("multibroadcast", {{"out_lens", {2, 3}}}),
    //            make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}),
    //        });

    // Case 2: {3, 2, 1} with strides {3, 2, 1}
    // Element at (i,j,k) is at index i*3 + j*2 + k*1
    // Max index is (2,1,0) = 2*3 + 1*2 + 0*1 = 8
    // So we need 9 elements total (indices 0-8)
    EXPECT(generate_for({3, 2, 1}, {3, 2, 1}, {9}) == std::nullopt);
    // EXPECT(generate_for({3, 2, 1}, {3, 2, 1}, {9}) ==
    //        ops{
    //            make_op("reshape", {{"dims", {9}}}),
    //            // Extract the specific pattern of elements based on strides
    //            make_op("reshape", {{"dims", {3, 3}}}),
    //            make_op("transpose", {{"permutation", {1, 0}}}),
    //            make_op("reshape", {{"dims", {3, 3}}}),
    //            make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}),
    //            make_op("reshape", {{"dims", {3, 2}}}),
    //            make_op("multibroadcast", {{"out_lens", {3, 2, 1}}}),
    //        });
}

TEST_CASE(generate_shape_transforms_for_offset)
{
    EXPECT(generate_for({3, 1}, {4, 1}, {30}, 1) ==
           ops{
               make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {24}}}),
               make_op("reshape", {{"dims", {2, 3, 4}}}),
               make_op("slice", {{"axes", {0, 2}}, {"starts", {0, 1}}, {"ends", {1, 2}}}),
           });

    EXPECT(generate_for({3, 1}, {5, 1}, {30}, 1) ==
           ops{
               make_op("reshape", {{"dims", {2, 3, 5}}}),
               make_op("slice", {{"axes", {0, 2}}, {"starts", {0, 1}}, {"ends", {1, 2}}}),
           });

    EXPECT(generate_for({3, 2}, {10, 1}, {60}, 1) ==
           ops{
               make_op("reshape", {{"dims", {2, 3, 10}}}),
               make_op("slice", {{"axes", {0, 2}}, {"starts", {0, 1}}, {"ends", {1, 3}}}),
           });

    EXPECT(generate_for({4, 3, 2}, {24, 4, 1}, {96}, 5) ==
           ops{
               make_op("reshape", {{"dims", {4, 6, 4}}}),
               make_op("slice", {{"axes", {1, 2}}, {"starts", {1, 1}}, {"ends", {4, 3}}}),
           });
}

TEST_CASE(is_transposed_basic)
{
    EXPECT(make_simple_descriptor({2, 3, 4}, make_op("transpose", {{"permutation", {0, 2, 1}}}))
               .is_transposed());
    EXPECT(not make_simple_descriptor({2, 3, 4}, make_op("reshape", {{"dims", {2, 12}}}))
                   .is_transposed());
    EXPECT(not make_simple_descriptor({2, 3, 4}, make_op("reshape", {{"dims", {2, 3, 2, 2}}}))
                   .is_transposed());
}

TEST_CASE(is_transposed_cancelled)
{
    // Two transposes that compose to the identity
    EXPECT(not make_simple_descriptor({2, 3, 4},
                                      make_op("transpose", {{"permutation", {0, 2, 1}}}),
                                      make_op("transpose", {{"permutation", {0, 2, 1}}}))
                   .is_transposed());
}

TEST_CASE(is_transposed_1_dim)
{
    // Moving a 1 dimension doesnt reorder any data
    EXPECT(not make_simple_descriptor({1, 3, 4}, make_op("transpose", {{"permutation", {1, 2, 0}}}))
                   .is_transposed());
}

TEST_CASE(is_transposed_split)
{
    // Split then swap the split dimensions
    EXPECT(make_simple_descriptor({6, 4},
                                  make_op("reshape", {{"dims", {2, 3, 4}}}),
                                  make_op("transpose", {{"permutation", {1, 0, 2}}}))
               .is_transposed());
}

TEST_CASE(rebase_broadcast_1d_to_higher_rank)
{
    // As simplify_reshapes creates it for a slice of a shape vector broadcast to {1, 12, 1, 1}.
    // Only the first axis comes from the 1-D input, so it rebases onto a length of 4.
    auto desc = shape_transform_descriptor::create(
        {1}, {make_op("multibroadcast", {{"out_lens", {1, 12, 1, 1}}})});
    auto rebased = desc.rebase({4});
    EXPECT(not rebased.empty());
    EXPECT(rebased.lens() == std::vector<std::size_t>{4, 12, 1, 1});
    EXPECT(compute_dims({4}, rebased.generate()) == std::vector<std::size_t>{4, 12, 1, 1});
}

TEST_CASE(is_collapsing_basic)
{
    EXPECT(
        make_simple_descriptor({2, 3, 4}, make_op("reshape", {{"dims", {6, 4}}})).is_collapsing());
    EXPECT(make_simple_descriptor({2, 3, 4}, make_op("reshape", {{"dims", {24}}})).is_collapsing());
    EXPECT(not make_simple_descriptor({2, 3, 4}, make_op("reshape", {{"dims", {2, 3, 2, 2}}}))
                   .is_collapsing());
}

TEST_CASE(is_collapsing_1_dims)
{
    EXPECT(not make_simple_descriptor({2, 3, 4}, make_op("unsqueeze", {{"axes", {0}}}))
                   .is_collapsing());
    EXPECT(
        not make_simple_descriptor({1, 3, 4}, make_op("squeeze", {{"axes", {0}}})).is_collapsing());
    // Merging with a 1 dimension isnt collapsing
    EXPECT(not make_simple_descriptor({1, 3, 4}, make_op("reshape", {{"dims", {3, 4}}}))
                   .is_collapsing());
}

TEST_CASE(is_collapsing_transposed)
{
    EXPECT(not make_simple_descriptor({2, 3, 4}, make_op("transpose", {{"permutation", {2, 0, 1}}}))
                   .is_collapsing());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
