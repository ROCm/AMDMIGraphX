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

#include <migraphx/shape.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/common.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/stringutils.hpp>
#include <array>
#include <algorithm>
#include <numeric>
#include <migraphx/verify.hpp>
#include "test.hpp"

using dd = migraphx::shape::dynamic_dimension;
using migraphx::sym::lit;
using migraphx::sym::var;

TEST_CASE(test_shape_default)
{
    migraphx::shape s{};
    EXPECT(s.elements() == 0);
    EXPECT(s.bytes() == 0);
}

TEST_CASE(test_dyn_4arg_constructor)
{
    migraphx::shape s0{migraphx::shape::float_type, {1, 4, 4}, {4, 4, 4}, {{}, {}, {}}};
    migraphx::shape s1{migraphx::shape::float_type, {1, 4, 4}, {4, 4, 4}, {}};
    std::vector<migraphx::shape::dynamic_dimension> expected_dyn_dims = {{1, 4}, {4, 4}, {4, 4}};
    EXPECT(s0.dynamic());
    EXPECT(s0.dyn_dims() == expected_dyn_dims);
    EXPECT(s1.dynamic());
    EXPECT(s1.dyn_dims() == expected_dyn_dims);
}

TEST_CASE(test_dyn_4arg_constructor_empty)
{
    std::vector<std::size_t> mins;
    std::vector<std::size_t> maxes;
    std::vector<std::set<std::size_t>> opts;
    migraphx::shape empty_dims{migraphx::shape::int32_type, mins, maxes, opts};

    std::vector<migraphx::shape::dynamic_dimension> expected_dyn_dims = {};
    EXPECT(empty_dims.dyn_dims() == expected_dyn_dims);
}

TEST_CASE(test_shape_assign)
{
    migraphx::shape s1{migraphx::shape::float_type, {100, 32, 8, 8}};
    migraphx::shape s2 = s1; // NOLINT
    EXPECT(s1 == s2);
    EXPECT(not(s1 != s2));
}

TEST_CASE(test_shape_packed_default)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_standard)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2, 3}, {6, 3, 1}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_standard_singleton_dim)
{
    migraphx::shape s{migraphx::shape::float_type, {5, 1, 8}, {8, 4, 1}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_standard_stray_singleton_dim)
{
    // A shape can be transposed (nonzero strides out of order) but still be considered
    // standard if the only out-of-order strides are on axes with a length of 1.
    migraphx::shape s{migraphx::shape::float_type, {5, 1, 1, 8}, {8, 3, 4, 1}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_min_max_opt)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2, 3}, {6, 3, 1}};
    EXPECT(s.min_lens() == s.lens());
    EXPECT(s.max_lens() == s.lens());
    EXPECT(s.opt_lens().empty());
}

TEST_CASE(test_shape_dynamic_fixed)
{
    migraphx::shape s{migraphx::shape::float_type, {{2, 2}, {2, 2}, {3, 3}}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
    EXPECT(s.dynamic());
    EXPECT(s.dyn_dims().size() == 3);
    EXPECT(s.dyn_dims().at(0).is_fixed());
    EXPECT(not s.dyn_dims().at(0).has_optimal());
    EXPECT(s.min_lens() == std::vector<std::size_t>{2, 2, 3});
    EXPECT(s.max_lens() == std::vector<std::size_t>{2, 2, 3});
    std::vector<std::set<std::size_t>> e_opt_lens = {{}, {}, {}};
    EXPECT(s.opt_lens() == e_opt_lens);
    EXPECT(s.bytes() == 2 * 2 * 3 * sizeof(float));
}

TEST_CASE(test_shape_dynamic_not_fixed)
{
    using migraphx::shape;
    std::vector<shape::dynamic_dimension> dims = {};
    dims.push_back(shape::dynamic_dimension{2, 5, {2}});
    dims.push_back(shape::dynamic_dimension{2, 8});
    migraphx::shape s{migraphx::shape::float_type, dims};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
    EXPECT(s.dynamic());
    EXPECT(s.dyn_dims().size() == 2);
    EXPECT(not s.dyn_dims().at(0).is_fixed());
    EXPECT(s.dyn_dims().at(0).has_optimal());
    EXPECT(s.min_lens() == std::vector<std::size_t>{2, 2});
    EXPECT(s.max_lens() == std::vector<std::size_t>{5, 8});
    EXPECT(s.opt_lens() == std::vector<std::set<std::size_t>>{{2}, {}});
    EXPECT(s.bytes() == 5 * 8 * sizeof(float));
}

TEST_CASE(test_shape_dynamic_compares)
{
    using migraphx::shape;
    auto a = shape::dynamic_dimension{2, 5, {2}};
    auto c = shape::dynamic_dimension{2, 5, {2}};
    auto d = shape::dynamic_dimension{3, 8};
    EXPECT(a == c);
    EXPECT(a != d);

    migraphx::shape s0{shape::float_type, {a, d}};
    migraphx::shape s1 = s0;
    migraphx::shape s2{shape::float_type, {a, d}};
    migraphx::shape s3{shape::int32_type, {a}};
    EXPECT(s0 == s1);
    EXPECT(s0 == s2);
    EXPECT(s0 != s3);

    std::stringstream ss0;
    std::stringstream ss1;
    std::stringstream ss3;
    ss0 << s0;
    ss1 << s1;
    ss3 << s3;
    EXPECT(ss0.str() == ss1.str());
    EXPECT(ss0.str() != ss3.str());
}

TEST_CASE(dynamic_shape_element_space)
{
    migraphx::shape s{migraphx::shape::float_type, {{1, 10}, {3, 20, {3}}}};
    EXPECT(s.element_space() == 200);
}

TEST_CASE(dynamic_shape_element_space_overflow0)
{
    std::size_t max_val = std::numeric_limits<std::size_t>::max();
    migraphx::shape s{migraphx::shape::float_type, {{0, max_val}, {0, max_val}}};
    EXPECT(s.element_space() == max_val);
}

TEST_CASE(dynamic_shape_element_space_overflow1)
{
    std::size_t max_val   = std::numeric_limits<std::size_t>::max();
    std::size_t large_val = max_val / 10;
    migraphx::shape s{migraphx::shape::float_type, {{0, large_val}, {0, large_val}}};
    EXPECT(s.element_space() == max_val);
}

TEST_CASE(dynamic_shape_element_space_zero)
{
    std::size_t large_val = std::numeric_limits<std::size_t>::max() / 10;
    migraphx::shape s{migraphx::shape::float_type, {{0, large_val}, {0, large_val}, {0, 0}}};
    EXPECT(s.element_space() == 0);
}

TEST_CASE(dynamic_dimension_size_t_compares)
{
    using migraphx::shape;
    auto a = shape::dynamic_dimension{2, 2, {2}};
    EXPECT(a == 2);
    EXPECT(a != 3);
    EXPECT(static_cast<std::size_t>(2) == a);
    EXPECT(static_cast<std::size_t>(3) != a);

    auto b = shape::dynamic_dimension{2, 4};
    EXPECT(b != 2);
    EXPECT(static_cast<std::size_t>(2) != b);
}

TEST_CASE(dynamic_dimension_add_sub_fixed)
{
    using migraphx::shape;
    auto a = shape::dynamic_dimension{2, 5, {2}};

    a += 3;
    EXPECT(a == shape::dynamic_dimension{5, 8, {5}});
    a -= 3;
    EXPECT(a == shape::dynamic_dimension{2, 5, {2}});

    auto b = shape::dynamic_dimension{3, 6, {3}};
    EXPECT((a + 1) == b);
    EXPECT((1 + a) == b);
    EXPECT((b - 1) == a);

    auto c = shape::dynamic_dimension{4, 7, {4}};
    EXPECT((a + 2) == c);
    EXPECT((2 + a) == c);
    EXPECT((c - 2) == a);

    auto d = shape::dynamic_dimension{4, 8};
    auto e = shape::dynamic_dimension{2, 6};
    EXPECT((d - 2) == e);
    EXPECT((e + 2) == d);
    EXPECT((2 + e) == d);
}

TEST_CASE(dynamic_dimension_mul_fixed)
{
    using migraphx::shape;
    auto a = shape::dynamic_dimension{2, 5, {2}};

    a *= 3;
    EXPECT(a == shape::dynamic_dimension{6, 15, {6}});

    auto b = shape::dynamic_dimension{3, 6, {3}};
    EXPECT((b * 1) == b);
    EXPECT((b * 0) == shape::dynamic_dimension{0, 0, {0}});
}

TEST_CASE(dynamic_dimension_intersection)
{
    using migraphx::shape;
    auto a   = shape::dynamic_dimension{2, 5, {2, 5}};
    auto b   = shape::dynamic_dimension{3, 4};
    auto aib = a.intersection(b);
    auto bia = b.intersection(a);
    EXPECT(aib.has_value());
    EXPECT(bia.has_value());
    EXPECT(aib.value() == shape::dynamic_dimension{3, 4});
    EXPECT(aib.value() == bia.value());

    auto c   = shape::dynamic_dimension{3, 8};
    auto cia = c.intersection(a);
    EXPECT(cia.value() == shape::dynamic_dimension{3, 5});

    auto d   = shape::dynamic_dimension{8, 10};
    auto dib = d.intersection(b);
    EXPECT(not dib.has_value());

    auto e   = shape::dynamic_dimension{4, 10};
    auto eib = e.intersection(b);
    EXPECT(eib.value() == shape::dynamic_dimension{4, 4});

    auto f   = shape::dynamic_dimension{0, std::numeric_limits<std::size_t>::max()};
    auto fib = f.intersection(b);
    EXPECT(fib.value() == shape::dynamic_dimension{3, 4});
}

TEST_CASE(dynamic_dimension_intersection_symbolic_error)
{
    auto k1 = var("k1", {1, 128});
    auto k2 = var("k2", {1, 128});
    dd a{k1};
    dd b{k2};
    EXPECT(test::throws([&] { a.intersection(a); }));
    EXPECT(test::throws([&] { a.intersection(b); }));
}

TEST_CASE(dynamic_dimension_intersection_symbolic_range_error)
{
    auto k = var("k", {1, 128});
    dd a{k};
    dd b{1, 64};
    EXPECT(test::throws([&] { a.intersection(b); }));
    EXPECT(test::throws([&] { b.intersection(a); }));
}

TEST_CASE(dynamic_dimension_serialize)
{
    using migraphx::shape;
    auto a  = shape::dynamic_dimension{2, 5, {2, 3}};
    auto b  = shape::dynamic_dimension{3, 6, {3}};
    auto v1 = migraphx::to_value(a);
    auto v2 = migraphx::to_value(b);
    EXPECT(v1 != v2);
    auto c = migraphx::from_value<shape::dynamic_dimension>(v1);
    EXPECT(a == c);
    auto d = migraphx::from_value<shape::dynamic_dimension>(v2);
    EXPECT(b == d);
}

TEST_CASE(test_shape_dynamic_errors)
{
    using migraphx::shape;
    std::vector<shape::dynamic_dimension> dims = {};
    dims.push_back(shape::dynamic_dimension{2, 5, {2}});
    dims.push_back(shape::dynamic_dimension{2, 8});
    migraphx::shape s{shape::float_type, dims};
    EXPECT(test::throws([&] { s.elements(); }));
    EXPECT(test::throws([&] { s.index({0, 1}); }));
    EXPECT(test::throws([&] { s.index(1); }));
    EXPECT(test::throws([&] { s.index(std::vector<std::size_t>{0, 1}); }));
    EXPECT(test::throws([&] { s.with_lens({3, 5}); }));
    EXPECT(test::throws([&] { s.with_lens(shape::float_type, {3, 5}); }));
    EXPECT(test::throws([&] { s.lens(); }));
    EXPECT(test::throws([&] { s.strides(); }));
}

TEST_CASE(test_shape_static_dyn_dim_error)
{
    using migraphx::shape;
    migraphx::shape s{shape::float_type, {2, 3, 4}};
    EXPECT(test::throws([&] { s.dyn_dims(); }));
}

TEST_CASE(test_shape_dynamic_serialize)
{
    using migraphx::shape;
    std::vector<shape::dynamic_dimension> dims1 = {};
    dims1.push_back(shape::dynamic_dimension{2, 5, {2}});
    dims1.push_back(shape::dynamic_dimension{2, 8});
    migraphx::shape s1{shape::float_type, dims1};
    auto v1 = migraphx::to_value(s1);

    std::vector<shape::dynamic_dimension> dims2 = {};
    dims2.push_back(shape::dynamic_dimension{2, 5, {2}});
    migraphx::shape s2{shape::uint64_type, dims2};
    auto v2 = migraphx::to_value(s2);
    EXPECT(v1 != v2);

    auto s3 = migraphx::from_value<shape>(v1);
    EXPECT(s3 == s1);
    auto s4 = migraphx::from_value<shape>(v2);
    EXPECT(s4 == s2);
    EXPECT(s3 != s4);
}

TEST_CASE(any_of_dynamic_true)
{
    std::vector<migraphx::shape> sub_shapes = {};
    sub_shapes.push_back(migraphx::shape{migraphx::shape::float_type, {{1, 4}, {4, 4}}});
    sub_shapes.push_back(migraphx::shape{migraphx::shape::float_type, {3, 4, 5}});
    migraphx::shape s0{sub_shapes};
    EXPECT(s0.any_of_dynamic());

    sub_shapes = {};
    sub_shapes.push_back(migraphx::shape{migraphx::shape::float_type, {{1, 1}, {4, 4}}});
    sub_shapes.push_back(migraphx::shape{migraphx::shape::float_type, {3, 4, 5}});
    migraphx::shape s1{sub_shapes};
    EXPECT(s1.any_of_dynamic());
}

TEST_CASE(any_of_dynamic_false)
{
    std::vector<migraphx::shape> sub_shapes = {};
    sub_shapes.push_back(migraphx::shape{migraphx::shape::float_type, {1, 4}});
    sub_shapes.push_back(migraphx::shape{migraphx::shape::float_type, {3, 4, 5}});
    migraphx::shape s{sub_shapes};
    EXPECT(not s.any_of_dynamic());
}

TEST_CASE(test_shape_packed)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2}, {2, 1}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_ndim_static)
{
    migraphx::shape s0{migraphx::shape::float_type, {2, 2}};
    EXPECT(s0.ndim() == 2);

    migraphx::shape s1{migraphx::shape::float_type, {1, 2, 4, 4}};
    EXPECT(s1.ndim() == 4);

    migraphx::shape s2{migraphx::shape::float_type, {2, 4, 4, 1, 3}};
    EXPECT(s2.ndim() == 5);
}

TEST_CASE(test_shape_ndim_dyn)
{
    migraphx::shape s0{migraphx::shape::float_type, {{2, 2}, {2, 2}}};
    EXPECT(s0.ndim() == 2);

    migraphx::shape s1{migraphx::shape::float_type, {{1, 1}, {2, 4}, {2, 4}, {2, 4}}};
    EXPECT(s1.ndim() == 4);

    migraphx::shape s2{migraphx::shape::float_type, {{1, 1}, {2, 4}, {2, 4}, {1, 1}, {3, 3}}};
    EXPECT(s2.ndim() == 5);
}

TEST_CASE(test_shape_non_packed_single_dim)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 64, 35, 35}, {156800, 1225, 35, 1}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_transposed1)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2}, {1, 2}};
    EXPECT(not s.standard());
    EXPECT(s.packed());
    EXPECT(s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_transposed2)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 1, 1, 1, 2}, {2, 2, 2, 2, 1}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_static_to_dynamic)
{
    migraphx::shape s0{migraphx::shape::float_type, {1, 2, 4, 4}};
    migraphx::shape s1 = s0.to_dynamic();
    migraphx::shape s2{migraphx::shape::float_type, {{1, 1}, {2, 2}, {4, 4}, {4, 4}}};
    EXPECT(s1 == s2);
}

TEST_CASE(test_shape_dyn_to_dynamic)
{
    migraphx::shape s0{migraphx::shape::float_type, {{1, 1}, {2, 4}, {2, 4}, {2, 4}}};
    migraphx::shape s1 = s0.to_dynamic();
    EXPECT(s0 == s1);
}

TEST_CASE(test_shape_subshapes_to_dynamic)
{
    std::vector<migraphx::shape> sub_shapes0 = {};
    sub_shapes0.push_back(migraphx::shape{migraphx::shape::float_type, {{1, 4}, {4, 4}}});
    sub_shapes0.push_back(migraphx::shape{migraphx::shape::float_type, {3, 4, 5}});
    migraphx::shape s0{sub_shapes0};
    migraphx::shape s1                       = s0.to_dynamic();
    std::vector<migraphx::shape> sub_shapes1 = {};
    sub_shapes1.push_back(migraphx::shape{migraphx::shape::float_type, {{1, 4}, {4, 4}}});
    sub_shapes1.push_back(migraphx::shape{migraphx::shape::float_type, {{3, 3}, {4, 4}, {5, 5}}});
    migraphx::shape s2{sub_shapes1};
    EXPECT(s1 == s2);
}

TEST_CASE(test_shape_static_to_symbolic)
{
    migraphx::shape s0{migraphx::shape::float_type, {1, 2, 4, 4}};
    migraphx::shape s1 = s0.to_symbolic();
    migraphx::shape s2{migraphx::shape::float_type,
                       {dd{lit(1)}, dd{lit(2)}, dd{lit(4)}, dd{lit(4)}},
                       {lit(32), lit(16), lit(4), lit(1)}};
    EXPECT(s1 == s2);
    EXPECT(s1.symbolic());
}

TEST_CASE(test_shape_symbolic_to_symbolic)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s0{migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}}};
    auto s1 = s0.to_symbolic();
    EXPECT(s0 == s1);
}

TEST_CASE(test_shape_dyn_to_symbolic_throws)
{
    migraphx::shape s0{migraphx::shape::float_type, {{1, 4}, {4, 4}}};
    EXPECT(test::throws([&] { s0.to_symbolic(); }));
}

TEST_CASE(test_shape_subshapes_to_symbolic)
{
    std::vector<migraphx::shape> sub_shapes0 = {};
    sub_shapes0.push_back(migraphx::shape{migraphx::shape::float_type, {2, 3}});
    sub_shapes0.push_back(migraphx::shape{migraphx::shape::float_type, {3, 4, 5}});
    migraphx::shape s0{sub_shapes0};
    migraphx::shape s1                       = s0.to_symbolic();
    std::vector<migraphx::shape> sub_shapes1 = {};
    sub_shapes1.push_back(
        migraphx::shape{migraphx::shape::float_type, {dd{lit(2)}, dd{lit(3)}}, {lit(3), lit(1)}});
    sub_shapes1.push_back(migraphx::shape{migraphx::shape::float_type,
                                          {dd{lit(3)}, dd{lit(4)}, dd{lit(5)}},
                                          {lit(20), lit(5), lit(1)}});
    migraphx::shape s2{sub_shapes1};
    EXPECT(s1 == s2);
}

TEST_CASE(test_shapes_to_dynamic_empty)
{
    auto out = migraphx::shape::to_dynamic({});
    EXPECT(out.empty());
}

TEST_CASE(test_shapes_to_dynamic_all_static)
{
    migraphx::shape a{migraphx::shape::float_type, {2, 3}};
    migraphx::shape b{migraphx::shape::float_type, {3, 4}};
    auto out = migraphx::shape::to_dynamic({a, b});
    EXPECT(out.size() == 2);
    EXPECT(out[0] == a.to_symbolic());
    EXPECT(out[1] == b.to_symbolic());
    EXPECT(out[0].symbolic());
    EXPECT(out[1].symbolic());
}

TEST_CASE(test_shapes_to_dynamic_all_symbolic)
{
    auto n = var("n", {1, 8});
    migraphx::shape a{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}};
    migraphx::shape b{migraphx::shape::float_type, {dd{lit(2)}, dd{n}}};
    auto out = migraphx::shape::to_dynamic({a, b});
    EXPECT(out[0] == a);
    EXPECT(out[1] == b);
}

TEST_CASE(test_shapes_to_dynamic_all_range)
{
    migraphx::shape a{migraphx::shape::float_type, {{1, 4}, {4, 4}}};
    migraphx::shape b{migraphx::shape::float_type, {{2, 2}, {3, 8}}};
    auto out = migraphx::shape::to_dynamic({a, b});
    EXPECT(out[0] == a);
    EXPECT(out[1] == b);
}

TEST_CASE(test_shapes_to_dynamic_sym_and_static)
{
    auto n = var("n", {1, 8});
    migraphx::shape a{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}};
    migraphx::shape b{migraphx::shape::float_type, {2, 4}};
    auto out = migraphx::shape::to_dynamic({a, b});
    EXPECT(out[0] == a);
    EXPECT(out[1] == b.to_symbolic());
    EXPECT(out[1].symbolic());
}

TEST_CASE(test_shapes_to_dynamic_range_and_static)
{
    migraphx::shape a{migraphx::shape::float_type, {{1, 4}, {4, 4}}};
    migraphx::shape b{migraphx::shape::float_type, {2, 4}};
    auto out = migraphx::shape::to_dynamic({a, b});
    EXPECT(out[0] == a);
    EXPECT(out[1] == b.to_dynamic());
    EXPECT(not out[1].symbolic());
    EXPECT(out[1].dynamic());
}

TEST_CASE(test_shapes_to_dynamic_sym_and_range_demotes)
{
    auto n = var("n", {1, 8});
    migraphx::shape a{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}};
    migraphx::shape b{migraphx::shape::float_type, {{2, 2}, {3, 8}}};
    auto out = migraphx::shape::to_dynamic({a, b});
    EXPECT(not out[0].symbolic());
    EXPECT(out[0].dynamic());
    EXPECT(out[0] == a.to_dynamic());
    EXPECT(out[1] == b);
}

TEST_CASE(test_shapes_to_dynamic_subshapes_recurse)
{
    migraphx::shape inner_static{migraphx::shape::float_type, {2, 3}};
    migraphx::shape inner_range{migraphx::shape::float_type, {{1, 4}, {3, 3}}};
    migraphx::shape tuple_with_range{std::vector<migraphx::shape>{inner_range, inner_static}};
    migraphx::shape plain_static{migraphx::shape::float_type, {3, 4}};
    auto out = migraphx::shape::to_dynamic({tuple_with_range, plain_static});
    EXPECT(out[0] == tuple_with_range.to_dynamic());
    EXPECT(out[1] == plain_static.to_dynamic());
}

TEST_CASE(test_shape_dyn_to_static)
{
    migraphx::shape s0{migraphx::shape::float_type, {{1, 1}, {2, 2}, {2, 10}, {2, 10}}};
    migraphx::shape s1 = s0.to_static(4);
    migraphx::shape s2{migraphx::shape::float_type, {1, 2, 4, 4}};
    EXPECT(s1 == s2);
}

TEST_CASE(test_shape_static_to_static)
{
    migraphx::shape s0{migraphx::shape::float_type, {1, 2, 4, 4}};
    migraphx::shape s1 = s0.to_static(8);
    EXPECT(s0 == s1);
}

TEST_CASE(test_shape_subshapes_to_static)
{
    std::vector<migraphx::shape> sub_shapes0 = {};
    sub_shapes0.push_back(migraphx::shape{migraphx::shape::float_type, {{1, 4}, {4, 4}}});
    sub_shapes0.push_back(migraphx::shape{migraphx::shape::float_type, {3, 4, 5}});
    migraphx::shape s0{sub_shapes0};
    migraphx::shape s1                       = s0.to_static(3);
    std::vector<migraphx::shape> sub_shapes1 = {};
    sub_shapes1.push_back(migraphx::shape{migraphx::shape::float_type, {3, 4}});
    sub_shapes1.push_back(migraphx::shape{migraphx::shape::float_type, {3, 4, 5}});
    migraphx::shape s2{sub_shapes1};
    EXPECT(s1 == s2);
}

TEST_CASE(test_shape_overlap)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2, 3}, {6, 3, 2}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_overlap2)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2, 3}, {6, 2, 1}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_overlap3)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2, 3}, {4, 2, 1}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_scalar1)
{
    migraphx::shape s{migraphx::shape::float_type};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_shape_scalar2)
{
    migraphx::shape s{migraphx::shape::float_type, {1}, {0}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_shape_scalar_broadcast)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 2, 3, 3}, {0, 0, 0, 0}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_shape_broadcasted)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2}, {1, 0}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_shape_broadcasted2)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 2}, {0, 1}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_shape_broadcasted3)
{
    migraphx::shape s{migraphx::shape::float_type, {3, 2}, {0, 1}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_shape_broadcasted4)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2, 3}, {6, 0, 1}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_shape_broadcasted5)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2, 3}, {1, 0, 6}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_shape_step_broadcasted)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2}, {0, 3}};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_shape_default_copy)
{
    migraphx::shape s1{};
    migraphx::shape s2{};
    EXPECT(s1 == s2);
    EXPECT(not(s1 != s2));
}

TEST_CASE(test_shape_normalize_standard1)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2, 3}, {6, 3, 1}};
    EXPECT(s.standard());
    auto n = s.normalize_standard();
    EXPECT(n == s);
}

TEST_CASE(test_shape_normalize_standard2)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 64, 35, 35}, {156800, 1225, 35, 1}};
    EXPECT(s.standard());
    auto n = s.normalize_standard();
    EXPECT(n.standard());
    EXPECT(n != s);
    EXPECT(n.lens() == s.lens());
    EXPECT(n.type() == s.type());
}

TEST_CASE(test_shape_normalize_standard3)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2}, {1, 2}};
    EXPECT(not s.standard());
    auto n = s.normalize_standard();
    EXPECT(n == s);
}

TEST_CASE(test_shape_normalize_scalar1)
{
    migraphx::shape s{migraphx::shape::float_type};
    EXPECT(s.standard());
    EXPECT(s.scalar());
    auto n = s.normalize_standard();
    EXPECT(n != s);
    EXPECT(n.standard());
    EXPECT(not n.scalar());
}

TEST_CASE(test_shape_normalize_scalar2)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2}, {0, 0}};
    EXPECT(not s.standard());
    EXPECT(s.scalar());
    auto n = s.normalize_standard();
    EXPECT(n == s);
}

TEST_CASE(test_shape4)
{
    migraphx::shape s{migraphx::shape::float_type, {100, 32, 8, 8}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
    EXPECT(s.type() == migraphx::shape::float_type);
    EXPECT(s.lens()[0] == 100);
    EXPECT(s.lens()[1] == 32);
    EXPECT(s.lens()[2] == 8);
    EXPECT(s.lens()[3] == 8);
    EXPECT(s.strides()[0] == s.lens()[1] * s.strides()[1]);
    EXPECT(s.strides()[1] == s.lens()[2] * s.strides()[2]);
    EXPECT(s.strides()[2] == s.lens()[3] * s.strides()[3]);
    EXPECT(s.strides()[3] == 1);
    EXPECT(s.elements() == 100 * 32 * 8 * 8);
    EXPECT(s.bytes() == 100 * 32 * 8 * 8 * sizeof(float));
    EXPECT(s.index({0, 0, 0, 0}) == 0);
    EXPECT(s.index({0, 0, 0, 1}) == 1);
    EXPECT(s.index({0, 0, 0, 0}) == s.index(0));
    EXPECT(s.index({0, 0, 0, 1}) == s.index(1));
    EXPECT(s.index({0, 0, 1, 0}) == s.index(8));
    EXPECT(s.index({0, 1, 0, 0}) == s.index(8 * 8));
    EXPECT(s.index({1, 0, 0, 0}) == s.index(8 * 8 * 32));
    EXPECT(s.index(0) == 0);
    EXPECT(s.index(1) == 1);
    EXPECT(s.index(8) == 8);
    EXPECT(s.index(8 * 8) == 8 * 8);
    EXPECT(s.index(8 * 8 * 32) == 8 * 8 * 32);
    EXPECT(s.index(s.elements() - 1) == s.elements() - 1);
}

TEST_CASE(test_shape42)
{
    migraphx::shape s{migraphx::shape::float_type, {100, 32, 8, 8}, {2048, 64, 8, 1}};
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
    EXPECT(s.type() == migraphx::shape::float_type);
    EXPECT(s.lens()[0] == 100);
    EXPECT(s.lens()[1] == 32);
    EXPECT(s.lens()[2] == 8);
    EXPECT(s.lens()[3] == 8);
    EXPECT(s.strides()[0] == s.lens()[1] * s.strides()[1]);
    EXPECT(s.strides()[1] == s.lens()[2] * s.strides()[2]);
    EXPECT(s.strides()[2] == s.lens()[3] * s.strides()[3]);
    EXPECT(s.strides()[3] == 1);
    EXPECT(s.elements() == 100 * 32 * 8 * 8);
    EXPECT(s.bytes() == 100 * 32 * 8 * 8 * sizeof(float));
    EXPECT(s.index({0, 0, 0, 0}) == 0);
    EXPECT(s.index({0, 0, 0, 1}) == 1);
    EXPECT(s.index({0, 0, 0, 0}) == s.index(0));
    EXPECT(s.index({0, 0, 0, 1}) == s.index(1));
    EXPECT(s.index({0, 0, 1, 0}) == s.index(8));
    EXPECT(s.index({0, 1, 0, 0}) == s.index(8 * 8));
    EXPECT(s.index({1, 0, 0, 0}) == s.index(8 * 8 * 32));
    EXPECT(s.index(0) == 0);
    EXPECT(s.index(1) == 1);
    EXPECT(s.index(8) == 8);
    EXPECT(s.index(8 * 8) == 8 * 8);
    EXPECT(s.index(8 * 8 * 32) == 8 * 8 * 32);
    EXPECT(s.index(s.elements() - 1) == s.elements() - 1);
}

TEST_CASE(test_shape4_transposed)
{
    migraphx::shape s{migraphx::shape::float_type, {32, 100, 8, 8}, {64, 2048, 8, 1}};
    EXPECT(s.transposed());
    EXPECT(s.packed());
    EXPECT(not s.standard());
    EXPECT(not s.broadcasted());
    EXPECT(s.type() == migraphx::shape::float_type);
    EXPECT(s.lens()[0] == 32);
    EXPECT(s.lens()[1] == 100);
    EXPECT(s.lens()[2] == 8);
    EXPECT(s.lens()[3] == 8);
    EXPECT(s.strides()[0] == 64);
    EXPECT(s.strides()[1] == 2048);
    EXPECT(s.strides()[2] == 8);
    EXPECT(s.strides()[3] == 1);
    EXPECT(s.elements() == 100 * 32 * 8 * 8);
    EXPECT(s.bytes() == 100 * 32 * 8 * 8 * sizeof(float));
    EXPECT(s.index({0, 0, 0, 0}) == 0);
    EXPECT(s.index({0, 0, 0, 1}) == 1);
    EXPECT(s.index({0, 0, 0, 0}) == s.index(0));
    EXPECT(s.index({0, 0, 0, 1}) == s.index(1));
    EXPECT(s.index({0, 0, 1, 0}) == s.index(8));
    EXPECT(s.index({0, 1, 0, 0}) == s.index(8 * 8));
    EXPECT(s.index({1, 0, 0, 0}) == s.index(8 * 8 * 100));
    EXPECT(s.index(0) == 0);
    EXPECT(s.index(1) == 1);
    EXPECT(s.index(8) == 8);
    EXPECT(s.index(8 * 8) == 2048);
    EXPECT(s.index(8 * 8 * 100) == 64);
    EXPECT(s.index(s.elements() - 1) == s.elements() - 1);
}

TEST_CASE(test_shape4_nonpacked)
{
    std::vector<std::size_t> lens       = {100, 32, 8, 8};
    std::array<std::size_t, 4> offsets  = {{5, 10, 0, 6}};
    std::array<std::size_t, 4> adj_lens = {{0, 0, 0, 0}};

    std::transform(
        lens.begin(), lens.end(), offsets.begin(), adj_lens.begin(), std::plus<size_t>());
    // adj_lens should be: { 105, 42, 8, 14 }
    std::vector<std::size_t> strides(4);
    strides.back() = 1;
    std::partial_sum(adj_lens.rbegin(),
                     adj_lens.rend() - 1,
                     strides.rbegin() + 1,
                     std::multiplies<std::size_t>());

    migraphx::shape s{migraphx::shape::float_type, lens, strides};
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
    EXPECT(s.type() == migraphx::shape::float_type);
    EXPECT(s.lens()[0] == 100);
    EXPECT(s.lens()[1] == 32);
    EXPECT(s.lens()[2] == 8);
    EXPECT(s.lens()[3] == 8);
    EXPECT(s.strides()[0] == 4704);
    EXPECT(s.strides()[1] == 112);
    EXPECT(s.strides()[2] == 14);
    EXPECT(s.strides()[3] == 1);
    EXPECT(s.elements() == 100 * 32 * 8 * 8);
    EXPECT(s.bytes() == sizeof(float) * 469274);

    EXPECT(s.index(0) == 0);
    EXPECT(s.index(1) == 1);
    EXPECT(s.index({0, 0, 0, 0}) == 0);
    EXPECT(s.index({0, 0, 0, 1}) == s.index(1));
    EXPECT(s.index({0, 0, 1, 0}) == s.index(8));
    EXPECT(s.index({0, 1, 0, 0}) == s.index(8 * 8));
    EXPECT(s.index({1, 0, 0, 0}) == s.index(8 * 8 * 32));
    EXPECT(s.index(s.elements() - 1) == 469273);
}

TEST_CASE(test_serialize)
{
    migraphx::shape s1{migraphx::shape::float_type, {100, 32, 8, 8}};
    auto v1 = migraphx::to_value(s1);
    migraphx::shape s2{migraphx::shape::uint64_type, {2, 2}};
    auto v2 = migraphx::to_value(s2);
    EXPECT(v1 != v2);

    auto s3 = migraphx::from_value<migraphx::shape>(v1);
    EXPECT(s3 == s1);
    auto s4 = migraphx::from_value<migraphx::shape>(v2);
    EXPECT(s4 == s2);
    EXPECT(s3 != s4);
}

TEST_CASE(tuple)
{
    migraphx::shape s{{migraphx::shape{migraphx::shape::float_type},
                       migraphx::shape{migraphx::shape::int8_type}}};
    EXPECT(s.type() == migraphx::shape::tuple_type);
    EXPECT(s.bytes() == 4 + 1);
    EXPECT(s.type_size() == 0);
    EXPECT(s.type_string() == "tuple_type");
    EXPECT(s.lens().empty());
    EXPECT(s.strides().empty());
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.broadcasted());
    EXPECT(not s.transposed());
    EXPECT(not s.scalar());
    EXPECT(s.sub_shapes().size() == 2);
    EXPECT(s.sub_shapes()[0].type() == migraphx::shape::float_type);
    EXPECT(s.sub_shapes()[0].elements() == 1);
    EXPECT(s.sub_shapes()[1].type() == migraphx::shape::int8_type);
    EXPECT(s.sub_shapes()[1].elements() == 1);
    EXPECT(test::throws([&] { s.visit_type([](auto) {}); }));
}

TEST_CASE(tuple_copy)
{
    migraphx::shape s1{{migraphx::shape{migraphx::shape::float_type},
                        migraphx::shape{migraphx::shape::int8_type}}};
    migraphx::shape s2{{migraphx::shape{migraphx::shape::float_type},
                        migraphx::shape{migraphx::shape::int8_type}}};
    EXPECT(s1 == s2);
    auto s3 = s1;
    EXPECT(s3 == s1);
    EXPECT(s3 == s2);
    migraphx::shape s4{{migraphx::shape{migraphx::shape::int8_type},
                        migraphx::shape{migraphx::shape::float_type}}};
    EXPECT(s4 != s1);
    EXPECT(s4 != s2);
    EXPECT(s4 != s3);
}

TEST_CASE(tuple_print)
{
    migraphx::shape s{{migraphx::shape{migraphx::shape::float_type},
                       migraphx::shape{migraphx::shape::int8_type}}};
    std::string x = migraphx::to_string(s);
    EXPECT(x.front() == '[');
    EXPECT(x.back() == ']');
    EXPECT(migraphx::contains(x, "float"));
    EXPECT(migraphx::contains(x, "int8"));
}

TEST_CASE(tuple_serialize)
{
    migraphx::shape s1{{migraphx::shape{migraphx::shape::float_type},
                        migraphx::shape{migraphx::shape::int8_type}}};
    migraphx::shape s2{{migraphx::shape{migraphx::shape::int8_type},
                        migraphx::shape{migraphx::shape::float_type}}};
    auto v1 = migraphx::to_value(s1);
    auto v2 = migraphx::to_value(s2);
    EXPECT(v1 != v2);

    auto s3 = migraphx::from_value<migraphx::shape>(v1);
    EXPECT(s3 == s1);
    auto s4 = migraphx::from_value<migraphx::shape>(v2);
    EXPECT(s4 == s2);
    EXPECT(s3 != s4);
}

TEST_CASE(test_with_lens1)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 2}, {1, 2}};
    auto s2 = s1.with_lens({4, 3});
    EXPECT(s2.transposed());
    migraphx::shape s3{migraphx::shape::float_type, {4, 3}, {1, 4}};
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens2)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 2}, {2, 1}};
    auto s2 = s1.with_lens({3, 4});
    EXPECT(s2.standard());
    migraphx::shape s3{migraphx::shape::float_type, {3, 4}};
    EXPECT(s2 == s3);
}

TEST_CASE(test_merge_broadcasts)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 3, 4, 5}, {0, 1, 0, 0}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 3, 4, 5}, {0, 0, 0, 1}};
    migraphx::shape expected{migraphx::shape::float_type, {2, 3, 4, 5}, {0, 5, 0, 1}};
    EXPECT(migraphx::shape::merge_broadcasts(s1, s2) == expected);
    EXPECT(migraphx::shape::merge_broadcasts(s2, s1) == expected);
    EXPECT(migraphx::shape::merge_broadcasts(s1, s1) == s1);
}

TEST_CASE(test_merge_broadcasts_all_axes)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 3, 4, 5}, {3, 1, 0, 0}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 3, 4, 5}, {0, 0, 5, 1}};
    migraphx::shape expected{migraphx::shape::float_type, {2, 3, 4, 5}};
    EXPECT(migraphx::shape::merge_broadcasts(s1, s2) == expected);
}

TEST_CASE(test_merge_broadcasts_scalar)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 3}, {0, 0}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 3}, {0, 1}};
    EXPECT(migraphx::shape::merge_broadcasts(s1, s2) == s2);
    EXPECT(migraphx::shape::merge_broadcasts(s1, s1) == s1);
}

TEST_CASE(test_merge_broadcasts_symbolic)
{
    auto n = var("n", {2, 8});
    std::vector<dd> dims{dd{n}, dd{lit(3)}, dd{lit(4)}};
    migraphx::shape s1{migraphx::shape::float_type, dims, {lit(0), lit(1), lit(0)}};
    migraphx::shape s2{migraphx::shape::float_type, dims, {lit(3), lit(1), lit(0)}};
    migraphx::shape expected{migraphx::shape::float_type, dims, {lit(3), lit(1), lit(0)}};
    EXPECT(migraphx::shape::merge_broadcasts(s1, s2) == expected);
}

TEST_CASE(test_with_lens_ambigous1)
{
    migraphx::shape s1{migraphx::shape::float_type, {64, 1, 24, 24}};
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(not s2.transposed());
    migraphx::shape s3{migraphx::shape::float_type, {64, 3, 24, 24}};
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous2)
{
    auto s1 = migraphx::reorder_shape({migraphx::shape::float_type, {64, 24, 24, 1}}, {0, 3, 1, 2});
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(s2.transposed());
    migraphx::shape s3 =
        migraphx::reorder_shape({migraphx::shape::float_type, {64, 24, 24, 3}}, {0, 3, 1, 2});
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous3)
{
    migraphx::shape s1{migraphx::shape::float_type, {64, 3, 1, 1}};
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(not s2.transposed());
    migraphx::shape s3{migraphx::shape::float_type, {64, 3, 24, 24}};
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous4)
{
    auto s1 = migraphx::reorder_shape({migraphx::shape::float_type, {64, 1, 1, 3}}, {0, 3, 1, 2});
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(s2.transposed());
    migraphx::shape s3 =
        migraphx::reorder_shape({migraphx::shape::float_type, {64, 24, 24, 3}}, {0, 3, 1, 2});
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous5)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 5, 24, 24}};
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(not s2.transposed());
    migraphx::shape s3{migraphx::shape::float_type, {64, 3, 24, 24}};
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous6)
{
    auto s1 = migraphx::reorder_shape({migraphx::shape::float_type, {1, 24, 24, 5}}, {0, 3, 1, 2});
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(s2.transposed());
    migraphx::shape s3 =
        migraphx::reorder_shape({migraphx::shape::float_type, {64, 24, 24, 3}}, {0, 3, 1, 2});
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous7)
{
    auto s1 = migraphx::reorder_shape({migraphx::shape::float_type, {1, 1, 1, 3}}, {0, 3, 1, 2});
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(s2.transposed());
    migraphx::shape s3 =
        migraphx::reorder_shape({migraphx::shape::float_type, {64, 24, 24, 3}}, {0, 3, 1, 2});
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous8)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 1, 24, 24}};
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(not s2.transposed());
    migraphx::shape s3{migraphx::shape::float_type, {64, 3, 24, 24}};
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous9)
{
    auto s1 = migraphx::reorder_shape({migraphx::shape::float_type, {1, 24, 24, 1}}, {0, 3, 1, 2});
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(s2.transposed());
    migraphx::shape s3 =
        migraphx::reorder_shape({migraphx::shape::float_type, {64, 24, 24, 3}}, {0, 3, 1, 2});
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous10)
{
    migraphx::shape s1{migraphx::shape::float_type, {3, 2, 4, 1}};
    auto s2 = s1.with_lens({3, 2, 4, 1});
    EXPECT(not s2.transposed());
    migraphx::shape s3{migraphx::shape::float_type, {3, 2, 4, 1}};
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous11)
{
    migraphx::shape s1{migraphx::shape::float_type, {64, 1, 1, 1}};
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(s1.standard());
    EXPECT(s2.standard());
    migraphx::shape s3{migraphx::shape::float_type, {64, 3, 24, 24}};
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous12)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 64, 1, 1}};
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(s1.standard());
    EXPECT(s2.standard());
    migraphx::shape s3{migraphx::shape::float_type, {64, 3, 24, 24}};
    EXPECT(s2 == s3);
}

TEST_CASE(test_with_lens_ambigous13)
{
    auto s1 = migraphx::reorder_shape({migraphx::shape::float_type, {1, 1, 1, 3}}, {0, 3, 1, 2});
    auto s2 = s1.with_lens({64, 3, 24, 24});
    EXPECT(s2.transposed());
    migraphx::shape s3 =
        migraphx::reorder_shape({migraphx::shape::float_type, {64, 24, 24, 3}}, {0, 3, 1, 2});
    EXPECT(s2 == s3);
}

TEST_CASE(cpp_type_name)
{
    EXPECT(migraphx::shape::cpp_type(migraphx::shape::int8_type) == "int8_t");
    EXPECT(migraphx::shape::cpp_type(migraphx::shape::float_type) == "float");
    EXPECT(migraphx::shape::cpp_type(migraphx::shape::half_type) == "half");
    EXPECT(test::throws([&] { migraphx::shape::cpp_type(migraphx::shape::tuple_type); }));
}

TEST_CASE(test_with_type)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 2}, {1, 0}};
    EXPECT(s.type() == migraphx::shape::float_type);
    auto new_s = s.with_type(migraphx::shape::half_type);
    EXPECT(s.type() == migraphx::shape::float_type);
    EXPECT(s.type() != new_s.type());
    EXPECT(s.lens() == new_s.lens());
    EXPECT(s.strides() == new_s.strides());
}

TEST_CASE(test_multi_index)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 4, 6}};
    EXPECT(s.multi(0) == std::vector<size_t>{0, 0, 0});
    EXPECT(s.multi(4) == std::vector<size_t>{0, 0, 4});
    EXPECT(s.multi(6) == std::vector<size_t>{0, 1, 0});
    EXPECT(s.multi(8) == std::vector<size_t>{0, 1, 2});
    EXPECT(s.multi(24) == std::vector<size_t>{1, 0, 0});
    EXPECT(s.multi(30) == std::vector<size_t>{1, 1, 0});
    EXPECT(s.multi(34) == std::vector<size_t>{1, 1, 4});
}

TEST_CASE(test_single_index)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 4, 6}};
    EXPECT(0 == s.single({0, 0, 0}));
    EXPECT(4 == s.single({0, 0, 4}));
    EXPECT(6 == s.single({0, 1, 0}));
    EXPECT(8 == s.single({0, 1, 2}));
    EXPECT(24 == s.single({1, 0, 0}));
    EXPECT(30 == s.single({1, 1, 0}));
    EXPECT(34 == s.single({1, 1, 4}));
}

TEST_CASE(find_permutation_2d_standard)
{
    migraphx::shape s                = {migraphx::shape::float_type, {2, 3}};
    std::vector<int64_t> permutation = {0, 1};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(find_permutation_2d_transpose)
{
    migraphx::shape s                = {migraphx::shape::float_type, {2, 3}, {1, 2}};
    std::vector<int64_t> permutation = {1, 0};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(find_permutation_3d)
{
    migraphx::shape s                = {migraphx::shape::float_type, {2, 3, 4}, {1, 8, 2}};
    std::vector<int64_t> permutation = {1, 2, 0};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(find_permutation_4d)
{
    // ori_lens = 2, 3, 4, 5
    // ori_strides = 60, 20, 5, 1
    // perm = 3, 2, 0, 1
    // inv_perm = 2, 3, 1, 0
    // out_strides = 5, 1, 20, 60
    migraphx::shape s                = {migraphx::shape::float_type, {5, 4, 2, 3}, {5, 1, 20, 60}};
    std::vector<int64_t> permutation = {3, 2, 0, 1};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(from_2d_permutation)
{
    std::vector<std::size_t> out_lens = {2, 3};
    std::vector<int64_t> permutation  = {1, 0};
    migraphx::shape out_shape =
        migraphx::shape::from_permutation(migraphx::shape::float_type, out_lens, permutation);
    EXPECT(out_shape.lens() == out_lens);
    EXPECT(migraphx::find_permutation(out_shape) == permutation);
}

TEST_CASE(from_3d_permutation)
{
    std::vector<std::size_t> out_lens = {2, 3, 4};
    std::vector<int64_t> permutation  = {1, 2, 0};
    migraphx::shape out_shape =
        migraphx::shape::from_permutation(migraphx::shape::float_type, out_lens, permutation);
    EXPECT(out_shape.lens() == out_lens);
    EXPECT(migraphx::find_permutation(out_shape) == permutation);
}

TEST_CASE(from_4d_permutation)
{
    std::vector<std::size_t> out_lens = {5, 4, 2, 3};
    std::vector<int64_t> permutation  = {3, 2, 0, 1};
    migraphx::shape out_shape =
        migraphx::shape::from_permutation(migraphx::shape::float_type, out_lens, permutation);
    EXPECT(out_shape.lens() == out_lens);
    EXPECT(migraphx::find_permutation(out_shape) == permutation);
}

TEST_CASE(find_permutation_multi_singleton_ambiguous)
{
    // A standard shape with a singleton channel is layout-ambiguous, so the
    // NHWC shape decides the layout.
    auto nhwc = migraphx::shape::from_permutation(
        migraphx::shape::float_type, {1, 511, 32, 32}, {0, 2, 3, 1});
    migraphx::shape single{migraphx::shape::float_type, {1, 1, 32, 32}};
    std::vector<int64_t> permutation = {0, 2, 3, 1};
    EXPECT(migraphx::find_permutation({nhwc, single}) == permutation);
    EXPECT(migraphx::find_permutation({single, nhwc}) == permutation);
}

TEST_CASE(find_permutation_multi_singleton_only)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 1, 32, 32}};
    migraphx::shape s2{migraphx::shape::float_type, {1, 1, 32, 32}};
    std::vector<int64_t> permutation = {0, 1, 2, 3};
    EXPECT(migraphx::find_permutation({s1, s2}) == permutation);
}

TEST_CASE(find_permutation_multi_majority)
{
    // Shapes without singleton dims keep one vote each, so the majority layout
    // still wins.
    auto nhwc =
        migraphx::shape::from_permutation(migraphx::shape::float_type, {2, 8, 4, 4}, {0, 2, 3, 1});
    migraphx::shape nchw1{migraphx::shape::float_type, {2, 8, 4, 4}};
    migraphx::shape nchw2{migraphx::shape::float_type, {2, 8, 4, 4}};
    std::vector<int64_t> permutation = {0, 1, 2, 3};
    EXPECT(migraphx::find_permutation({nchw1, nhwc, nchw2}) == permutation);
}

TEST_CASE(multi_within_bounds)
{
    migraphx::shape in_shape{migraphx::shape::float_type, {3, 2, 2}};
    std::vector<std::size_t> multi_0 = {3, 1, 1};
    EXPECT(not in_shape.multi_within_bounds(multi_0));
    std::vector<std::size_t> multi_1 = {2, 1, 1};
    EXPECT(in_shape.multi_within_bounds(multi_1));
    std::vector<std::size_t> multi_2 = {0, 0, 0};
    EXPECT(in_shape.multi_within_bounds(multi_2));
    std::vector<std::size_t> multi_3 = {100, 1, 1};
    EXPECT(not in_shape.multi_within_bounds(multi_3));
    std::vector<std::size_t> multi_4 = {1, 2, 1};
    EXPECT(not in_shape.multi_within_bounds(multi_4));
}

TEST_CASE(shape_computable)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 1, 8}, {8, 8, 1}};
    migraphx::shape s2{migraphx::shape::fp4x2_type, {1, 1, 8}, {8, 8, 1}};
    EXPECT(s1.computable());
    EXPECT(not s2.computable());
}

TEST_CASE(shape_fp8e8m0fnu)
{
    migraphx::shape s{migraphx::shape::fp8e8m0fnu_type, {2, 3}};
    EXPECT(s.computable());
    EXPECT(s.type_size() == 1);
    EXPECT(s.bytes() == 6);
    EXPECT(s.type_string() == "fp8e8m0fnu_type");
    EXPECT(migraphx::shape::cpp_type(migraphx::shape::fp8e8m0fnu_type) ==
           "migraphx::fp8::fp8e8m0fnu");
    EXPECT(migraphx::shape::parse_type("fp8e8m0fnu_type") == migraphx::shape::fp8e8m0fnu_type);
    EXPECT(migraphx::contains(migraphx::shape::types(), migraphx::shape::fp8e8m0fnu_type));
    bool visited = false;
    s.visit_type([&](auto as) {
        visited = std::is_same<typename decltype(as)::type, migraphx::fp8::fp8e8m0fnu>{};
    });
    EXPECT(visited);
}

TEST_CASE(shape_is_compatible_diff_strides)
{
    migraphx::shape actual{migraphx::shape::float_type, {1, 1, 8}, {8, 8, 1}};
    migraphx::shape expected{migraphx::shape::float_type, {1, 1, 8}, {1, 1, 1}};
    EXPECT(actual != expected);
    EXPECT(migraphx::shape::is_compatible(actual, expected));
}
TEST_CASE(shape_is_compatible_diff_lens)
{
    migraphx::shape actual{migraphx::shape::float_type, {1, 2, 8}, {8, 8, 1}};
    migraphx::shape expected{migraphx::shape::float_type, {1, 1, 8}, {8, 8, 1}};
    EXPECT(actual != expected);
    EXPECT(not migraphx::shape::is_compatible(actual, expected));
}
TEST_CASE(shape_is_compatible_diff_type)
{
    migraphx::shape actual{migraphx::shape::float_type, {1, 2, 8}};
    migraphx::shape expected{migraphx::shape::half_type, {1, 2, 8}};
    EXPECT(actual != expected);
    EXPECT(not migraphx::shape::is_compatible(actual, expected));
}
TEST_CASE(shape_is_compatible_dynamic)
{
    migraphx::shape actual{migraphx::shape::float_type, {1, 2, 2, 4}};
    migraphx::shape expected{migraphx::shape::float_type, {{1, 1}, {2, 4}, {2, 4}, {2, 4}}};
    EXPECT(actual != expected);
    EXPECT(migraphx::shape::is_compatible(actual, expected));
}
TEST_CASE(shape_is_compatible_dynamic_actual)
{
    migraphx::shape actual{migraphx::shape::float_type, {{1, 1}, {2, 4}, {2, 4}, {2, 4}}};
    migraphx::shape expected{migraphx::shape::float_type, {1, 2, 2, 4}};
    EXPECT(actual != expected);
    EXPECT(not migraphx::shape::is_compatible(actual, expected));
}
TEST_CASE(shape_is_compatible_dynamic_diff_type)
{
    migraphx::shape actual{migraphx::shape::float_type, {1, 2, 2, 4}};
    migraphx::shape expected{migraphx::shape::half_type, {{1, 1}, {2, 4}, {2, 4}, {2, 4}}};
    EXPECT(actual != expected);
    EXPECT(not migraphx::shape::is_compatible(actual, expected));
}
TEST_CASE(shape_is_compatible_dynamic_diff_rank)
{
    migraphx::shape actual{migraphx::shape::float_type, {1, 2, 2}};
    migraphx::shape expected{migraphx::shape::half_type, {{1, 1}, {2, 4}, {2, 4}, {2, 4}}};
    EXPECT(actual != expected);
    EXPECT(not migraphx::shape::is_compatible(actual, expected));
}
TEST_CASE(shape_is_compatible_diff_strides_tuple)
{
    migraphx::shape actual{migraphx::shape{migraphx::shape::float_type, {1, 1, 8}, {8, 8, 1}}};
    migraphx::shape expected{migraphx::shape{migraphx::shape::float_type, {1, 1, 8}, {1, 1, 1}}};
    EXPECT(actual != expected);
    EXPECT(migraphx::shape::is_compatible(actual, expected));
}
TEST_CASE(shape_is_compatible_diff_lens_tuple)
{
    migraphx::shape actual{migraphx::shape{migraphx::shape::float_type, {1, 2, 8}}};
    migraphx::shape expected{migraphx::shape{migraphx::shape::float_type, {1, 1, 8}}};
    EXPECT(actual != expected);
    EXPECT(not migraphx::shape::is_compatible(actual, expected));
}
TEST_CASE(shape_is_compatible_type_and_lens_static)
{
    migraphx::shape expected{migraphx::shape::float_type, {1, 1, 8}, {1, 1, 1}};
    migraphx::shape different_strides{migraphx::shape::float_type, {1, 1, 8}, {8, 8, 1}};
    EXPECT(migraphx::shape::is_compatible_type_and_lens(expected, expected));
    EXPECT(not migraphx::shape::is_compatible_type_and_lens(different_strides, expected));
}
TEST_CASE(shape_is_compatible_type_and_lens_dynamic)
{
    migraphx::shape expected{migraphx::shape::float_type, {{1, 1}, {2, 4}, {3, 9}, {16, 32}}};
    migraphx::shape compatible{migraphx::shape::float_type, {1, 2, 4, 32}};
    migraphx::shape incompatible_lens{migraphx::shape::float_type, {1, 6, 4, 32}};
    migraphx::shape incompatible_type{migraphx::shape::half_type, {1, 2, 4, 32}};
    EXPECT(migraphx::shape::is_compatible_type_and_lens(compatible, expected));
    EXPECT(not migraphx::shape::is_compatible_type_and_lens(incompatible_lens, expected));
    EXPECT(not migraphx::shape::is_compatible_type_and_lens(incompatible_type, expected));
}
TEST_CASE(shape_is_compatible_lens_static)
{
    migraphx::shape actual1{migraphx::shape{migraphx::shape::float_type, {1, 2, 8}}};
    migraphx::shape actual2{migraphx::shape{migraphx::shape::float_type, {1, 1, 8}}};
    migraphx::shape expected{migraphx::shape{migraphx::shape::float_type, {1, 1, 8}}};
    EXPECT(migraphx::shape::is_compatible_lens(actual2, expected));
    EXPECT(not migraphx::shape::is_compatible_lens(actual1, expected));
}
TEST_CASE(shape_is_compatible_lens_dynamic_actual)
{
    migraphx::shape actual{migraphx::shape::float_type, {{1, 1}, {2, 4}, {2, 4}, {2, 4}}};
    migraphx::shape expected1{migraphx::shape::float_type, {1, 2, 2, 4}};
    migraphx::shape expected2{migraphx::shape::float_type, {{1, 1}, {2, 4}, {2, 4}, {2, 4}}};

    EXPECT(not migraphx::shape::is_compatible_lens(actual, expected1));
    EXPECT(migraphx::shape::is_compatible_lens(actual, expected2));
}
TEST_CASE(shape_is_compatible_lens_dynamic_expected)
{
    migraphx::shape actual1{migraphx::shape::float_type, {1, 2, 4, 32}};
    migraphx::shape actual2{migraphx::shape::float_type, {1, 6, 4, 32}};
    migraphx::shape expected{migraphx::shape::float_type, {{1, 1}, {2, 4}, {3, 9}, {16, 32}}};

    EXPECT(migraphx::shape::is_compatible_lens(actual1, expected));
    EXPECT(not migraphx::shape::is_compatible_lens(actual2, expected));
}

TEST_CASE(shape_same_lens_static)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 2, 8}};
    migraphx::shape s2{migraphx::shape::half_type, {1, 2, 8}};
    migraphx::shape s3{migraphx::shape::float_type, {2, 2, 8}};
    EXPECT(migraphx::shape::same_lens(s1, s2));
    EXPECT(not migraphx::shape::same_lens(s1, s3));
}

TEST_CASE(shape_same_lens_dynamic)
{
    migraphx::shape s1{migraphx::shape::float_type, {{1, 1}, {3, 4}, {1, 2}, {8, 16}}};
    migraphx::shape s2{migraphx::shape::half_type, {{1, 1}, {3, 4}, {1, 2}, {8, 16}}};
    migraphx::shape s3{migraphx::shape::float_type, {{1, 3}, {3, 4}, {1, 2}, {8, 16}}};
    EXPECT(migraphx::shape::same_lens(s1, s2));
    EXPECT(not migraphx::shape::same_lens(s1, s3));
}

TEST_CASE(shape_same_lens_static_dynamic)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 2, 8}};
    migraphx::shape s2{migraphx::shape::half_type, {{1, 1}, {2, 2}, {8, 8}}};
    migraphx::shape s3{migraphx::shape::float_type, {{1, 1}, {2, 4}, {8, 8}}};
    EXPECT(migraphx::shape::same_lens(s1, s2));
    EXPECT(not migraphx::shape::same_lens(s1, s3));
}

TEST_CASE(shape_same_lens_symbolic_fixed)
{
    auto n = var("n", {4, 4});
    migraphx::shape s_static{migraphx::shape::float_type, {1, 4, 8}};
    migraphx::shape s_sym_lit{migraphx::shape::half_type, {dd{lit(1)}, dd{lit(4)}, dd{lit(8)}}};
    migraphx::shape s_sym_fixed_var{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(8)}}};
    migraphx::shape s_dyn_fixed{migraphx::shape::float_type, {{1, 1}, {4, 4}, {8, 8}}};
    EXPECT(migraphx::shape::same_lens(s_static, s_sym_lit));
    EXPECT(migraphx::shape::same_lens(s_static, s_sym_fixed_var));
    EXPECT(migraphx::shape::same_lens(s_sym_lit, s_dyn_fixed));
    EXPECT(migraphx::shape::same_lens(s_sym_fixed_var, s_dyn_fixed));
}

TEST_CASE(shape_same_lens_symbolic_nonfixed)
{
    auto n = var("n", {1, 8});
    auto m = var("m", {1, 8});
    migraphx::shape s_n{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}};
    migraphx::shape s_n_again{migraphx::shape::half_type, {dd{n}, dd{lit(4)}}};
    migraphx::shape s_m{migraphx::shape::float_type, {dd{m}, dd{lit(4)}}};
    migraphx::shape s_range{migraphx::shape::float_type, {{1, 8}, {4, 4}}};
    EXPECT(migraphx::shape::same_lens(s_n, s_n_again));
    EXPECT(not migraphx::shape::same_lens(s_n, s_m));
    EXPECT(not migraphx::shape::same_lens(s_n, s_range));
}

TEST_CASE(shape_is_fixed)
{
    migraphx::shape s_static{migraphx::shape::float_type, {1, 2, 8}};
    migraphx::shape s_dyn_fixed{migraphx::shape::float_type, {{1, 1}, {2, 2}, {8, 8}}};
    migraphx::shape s_dyn_range{migraphx::shape::float_type, {{1, 4}, {2, 2}, {8, 8}}};
    migraphx::shape s_sym_lit{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(2)}}};
    migraphx::shape s_sym_var{migraphx::shape::float_type, {dd{var("n", {1, 8})}, dd{lit(2)}}};
    EXPECT(s_static.is_fixed());
    EXPECT(s_dyn_fixed.is_fixed());
    EXPECT(not s_dyn_range.is_fixed());
    EXPECT(s_sym_lit.is_fixed());
    EXPECT(not s_sym_var.is_fixed());
    migraphx::shape s_tuple_fixed{{s_static, s_sym_lit}};
    migraphx::shape s_tuple_mixed{{s_static, s_sym_var}};
    EXPECT(s_tuple_fixed.is_fixed());
    EXPECT(not s_tuple_mixed.is_fixed());
}

// ===================================================================
// Symbolic dynamic_dimension tests
// ===================================================================

TEST_CASE(test_dd_symbolic_add_size_t)
{
    auto n = var("n", {1, 8});
    dd d{n};
    d += 2;
    EXPECT(d.get_interval().min == 3);
    EXPECT(d.get_interval().max == 10);
    EXPECT(d.sym_expr == n + 2);
}

TEST_CASE(test_dd_symbolic_sub_size_t)
{
    auto n = var("n", {3, 8});
    dd d{n};
    d -= 1;
    EXPECT(d.get_interval().min == 2);
    EXPECT(d.get_interval().max == 7);
    EXPECT(d.sym_expr == n - 1);
}

TEST_CASE(test_dd_symbolic_mul_size_t)
{
    auto n = var("n", {1, 8});
    dd d{n};
    d *= 3;
    EXPECT(d.get_interval().min == 3);
    EXPECT(d.get_interval().max == 24);
    EXPECT(d.sym_expr == n * 3);
}

TEST_CASE(test_dd_symbolic_div_size_t)
{
    auto n = var("n", {4, 16});
    dd d{n};
    d /= 2;
    EXPECT(d.get_interval().min == 2);
    EXPECT(d.get_interval().max == 8);
    EXPECT(d.sym_expr == n / 2);
}

TEST_CASE(test_dd_symbolic_add_dd)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {2, 4});
    auto r = dd{n} + dd{c};
    EXPECT(r.get_interval().min == 3);
    EXPECT(r.get_interval().max == 12);
    EXPECT(r.sym_expr == n + c);
}

TEST_CASE(test_dd_symbolic_sub_dd)
{
    auto n = var("n", {4, 16});
    auto k = var("k", {1, 4});
    auto r = dd{n} - dd{k};
    EXPECT(r.get_interval().min == 0);
    EXPECT(r.get_interval().max == 15);
    EXPECT(r.sym_expr == n - k);
}

TEST_CASE(test_dd_symbolic_mul_dd)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {2, 4});
    auto r = dd{n} * dd{c};
    EXPECT(r.get_interval().min == 2);
    EXPECT(r.get_interval().max == 32);
    EXPECT(r.sym_expr == n * c);
}

TEST_CASE(test_dd_symbolic_div_dd)
{
    auto n = var("n", {4, 16});
    auto k = var("k", {2, 4});
    auto r = dd{n} / dd{k};
    EXPECT(r.get_interval().min == 1);
    EXPECT(r.get_interval().max == 8);
    EXPECT(r.sym_expr == n / k);
}

TEST_CASE(test_dd_symbolic_plus_range_fixed)
{
    auto n = var("n", {1, 8});
    dd a{n};
    dd b{3, 3};
    auto r = a + b;
    EXPECT(r.sym_expr.empty());
    EXPECT(r.get_interval().min == 4);
    EXPECT(r.get_interval().max == 11);
}

TEST_CASE(test_dd_nonfixed_nonsymbolic_plus_symbolic_drops_sym)
{
    auto c = var("c", {2, 4});
    dd a{1, 8};
    dd b{c};
    auto r = a + b;
    EXPECT(r.sym_expr.empty());
    EXPECT(r.get_interval().min == 3);
    EXPECT(r.get_interval().max == 12);
}

TEST_CASE(test_dd_nonsymbolic_remains_nonsymbolic)
{
    dd a{1, 8};
    dd b{2, 4};
    auto r = a + b;
    EXPECT(r.sym_expr.empty());
}

TEST_CASE(test_dd_equality_with_sym)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 8});
    dd a{n};
    dd b{n};
    dd d2{c};
    dd d{1, 8};
    EXPECT(a == b);
    EXPECT(a != d2);
    EXPECT(a != d);
}

TEST_CASE(test_symbolic_shape_construction)
{
    auto n = var("n", {1, 8});
    migraphx::shape sh{migraphx::shape::float_type,
                       {dd{n}, dd{lit(3)}, dd{lit(224)}},
                       {n * 3 * 224, lit(224), lit(1)}};
    EXPECT(sh.dynamic());
    EXPECT(sh.symbolic());
    EXPECT(sh.dyn_dims().size() == 3);
    EXPECT(sh.dyn_strides().size() == 3);
}

TEST_CASE(test_symbolic_stride_auto_compute)
{
    auto n = var("n", {1, 8});
    auto s = var("s", {1, 16});
    migraphx::shape sh{migraphx::shape::float_type, {dd{n}, dd{s}, dd{lit(4)}}};
    EXPECT(sh.symbolic());
    EXPECT(sh.dyn_strides().size() == 3);
    EXPECT(sh.dyn_strides()[2] == lit(1));
    EXPECT(sh.dyn_strides()[1] == lit(4));
    EXPECT(sh.dyn_strides()[0] == s * 4);
}

TEST_CASE(test_has_fixed_strides)
{
    migraphx::shape static_shape{migraphx::shape::float_type, {2, 4}};
    migraphx::shape range_shape{migraphx::shape::float_type, {{1, 8}, {4, 4}}};
    auto fixed = var("fixed", {3, 3});
    migraphx::shape fixed_symbolic{migraphx::shape::float_type, {dd{fixed}, dd{lit(4)}}};
    auto n = var("n", {1, 8});
    migraphx::shape variable_symbolic{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(4)}}};

    EXPECT(static_shape.has_fixed_strides());
    EXPECT(not range_shape.has_fixed_strides());
    EXPECT(fixed_symbolic.has_fixed_strides());
    EXPECT(not variable_symbolic.has_fixed_strides());
}

TEST_CASE(test_symbolic_to_static)
{
    auto n = var("n", {1, 8});
    auto s = var("s", {1, 16});
    migraphx::shape sh{migraphx::shape::float_type, {dd{n}, dd{s}, dd{lit(4)}}};
    std::unordered_map<migraphx::sym::expr, std::size_t> symbol_map = {{n, 2}, {s, 8}};
    auto s_static                                                   = sh.to_static(symbol_map);
    EXPECT(not s_static.dynamic());
    EXPECT(s_static.lens() == std::vector<std::size_t>{2, 8, 4});
    EXPECT(s_static.strides() == std::vector<std::size_t>{32, 4, 1});
}

TEST_CASE(test_fixed_symbolic_standard_to_static)
{
    auto n      = var("n", {3, 4});
    auto extent = (n - 1) / 2 + 1;
    migraphx::shape s{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{extent}}};

    EXPECT(s.is_fixed());
    EXPECT(s.standard());
    EXPECT(s.to_static() == migraphx::shape{migraphx::shape::float_type, {1, 1, 2}});
}

TEST_CASE(test_symbolic_shape_serialize)
{
    auto n = var("n", {1, 8});
    auto s = var("s", {1, 16});
    migraphx::shape s1{migraphx::shape::float_type, {dd{n}, dd{s}, dd{lit(4)}}};
    auto v  = migraphx::to_value(s1);
    auto s2 = migraphx::from_value<migraphx::shape>(v);
    EXPECT(s1 == s2);
    EXPECT(s2.symbolic());
    EXPECT(s2.dyn_strides().size() == 3);
    EXPECT(s2.dyn_strides()[0] == s * 4);
    EXPECT(s2.dyn_strides()[2] == lit(1));
}

TEST_CASE(test_symbolic_shape_equality)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 8});
    migraphx::shape s1{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    migraphx::shape s2{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    migraphx::shape s3{migraphx::shape::float_type, {dd{c}, dd{lit(3)}}};
    EXPECT(s1 == s2);
    EXPECT(s1 != s3);
}

TEST_CASE(test_symbolic_dyn_dim_equality)
{
    auto n      = var("n", {1, 8});
    auto narrow = var("n", {1, 4});
    auto opt2   = var("n", {1, 8}, std::set<migraphx::sym::scalar>{int64_t{2}});
    auto opt4   = var("n", {1, 8}, std::set<migraphx::sym::scalar>{int64_t{4}});
    EXPECT(dd{n} == dd{n});
    EXPECT(dd{n + 1} == dd{n + 1});
    EXPECT(dd{n} != dd{narrow});
    EXPECT(dd{opt2} != dd{opt4});
    EXPECT(dd{n} != dd{var("c", {1, 8})});
}

TEST_CASE(test_symbolic_shape_print)
{
    auto n      = var("n", {1, 8});
    auto c      = var("c", {1, 8});
    auto to_str = [](const migraphx::shape& sh) {
        std::stringstream ss;
        ss << sh;
        return ss.str();
    };
    migraphx::shape s1{migraphx::shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}};
    migraphx::shape s2{migraphx::shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}};
    migraphx::shape s3{migraphx::shape::float_type, {dd{c}, dd{lit(3)}, dd{lit(4)}}};
    EXPECT(to_str(s1) == to_str(s2));
    EXPECT(to_str(s1) != to_str(s3));
}

// -------------------------------------------------------------------
// Symbolic shapes: packed/standard/transposed/broadcasted/scalar
// -------------------------------------------------------------------

TEST_CASE(test_symbolic_packed_default)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    EXPECT(s.symbolic());
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_symbolic_standard)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}}};
    EXPECT(s.symbolic());
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_symbolic_standard_singleton_dim)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{
        migraphx::shape::float_type, {dd{n}, dd{lit(1)}, dd{lit(8)}}, {lit(8), lit(4), lit(1)}};
    EXPECT(s.symbolic());
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_shape_ndim_symbolic)
{
    auto n = var("n", {1, 8});
    migraphx::shape s0{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    EXPECT(s0.ndim() == 2);

    auto c = var("c", {1, 16});
    migraphx::shape s1{migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}, dd{lit(4)}}};
    EXPECT(s1.ndim() == 4);
}

TEST_CASE(test_symbolic_transposed)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}}, {lit(1), n, n * c}};
    EXPECT(s.symbolic());
    EXPECT(not s.standard());
    EXPECT(s.packed());
    EXPECT(s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_symbolic_to_dynamic_demotes)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}}};
    auto s2 = s.to_dynamic();
    EXPECT(not s2.symbolic());
    EXPECT(s2.dynamic());
    migraphx::shape expected{migraphx::shape::float_type, {{1, 8}, {1, 16}, {4, 4}}};
    EXPECT(s2 == expected);
}

TEST_CASE(test_symbolic_overlap)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{
        migraphx::shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}, {lit(6), lit(3), lit(2)}};
    EXPECT(s.symbolic());
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(not s.broadcasted());
}

TEST_CASE(test_symbolic_scalar)
{
    migraphx::shape s{migraphx::shape::float_type, {dd{lit(1)}}, {lit(0)}};
    EXPECT(s.symbolic());
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_symbolic_scalar_broadcast)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{
        migraphx::shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}, {lit(0), lit(0), lit(0)}};
    EXPECT(s.symbolic());
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_symbolic_broadcasted)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(1), lit(0)}};
    EXPECT(s.symbolic());
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_symbolic_broadcasted2)
{
    auto c = var("c", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{lit(1)}, dd{c}}, {lit(0), lit(1)}};
    EXPECT(s.symbolic());
    EXPECT(s.standard());
    EXPECT(s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_symbolic_broadcasted3)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(0), lit(1)}};
    EXPECT(s.symbolic());
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_symbolic_broadcasted4)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s{
        migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}}, {c * lit(4), lit(0), lit(1)}};
    EXPECT(s.symbolic());
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_symbolic_broadcasted5)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s{
        migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}}, {lit(1), lit(0), n * c}};
    EXPECT(s.symbolic());
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_symbolic_step_broadcasted)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(0), n}};
    EXPECT(s.symbolic());
    EXPECT(not s.standard());
    EXPECT(not s.packed());
    EXPECT(not s.transposed());
    EXPECT(s.broadcasted());
}

TEST_CASE(test_symbolic_normalize_standard)
{
    auto n = var("n", {1, 4});
    auto c = var("c", {1, 64});
    migraphx::shape s{migraphx::shape::float_type,
                      {dd{n}, dd{c}, dd{lit(35)}, dd{lit(35)}},
                      {c * 1225, lit(1225), lit(35), lit(1)}};
    EXPECT(s.standard());
    auto ns = s.normalize_standard();
    EXPECT(ns.standard());
    EXPECT(ns.symbolic());
    EXPECT(ns.dyn_dims() == s.dyn_dims());
    EXPECT(ns.type() == s.type());
}

TEST_CASE(test_symbolic_normalize_standard_transposed)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s{
        migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}}, {lit(1), lit(4), c * 4}};
    EXPECT(not s.standard());
    EXPECT(s.transposed());
    auto ns = s.normalize_standard();
    EXPECT(ns == s);
}

// -------------------------------------------------------------------
// Symbolic with_lens / from_permutation / find_permutation
// -------------------------------------------------------------------

TEST_CASE(test_symbolic_with_lens_standard)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    auto b                   = var("b", {1, 16});
    std::vector<dd> new_dims = {dd{b}, dd{lit(4)}};
    auto s2                  = s.with_lens(new_dims);
    EXPECT(s2.symbolic());
    EXPECT(s2.standard());
    EXPECT(not s2.transposed());
    EXPECT(s2.dyn_dims() == new_dims);
}

TEST_CASE(test_symbolic_with_lens_transposed)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(1), n}};
    EXPECT(s.transposed());
    auto b                   = var("b", {1, 16});
    std::vector<dd> new_dims = {dd{b}, dd{lit(4)}};
    auto s2                  = s.with_lens(new_dims);
    EXPECT(s2.symbolic());
    EXPECT(s2.transposed());
    EXPECT(s2.dyn_dims() == new_dims);
}

TEST_CASE(test_symbolic_with_lens_4d)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}, dd{lit(4)}}};
    auto b                   = var("b", {1, 32});
    auto ch                  = var("ch", {1, 64});
    std::vector<dd> new_dims = {dd{b}, dd{ch}, dd{lit(8)}, dd{lit(8)}};
    auto s2                  = s.with_lens(new_dims);
    EXPECT(s2.symbolic());
    EXPECT(s2.standard());
    EXPECT(not s2.transposed());
    EXPECT(s2.dyn_dims() == new_dims);
}

TEST_CASE(test_symbolic_with_lens_ambiguous_singleton_nchw)
{
    auto n = var("n", {1, 64});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(1)}, dd{lit(24)}, dd{lit(24)}}};
    auto c                   = var("c", {1, 16});
    std::vector<dd> new_dims = {dd{n}, dd{c}, dd{lit(24)}, dd{lit(24)}};
    auto s2                  = s.with_lens(new_dims);
    EXPECT(s2.symbolic());
    EXPECT(not s2.transposed());
    EXPECT(s2.dyn_dims() == new_dims);
}

TEST_CASE(test_symbolic_with_lens_ambiguous_singleton_nhwc)
{
    auto n  = var("n", {1, 64});
    auto s1 = migraphx::reorder_shape(
        migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(24)}, dd{lit(24)}, dd{lit(1)}}},
        {0, 3, 1, 2});
    EXPECT(s1.transposed());
    auto c                   = var("c", {1, 16});
    std::vector<dd> new_dims = {dd{n}, dd{c}, dd{lit(24)}, dd{lit(24)}};
    auto s2                  = s1.with_lens(new_dims);
    EXPECT(s2.symbolic());
    EXPECT(s2.transposed());
    EXPECT(s2.dyn_dims() == new_dims);
}

TEST_CASE(test_symbolic_with_lens_ambiguous_all_singleton)
{
    auto n = var("n", {1, 64});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(1)}, dd{lit(1)}, dd{lit(1)}}};
    auto c                   = var("c", {1, 16});
    std::vector<dd> new_dims = {dd{n}, dd{c}, dd{lit(24)}, dd{lit(24)}};
    auto s2                  = s.with_lens(new_dims);
    EXPECT(s2.symbolic());
    EXPECT(s2.standard());
    EXPECT(s2.dyn_dims() == new_dims);
}

TEST_CASE(test_symbolic_with_lens_ambiguous_nhwc_all_singleton)
{
    auto n  = var("n", {1, 64});
    auto s1 = migraphx::reorder_shape(
        migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(1)}, dd{lit(1)}, dd{lit(3)}}},
        {0, 3, 1, 2});
    auto c                   = var("c", {1, 16});
    std::vector<dd> new_dims = {dd{n}, dd{c}, dd{lit(24)}, dd{lit(24)}};
    auto s2                  = s1.with_lens(new_dims);
    EXPECT(s2.symbolic());
    EXPECT(s2.transposed());
    EXPECT(s2.dyn_dims() == new_dims);
}

TEST_CASE(find_permutation_symbolic_2d_standard)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    std::vector<int64_t> permutation = {0, 1};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(find_permutation_symbolic_2d_transpose)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(1), n}};
    std::vector<int64_t> permutation = {1, 0};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(find_permutation_symbolic_3d)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    auto h = var("h", {2, 32});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{c}, dd{h}}, {lit(1), c * h, n}};
    std::vector<int64_t> permutation = {1, 2, 0};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(find_permutation_symbolic_zero_extent)
{
    auto k = var("k", {0, 200});
    migraphx::shape s{migraphx::shape::float_type, {dd{lit(1)}, dd{k}}};
    std::vector<int64_t> permutation = {0, 1};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(find_permutation_symbolic_compound_zero_extent)
{
    auto k = var("k", {0, 200});
    migraphx::shape s{migraphx::shape::float_type, {dd{lit(2)}, dd{lit(2) * k}, dd{lit(4)}}};
    std::vector<int64_t> permutation = {0, 1, 2};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(find_permutation_symbolic_always_empty)
{
    auto a = var("a", {1, 16});
    auto b = var("b", {1, 4});
    auto c = var("c", {1, 8});
    auto z = var("z", {0, 0});
    migraphx::shape s{migraphx::shape::float_type, {dd{a}, dd{c}, dd{z}}, {a / b, c, lit(1)}};
    std::vector<int64_t> permutation = {0, 1, 2};
    EXPECT(migraphx::find_permutation(s) == permutation);
}

TEST_CASE(from_symbolic_2d_permutation)
{
    auto n                           = var("n", {1, 8});
    std::vector<dd> out_dims         = {dd{n}, dd{lit(3)}};
    std::vector<int64_t> permutation = {1, 0};
    migraphx::shape out_shape =
        migraphx::shape::from_permutation(migraphx::shape::float_type, out_dims, permutation);
    EXPECT(out_shape.dyn_dims() == out_dims);
    EXPECT(migraphx::find_permutation(out_shape) == permutation);
}

TEST_CASE(from_symbolic_3d_permutation)
{
    auto n                           = var("n", {1, 8});
    auto c                           = var("c", {1, 16});
    std::vector<dd> out_dims         = {dd{n}, dd{c}, dd{lit(4)}};
    std::vector<int64_t> permutation = {1, 2, 0};
    migraphx::shape out_shape =
        migraphx::shape::from_permutation(migraphx::shape::float_type, out_dims, permutation);
    EXPECT(out_shape.dyn_dims() == out_dims);
    EXPECT(migraphx::find_permutation(out_shape) == permutation);
}

TEST_CASE(from_symbolic_4d_permutation)
{
    auto n                           = var("n", {1, 8});
    auto c                           = var("c", {1, 64});
    auto h                           = var("h", {2, 32});
    auto w                           = var("w", {2, 32});
    std::vector<dd> out_dims         = {dd{n}, dd{c}, dd{h}, dd{w}};
    std::vector<int64_t> permutation = {3, 2, 0, 1};
    migraphx::shape out_shape =
        migraphx::shape::from_permutation(migraphx::shape::float_type, out_dims, permutation);
    EXPECT(out_shape.dyn_dims() == out_dims);
    EXPECT(migraphx::find_permutation(out_shape) == permutation);
}

TEST_CASE(reorder_shape_symbolic)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}}};
    std::vector<int64_t> perm = {2, 0, 1};
    auto reordered            = migraphx::reorder_shape(s, perm);
    EXPECT(reordered.symbolic());
    std::vector<dd> expected_dims = {dd{lit(4)}, dd{n}, dd{c}};
    EXPECT(reordered.dyn_dims() == expected_dims);
    EXPECT(reordered.dyn_strides()[0] == s.dyn_strides()[2]);
    EXPECT(reordered.dyn_strides()[1] == s.dyn_strides()[0]);
    EXPECT(reordered.dyn_strides()[2] == s.dyn_strides()[1]);
}

TEST_CASE(reorder_shape_dyn)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 8}, {4, 4, 8}, {{}, {}, {}}};
    std::vector<int64_t> perm = {2, 0, 1};
    auto reordered            = migraphx::reorder_shape(s, perm);
    EXPECT(reordered.dynamic());
    EXPECT(not reordered.symbolic());
    std::vector<dd> expected_dims = {{8, 8}, {1, 4}, {4, 4}};
    EXPECT(reordered.dyn_dims() == expected_dims);
}

TEST_CASE(find_permutation_symbolic_stride_ordering_reversal)
{
    auto a = var("a", {1, 16});
    auto b = var("b", {1, 4});
    auto c = var("c", {1, 8});
    // a/b has interval [0, 16], c has interval [1, 8].
    // At max: 16 > 8 (a/b sorted first), at min: 0 < 1 (reversal).
    migraphx::shape s{migraphx::shape::float_type, {dd{a}, dd{c}}, {a / b, c}};
    EXPECT(test::throws([&] { migraphx::find_permutation(s); }));
}

TEST_CASE(find_permutation_symbolic_zero_extent_stride_ordering_reversal)
{
    auto a = var("a", {1, 16});
    auto b = var("b", {1, 4});
    auto c = var("c", {1, 8});
    auto z = var("z", {0, 4});
    migraphx::shape s{migraphx::shape::float_type, {dd{a}, dd{c}, dd{z}}, {a / b, c, lit(1)}};
    EXPECT(test::throws([&] { migraphx::find_permutation(s); }));
}

TEST_CASE(test_symbolic_elements_via_to_static)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{c}, dd{lit(4)}}};
    std::unordered_map<migraphx::sym::expr, std::size_t> symbol_map = {{n, 2}, {c, 8}};
    auto ss                                                         = s.to_static(symbol_map);
    EXPECT(ss.elements() == 2 * 8 * 4);
    EXPECT(ss.strides() == std::vector<std::size_t>{32, 4, 1});
}

// -------------------------------------------------------------------
// Dynamic dimension: div, add/sub/mul/div with two dd's
// -------------------------------------------------------------------

TEST_CASE(dynamic_dimension_div_fixed)
{
    dd a{10, 30, {12, 24}};
    a /= 3;
    EXPECT(a.get_interval().min == 3);
    EXPECT(a.get_interval().max == 10);
    EXPECT(a.get_optimals() == std::set<std::size_t>{4, 8});
}

TEST_CASE(dynamic_dimension_add_dd)
{
    dd a{2, 8, {4, 6}};
    dd b{3, 5, {3, 5}};
    auto r = a + b;
    EXPECT(r.get_interval().min == 5);
    EXPECT(r.get_interval().max == 13);
    EXPECT(r.get_optimals().empty());
    EXPECT(r.sym_expr.empty());
}

TEST_CASE(dynamic_dimension_sub_dd)
{
    dd a{10, 30, {15, 25}};
    dd b{2, 5, {3}};
    auto r = a - b;
    EXPECT(r.get_interval().min == 5);
    EXPECT(r.get_interval().max == 28);
    EXPECT(r.get_optimals().empty());
    EXPECT(r.sym_expr.empty());
}

TEST_CASE(dynamic_dimension_mul_dd)
{
    dd a{2, 8, {4}};
    dd b{3, 5, {3, 5}};
    auto r = a * b;
    EXPECT(r.get_interval().min == 6);
    EXPECT(r.get_interval().max == 40);
    EXPECT(r.get_optimals().empty());
    EXPECT(r.sym_expr.empty());
}

TEST_CASE(dynamic_dimension_div_dd)
{
    dd a{10, 40, {20, 30}};
    dd b{2, 5, {2, 4}};
    auto r = a / b;
    EXPECT(r.get_interval().min == 2);
    EXPECT(r.get_interval().max == 20);
    EXPECT(r.get_optimals().empty());
    EXPECT(r.sym_expr.empty());
}

TEST_CASE(dynamic_dimension_sub_clamp_zero)
{
    dd a{2, 5};
    dd b{4, 8};
    auto r = a - b;
    EXPECT(r.get_interval().min == 0);
    EXPECT(r.get_interval().max == 1);
}

TEST_CASE(dynamic_dimension_add_one_fixed)
{
    dd a{4, 4, {4}};
    dd b{2, 8, {3, 6}};
    auto r = a + b;
    EXPECT(r.get_interval().min == 6);
    EXPECT(r.get_interval().max == 12);
    EXPECT(r.get_optimals() == std::set<std::size_t>({7, 10}));
    EXPECT(r.sym_expr.empty());
}

TEST_CASE(dynamic_dimension_mul_one_fixed)
{
    dd a{3, 3};
    dd b{2, 8, {4, 6}};
    auto r = a * b;
    EXPECT(r.get_interval().min == 6);
    EXPECT(r.get_interval().max == 24);
    EXPECT(r.get_optimals() == std::set<std::size_t>({12, 18}));
    EXPECT(r.sym_expr.empty());
}

// -------------------------------------------------------------------
// Dynamic dimension: symbolic construction and arithmetic
// -------------------------------------------------------------------

TEST_CASE(test_dd_from_empty_expr_throws)
{
    migraphx::sym::expr empty_expr;
    EXPECT(test::throws([&] { dd{empty_expr}; }));
}

TEST_CASE(test_dd_accessors_range_based)
{
    dd a{3, 10, {4, 7}};
    auto iv = a.get_interval();
    EXPECT(iv.min == 3);
    EXPECT(iv.max == 10);
    EXPECT(a.get_optimals() == std::set<std::size_t>({4, 7}));
}

TEST_CASE(test_dd_accessors_symbolic)
{
    auto n = var("n", {2, 16}, {4, 8});
    dd d{n};
    EXPECT(d.get_interval().min == 2);
    EXPECT(d.get_interval().max == 16);
    EXPECT(d.get_optimals() == std::set<std::size_t>({4, 8}));
}

TEST_CASE(test_dd_symbolic_no_optimals)
{
    auto n = var("n", {3, 12});
    dd d{n};
    EXPECT(d.get_interval().min == 3);
    EXPECT(d.get_interval().max == 12);
    EXPECT(d.get_optimals().empty());
}

TEST_CASE(test_dd_symbolic_add_dd_optimals)
{
    auto h = var("h", {5, 20}, {10, 15});
    auto w = var("w", {5, 20}, {10, 15});
    auto r = dd{h} + dd{w};
    EXPECT(r.sym_expr == h + w);
    EXPECT(r.get_interval().min == 10);
    EXPECT(r.get_interval().max == 40);
    EXPECT(r.get_optimals() == std::set<std::size_t>({20, 25, 30}));
}

TEST_CASE(test_dd_symbolic_sub_dd_optimals)
{
    auto n = var("n", {10, 50}, {20, 30});
    auto k = var("k", {1, 5}, {2, 4});
    auto r = dd{n} - dd{k};
    EXPECT(r.sym_expr == n - k);
    EXPECT(r.get_interval().min == 5);
    EXPECT(r.get_interval().max == 49);
    EXPECT(r.get_optimals() == std::set<std::size_t>({16, 18, 26, 28}));
}

TEST_CASE(test_dd_symbolic_mul_dd_optimals)
{
    auto n = var("n", {1, 8}, {2, 4});
    auto c = var("c", {1, 4}, {2, 3});
    auto r = dd{n} * dd{c};
    EXPECT(r.sym_expr == n * c);
    EXPECT(r.get_interval().min == 1);
    EXPECT(r.get_interval().max == 32);
    EXPECT(r.get_optimals() == std::set<std::size_t>({4, 6, 8, 12}));
}

TEST_CASE(test_dd_symbolic_div_dd_optimals)
{
    auto n = var("n", {10, 50}, {20, 40});
    auto k = var("k", {2, 5}, {2, 5});
    auto r = dd{n} / dd{k};
    EXPECT(r.sym_expr == n / k);
    EXPECT(r.get_interval().min == 2);
    EXPECT(r.get_interval().max == 25);
    EXPECT(r.get_optimals() == std::set<std::size_t>({4, 8, 10, 20}));
}

TEST_CASE(test_dd_symbolic_add_size_t_optimals)
{
    auto n = var("n", {1, 8}, {4, 6});
    dd d{n};
    d += 2;
    EXPECT(d.sym_expr == n + 2);
    EXPECT(d.get_interval().min == 3);
    EXPECT(d.get_interval().max == 10);
    EXPECT(d.get_optimals() == std::set<std::size_t>({6, 8}));
}

TEST_CASE(test_dd_symbolic_mul_size_t_optimals)
{
    auto n = var("n", {1, 8}, {2, 4});
    dd d{n};
    d *= 3;
    EXPECT(d.sym_expr == n * 3);
    EXPECT(d.get_interval().min == 3);
    EXPECT(d.get_interval().max == 24);
    EXPECT(d.get_optimals() == std::set<std::size_t>({6, 12}));
}

TEST_CASE(test_dd_symbolic_chained_arithmetic_optimals)
{
    auto h = var("h", {10, 50}, {20, 30});
    dd d{h};
    d -= 3;
    d /= 2;
    d += 1;
    EXPECT(d.sym_expr == (h - 3) / 2 + 1);
    EXPECT(d.get_interval().min == 4);
    EXPECT(d.get_interval().max == 24);
    EXPECT(d.get_optimals() == std::set<std::size_t>({9, 14}));
}

TEST_CASE(test_dd_symbolic_arithmetic_invalidates_cache)
{
    auto n = var("n", {2, 8}, {4});
    dd d{n};
    EXPECT(d.get_interval().min == 2);
    EXPECT(d.get_interval().max == 8);
    d += 1;
    EXPECT(d.sym_expr == n + 1);
    EXPECT(d.get_interval().min == 3);
    EXPECT(d.get_interval().max == 9);
    EXPECT(d.get_optimals() == std::set<std::size_t>({5}));
}

TEST_CASE(test_dd_range_arithmetic_keeps_cache)
{
    dd a{2, 8, {4}};
    dd b{1, 3};
    auto r = a + b;
    EXPECT(r.sym_expr.empty());
    EXPECT(r.get_interval().min == 3);
    EXPECT(r.get_interval().max == 11);
}

TEST_CASE(test_dd_serialize_range_based)
{
    dd a{3, 10, {5, 7}};
    auto v = migraphx::to_value(a);
    auto b = migraphx::from_value<dd>(v);
    EXPECT(a == b);
    EXPECT(b.get_interval().min == 3);
    EXPECT(b.get_interval().max == 10);
    EXPECT(b.get_optimals() == std::set<std::size_t>({5, 7}));
}

TEST_CASE(test_dd_serialize_symbolic)
{
    auto n = var("n", {2, 16}, {4, 8});
    dd d{n};
    auto v  = migraphx::to_value(d);
    auto d2 = migraphx::from_value<dd>(v);
    EXPECT(d == d2);
    EXPECT(d2.get_interval().min == 2);
    EXPECT(d2.get_interval().max == 16);
    EXPECT(d2.get_optimals() == std::set<std::size_t>({4, 8}));
}

// -------------------------------------------------------------------
// is_compatible / is_compatible_lens for symbolic shapes
// -------------------------------------------------------------------

TEST_CASE(shape_is_compatible_symbolic_same)
{
    auto n = var("n", {1, 8});
    migraphx::shape actual{migraphx::shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}};
    migraphx::shape expected{migraphx::shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}};
    EXPECT(migraphx::shape::is_compatible(actual, expected));
}

TEST_CASE(shape_is_compatible_lens_symbolic_same)
{
    auto n = var("n", {1, 8});
    migraphx::shape s1{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(3)}, dd{lit(4)}}};
    migraphx::shape s2{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(3)}, dd{lit(4)}}};
    EXPECT(migraphx::shape::is_compatible_lens(s1, s2));
}

TEST_CASE(shape_is_compatible_symbolic_diff_strides)
{
    auto n = var("n", {1, 8});
    migraphx::shape actual{
        migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{n}}, {n, n, lit(1)}};
    migraphx::shape expected{
        migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{n}}, {lit(1), lit(1), lit(1)}};
    EXPECT(actual != expected);
    EXPECT(migraphx::shape::is_compatible(actual, expected));
}

TEST_CASE(shape_is_compatible_symbolic_diff_dims)
{
    auto n = var("n", {1, 8});
    auto m = var("m", {1, 16});
    migraphx::shape actual{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    migraphx::shape expected{migraphx::shape::float_type, {dd{m}, dd{lit(3)}}};
    EXPECT(actual != expected);
    EXPECT(not migraphx::shape::is_compatible(actual, expected));
}

TEST_CASE(shape_is_compatible_lens_symbolic_diff)
{
    auto n = var("n", {1, 8});
    auto m = var("m", {1, 8});
    migraphx::shape s1{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(3)}}};
    migraphx::shape s2{migraphx::shape::float_type, {dd{lit(1)}, dd{m}, dd{lit(3)}}};
    EXPECT(not migraphx::shape::is_compatible_lens(s1, s2));
}

TEST_CASE(shape_is_compatible_lens_static_vs_symbolic)
{
    auto n = var("n", {2, 8});
    migraphx::shape actual1{migraphx::shape::float_type, {1, 4, 3}};
    migraphx::shape actual2{migraphx::shape::float_type, {1, 16, 3}};
    migraphx::shape expected{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(3)}}};
    EXPECT(migraphx::shape::is_compatible_lens(actual1, expected));
    EXPECT(not migraphx::shape::is_compatible_lens(actual2, expected));
}

TEST_CASE(shape_is_compatible_lens_repeated_symbol)
{
    auto n = var("n", {1, 4});
    migraphx::shape expected{migraphx::shape::float_type, {dd{n}, dd{n}}};
    migraphx::shape matching{migraphx::shape::float_type, {2, 2}};
    migraphx::shape mismatching{migraphx::shape::float_type, {2, 3}};
    EXPECT(migraphx::shape::is_compatible_lens(matching, expected));
    EXPECT(not migraphx::shape::is_compatible_lens(mismatching, expected));
}

TEST_CASE(make_bcast_shape_static)
{
    migraphx::shape input{migraphx::shape::float_type, {1, 1, 3, 4}};
    auto out = migraphx::make_bcast_shape(input, {2, 5, 3, 4});
    EXPECT(not out.dynamic());
    EXPECT(out.lens() == std::vector<std::size_t>{2, 5, 3, 4});
    EXPECT(out.strides() == std::vector<std::size_t>{0, 0, 4, 1});
}

TEST_CASE(make_bcast_shape_symbolic_same_rank_match)
{
    auto n = var("n", {2, 8});
    migraphx::shape input{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(3)}, dd{lit(4)}}};
    auto out = migraphx::make_bcast_shape(
        input, std::vector<dd>{dd{lit(1)}, dd{n}, dd{lit(3)}, dd{lit(4)}});
    EXPECT(out.symbolic());
    EXPECT(out.dyn_dims() == input.dyn_dims());
    EXPECT(out.dyn_strides() == input.dyn_strides());
}

TEST_CASE(make_bcast_shape_symbolic_broadcast_axis)
{
    auto n = var("n", {2, 8});
    migraphx::shape input{migraphx::shape::float_type,
                          {dd{lit(1)}, dd{lit(1)}, dd{lit(3)}, dd{lit(4)}}};
    auto out = migraphx::make_bcast_shape(
        input, std::vector<dd>{dd{lit(1)}, dd{n}, dd{lit(3)}, dd{lit(4)}});
    EXPECT(out.symbolic());
    EXPECT(out.dyn_dims() == (std::vector<dd>{dd{lit(1)}, dd{n}, dd{lit(3)}, dd{lit(4)}}));
    EXPECT(out.dyn_strides() ==
           (std::vector<migraphx::sym::expr>{lit(12), lit(0), lit(4), lit(1)}));
}

TEST_CASE(make_bcast_shape_symbolic_rank_extend)
{
    auto n = var("n", {2, 8});
    migraphx::shape input{migraphx::shape::float_type, {dd{lit(3)}, dd{lit(4)}}};
    auto out = migraphx::make_bcast_shape(
        input, std::vector<dd>{dd{lit(2)}, dd{n}, dd{lit(3)}, dd{lit(4)}});
    EXPECT(out.symbolic());
    EXPECT(out.dyn_dims() == (std::vector<dd>{dd{lit(2)}, dd{n}, dd{lit(3)}, dd{lit(4)}}));
    EXPECT(out.dyn_strides() == (std::vector<migraphx::sym::expr>{lit(0), lit(0), lit(4), lit(1)}));
}

TEST_CASE(make_bcast_shape_static_input_via_to_symbolic)
{
    auto n = var("n", {2, 8});
    migraphx::shape input{migraphx::shape::float_type, {1, 1, 3, 4}};
    auto out = migraphx::make_bcast_shape(
        input.to_symbolic(), std::vector<dd>{dd{lit(1)}, dd{n}, dd{lit(3)}, dd{lit(4)}});
    EXPECT(out.symbolic());
    EXPECT(out.dyn_dims() == (std::vector<dd>{dd{lit(1)}, dd{n}, dd{lit(3)}, dd{lit(4)}}));
    EXPECT(out.dyn_strides() ==
           (std::vector<migraphx::sym::expr>{lit(12), lit(0), lit(4), lit(1)}));
}

TEST_CASE(can_multibroadcast)
{
    EXPECT(migraphx::can_multibroadcast({1, 1, 384, 384}, {1, 12, 384, 384}));
    EXPECT(not migraphx::can_multibroadcast({1, 1, 384, 384}, {1, 12, 2, 384, 192}));
    EXPECT(migraphx::can_multibroadcast({1}, {1, 12, 384, 384}));
    EXPECT(not migraphx::can_multibroadcast({1, 12, 2, 384}, {1, 12, 384, 384}));
}

TEST_CASE(to_symbolic_static)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3, 4}};
    auto sym = s.to_symbolic();
    EXPECT(sym.symbolic());
    EXPECT(sym.type() == s.type());
    EXPECT(sym.dyn_dims() == (std::vector<dd>{dd{lit(2)}, dd{lit(3)}, dd{lit(4)}}));
    EXPECT(sym.dyn_strides() == (std::vector<migraphx::sym::expr>{lit(12), lit(4), lit(1)}));
}

TEST_CASE(to_symbolic_static_with_strides)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3, 4}, {0, 4, 1}};
    auto sym = s.to_symbolic();
    EXPECT(sym.symbolic());
    EXPECT(sym.dyn_strides() == (std::vector<migraphx::sym::expr>{lit(0), lit(4), lit(1)}));
}

TEST_CASE(to_symbolic_already_symbolic_is_identity)
{
    auto n = var("n", {2, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(3)}}};
    auto sym = s.to_symbolic();
    EXPECT(sym.symbolic());
    EXPECT(sym == s);
}

TEST_CASE(to_symbolic_range_based_throws)
{
    migraphx::shape s{migraphx::shape::float_type, {{1, 4}, {3, 3}, {4, 4}}};
    EXPECT(test::throws([&] { s.to_symbolic(); }));
}

static bool value_shape_roundtrips(const migraphx::shape& s)
{
    return migraphx::from_value<migraphx::shape>(migraphx::to_value(s)) == s;
}

TEST_CASE(value_roundtrip_static)
{
    EXPECT(value_shape_roundtrips({migraphx::shape::float_type, {2, 3, 4}}));
}

TEST_CASE(value_roundtrip_static_non_standard_strides)
{
    EXPECT(value_shape_roundtrips({migraphx::shape::float_type, {2, 3, 4}, {0, 4, 1}}));
}

TEST_CASE(value_roundtrip_dyn_range)
{
    EXPECT(value_shape_roundtrips({migraphx::shape::float_type, {{1, 4, {2, 4}}, {3, 3}}}));
}

TEST_CASE(value_roundtrip_symbolic)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    EXPECT(s.symbolic());
    EXPECT(not s.dyn_strides().empty());
    EXPECT(value_shape_roundtrips(s));
}

TEST_CASE(value_roundtrip_symbolic_compound_expr)
{
    auto n = var("n", {1, 8});
    auto m = var("m", {2, 16}, {4, 8});
    EXPECT(value_shape_roundtrips({migraphx::shape::float_type, {dd{n * 3 + 1}, dd{m}}}));
}

TEST_CASE(value_roundtrip_symbolic_non_standard_strides)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(1), n}};
    EXPECT(not s.standard());
    EXPECT(value_shape_roundtrips(s));
}

TEST_CASE(mixed_dynamic_dimensions_throw)
{
    auto n = var("n", {1, 8});
    EXPECT(test::throws(
        [&] { return migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{3, 5}}}; }));
}

TEST_CASE(non_symbolic_dynamic_dimensions_with_strides_throw)
{
    EXPECT(test::throws([] {
        return migraphx::shape{migraphx::shape::float_type,
                               std::vector<dd>{{1, 4}, {3, 5}},
                               std::vector<migraphx::sym::expr>{lit(3), lit(1)}};
    }));
}

TEST_CASE(make_symbolic_shape_dims)
{
    auto s =
        migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..8]{2, 4}", "3"});
    EXPECT(s == (migraphx::shape{
                    migraphx::shape::float_type,
                    {dd{var("n", {1, 8}, {std::int64_t{2}, std::int64_t{4}})}, dd{lit(3)}}}));
    EXPECT(s.standard());
}

TEST_CASE(make_symbolic_shape_compound_expression)
{
    auto n = var("n", {1, 8});
    EXPECT(migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"3*n[1..8] + 1"}) ==
           (migraphx::shape{migraphx::shape::float_type, {dd{n * 3 + 1}}}));
}

// A stride carries the same self-contained symbolic variable as the dimension.
TEST_CASE(make_symbolic_shape_strides)
{
    auto n = var("n", {1, 8});
    auto s = migraphx::shape::make_symbolic_shape(
        migraphx::shape::float_type, {"n[1..8]", "3"}, {"1", "n[1..8]"});
    EXPECT(s == (migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(1), n}}));
    EXPECT(not s.standard());
}

TEST_CASE(make_symbolic_shape_multiple_constraints)
{
    auto s =
        migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..20][2..10]{4}"});
    EXPECT(s.dyn_dims().front() ==
           dd{var("n", std::vector<migraphx::sym::interval>{{1, 20}, {2, 10}}, {std::int64_t{4}})});
}

static bool expression_strings_roundtrip(const migraphx::shape& s)
{
    std::vector<std::string> dims;
    std::transform(s.dyn_dims().begin(),
                   s.dyn_dims().end(),
                   std::back_inserter(dims),
                   [](const auto& d) { return d.sym_expr.to_string(); });
    std::vector<std::string> strides;
    std::transform(s.dyn_strides().begin(),
                   s.dyn_strides().end(),
                   std::back_inserter(strides),
                   [](const auto& e) { return e.to_string(); });
    if(s.standard())
        strides.clear();
    return migraphx::shape::make_symbolic_shape(s.type(), dims, strides) == s;
}

TEST_CASE(symbolic_shape_expression_strings_roundtrip)
{
    auto n = var("n", {1, 8}, {2, 4});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    EXPECT(expression_strings_roundtrip(s));
}

TEST_CASE(symbolic_shape_compound_expression_strings_roundtrip)
{
    auto n = var("n", {1, 8});
    auto m = var("m", {2, 4});
    migraphx::shape s{migraphx::shape::float_type, {dd{n * 3 + 1}, dd{m}}};
    EXPECT(expression_strings_roundtrip(s));
}

TEST_CASE(symbolic_shape_stride_expression_strings_roundtrip)
{
    auto n = var("n", {1, 8});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(1), n}};
    EXPECT(not s.standard());
    EXPECT(expression_strings_roundtrip(s));
}

TEST_CASE(symbolic_shape_multiple_constraints_expression_strings_roundtrip)
{
    auto n = var("n", std::vector<migraphx::sym::interval>{{1, 20}, {2, 10}}, {4});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}}};
    EXPECT(expression_strings_roundtrip(s));
}

// Same-named variables can carry different metadata in separate expressions; printing each
// expression independently preserves that distinction.
TEST_CASE(symbolic_shape_same_name_different_constraints_roundtrip)
{
    migraphx::shape s{migraphx::shape::float_type, {dd{var("n", {1, 8})}, dd{var("n", {1, 4})}}};
    EXPECT(expression_strings_roundtrip(s));
}

TEST_CASE(make_symbolic_shape_errors)
{
    EXPECT(test::throws(
        [] { return migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {""}); }));
    // One stride per dimension or none at all.
    EXPECT(test::throws([] {
        return migraphx::shape::make_symbolic_shape(
            migraphx::shape::float_type, {"n[1..8]", "3"}, {"1"});
    }));
}

TEST_CASE(value_roundtrip_tuple_of_symbolic)
{
    auto n = var("n", {1, 8});
    migraphx::shape s0{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}};
    migraphx::shape s1{migraphx::shape::int64_type, {2, 2}};
    EXPECT(value_shape_roundtrips(migraphx::shape{{s0, s1}}));
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
