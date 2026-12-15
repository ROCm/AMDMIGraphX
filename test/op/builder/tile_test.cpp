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

#include <op_builder_test_utils.hpp>

#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/verify.hpp>

namespace {
std::vector<float> run_with_data(const migraphx::module& m,
                                 const migraphx::shape& input_shape,
                                 std::vector<float> data)
{
    migraphx::program p{m};
    p.compile(migraphx::make_target("ref"));

    migraphx::parameter_map pp;
    pp["x"] = migraphx::argument(input_shape, data.data());

    migraphx::argument result = p.eval(pp).back();
    std::vector<float> result_vector;
    result.visit([&](auto output) { result_vector.assign(output.begin(), output.end()); });

    return result_vector;
}
} // namespace

TEST_CASE(tile_op_builder_test)
{
    migraphx::module mm;
    auto input = mm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {2, 2}});
    auto unsq  = mm.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 2}}}), input);
    auto mbcast =
        mm.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 2, 2, 2}}}), unsq);
    mm.add_instruction(migraphx::make_op("reshape", {{"dims", {6, 4}}}), mbcast);

    EXPECT(mm == make_op_module("tile", {{"repeats", {3, 2}}}, mm.get_parameters()));
}

TEST_CASE(tile_symbolic_op_builder_test)
{
    using dd = migraphx::shape::dynamic_dimension;
    using migraphx::sym::lit;
    auto n                                             = migraphx::sym::var("n", {1, 4});
    const std::vector<migraphx::sym::expr> bcast_exprs = {lit(3), n, lit(2)};
    const std::vector<migraphx::sym::expr> tile_exprs  = {n * 3, lit(2)};
    const std::vector<dd> bcast_dims{bcast_exprs.begin(), bcast_exprs.end()};
    const std::vector<dd> tile_dims{tile_exprs.begin(), tile_exprs.end()};

    // Only the first axis is tiled, the repeat of 1 adds nothing
    migraphx::module mm;
    auto input =
        mm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(2)}}});
    auto unsq = mm.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), input);
    auto dims = mm.add_literal(migraphx::literal{{migraphx::shape::int64_type, {3}}, {3, 1, 1}});
    auto bcast =
        mm.add_instruction(migraphx::make_op("broadcast_with_dims",
                                             {{"out_dyn_dims", migraphx::to_value(bcast_dims)}}),
                           unsq,
                           dims);
    auto tile_lens =
        mm.add_instruction(migraphx::make_op("eval_expr_from_shape",
                                             {{"expressions", migraphx::to_value(tile_exprs)}}),
                           input);
    auto tile_alloc = mm.add_instruction(
        migraphx::make_op(
            "allocate",
            {{"shape",
              migraphx::to_value(migraphx::shape{migraphx::shape::float_type, tile_dims})}}),
        tile_lens);
    mm.add_instruction(migraphx::make_op("reshape"), bcast, tile_alloc);

    EXPECT(mm == make_op_module("tile", {{"repeats", {3, 1}}}, mm.get_parameters()));
}

TEST_CASE(tile_symbolic_identity_op_builder_test)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 4});

    migraphx::module mm;
    auto x = mm.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(2)}}});
    auto result = migraphx::op::builder::add("tile", mm, {x}, {{"repeats", {1, 1}}}).at(0);
    EXPECT(result == x);
}

TEST_CASE(tile_symbolic_verify_op_builder_test)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 4});

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(2)}}});
    auto r = migraphx::op::builder::add("tile", *mm, {x}, {{"repeats", {2, 2}}}).at(0);
    mm->add_return({r});
    p.compile(migraphx::make_target("ref"));

    migraphx::shape xs{migraphx::shape::float_type, {3, 2}};
    std::vector<float> data = {1, 2, 3, 4, 5, 6};
    auto result             = p.eval({{"x", migraphx::argument(xs, data.data())}}).back();

    EXPECT(result.get_shape().lens() == std::vector<std::size_t>{6, 4});
    EXPECT(result.to_vector<float>() == std::vector<float>{1, 2, 1, 2, 3, 4, 3, 4, 5, 6, 5, 6,
                                                           1, 2, 1, 2, 3, 4, 3, 4, 5, 6, 5, 6});
}

// The input of the second tile has the dim 2 * n, which is not a variable
TEST_CASE(tile_symbolic_twice_verify_op_builder_test)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 4});

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(2)}}});
    auto t = migraphx::op::builder::add("tile", *mm, {x}, {{"repeats", {2, 1}}}).at(0);
    auto r = migraphx::op::builder::add("tile", *mm, {t}, {{"repeats", {3, 1}}}).at(0);
    mm->add_return({r});
    p.compile(migraphx::make_target("ref"));

    migraphx::shape xs{migraphx::shape::float_type, {2, 2}};
    std::vector<float> data = {1, 2, 3, 4};
    auto result             = p.eval({{"x", migraphx::argument(xs, data.data())}}).back();

    EXPECT(result.get_shape().lens() == std::vector<std::size_t>{12, 2});
    EXPECT(result.to_vector<float>() == std::vector<float>{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4,
                                                           1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4});
}

TEST_CASE(tile_symbolic_no_source_op_builder_test)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 4});

    migraphx::module mm;
    mm.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{n * 2}, dd{migraphx::sym::lit(2)}}});

    EXPECT(test::throws<migraphx::exception>(
        [&] { make_op_module("tile", {{"repeats", {3, 1}}}, mm.get_parameters()); },
        "no instruction gives the variables of the input dimensions"));
}

TEST_CASE(tile_range_dynamic_op_builder_test)
{
    migraphx::module mm;
    mm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {{1, 4}, {2, 2}}});

    EXPECT(test::throws<migraphx::exception>(
        [&] { make_op_module("tile", {{"repeats", {3, 2}}}, mm.get_parameters()); },
        "a dynamic input needs symbolic dimensions"));
}

TEST_CASE(tile_repeats_size_mismatch_op_builder_test)
{
    migraphx::module mm;
    mm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {2, 2}});

    EXPECT(test::throws<migraphx::exception>(
        [&] { make_op_module("tile", {{"repeats", {2}}}, mm.get_parameters()); },
        "repeats size mismatch with input shape"));
}

TEST_CASE(tile_verify_2d_op_builder_test)
{
    migraphx::module mm;
    const migraphx::shape sh_data = migraphx::shape{migraphx::shape::float_type, {2, 2}};

    auto a0 = mm.add_parameter("x", sh_data);
    migraphx::op::builder::add("tile", mm, {a0}, {{"repeats", {3, 2}}});

    const std::vector<float> result_vector = run_with_data(mm, sh_data, {1.0, 2.0, 3.0, 4.0});

    /*
    from:
    [ 1.0, 2.0,
      3.0, 4.0 ]

    to:
    [ 1.0, 2.0,   1.0, 2.0,
      3.0, 4.0,   3.0, 4.0,

      1.0, 2.0,   1.0, 2.0,
      3.0, 4.0,   3.0, 4.0,

      1.0, 2.0,   1.0, 2.0,
      3.0, 4.0,   3.0, 4.0 ]
    */

    const std::vector<float> expected_result = {
        1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 1.0, 2.0, 1.0, 2.0,
        3.0, 4.0, 3.0, 4.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0,
    };

    EXPECT(migraphx::verify::verify_rms_range(result_vector, expected_result));
}

TEST_CASE(tile_verify_1d_op_builder_test)
{
    migraphx::module mm;
    const migraphx::shape sh_data = migraphx::shape{migraphx::shape::float_type, {1}};

    auto a0 = mm.add_parameter("x", sh_data);
    migraphx::op::builder::add("tile", mm, {a0}, {{"repeats", {5}}});
    const std::vector<float> result_vector   = run_with_data(mm, sh_data, {1.0});
    const std::vector<float> expected_result = {1.0, 1.0, 1.0, 1.0, 1.0};

    EXPECT(migraphx::verify::verify_rms_range(result_vector, expected_result));
}
