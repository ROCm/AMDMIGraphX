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
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/sym.hpp>

#include <test.hpp>

TEST_CASE(eval_expr_from_shape_input)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("N", {1, 16});
    auto h   = migraphx::sym::var("H", {1, 32});
    auto w   = migraphx::sym::var("W", {1, 32});

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x",
                                 migraphx::shape{migraphx::shape::float_type,
                                                 {dd{n}, dd{migraphx::sym::lit(3)}, dd{h}, dd{w}}});
    mm->add_instruction(migraphx::make_op("eval_expr_from_shape",
                                          {{"expressions",
                                            migraphx::value::array{
                                                migraphx::to_value(n),
                                                migraphx::to_value(h / migraphx::sym::lit(2)),
                                                migraphx::to_value(w / migraphx::sym::lit(2))}}}),
                        x);
    p.compile(migraphx::make_target("ref"));

    migraphx::shape input_shape{migraphx::shape::float_type, {7, 3, 10, 12}};
    std::vector<float> data(input_shape.elements());
    auto result = p.eval({{"x", migraphx::argument{input_shape, data.data()}}}).back();

    std::vector<int64_t> values;
    result.visit([&](auto output) { values.assign(output.begin(), output.end()); });
    EXPECT(result.get_shape() == migraphx::shape{migraphx::shape::int64_type, {3}});
    EXPECT(values == std::vector<int64_t>{7, 5, 6});
}

TEST_CASE(eval_expr_from_shape_multi_symbol)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto m   = migraphx::sym::var("M", {1, 16});
    auto n   = migraphx::sym::var("N", {1, 16});

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{m}, dd{n}}});
    mm->add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::value::array{migraphx::to_value(m + n)}}}),
        x);
    p.compile(migraphx::make_target("ref"));

    migraphx::shape input_shape{migraphx::shape::float_type, {3, 4}};
    std::vector<float> data(input_shape.elements());
    auto result = p.eval({{"x", migraphx::argument{input_shape, data.data()}}}).back();

    EXPECT(result.get_shape() == migraphx::shape{migraphx::shape::int64_type, {1}});
    EXPECT(result.at<int64_t>() == 7);
}

TEST_CASE(eval_expr_from_shape_compound_input)
{
    using dd             = migraphx::shape::dynamic_dimension;
    auto sequence        = migraphx::sym::var("sequence", {1, 4}, {4});
    auto source_sequence = migraphx::sym::var("sequence", {2, 4});
    auto extent          = sequence + migraphx::sym::lit(16);
    auto source_extent   = source_sequence + migraphx::sym::lit(16);

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x",
                                 migraphx::shape{migraphx::shape::float_type,
                                                 {dd{source_extent}, dd{migraphx::sym::lit(4)}}});
    mm->add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::value::array{migraphx::to_value(extent)}}}),
        x);
    p.compile(migraphx::make_target("ref"));

    migraphx::shape input_shape{migraphx::shape::float_type, {19, 4}};
    std::vector<float> data(input_shape.elements());
    auto result = p.eval({{"x", migraphx::argument{input_shape, data.data()}}}).back();

    EXPECT(result.get_shape() == migraphx::shape{migraphx::shape::int64_type, {1}});
    EXPECT(result.at<int64_t>() == 19);
}

TEST_CASE(eval_expr_from_shape_symbol_metadata)
{
    using dd             = migraphx::shape::dynamic_dimension;
    auto sequence        = migraphx::sym::var("sequence", {1, 8}, {8});
    auto source_sequence = migraphx::sym::var("sequence", {2, 8});

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x =
        mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{source_sequence}}});
    mm->add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::value::array{migraphx::to_value(sequence)}}}),
        x);
    p.compile(migraphx::make_target("ref"));

    migraphx::shape input_shape{migraphx::shape::float_type, {5}};
    std::vector<float> data(input_shape.elements());
    auto result = p.eval({{"x", migraphx::argument{input_shape, data.data()}}}).back();

    EXPECT(result.get_shape() == migraphx::shape{migraphx::shape::int64_type, {1}});
    EXPECT(result.at<int64_t>() == 5);
}

TEST_CASE(eval_expr_from_shape_cross_input)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto m   = migraphx::sym::var("M", {1, 16});
    auto n   = migraphx::sym::var("N", {1, 16});

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto a   = mm->add_parameter(
        "a", migraphx::shape{migraphx::shape::float_type, {dd{m}, dd{migraphx::sym::lit(3)}}});
    auto b = mm->add_parameter(
        "b", migraphx::shape{migraphx::shape::float_type, {dd{migraphx::sym::lit(2)}, dd{n}}});
    mm->add_instruction(migraphx::make_op("eval_expr_from_shape",
                                          {{"expressions",
                                            migraphx::value::array{migraphx::to_value(m + n),
                                                                   migraphx::to_value(m),
                                                                   migraphx::to_value(n)}}}),
                        a,
                        b);
    p.compile(migraphx::make_target("ref"));

    migraphx::shape a_shape{migraphx::shape::float_type, {5, 3}};
    migraphx::shape b_shape{migraphx::shape::float_type, {2, 7}};
    std::vector<float> a_data(a_shape.elements());
    std::vector<float> b_data(b_shape.elements());
    auto result = p.eval({{"a", migraphx::argument{a_shape, a_data.data()}},
                          {"b", migraphx::argument{b_shape, b_data.data()}}})
                      .back();

    std::vector<int64_t> values;
    result.visit([&](auto output) { values.assign(output.begin(), output.end()); });
    EXPECT(result.get_shape() == migraphx::shape{migraphx::shape::int64_type, {3}});
    EXPECT(values == std::vector<int64_t>{12, 5, 7});
}

TEST_CASE(eval_expr_from_compound_shape_cross_input)
{
    using dd = migraphx::shape::dynamic_dimension;
    using migraphx::sym::lit;
    using migraphx::sym::var;

    auto m = var("M", {1, 16});
    auto n = var("N", {1, 16});

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto a = mm->add_parameter("a", migraphx::shape{migraphx::shape::float_type, {dd{m + lit(1)}}});
    auto b = mm->add_parameter("b", migraphx::shape{migraphx::shape::float_type, {dd{n * lit(2)}}});
    auto expression = migraphx::sym::min(var("M") + lit(1), var("N") * lit(2));
    mm->add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::value::array{migraphx::to_value(expression)}}}),
        a,
        b);
    p.compile(migraphx::make_target("ref"));

    migraphx::shape a_shape{migraphx::shape::float_type, {5}};
    migraphx::shape b_shape{migraphx::shape::float_type, {6}};
    std::vector<float> a_data(a_shape.elements());
    std::vector<float> b_data(b_shape.elements());
    auto result = p.eval({{"a", migraphx::argument{a_shape, a_data.data()}},
                          {"b", migraphx::argument{b_shape, b_data.data()}}})
                      .back();

    EXPECT(result.at<int64_t>() == 5);
}

TEST_CASE(eval_expr_from_compound_shape)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("N", {1, 16});
    auto e   = migraphx::sym::min(n + migraphx::sym::lit(1), migraphx::sym::lit(8));

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{e}, dd{migraphx::sym::lit(2)}}});
    mm->add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions",
              migraphx::to_value(std::vector<migraphx::sym::expr>{e, e * migraphx::sym::lit(2)})}}),
        x);
    p.compile(migraphx::make_target("ref"));

    migraphx::shape input_shape{migraphx::shape::float_type, {5, 2}};
    std::vector<float> data(input_shape.elements());
    auto result = p.eval({{"x", migraphx::argument{input_shape, data.data()}}}).back();

    EXPECT(result.to_vector<int64_t>() == std::vector<int64_t>{5, 10});
}

TEST_CASE(eval_expr_from_compound_shape_unresolved)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("N", {1, 16});
    auto e   = migraphx::sym::min(n + migraphx::sym::lit(1), migraphx::sym::lit(8));

    migraphx::module m;
    auto x = m.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{e}, dd{migraphx::sym::lit(2)}}});
    EXPECT(test::throws([&] {
        m.add_instruction(
            migraphx::make_op(
                "eval_expr_from_shape",
                {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{n})}}),
            x);
    }));
}

TEST_CASE(eval_expr_from_dispatch_shape)
{
    using dd        = migraphx::shape::dynamic_dimension;
    auto n          = migraphx::sym::var("N", {0, 16});
    auto target     = migraphx::sym::var("split_sym_dim_N_target", {0, 16}, {0, 4, 8, 16});
    auto dispatched = migraphx::sym::min(n, target);

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{dispatched}}});
    mm->add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{dispatched})}}),
        x);
    p.compile(migraphx::make_target("ref"));

    std::vector<float> data(5);
    auto result =
        p.eval({{"x", migraphx::argument{{migraphx::shape::float_type, {5}}, data.data()}}}).back();
    EXPECT(result.to_vector<int64_t>() == std::vector<int64_t>{5});
}

TEST_CASE(eval_expr_from_dispatch_shape_unresolved)
{
    using dd        = migraphx::shape::dynamic_dimension;
    auto n          = migraphx::sym::var("N", {0, 16});
    auto target     = migraphx::sym::var("split_sym_dim_N_target", {0, 16}, {0, 4, 8, 16});
    auto dispatched = migraphx::sym::min(n, target);

    migraphx::module m;
    auto x = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{dispatched}}});
    EXPECT(test::throws([&] {
        m.add_instruction(
            migraphx::make_op(
                "eval_expr_from_shape",
                {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{n})}}),
            x);
    }));
}

TEST_CASE(eval_expr_from_dispatch_compound_shape_unresolved)
{
    using dd = migraphx::shape::dynamic_dimension;
    using migraphx::sym::lit;
    auto n          = migraphx::sym::var("N", {0, 16});
    auto target     = migraphx::sym::var("split_sym_dim_N_target", {0, 16}, {0, 4, 8, 16});
    auto source     = lit(2) * n;
    auto dispatched = migraphx::sym::min(source, lit(2) * target);

    migraphx::module m;
    auto x = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{dispatched}}});
    EXPECT(test::throws([&] {
        m.add_instruction(
            migraphx::make_op(
                "eval_expr_from_shape",
                {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{source})}}),
            x);
    }));
}

TEST_CASE(eval_expr_from_compound_shape_inconsistent)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("N", {1, 16});
    auto e   = migraphx::sym::min(n + migraphx::sym::lit(1), migraphx::sym::lit(8));

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{e}}});
    auto y   = mm->add_parameter("y", migraphx::shape{migraphx::shape::float_type, {dd{e}}});
    mm->add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{e})}}),
        x,
        y);
    p.compile(migraphx::make_target("ref"));

    std::vector<float> x_data(5);
    std::vector<float> y_data(6);
    EXPECT(test::throws([&] {
        std::ignore =
            p.eval({{"x", migraphx::argument{{migraphx::shape::float_type, {5}}, x_data.data()}},
                    {"y", migraphx::argument{{migraphx::shape::float_type, {6}}, y_data.data()}}});
    }));
}
TEST_CASE(eval_expr_from_shape_derived_dim)
{
    // y has the length n + 1, where x gives n
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("N", {1, 16});

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto y   = mm->add_parameter(
        "y", migraphx::shape{migraphx::shape::float_type, {dd{n + migraphx::sym::lit(1)}}});
    mm->add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{n})}}),
        x,
        y);
    p.compile(migraphx::make_target("ref"));

    std::vector<float> data(8);
    auto run = [&](std::size_t y_len) {
        return p.eval(
            {{"x", migraphx::argument{{migraphx::shape::float_type, {7}}, data.data()}},
             {"y", migraphx::argument{{migraphx::shape::float_type, {y_len}}, data.data()}}});
    };
    EXPECT(run(8).back().at<int64_t>() == 7);
#ifndef NDEBUG
    EXPECT(test::throws([&] { std::ignore = run(5); }));
#endif
}
