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

TEST_CASE(flatten_op_builder_test)
{
    migraphx::module mm;
    auto x = mm.add_parameter("x", {migraphx::shape::float_type, {2, 3, 4, 5}});
    mm.add_instruction(migraphx::make_op("reshape", {{"dims", {6, 20}}}), x);

    EXPECT(mm == make_op_module("flatten", {{"axis", 2}}, mm.get_parameters()));
}

TEST_CASE(flatten_default_axis_op_builder_test)
{
    migraphx::module mm;
    auto x = mm.add_parameter("x", {migraphx::shape::float_type, {2, 3, 4, 5}});
    mm.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 60}}}), x);

    EXPECT(mm == make_op_module("flatten", mm.get_parameters()));
}

TEST_CASE(flatten_outer_axes_op_builder_test)
{
    migraphx::module mm;
    auto x = mm.add_parameter("x", {migraphx::shape::float_type, {2, 3, 4}});
    mm.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 24}}}), x);
    mm.add_instruction(migraphx::make_op("reshape", {{"dims", {24, 1}}}), x);
    mm.add_instruction(migraphx::make_op("reshape", {{"dims", {6, 4}}}), x);

    migraphx::module built;
    auto y = built.add_parameter("x", {migraphx::shape::float_type, {2, 3, 4}});
    migraphx::op::builder::add("flatten", built, {y}, {{"axis", 0}});
    migraphx::op::builder::add("flatten", built, {y}, {{"axis", 3}});
    migraphx::op::builder::add("flatten", built, {y}, {{"axis", -1}});

    EXPECT(mm == built);
}

TEST_CASE(flatten_invalid_axis_op_builder_test)
{
    migraphx::module mm;
    mm.add_parameter("x", {migraphx::shape::float_type, {2, 3, 4}});

    EXPECT(test::throws<migraphx::exception>(
        [&] { make_op_module("flatten", {{"axis", 4}}, mm.get_parameters()); }, "out of range"));
    EXPECT(test::throws<migraphx::exception>(
        [&] { make_op_module("flatten", {{"axis", -4}}, mm.get_parameters()); }, "out of range"));
}

TEST_CASE(flatten_symbolic_op_builder_test)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 4});
    auto m   = migraphx::sym::var("m", {1, 4});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{m}, dd{migraphx::sym::lit(3)}}};

    migraphx::module mm;
    auto x               = mm.add_parameter("x", s);
    const auto out_exprs = std::vector<migraphx::sym::expr>{n, m * 3};
    const auto out_shape = migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{m * 3}}};
    auto dims            = mm.add_instruction(
        migraphx::make_op("eval_expr_from_shape", {{"expressions", migraphx::to_value(out_exprs)}}),
        x);
    auto allocation = mm.add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(out_shape)}}), dims);
    mm.add_instruction(migraphx::make_op("reshape"), x, allocation);

    auto built = make_op_module("flatten", {{"axis", 1}}, mm.get_parameters());
    EXPECT(mm == built);
    EXPECT(std::none_of(
        built.begin(), built.end(), [](const auto& ins) { return ins.name() == "flatten"; }));
}

TEST_CASE(flatten_symbolic_no_source_op_builder_test)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 4});
    migraphx::module mm;
    auto x = mm.add_parameter(
        "x", {migraphx::shape::float_type, {dd{n * 2}, dd{migraphx::sym::lit(3)}}});
    mm.add_instruction(migraphx::make_op("flatten", {{"axis", 0}}), x);

    EXPECT(mm == make_op_module("flatten", {{"axis", 0}}, mm.get_parameters()));
}

TEST_CASE(flatten_zero_elements_op_builder_test)
{
    migraphx::module mm;
    auto x = mm.add_parameter("x", {migraphx::shape::float_type, {2, 3, 0}});
    mm.add_instruction(migraphx::make_op("flatten", {{"axis", 1}}), x);

    auto built = make_op_module("flatten", {{"axis", 1}}, mm.get_parameters());
    EXPECT(mm == built);
    EXPECT(std::prev(built.end())->get_shape().lens() == std::vector<std::size_t>{2, 0});
}

TEST_CASE(flatten_range_dynamic_op_builder_test)
{
    migraphx::module mm;
    auto x = mm.add_parameter("x", {migraphx::shape::float_type, {{1, 4}, {3, 3}, {4, 4}, {5, 5}}});
    mm.add_instruction(migraphx::make_op("flatten", {{"axis", 2}}), x);

    EXPECT(mm == make_op_module("flatten", {{"axis", -2}}, mm.get_parameters()));
}

TEST_CASE(flatten_symbolic_verify_op_builder_test)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 4});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(2)}, dd{n}}};

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", s);
    auto t   = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), x);
    auto r   = migraphx::op::builder::add("flatten", *mm, {t}, {{"axis", 2}}).at(0);
    mm->add_return({r});
    p.compile(migraphx::make_target("ref"));

    migraphx::shape xs{migraphx::shape::float_type, {3, 2, 3}};
    std::vector<float> data(xs.elements());
    std::iota(data.begin(), data.end(), 0);
    auto result = p.eval({{"x", migraphx::argument(xs, data.data())}}).back();

    // transpose {3, 2, 3} -> {3, 3, 2}, then flatten to {9, 2}
    EXPECT(result.get_shape().lens() == std::vector<std::size_t>{9, 2});
    std::vector<float> values;
    result.visit([&](auto output) { values.assign(output.begin(), output.end()); });
    std::vector<float> gold = {0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11, 12, 15, 13, 16, 14, 17};
    EXPECT(values == gold);
}
