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
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>

TEST_CASE(cast_e8m0_invalid_round_mode_op_builder_test)
{
    migraphx::module mm;
    auto x                  = mm.add_parameter("x", {migraphx::shape::float_type, {4}});
    migraphx::value options = {{"target_type", migraphx::shape::fp8e8m0fnu_type},
                               {"round_mode", "bogus"}};
    EXPECT(test::throws([&] { migraphx::op::builder::add("cast", mm, {x}, options); }));
}

TEST_CASE(cast_e8m0_to_e8m0_op_builder_test)
{
    migraphx::module mm;
    auto x                  = mm.add_parameter("x", {migraphx::shape::fp8e8m0fnu_type, {4}});
    migraphx::value options = {{"target_type", migraphx::shape::fp8e8m0fnu_type}};
    auto result             = migraphx::op::builder::add("cast", mm, {x}, options).at(0);
    EXPECT(result == x);
    EXPECT(mm.size() == 1);
}

TEST_CASE(cast_half_to_e8m0_op_builder_test)
{
    migraphx::module mm;
    auto x                  = mm.add_parameter("x", {migraphx::shape::half_type, {4}});
    migraphx::value options = {{"target_type", migraphx::shape::fp8e8m0fnu_type},
                               {"round_mode", "nearest"}};
    migraphx::op::builder::add("cast", mm, {x}, options);

    migraphx::module expected;
    auto y = expected.add_parameter("x", {migraphx::shape::half_type, {4}});
    y      = expected.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), y);
    y = expected.add_instruction(migraphx::make_op("abs"), y);
    expected.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::fp8e8m0fnu_type}}), y);
    EXPECT(mm == expected);
}
