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

#include <onnx_test.hpp>
#include <migraphx/common.hpp>
#include <cmath>

// round_mode up: the nearest power of two, doubled when it is below |x| and below 2^127
TEST_CASE(cast_e8m0_test)
{
    migraphx::program p;
    auto* mm      = p.get_main_module();
    auto to_float = migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}});
    auto to_e8m0 =
        migraphx::make_op("convert", {{"target_type", migraphx::shape::fp8e8m0fnu_type}});
    auto x       = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {8}});
    auto y       = mm->add_instruction(migraphx::make_op("abs"), x);
    auto nearest = mm->add_instruction(to_float, mm->add_instruction(to_e8m0, y));
    auto below   = migraphx::add_common_op(*mm, migraphx::make_op("less"), {nearest, y});
    auto two =
        mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type}, {2.0f}});
    auto stepped = migraphx::add_common_op(*mm, migraphx::make_op("mul"), {nearest, two});
    auto max     = mm->add_literal(
        migraphx::literal{migraphx::shape{migraphx::shape::float_type}, {std::ldexp(1.0f, 127)}});
    auto below_max = migraphx::add_common_op(*mm, migraphx::make_op("less"), {nearest, max});
    stepped =
        migraphx::add_common_op(*mm, migraphx::make_op("where"), {below_max, stepped, nearest});
    auto rounded =
        migraphx::add_common_op(*mm, migraphx::make_op("where"), {below, stepped, nearest});
    mm->add_instruction(to_e8m0, rounded);

    auto prog = optimize_onnx("cast_e8m0_test.onnx");
    EXPECT(p == prog);
}

// round_mode nearest is the convert itself
TEST_CASE(cast_e8m0_nearest_test)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {8}});
    auto y   = mm->add_instruction(migraphx::make_op("abs"), x);
    mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::fp8e8m0fnu_type}}), y);

    auto prog = optimize_onnx("cast_e8m0_nearest_test.onnx");
    EXPECT(p == prog);
}

TEST_CASE(cast_from_e8m0_test)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::fp8e8m0fnu_type, {8}});
    mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), x);

    auto prog = optimize_onnx("cast_from_e8m0_test.onnx");
    EXPECT(p == prog);
}
