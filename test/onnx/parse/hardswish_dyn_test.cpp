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

TEST_CASE(hardswish_dyn_test)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto input_type = migraphx::shape::float_type;
    migraphx::shape s{input_type, {{1, 4}, {5, 5}}};
    auto dds = to_value(s.dyn_dims());

    auto x = mm->add_parameter("x", s);

    float alpha = 1.0 / 6.0;
    float beta  = 0.5;

    auto l_alpha = mm->add_literal(migraphx::literal{migraphx::shape{input_type}, {alpha}});
    auto l_beta  = mm->add_literal(migraphx::literal{migraphx::shape{input_type}, {beta}});
    auto l_zero  = mm->add_literal(migraphx::literal{migraphx::shape{input_type}, {0}});
    auto l_one   = mm->add_literal(migraphx::literal{migraphx::shape{input_type}, {1}});

    auto mb_alpha = mm->add_instruction(
        migraphx::make_op("multibroadcast", {{"out_dyn_dims", dds}}), l_alpha, x);
    auto mb_x = mm->add_instruction(
        migraphx::make_op("multibroadcast", {{"out_dyn_dims", dds}}), x, mb_alpha);
    auto mul = mm->add_instruction(migraphx::make_op("mul"), mb_alpha, mb_x);

    auto mb_beta = mm->add_instruction(
        migraphx::make_op("multibroadcast", {{"out_dyn_dims", dds}}), l_beta, mul);
    auto mb_mul = mm->add_instruction(
        migraphx::make_op("multibroadcast", {{"out_dyn_dims", dds}}), mul, mb_beta);
    auto add = mm->add_instruction(migraphx::make_op("add"), mb_beta, mb_mul);

    auto mb_add = mm->add_instruction(
        migraphx::make_op("multibroadcast", {{"out_dyn_dims", dds}}), add, l_zero, l_one);
    auto mb_zero = mm->add_instruction(
        migraphx::make_op("multibroadcast", {{"out_dyn_dims", dds}}), l_zero, mb_add);
    auto mb_one = mm->add_instruction(
        migraphx::make_op("multibroadcast", {{"out_dyn_dims", dds}}), l_one, mb_add);
    auto r = mm->add_instruction(migraphx::make_op("clip"), mb_add, mb_zero, mb_one);
    r      = mm->add_instruction(migraphx::make_op("mul"), x, r);
    mm->add_return({r});

    migraphx::onnx_options options;
    options.map_dyn_input_dims["x"] = {{1, 4}, {5, 5}};
    auto prog                       = read_onnx("hardswish_test.onnx", options);
    EXPECT(p == prog);
}
