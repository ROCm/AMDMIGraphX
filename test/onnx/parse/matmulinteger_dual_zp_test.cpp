/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2015-2024 Advanced Micro Devices, Inc. All rights reserved.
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

TEST_CASE(matmulinteger_dual_zp_test)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto l2 = mm->add_literal(
        migraphx::literal(migraphx::shape{migraphx::shape::int8_type, {1}, {0}}, {1}));
    auto l3 = mm->add_literal(
        migraphx::literal(migraphx::shape{migraphx::shape::uint8_type, {1}, {0}}, {1}));
    auto l0 = mm->add_parameter("1", migraphx::shape{migraphx::shape::int8_type, {4, 3}});
    auto l1 = mm->add_parameter("2", migraphx::shape{migraphx::shape::uint8_type, {3, 2}});

    auto za = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), l2);
    za = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1}}}), za);

    // Shift uint8 zero point
    auto zb = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), l3);
    auto zp_shift =
        mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int32_type}, {128}});
    zb = migraphx::add_common_op(*mm, migraphx::make_op("sub"), {zb, zp_shift});
    zb = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1}}}), zb);

    // Shift uint8 input
    auto wide_input = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), l1);
    auto int8_shift =
        mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int32_type}, {128}});
    auto shifted_input =
        migraphx::add_common_op(*mm, migraphx::make_op("sub"), {wide_input, int8_shift});

    l1 = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int8_type}}), shifted_input);

    // dot(a - za, b - zb) = dot(a, b) - za * sum(b) - sum(a - za) * zb
    auto dot    = mm->add_instruction(migraphx::make_op("quant_dot"), l0, l1);
    auto wide_b = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), l1);
    auto sum_b    = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), wide_b);
    auto za_sum_b = migraphx::add_common_op(*mm, migraphx::make_op("mul"), {za, sum_b});
    auto result   = migraphx::add_common_op(*mm, migraphx::make_op("sub"), {dot, za_sum_b});
    auto wide_a   = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), l0);
    auto centered_a = migraphx::add_common_op(*mm, migraphx::make_op("sub"), {wide_a, za});
    auto sum_a = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), centered_a);
    auto sum_a_zb = migraphx::add_common_op(*mm, migraphx::make_op("mul"), {sum_a, zb});
    migraphx::add_common_op(*mm, migraphx::make_op("sub"), {result, sum_a_zb});

    auto prog = optimize_onnx("matmulinteger_int8_uint8_dual_zp_test.onnx");

    EXPECT(p.sort() == prog.sort());
}
