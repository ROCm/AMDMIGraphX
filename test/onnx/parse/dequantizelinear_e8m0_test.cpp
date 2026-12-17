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

TEST_CASE(dequantizelinear_e8m0_test)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::int8_type, {2, 8}});
    auto scale =
        mm->add_parameter("scale", migraphx::shape{migraphx::shape::fp8e8m0fnu_type, {2, 2}});
    scale = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale);
    scale = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale);
    scale =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 4}}}), scale);
    scale = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 8}}}), scale);
    mm->add_instruction(migraphx::make_op("dequantizelinear"), x, scale);

    auto prog = optimize_onnx("dequantizelinear_e8m0_test.onnx");
    EXPECT(p == prog);
}

// output_dtype overrides the type of the scale; the scale itself stays float so no exponent is lost
TEST_CASE(dequantizelinear_e8m0_fp16_test)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::int8_type, {2, 8}});
    auto scale =
        mm->add_parameter("scale", migraphx::shape{migraphx::shape::fp8e8m0fnu_type, {2, 2}});
    scale = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale);
    scale = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale);
    scale =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 4}}}), scale);
    scale  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 8}}}), scale);
    auto y = mm->add_instruction(migraphx::make_op("dequantizelinear"), x, scale);
    mm->add_instruction(migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                        y);

    auto prog = optimize_onnx("dequantizelinear_e8m0_fp16_test.onnx");
    EXPECT(p == prog);
}

TEST_CASE(dequantizelinear_e8m0_raw_test)
{
    migraphx::program p;
    auto* mm                         = p.get_main_module();
    std::vector<uint8_t> scale_bytes = {126, 127, 128, 0};
    auto scale                       = mm->add_literal(migraphx::literal::from_raw_buffer(
        migraphx::shape{migraphx::shape::fp8e8m0fnu_type, {2, 2}}, scale_bytes.data()));
    auto x = mm->add_parameter("x", migraphx::shape{migraphx::shape::int8_type, {2, 8}});
    scale  = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale);
    scale = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale);
    scale =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 4}}}), scale);
    scale = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 8}}}), scale);
    mm->add_instruction(migraphx::make_op("dequantizelinear"), x, scale);

    auto prog = optimize_onnx("dequantizelinear_e8m0_raw_test.onnx");
    EXPECT(p == prog);
}

TEST_CASE(dequantizelinear_e8m0_int32_data_test)
{
    migraphx::program p;
    auto* mm                         = p.get_main_module();
    std::vector<uint8_t> scale_bytes = {126, 127, 128, 0};
    auto scale                       = mm->add_literal(migraphx::literal::from_raw_buffer(
        migraphx::shape{migraphx::shape::fp8e8m0fnu_type, {2, 2}}, scale_bytes.data()));
    auto x = mm->add_parameter("x", migraphx::shape{migraphx::shape::int8_type, {2, 8}});
    scale  = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale);
    scale = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale);
    scale =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 4}}}), scale);
    scale = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 8}}}), scale);
    mm->add_instruction(migraphx::make_op("dequantizelinear"), x, scale);

    auto prog = optimize_onnx("dequantizelinear_e8m0_int32_data_test.onnx");
    EXPECT(p == prog);
}
