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

#include "verify_program.hpp"
#include <migraphx/program.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/make_op.hpp>

/**
 * FP4 activations whose block scales are E4M3 values times a per-tensor scale, times FP8 weights
 * with power-of-two block scales, as AIMIGRAPHX-595 lists for gfx1250.
 */
struct test_mx_fp4_e4m3_x_fp8_gemm : verify_program<test_mx_fp4_e4m3_x_fp8_gemm>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {32, 256}});
        // Not powers of two, and different for the first and last four blocks along K. One row per
        // row of x, since simplify_algebra fails on a broadcast of a {1, 8} scale.
        std::vector<float> row = {1.25f, 1.25f, 1.25f, 1.25f, 0.75f, 0.75f, 0.75f, 0.75f};
        std::vector<float> scales;
        for(int i = 0; i < 32; i++)
            scales.insert(scales.end(), row.begin(), row.end());
        auto e4m3 = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::fp8e4m3fn_type, {32, 8}}, scales});
        auto g = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.5f}});
        g = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {32, 8}}}), g);
        auto scale_x = mm->add_instruction(migraphx::make_op("dequantizelinear"), e4m3, g);
        scale_x = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_x);
        scale_x = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {32, 8, 32}}}), scale_x);
        scale_x = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {32, 256}}}), scale_x);
        x       = mm->add_instruction(
            migraphx::make_op("quantizelinear", {{"out_type", migraphx::shape::float_type}}),
            x,
            scale_x);
        x = mm->add_instruction(migraphx::make_op("pack_fp4", {{"axis", 1}}), x);
        x = mm->add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 1}}), x);
        x = mm->add_instruction(migraphx::make_op("dequantizelinear"), x, scale_x);

        auto w = mm->add_literal(
            migraphx::generate_literal(migraphx::shape{migraphx::shape::float_type, {256, 64}}, 2));
        auto scale_w =
            mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {8, 64}},
                                              std::vector<float>(8 * 64, 0.0625f)});
        scale_w = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_w);
        scale_w = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 32, 64}}}), scale_w);
        scale_w = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {256, 64}}}), scale_w);
        w       = mm->add_instruction(
            migraphx::make_op("quantizelinear", {{"out_type", migraphx::shape::fp8e4m3fn_type}}),
            w,
            scale_w);
        w = mm->add_instruction(migraphx::make_op("dequantizelinear"), w, scale_w);
        mm->add_instruction(migraphx::make_op("dot"), x, w);
        return p;
    }
    std::string section() const { return "gemm"; }

    // Without a scaled GEMM (gfx1151, gfx950) the GPU drops the fake quantization, which the
    // reference keeps, as in test_mxfp4_gemm
    std::size_t get_tolerance() const { return 4e5; };
};
