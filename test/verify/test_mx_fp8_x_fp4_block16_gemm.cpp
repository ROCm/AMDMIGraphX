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
#include <algorithm>
#include <numeric>

/**
 * FP8 activations times FP4 weights whose power-of-two block scales are shared by 16 values, which
 * gfx1250's v_wmma_scale16 reads.
 */
struct test_mx_fp8_x_fp4_block16_gemm : verify_program<test_mx_fp8_x_fp4_block16_gemm>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {32, 256}});
        auto scale_x = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {32, 16}},
                              std::vector<float>(32 * 16, 0.0625f)});
        scale_x = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_x);
        scale_x = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {32, 16, 16}}}), scale_x);
        scale_x = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {32, 256}}}), scale_x);
        x       = mm->add_instruction(
            migraphx::make_op("quantizelinear", {{"out_type", migraphx::shape::fp8e4m3fn_type}}),
            x,
            scale_x);
        x = mm->add_instruction(migraphx::make_op("dequantizelinear"), x, scale_x);

        auto w = mm->add_literal(
            migraphx::generate_literal(migraphx::shape{migraphx::shape::float_type, {256, 64}}, 2));
        // Different for neighboring blocks of 16 along K
        std::vector<std::size_t> indices(16 * 64);
        std::iota(indices.begin(), indices.end(), 0);
        std::vector<float> w_scales(indices.size());
        std::transform(indices.begin(), indices.end(), w_scales.begin(), [](std::size_t i) {
            return (i / 64) % 2 == 0 ? 0.25f : 0.5f;
        });
        auto scale_w = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {16, 64}}, w_scales});
        scale_w = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_w);
        scale_w = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {16, 16, 64}}}), scale_w);
        scale_w = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {256, 64}}}), scale_w);
        w       = mm->add_instruction(
            migraphx::make_op("quantizelinear", {{"out_type", migraphx::shape::float_type}}),
            w,
            scale_w);
        w = mm->add_instruction(migraphx::make_op("pack_fp4", {{"axis", 0}}), w);
        w = mm->add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 0}}), w);
        w = mm->add_instruction(migraphx::make_op("dequantizelinear"), w, scale_w);
        mm->add_instruction(migraphx::make_op("dot"), x, w);
        return p;
    }
    std::string section() const { return "gemm"; }

    // Without a scaled GEMM (gfx1151, gfx950) the GPU drops the fake quantization, which the
    // reference keeps, as in test_mxfp4_gemm
    std::size_t get_tolerance() const { return 4e5; };
};
