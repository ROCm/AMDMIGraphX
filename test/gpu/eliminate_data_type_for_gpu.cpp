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

#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/eliminate_data_type_for_gpu.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/op/common.hpp>
#include <migraphx/pass_manager.hpp>

#include <test.hpp>

static void run_pass(migraphx::module& m, const migraphx::gpu::context& ctx)
{
    migraphx::run_passes(m,
                         {migraphx::gpu::eliminate_data_type_for_gpu{.ctx = &ctx},
                          migraphx::dead_code_elimination{}});
}

TEST_CASE(keep_fp8_dot_without_hipblaslt)
{
    migraphx::gpu::device_description desc;
    desc.arch = "gfx940";
    migraphx::gpu::context ctx{desc};

    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::fp8e4m3fnuz_type, {2, 2}});
        auto y   = m1.add_parameter("y", {migraphx::shape::fp8e4m3fnuz_type, {2, 2}});
        auto dot = m1.add_instruction(migraphx::make_op("dot"), x, y);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;
    run_pass(m1, ctx);
    EXPECT(m1 == m2);
}

TEST_CASE(keep_fp8_quant_dot_without_hipblaslt)
{
    migraphx::gpu::device_description desc;
    desc.arch = "gfx940";
    migraphx::gpu::context ctx{desc};

    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::fp8e4m3fnuz_type, {2, 2}});
        auto y   = m1.add_parameter("y", {migraphx::shape::fp8e4m3fnuz_type, {2, 2}});
        auto dot = m1.add_instruction(migraphx::make_op("quant_dot"), x, y);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;
    run_pass(m1, ctx);
    EXPECT(m1 == m2);
}

TEST_CASE(keep_ocp_fp8_quant_dot_gfx1170)
{
    migraphx::gpu::device_description desc;
    desc.arch = "gfx1170";
    migraphx::gpu::context ctx{desc};

    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::fp8e4m3fn_type, {2, 2}});
        auto y   = m1.add_parameter("y", {migraphx::shape::fp8e4m3fn_type, {2, 2}});
        auto dot = m1.add_instruction(migraphx::make_op("quant_dot"), x, y);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;
    run_pass(m1, ctx);
    EXPECT(m1 == m2);
}

TEST_CASE(keep_ocp_fp8_convolution_gfx1170)
{
    migraphx::gpu::device_description desc;
    desc.arch = "gfx1170";
    migraphx::gpu::context ctx{desc};

    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::fp8e4m3fn_type, {1, 1, 2, 2}});
        auto w    = m1.add_parameter("w", {migraphx::shape::fp8e4m3fn_type, {1, 1, 1, 1}});
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), x, w);
        m1.add_return({conv});
    }
    migraphx::module m2 = m1;
    run_pass(m1, ctx);
    EXPECT(m1 == m2);
}

// The GEMM and convolution libraries take no e8m0, so these ops run in float and convert back
TEST_CASE(e8m0_dot_runs_in_float)
{
    migraphx::gpu::device_description desc;
    desc.arch = "gfx950";
    migraphx::gpu::context ctx{desc};
    auto to_float = migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}});
    auto to_e8m0 =
        migraphx::make_op("convert", {{"target_type", migraphx::shape::fp8e8m0fnu_type}});

    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::fp8e8m0fnu_type, {2, 2}});
        auto y   = m1.add_parameter("y", {migraphx::shape::fp8e8m0fnu_type, {2, 2}});
        auto dot = m1.add_instruction(migraphx::make_op("dot"), x, y);
        m1.add_return({dot});
    }
    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::fp8e8m0fnu_type, {2, 2}});
        auto y   = m2.add_parameter("y", {migraphx::shape::fp8e8m0fnu_type, {2, 2}});
        auto fx  = m2.add_instruction(to_float, x);
        auto fy  = m2.add_instruction(to_float, y);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), fx, fy);
        auto out = m2.add_instruction(to_e8m0, dot);
        m2.add_return({out});
    }
    run_pass(m1, ctx);
    EXPECT(m1 == m2);
}

TEST_CASE(e8m0_convolution_runs_in_float)
{
    migraphx::gpu::device_description desc;
    desc.arch = "gfx950";
    migraphx::gpu::context ctx{desc};
    auto to_float = migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}});
    auto to_e8m0 =
        migraphx::make_op("convert", {{"target_type", migraphx::shape::fp8e8m0fnu_type}});

    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::fp8e8m0fnu_type, {1, 1, 2, 2}});
        auto w    = m1.add_parameter("w", {migraphx::shape::fp8e8m0fnu_type, {1, 1, 1, 1}});
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), x, w);
        m1.add_return({conv});
    }
    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::fp8e8m0fnu_type, {1, 1, 2, 2}});
        auto w    = m2.add_parameter("w", {migraphx::shape::fp8e8m0fnu_type, {1, 1, 1, 1}});
        auto fx   = m2.add_instruction(to_float, x);
        auto fw   = m2.add_instruction(to_float, w);
        auto conv = m2.add_instruction(migraphx::make_op("convolution"), fx, fw);
        auto out  = m2.add_instruction(to_e8m0, conv);
        m2.add_return({out});
    }
    run_pass(m1, ctx);
    EXPECT(m1 == m2);
}

// Pooling goes through MIOpen, which is only in the unsupported ops when MIOpen is built
TEST_CASE(e8m0_pooling_runs_in_float_with_miopen)
{
    migraphx::gpu::device_description desc;
    desc.arch = "gfx950";
    migraphx::gpu::context ctx{desc};
    auto to_float = migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}});
    auto to_e8m0 =
        migraphx::make_op("convert", {{"target_type", migraphx::shape::fp8e8m0fnu_type}});
    auto pooling = migraphx::make_op("pooling",
                                     {{"mode", migraphx::op::pooling_mode::average},
                                      {"padding", {0, 0}},
                                      {"stride", {1, 1}},
                                      {"lengths", {2, 2}}});

    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::fp8e8m0fnu_type, {1, 1, 4, 4}});
        auto pool = m1.add_instruction(pooling, x);
        m1.add_return({pool});
    }
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::fp8e8m0fnu_type, {1, 1, 4, 4}});
#if MIGRAPHX_USE_MIOPEN
        auto fx   = m2.add_instruction(to_float, x);
        auto pool = m2.add_instruction(pooling, fx);
        auto out  = m2.add_instruction(to_e8m0, pool);
        m2.add_return({out});
#else
        auto pool = m2.add_instruction(pooling, x);
        m2.add_return({pool});
#endif
    }
    run_pass(m1, ctx);
    EXPECT(m1 == m2);
}

// A scaled quant_dot reads its block scales as e8m0, so they must not be converted to float
TEST_CASE(keep_e8m0_scales_of_quant_dot)
{
    migraphx::gpu::device_description desc;
    desc.arch = "gfx950";
    migraphx::gpu::context ctx{desc};

    migraphx::module m1;
    {
        auto a  = m1.add_parameter("a", {migraphx::shape::fp8e4m3fn_type, {2, 64}});
        auto b  = m1.add_parameter("b", {migraphx::shape::fp8e4m3fn_type, {64, 8}});
        auto sa = m1.add_parameter("sa", {migraphx::shape::fp8e8m0fnu_type, {2, 64}});
        auto sb = m1.add_parameter("sb", {migraphx::shape::fp8e8m0fnu_type, {64, 8}});
        auto qd = m1.add_instruction(migraphx::make_op("quant_dot"), a, b, sa, sb);
        m1.add_return({qd});
    }
    migraphx::module m2 = m1;
    run_pass(m1, ctx);
    EXPECT(m1 == m2);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
