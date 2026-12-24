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
#include <migraphx/simplify_qdq.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/instruction.hpp>
#include <test.hpp>
#include <quantize_helpers.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/op/pooling.hpp>
#include <migraphx/eliminate_common_subexpression.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/matcher.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/verify.hpp>
#include <migraphx/apply_alpha_beta.hpp>
#include <numeric>

namespace match = migraphx::match;

static bool is_convolution(const migraphx::instruction& ins) { return ins.name() == "convolution"; }
static bool is_dot(const migraphx::instruction& ins) { return ins.name() == "dot"; }

static void run_pass(migraphx::module& m)
{
    run_passes(m,
               {migraphx::simplify_qdq{.remove_qdq_only = false, .use_mx_quant = true},
                migraphx::dead_code_elimination{}});
}

static void run_cse(migraphx::module& m)
{
    run_passes(m, {migraphx::eliminate_common_subexpression{}, migraphx::dead_code_elimination{}});
}

static migraphx::instruction_ref init_zero_point(migraphx::module& m,
                                                 migraphx::instruction_ref q_ins)
{
    auto zp = m.add_literal(migraphx::literal{migraphx::shape{q_ins->get_shape().type()}, {0}});
    return m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", q_ins->get_shape().lens()}}), zp);
}

static migraphx::instruction_ref add_uint8_rebias(migraphx::module& m, migraphx::instruction_ref x)
{
    auto x_i32 = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), x);
    auto lit =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int32_type}, {128}});
    auto lit_b = m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), lit);
    auto diff = m.add_instruction(migraphx::make_op("sub"), x_i32, lit_b);
    return m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int8_type}}), diff);
}

TEST_CASE(remove_qdq)
{
    migraphx::shape sh1{migraphx::shape::float_type, {100, 100}};
    migraphx::shape sh2{migraphx::shape::float_type, {100, 100}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale, zero);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        m1.add_return({add});
    }

    migraphx::module m2;
    {
        auto t1 = m2.add_parameter("t1", sh1);
        auto t2 = m2.add_parameter("t2", sh2);

        auto add = m2.add_instruction(migraphx::make_op("add"), t1, t2);
        m2.add_return({add});
    }

    // remove_qdq_only drops the pair even though its user is not quantized
    migraphx::run_passes(m1, {migraphx::simplify_qdq{.remove_qdq_only = true}});
    EXPECT(m1 == m2);
}

TEST_CASE(remove_qdq_only_runs_dce)
{
    migraphx::shape s{migraphx::shape::float_type, {4, 4}};

    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});
        auto q     = add_quantize_op(m1, "quantizelinear", input, scale, zero);
        auto dq    = add_quantize_op(m1, "dequantizelinear", q, scale, zero);
        m1.add_return({dq});
    }

    migraphx::module m2;
    {
        auto input = m2.add_parameter("input", s);
        m2.add_return({input});
    }

    migraphx::run_passes(m1, {migraphx::simplify_qdq{.remove_qdq_only = true}});
    EXPECT(m1 == m2);
}

TEST_CASE(remove_qdq_preserve_shape_ops)
{
    migraphx::shape input_shape{migraphx::shape::float_type, {4, 4}};
    migraphx::shape output_shape{migraphx::shape::float_type, {4, 2}};

    migraphx::module m1;
    {
        auto a     = m1.add_parameter("a", input_shape);
        auto b     = m1.add_parameter("b", output_shape);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q = add_quantize_op(m1, "quantizelinear", a, scale, zero);
        auto s = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), q);
        auto r   = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 2}}}), s);
        auto dq  = add_quantize_op(m1, "dequantizelinear", r, scale, zero);
        auto add = m1.add_instruction(migraphx::make_op("add"), dq, b);
        m1.add_return({add});
    }

    migraphx::module m2;
    {
        auto a = m2.add_parameter("a", input_shape);
        auto b = m2.add_parameter("b", output_shape);
        auto s = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), a);
        auto r   = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 2}}}), s);
        auto add = m2.add_instruction(migraphx::make_op("add"), r, b);
        m2.add_return({add});
    }

    // remove_qdq_only drops the pair even though its user is not quantized
    migraphx::run_passes(m1, {migraphx::simplify_qdq{.remove_qdq_only = true}});
    EXPECT(m1 == m2);
}

TEST_CASE(remove_qdq_pad_without_pack_not_removed)
{
    // pad is only skipped as part of an MXFP4 pack/unpack path, so q -> pad -> dq stays.
    migraphx::shape input_shape{migraphx::shape::float_type, {4, 4}};
    migraphx::shape output_shape{migraphx::shape::float_type, {4, 5}};

    migraphx::module m1;
    {
        auto a     = m1.add_parameter("a", input_shape);
        auto b     = m1.add_parameter("b", output_shape);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q   = add_quantize_op(m1, "quantizelinear", a, scale, zero);
        auto pad = m1.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 0, 1}}}), q);
        auto dq  = add_quantize_op(m1, "dequantizelinear", pad, scale, zero);
        auto add = m1.add_instruction(migraphx::make_op("add"), dq, b);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;

    migraphx::run_passes(m1, {migraphx::simplify_qdq{.remove_qdq_only = true}});
    EXPECT(m1 == m2);
}

TEST_CASE(remove_qdq_pack_shape_mismatch_not_removed)
{
    // The pad is not sliced off after unpack_fp4, so bypassing the pair would change the shape.
    migraphx::shape input_shape{migraphx::shape::float_type, {4, 3}};
    migraphx::shape output_shape{migraphx::shape::float_type, {4, 4}};

    migraphx::module m1;
    {
        auto a     = m1.add_parameter("a", input_shape);
        auto b     = m1.add_parameter("b", output_shape);
        auto scale = m1.add_literal(0.5f);

        auto q      = add_quantize_op(m1, "quantizelinear", a, scale);
        auto pad    = m1.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 0, 1}}}), q);
        auto pack   = m1.add_instruction(migraphx::make_op("pack_fp4"), pad);
        auto unpack = m1.add_instruction(migraphx::make_op("unpack_fp4"), pack);
        auto dq     = add_quantize_op(m1, "dequantizelinear", unpack, scale);
        auto add    = m1.add_instruction(migraphx::make_op("add"), dq, b);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;

    migraphx::run_passes(m1, {migraphx::simplify_qdq{.remove_qdq_only = true}});
    EXPECT(m1 == m2);
}

TEST_CASE(remove_qdq_broadcast_input)
{
    migraphx::shape xs{migraphx::shape::half_type, {4, 8}};
    migraphx::shape bs{migraphx::shape::half_type, {8}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", xs);
        auto b = m1.add_parameter("b", bs);
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 8}}}), b);
        auto scale =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::half_type}, {0.5f}});
        auto q   = add_quantize_op(m1, "quantizelinear", mb, scale);
        auto dq  = add_quantize_op(m1, "dequantizelinear", q, scale);
        auto add = m1.add_instruction(migraphx::make_op("add"), x, dq);
        m1.add_return({add});
    }
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", xs);
        auto b = m2.add_parameter("b", bs);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 8}}}), b);
        auto add = m2.add_instruction(migraphx::make_op("add"), x, mb);
        m2.add_return({add});
    }
    // remove_qdq_only drops the pair even though its user is not quantized
    migraphx::run_passes(m1, {migraphx::simplify_qdq{.remove_qdq_only = true}});
    EXPECT(m1 == m2);
}

TEST_CASE(remove_qdq_slice_input)
{
    migraphx::shape xs{migraphx::shape::half_type, {4, 24}};
    migraphx::shape ys{migraphx::shape::half_type, {4, 8}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", xs);
        auto y  = m1.add_parameter("y", ys);
        auto sl = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {8}}, {"ends", {16}}}), x);
        auto scale =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::half_type}, {0.5f}});
        auto q   = add_quantize_op(m1, "quantizelinear", sl, scale);
        auto dq  = add_quantize_op(m1, "dequantizelinear", q, scale);
        auto add = m1.add_instruction(migraphx::make_op("add"), dq, y);
        m1.add_return({add});
    }
    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", xs);
        auto y  = m2.add_parameter("y", ys);
        auto sl = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {8}}, {"ends", {16}}}), x);
        auto add = m2.add_instruction(migraphx::make_op("add"), sl, y);
        m2.add_return({add});
    }
    // remove_qdq_only drops the pair even though its user is not quantized
    migraphx::run_passes(m1, {migraphx::simplify_qdq{.remove_qdq_only = true}});
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_different_scales)
{
    migraphx::shape sh1{migraphx::shape::float_type, {100, 100}};
    migraphx::shape sh2{migraphx::shape::float_type, {100, 100}};

    migraphx::module m1;
    {
        auto t1     = m1.add_parameter("t1", sh1);
        auto t2     = m1.add_parameter("t2", sh2);
        auto scale1 = m1.add_literal(0.5f);
        auto scale2 = m1.add_literal(0.4f);
        auto zero   = m1.add_literal(std::int8_t{1});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale1, zero);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale2, zero);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale1, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale2, zero);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        m1.add_return({add});
    }

    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1000, 1024}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale, zero);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto q1 = add_quantize_op(m2, "quantizelinear", t1, scale, zero);
        auto q2 = add_quantize_op(m2, "quantizelinear", t2, scale, zero);

        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_fp16)
{
    migraphx::shape sh1{migraphx::shape::half_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::half_type, {1000, 1024}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});
        auto t1f   = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), t1);
        auto t2f = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), t2);
        auto q1  = add_quantize_op(m1, "quantizelinear", t1f, scale, zero);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2f, scale, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto d1h = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), d1);
        auto d2h = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), d2);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1h, d2h);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});
        auto t1f   = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), t1);
        auto t2f = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), t2);

        auto q1 = add_quantize_op(m2, "quantizelinear", t1f, scale, zero);
        auto q2 = add_quantize_op(m2, "quantizelinear", t2f, scale, zero);

        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        auto d3h       = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), d3);
        m2.add_return({d3h});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_multi_scale)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1000, 1024}};
    migraphx::shape sh3{migraphx::shape::float_type, {1280}};

    migraphx::module m1;
    {
        auto t1     = m1.add_parameter("t1", sh1);
        auto t2     = m1.add_parameter("t2", sh2);
        auto scale1 = m1.add_literal(migraphx::generate_literal(sh3, 0));
        auto scale2 = m1.add_literal(0.4f);
        auto zero   = m1.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale1, zero, 0);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale1, zero, 0);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale2, zero, 1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale2, zero, 1);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1     = m2.add_parameter("t1", sh1);
        auto t2     = m2.add_parameter("t2", sh2);
        auto scale1 = m2.add_literal(migraphx::generate_literal(sh3, 0));
        auto scale2 = m2.add_literal(0.4f);
        auto zero   = m2.add_literal(std::int8_t{0});

        auto q1 = add_quantize_op(m2, "quantizelinear", t1, scale1, zero, 0);
        auto q2 = add_quantize_op(m2, "quantizelinear", t2, scale2, zero, 1);

        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2);
        auto out_scale = add_scale_mul(m2, scale1, scale2, 0, 1, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_broadcasted)
{
    migraphx::shape sh1{migraphx::shape::float_type, {2, 1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1000, 1024}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q1    = add_quantize_op(m1, "quantizelinear", t1, scale, zero);
        auto d1    = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2    = add_quantize_op(m1, "quantizelinear", t2, scale, zero);
        auto d2    = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto d2_mb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 1000, 1024}}}), d2);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2_mb);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto q1    = add_quantize_op(m2, "quantizelinear", t1, scale, zero);
        auto q2    = add_quantize_op(m2, "quantizelinear", t2, scale, zero);
        auto q2_mb = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 1000, 1024}}}), q2);

        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2_mb);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_transposed)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1024, 1000}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q1 = add_quantize_op(m1, "quantizelinear", t1, scale, zero);
        auto d1 = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2 = add_quantize_op(m1, "quantizelinear", t2, scale, zero);
        auto d2 = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto d2_t =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), d2);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2_t);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto q1 = add_quantize_op(m2, "quantizelinear", t1, scale, zero);
        auto q2 = add_quantize_op(m2, "quantizelinear", t2, scale, zero);
        auto q2_t =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), q2);

        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2_t);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_uint8_input)
{
    // uint8 activation with int8 weight must still become a quant_dot (uint8 rebiased to int8),
    // not have its Q/DQ stripped.
    migraphx::shape sh1{migraphx::shape::float_type, {4, 8}};
    migraphx::shape sh2{migraphx::shape::float_type, {8, 6}};

    migraphx::module m1;
    {
        auto t1      = m1.add_parameter("t1", sh1);
        auto t2      = m1.add_parameter("t2", sh2);
        auto a_scale = m1.add_literal(0.5f);
        auto a_zp    = m1.add_literal(std::uint8_t{128});
        auto w_scale = m1.add_literal(0.25f);
        auto w_zp    = m1.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, a_scale, a_zp);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, a_scale, a_zp);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, w_scale, w_zp);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, w_scale, w_zp);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1      = m2.add_parameter("t1", sh1);
        auto t2      = m2.add_parameter("t2", sh2);
        auto a_scale = m2.add_literal(0.5f);
        auto a_zp    = m2.add_literal(std::uint8_t{128});
        auto w_scale = m2.add_literal(0.25f);
        auto w_zp    = m2.add_literal(std::int8_t{0});

        auto q1    = add_quantize_op(m2, "quantizelinear", t1, a_scale, a_zp);
        auto q2    = add_quantize_op(m2, "quantizelinear", t2, w_scale, w_zp);
        auto q1_i8 = add_uint8_rebias(m2, q1);

        // The uint8 zero point of 128 rebiases to int8 0, so no zero-point correction is needed.
        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1_i8, q2);
        auto out_scale = add_scale_mul(m2, a_scale, w_scale, 1, 1, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_reshape_unquantized_dot)
{
    // q -> reshape -> dq feeding an unquantized dot: remove_qdq_pairs must not drop the reshape,
    // which would leave the dot with mismatched ranks, so it is replayed on the float input.
    migraphx::shape xsh{migraphx::shape::float_type, {1, 1024, 1, 1}};
    migraphx::shape wsh{migraphx::shape::float_type, {1024, 1000}};

    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", xsh);
        auto w     = m1.add_parameter("w", wsh);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});

        auto q1  = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto rs  = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1024}}}), q1);
        auto d1  = add_quantize_op(m1, "dequantizelinear", rs, scale, zero);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, w);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", xsh);
        auto w   = m2.add_parameter("w", wsh);
        auto rs  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1024}}}), x);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), rs, w);
        m2.add_return({dot});
    }

    // remove_qdq_only drops the pair even though its user is not quantized
    migraphx::run_passes(m1, {migraphx::simplify_qdq{.remove_qdq_only = true}});
    EXPECT(m1 == m2);
}

TEST_CASE(dot_reshaped)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1024, 1000}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q1   = add_quantize_op(m1, "quantizelinear", t1, scale, zero);
        auto d1   = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2   = add_quantize_op(m1, "quantizelinear", t2, scale, zero);
        auto d2   = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto d2_t = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1000, 1024}}}), d2);
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), d1, d2_t);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto q1   = add_quantize_op(m2, "quantizelinear", t1, scale, zero);
        auto q2   = add_quantize_op(m2, "quantizelinear", t2, scale, zero);
        auto q2_t = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1000, 1024}}}), q2);

        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2_t);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_multi_scale_all_skip_post_dq_ops)
{
    migraphx::shape sh1{migraphx::shape::float_type, {2, 3, 1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1024, 10, 100}};
    migraphx::shape sh3{migraphx::shape::float_type, {1280}};
    migraphx::shape sh4{migraphx::shape::float_type, {1024}};

    migraphx::module m1;
    {
        auto t1     = m1.add_parameter("t1", sh1);
        auto t2     = m1.add_parameter("t2", sh2);
        auto scale1 = m1.add_literal(migraphx::generate_literal(sh3, 0));
        auto scale2 = m1.add_literal(migraphx::generate_literal(sh4, 0));
        auto zero   = m1.add_literal(std::int8_t{0});

        auto q1   = add_quantize_op(m1, "quantizelinear", t1, scale1, zero, 2);
        auto d1   = add_quantize_op(m1, "dequantizelinear", q1, scale1, zero, 2);
        auto q2   = add_quantize_op(m1, "quantizelinear", t2, scale2, zero, 0);
        auto d2   = add_quantize_op(m1, "dequantizelinear", q2, scale2, zero, 0);
        auto d2_r = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1024, 1000}}}), d2);
        auto d2_t =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), d2_r);
        auto d2_mb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 1000, 1024}}}), d2_t);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2_mb);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1     = m2.add_parameter("t1", sh1);
        auto t2     = m2.add_parameter("t2", sh2);
        auto scale1 = m2.add_literal(migraphx::generate_literal(sh3, 0));
        auto scale2 = m2.add_literal(migraphx::generate_literal(sh4, 0));
        auto zero   = m2.add_literal(std::int8_t{0});

        auto q1   = add_quantize_op(m2, "quantizelinear", t1, scale1, zero, 2);
        auto q2   = add_quantize_op(m2, "quantizelinear", t2, scale2, zero, 0);
        auto q2_r = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1024, 1000}}}), q2);
        auto q2_t =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), q2_r);
        auto q2_mb = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 1000, 1024}}}), q2_t);

        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2_mb);
        auto out_scale = add_scale_mul(m2, scale1, scale2, 2, 3, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_multi_scale_unsupported_axis)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1000, 1024}};
    migraphx::shape sh3{migraphx::shape::float_type, {1000}};

    migraphx::module m1;
    {
        auto t1     = m1.add_parameter("t1", sh1);
        auto t2     = m1.add_parameter("t2", sh2);
        auto scale1 = m1.add_literal(migraphx::generate_literal(sh3, 0));
        auto scale2 = m1.add_literal(0.4f);
        auto zero   = m1.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale1, zero, 1);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale1, zero, 1);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale2, zero, 1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale2, zero, 1);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        m1.add_return({dot});
    }

    // quant_dot does not support the per-column scale of t1, so the dot keeps its input pairs
    migraphx::module m2;
    {
        auto t1     = m2.add_parameter("t1", sh1);
        auto t2     = m2.add_parameter("t2", sh2);
        auto scale1 = m2.add_literal(migraphx::generate_literal(sh3, 0));
        auto scale2 = m2.add_literal(0.4f);
        auto zero   = m2.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m2, "quantizelinear", t1, scale1, zero, 1);
        auto d1  = add_quantize_op(m2, "dequantizelinear", q1, scale1);
        auto q2  = add_quantize_op(m2, "quantizelinear", t2, scale2, zero, 1);
        auto d2  = add_quantize_op(m2, "dequantizelinear", q2, scale2);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), d1, d2);
        m2.add_return({dot});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_asymmetric_first_arg)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1000, 1024}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zp1   = m1.add_literal(std::int8_t{1});
        auto zp2   = m1.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale, zp1);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale, zp1);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale, zp2);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zp2);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zp1   = m2.add_literal(std::int8_t{1});
        auto zp2   = m2.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m2, "quantizelinear", t1, scale, zp1);
        auto q2  = add_quantize_op(m2, "quantizelinear", t2, scale, zp2);
        auto dot = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2);

        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());

        auto out_zp  = init_zero_point(m2, dot);
        auto zp1_bc  = broadcast_shift(m2, zp1, t1->get_shape().lens());
        auto zp_term = m2.add_instruction(migraphx::make_op("quant_dot"), zp1_bc, q2);
        out_zp       = m2.add_instruction(migraphx::make_op("add"), out_zp, zp_term);

        auto d3 = add_quantize_op(m2, "dequantizelinear", dot, out_scale, out_zp);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_asymmetric_second_arg)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1000, 1024}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zp1   = m1.add_literal(std::int8_t{0});
        auto zp2   = m1.add_literal(std::int8_t{1});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale, zp1);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale, zp1);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale, zp2);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zp2);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zp1   = m2.add_literal(std::int8_t{0});
        auto zp2   = m2.add_literal(std::int8_t{1});

        auto q1  = add_quantize_op(m2, "quantizelinear", t1, scale, zp1);
        auto q2  = add_quantize_op(m2, "quantizelinear", t2, scale, zp2);
        auto dot = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2);

        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());

        auto out_zp  = init_zero_point(m2, dot);
        auto zp2_bc  = broadcast_shift(m2, zp2, t2->get_shape().lens());
        auto zp_term = m2.add_instruction(migraphx::make_op("quant_dot"), q1, zp2_bc);
        out_zp       = m2.add_instruction(migraphx::make_op("add"), out_zp, zp_term);

        auto d3 = add_quantize_op(m2, "dequantizelinear", dot, out_scale, out_zp);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_asymmetric_both_args)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1000, 1024}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zp1   = m1.add_literal(std::int8_t{2});
        auto zp2   = m1.add_literal(std::int8_t{1});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale, zp1);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale, zp1);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale, zp2);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zp2);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zp1   = m2.add_literal(std::int8_t{2});
        auto zp2   = m2.add_literal(std::int8_t{1});

        auto q1  = add_quantize_op(m2, "quantizelinear", t1, scale, zp1);
        auto q2  = add_quantize_op(m2, "quantizelinear", t2, scale, zp2);
        auto dot = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2);

        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());

        auto out_zp   = init_zero_point(m2, dot);
        auto zp1_bc   = broadcast_shift(m2, zp1, t1->get_shape().lens());
        auto zp2_bc   = broadcast_shift(m2, zp2, t2->get_shape().lens());
        auto zp_term1 = m2.add_instruction(migraphx::make_op("quant_dot"), zp1_bc, q2);
        out_zp        = m2.add_instruction(migraphx::make_op("add"), out_zp, zp_term1);
        auto zp_term2 = m2.add_instruction(migraphx::make_op("quant_dot"), q1, zp2_bc);
        out_zp        = m2.add_instruction(migraphx::make_op("add"), out_zp, zp_term2);
        auto zp_term3 = m2.add_instruction(migraphx::make_op("quant_dot"), zp1_bc, zp2_bc);
        out_zp        = m2.add_instruction(migraphx::make_op("sub"), out_zp, zp_term3);

        auto d3 = add_quantize_op(m2, "dequantizelinear", dot, out_scale, out_zp);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_uint8)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1000, 1024}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::uint8_t{0});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale, zero);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::uint8_t{0});

        auto q1 = add_quantize_op(m2, "quantizelinear", t1, scale, zero);
        auto q2 = add_quantize_op(m2, "quantizelinear", t2, scale, zero);

        // Both operands are uint8, so each is rebiased to int8 along with its zero point.
        auto zp1 = add_uint8_rebias(m2, zero);
        auto a1  = add_uint8_rebias(m2, q1);
        auto zp2 = add_uint8_rebias(m2, zero);
        auto a2  = add_uint8_rebias(m2, q2);

        auto dot = m2.add_instruction(migraphx::make_op("quant_dot"), a1, a2);

        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());

        // Rebiasing shifts both zero points to -128, so none is symmetric and all three correction
        // terms are emitted.
        auto out_zp   = init_zero_point(m2, dot);
        auto zp1_bc   = broadcast_shift(m2, zp1, sh1.lens());
        auto zp2_bc   = broadcast_shift(m2, zp2, sh2.lens());
        auto zp_term1 = m2.add_instruction(migraphx::make_op("quant_dot"), zp1_bc, a2);
        out_zp        = m2.add_instruction(migraphx::make_op("add"), out_zp, zp_term1);
        auto zp_term2 = m2.add_instruction(migraphx::make_op("quant_dot"), a1, zp2_bc);
        out_zp        = m2.add_instruction(migraphx::make_op("add"), out_zp, zp_term2);
        auto zp_term3 = m2.add_instruction(migraphx::make_op("quant_dot"), zp1_bc, zp2_bc);
        out_zp        = m2.add_instruction(migraphx::make_op("sub"), out_zp, zp_term3);

        auto d3 = add_quantize_op(m2, "dequantizelinear", dot, out_scale, out_zp);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_add)
{
    migraphx::shape sh1{migraphx::shape::float_type, {1280, 1000}};
    migraphx::shape sh2{migraphx::shape::float_type, {1000, 1024}};
    migraphx::shape sh3{migraphx::shape::float_type, {1280, 1024}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto ab    = m1.add_parameter("ab", sh3);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale, zero);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        auto q3  = add_quantize_op(m1, "quantizelinear", dot, scale, zero);
        auto d3  = add_quantize_op(m1, "dequantizelinear", q3, scale, zero);
        auto add = m1.add_instruction(migraphx::make_op("add"), d3, ab);
        m1.add_return({add});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto ab    = m2.add_parameter("ab", sh3);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto q1        = add_quantize_op(m2, "quantizelinear", t1, scale, zero);
        auto q2        = add_quantize_op(m2, "quantizelinear", t2, scale, zero);
        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        // The add is not quantized, so it computes on the rounded and clipped dot output
        auto q3  = add_quantize_op(m2, "quantizelinear", d3, scale, zero);
        auto d4  = add_quantize_op(m2, "dequantizelinear", q3, scale);
        auto add = m2.add_instruction(migraphx::make_op("add"), d4, ab);
        m2.add_return({add});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_add_multiple_dq_use)
{
    migraphx::shape sh1{migraphx::shape::float_type, {32, 1}};
    migraphx::shape sh2{migraphx::shape::float_type, {32, 32}};
    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q1 = add_quantize_op(m1, "quantizelinear", t1, scale, zero);
        auto d1 = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto d1_t =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), d1);
        auto d1_tmb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {32, 32}}}), d1_t);
        auto d1_tmbc = m1.add_instruction(migraphx::make_op("contiguous"), d1_tmb);
        auto q2      = add_quantize_op(m1, "quantizelinear", t2, scale, zero);
        auto d2      = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto dot_1   = m1.add_instruction(migraphx::make_op("dot"), d1_tmbc, d2);
        auto q3      = add_quantize_op(m1, "quantizelinear", dot_1, scale, zero);
        auto d3      = add_quantize_op(m1, "dequantizelinear", q3, scale, zero);
        auto dot_2   = m1.add_instruction(migraphx::make_op("dot"), d3, d1);
        auto add     = m1.add_instruction(migraphx::make_op("add"), {dot_2, d1});
        m1.add_return({add});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto q1       = add_quantize_op(m2, "quantizelinear", t1, scale, zero);
        auto d1_scale = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", sh1.lens()}}), scale);
        auto q1_t =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), q1);
        auto q1_tmb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {32, 32}}}), q1_t);
        auto q1_tmbc = m2.add_instruction(migraphx::make_op("contiguous"), q1_tmb);
        // The add is not quantized, so it computes on the rounded and clipped t1
        auto d1          = m2.add_instruction(migraphx::make_op("dequantizelinear"), q1, d1_scale);
        auto q2          = add_quantize_op(m2, "quantizelinear", t2, scale, zero);
        auto dot_1       = m2.add_instruction(migraphx::make_op("quant_dot"), q1_tmbc, q2);
        auto out_scale   = add_scale_mul(m2, scale, scale, 1, 1, dot_1->get_shape().lens());
        auto d3          = add_quantize_op(m2, "dequantizelinear", dot_1, out_scale);
        auto d3_q        = add_quantize_op(m2, "quantizelinear", d3, scale, zero);
        auto dot_2       = m2.add_instruction(migraphx::make_op("quant_dot"), d3_q, q1);
        auto out_scale_2 = add_scale_mul(m2, scale, scale, 1, 1, dot_2->get_shape().lens());
        auto d4          = add_quantize_op(m2, "dequantizelinear", dot_2, out_scale_2);
        auto add         = m2.add_instruction(migraphx::make_op("add"), d4, d1);
        m2.add_return({add});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(conv)
{
    migraphx::shape s4{migraphx::shape::int8_type, {1280, 320, 1, 1}};
    migraphx::shape s7{migraphx::shape::float_type, {1, 320, 7, 7}};

    migraphx::module m1;
    {
        auto input   = m1.add_parameter("input", s7);
        auto weights = m1.add_parameter("weights", s4);
        auto scale   = m1.add_literal(0.5f);
        auto zero    = m1.add_literal(std::int8_t{0});

        auto d1 = add_quantize_op(m1, "dequantizelinear", weights, scale, zero);
        auto q1 = add_quantize_op(m1, "quantizelinear", input, scale, zero);
        auto d5 = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto c1 = m1.add_instruction(migraphx::make_op("convolution",
                                                       {{"padding", {0, 0, 0, 0}},
                                                        {"stride", {1, 1}},
                                                        {"dilation", {1, 1}},
                                                        {"group", 1},
                                                        {"padding_mode", 0}}),
                                     d5,
                                     d1);
        m1.add_return({c1});
    }

    migraphx::module m2;
    {
        auto input   = m2.add_parameter("input", s7);
        auto weights = m2.add_parameter("weights", s4);
        auto scale   = m2.add_literal(0.5f);
        auto zero    = m2.add_literal(std::int8_t{0});

        auto q1        = add_quantize_op(m2, "quantizelinear", input, scale, zero);
        auto c1        = m2.add_instruction(migraphx::make_op("quant_convolution",
                                                              {{"padding", {0, 0, 0, 0}},
                                                               {"stride", {1, 1}},
                                                               {"dilation", {1, 1}},
                                                               {"group", 1},
                                                               {"padding_mode", 0}}),
                                     q1,
                                     weights);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, c1->get_shape().lens());
        auto d6        = add_quantize_op(m2, "dequantizelinear", c1, out_scale);
        m2.add_return({d6});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// {1}-shaped qparams must broadcast like scalars
TEST_CASE(conv_single_element_qparams)
{
    migraphx::shape s4{migraphx::shape::int8_type, {1280, 320, 1, 1}};
    migraphx::shape s7{migraphx::shape::float_type, {1, 320, 7, 7}};
    migraphx::shape s1{migraphx::shape::float_type, {1}};
    migraphx::shape z1{migraphx::shape::int8_type, {1}};

    migraphx::module m1;
    {
        auto input   = m1.add_parameter("input", s7);
        auto weights = m1.add_parameter("weights", s4);
        auto scale   = m1.add_literal(migraphx::literal{s1, {0.5f}});
        auto zero    = m1.add_literal(migraphx::literal{z1, {0}});

        auto d1 = add_quantize_op(m1, "dequantizelinear", weights, scale, zero);
        auto q1 = add_quantize_op(m1, "quantizelinear", input, scale, zero);
        auto d5 = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto c1 = m1.add_instruction(migraphx::make_op("convolution",
                                                       {{"padding", {0, 0, 0, 0}},
                                                        {"stride", {1, 1}},
                                                        {"dilation", {1, 1}},
                                                        {"group", 1},
                                                        {"padding_mode", 0}}),
                                     d5,
                                     d1);
        m1.add_return({c1});
    }

    migraphx::module m2;
    {
        auto input   = m2.add_parameter("input", s7);
        auto weights = m2.add_parameter("weights", s4);
        auto scale   = m2.add_literal(migraphx::literal{s1, {0.5f}});
        auto zero    = m2.add_literal(migraphx::literal{z1, {0}});

        auto q1        = add_quantize_op(m2, "quantizelinear", input, scale, zero);
        auto c1        = m2.add_instruction(migraphx::make_op("quant_convolution",
                                                              {{"padding", {0, 0, 0, 0}},
                                                               {"stride", {1, 1}},
                                                               {"dilation", {1, 1}},
                                                               {"group", 1},
                                                               {"padding_mode", 0}}),
                                            q1,
                                            weights);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, c1->get_shape().lens());
        auto d6        = add_quantize_op(m2, "dequantizelinear", c1, out_scale);
        m2.add_return({d6});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(conv_asymmetric_input)
{
    migraphx::shape s4{migraphx::shape::int8_type, {1280, 320, 1, 1}};
    migraphx::shape s7{migraphx::shape::float_type, {1, 320, 7, 7}};

    migraphx::module m1;
    {
        auto input   = m1.add_parameter("input", s7);
        auto weights = m1.add_parameter("weights", s4);
        auto scale   = m1.add_literal(0.5f);
        auto zp_in   = m1.add_literal(std::int8_t{1});
        auto zp_w    = m1.add_literal(std::int8_t{0});

        auto d1 = add_quantize_op(m1, "dequantizelinear", weights, scale, zp_w);
        auto q1 = add_quantize_op(m1, "quantizelinear", input, scale, zp_in);
        auto d5 = add_quantize_op(m1, "dequantizelinear", q1, scale, zp_in);
        auto c1 = m1.add_instruction(migraphx::make_op("convolution",
                                                       {{"padding", {0, 0, 0, 0}},
                                                        {"stride", {1, 1}},
                                                        {"dilation", {1, 1}},
                                                        {"group", 1},
                                                        {"padding_mode", 0}}),
                                     d5,
                                     d1);
        m1.add_return({c1});
    }

    migraphx::module m2;
    {
        auto input   = m2.add_parameter("input", s7);
        auto weights = m2.add_parameter("weights", s4);
        auto scale   = m2.add_literal(0.5f);
        auto zp_in   = m2.add_literal(std::int8_t{1});

        auto q1        = add_quantize_op(m2, "quantizelinear", input, scale, zp_in);
        auto c1        = m2.add_instruction(migraphx::make_op("quant_convolution",
                                                              {{"padding", {0, 0, 0, 0}},
                                                               {"stride", {1, 1}},
                                                               {"dilation", {1, 1}},
                                                               {"group", 1},
                                                               {"padding_mode", 0}}),
                                     q1,
                                     weights);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, c1->get_shape().lens());
        auto out_zp    = init_zero_point(m2, c1);
        auto zp_in_bc  = broadcast_shift(m2, zp_in, input->get_shape().lens());
        auto zp_term   = m2.add_instruction(migraphx::make_op("quant_convolution",
                                                              {{"padding", {0, 0, 0, 0}},
                                                               {"stride", {1, 1}},
                                                               {"dilation", {1, 1}},
                                                               {"group", 1},
                                                               {"padding_mode", 0}}),
                                          zp_in_bc,
                                          weights);
        out_zp         = m2.add_instruction(migraphx::make_op("add"), out_zp, zp_term);
        auto d6        = add_quantize_op(m2, "dequantizelinear", c1, out_scale, out_zp);
        m2.add_return({d6});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(conv_uint8_input)
{
    migraphx::shape s4{migraphx::shape::int8_type, {1280, 320, 1, 1}};
    migraphx::shape s7{migraphx::shape::float_type, {1, 320, 7, 7}};

    migraphx::module m1;
    {
        auto input   = m1.add_parameter("input", s7);
        auto weights = m1.add_parameter("weights", s4);
        auto a_scale = m1.add_literal(0.5f);
        auto a_zp    = m1.add_literal(std::uint8_t{129});
        auto w_scale = m1.add_literal(0.25f);
        auto w_zp    = m1.add_literal(std::int8_t{0});

        auto d1 = add_quantize_op(m1, "dequantizelinear", weights, w_scale, w_zp);
        auto q1 = add_quantize_op(m1, "quantizelinear", input, a_scale, a_zp);
        auto d5 = add_quantize_op(m1, "dequantizelinear", q1, a_scale, a_zp);
        auto c1 = m1.add_instruction(migraphx::make_op("convolution",
                                                       {{"padding", {0, 0, 0, 0}},
                                                        {"stride", {1, 1}},
                                                        {"dilation", {1, 1}},
                                                        {"group", 1},
                                                        {"padding_mode", 0}}),
                                     d5,
                                     d1);
        m1.add_return({c1});
    }

    migraphx::module m2;
    {
        auto input   = m2.add_parameter("input", s7);
        auto weights = m2.add_parameter("weights", s4);
        auto a_scale = m2.add_literal(0.5f);
        auto a_zp    = m2.add_literal(std::uint8_t{129});
        auto w_scale = m2.add_literal(0.25f);

        auto q1 = add_quantize_op(m2, "quantizelinear", input, a_scale, a_zp);

        // Only the activation is uint8, so the int8 weights pass through unrebiased and their
        // symmetric zero point contributes no correction term.
        auto zp1 = add_uint8_rebias(m2, a_zp);
        auto a1  = add_uint8_rebias(m2, q1);

        auto c1        = m2.add_instruction(migraphx::make_op("quant_convolution",
                                                              {{"padding", {0, 0, 0, 0}},
                                                               {"stride", {1, 1}},
                                                               {"dilation", {1, 1}},
                                                               {"group", 1},
                                                               {"padding_mode", 0}}),
                                            a1,
                                            weights);
        auto out_scale = add_scale_mul(m2, a_scale, w_scale, 1, 1, c1->get_shape().lens());
        auto out_zp    = init_zero_point(m2, c1);
        auto zp1_bc    = broadcast_shift(m2, zp1, input->get_shape().lens());
        auto zp_term   = m2.add_instruction(migraphx::make_op("quant_convolution",
                                                              {{"padding", {0, 0, 0, 0}},
                                                               {"stride", {1, 1}},
                                                               {"dilation", {1, 1}},
                                                               {"group", 1},
                                                               {"padding_mode", 0}}),
                                            zp1_bc,
                                            weights);
        out_zp         = m2.add_instruction(migraphx::make_op("add"), out_zp, zp_term);
        auto d6        = add_quantize_op(m2, "dequantizelinear", c1, out_scale, out_zp);
        m2.add_return({d6});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(conv_multi_scale)
{
    migraphx::shape s4{migraphx::shape::int8_type, {1280, 320, 1, 1}};
    migraphx::shape s7{migraphx::shape::float_type, {1, 320, 7, 7}};
    migraphx::shape s8{migraphx::shape::float_type, {1280}};

    migraphx::module m1;
    {
        auto input     = m1.add_parameter("input", s7);
        auto weights   = m1.add_parameter("weights", s4);
        auto w_scale   = m1.add_literal(migraphx::generate_literal(s8, 0));
        auto inp_scale = m1.add_literal(0.5f);
        auto zero      = m1.add_literal(std::int8_t{0});

        auto d1 = add_quantize_op(m1, "dequantizelinear", weights, w_scale, zero, 0);
        auto q1 = add_quantize_op(m1, "quantizelinear", input, inp_scale, zero);
        auto d5 = add_quantize_op(m1, "dequantizelinear", q1, inp_scale, zero);
        auto c1 = m1.add_instruction(migraphx::make_op("convolution",
                                                       {{"padding", {0, 0, 0, 0}},
                                                        {"stride", {1, 1}},
                                                        {"dilation", {1, 1}},
                                                        {"group", 1},
                                                        {"padding_mode", 0}}),
                                     d5,
                                     d1);
        m1.add_return({c1});
    }

    migraphx::module m2;
    {
        auto input     = m2.add_parameter("input", s7);
        auto weights   = m2.add_parameter("weights", s4);
        auto w_scale   = m2.add_literal(migraphx::generate_literal(s8, 0));
        auto inp_scale = m2.add_literal(0.5f);
        auto zero      = m2.add_literal(std::int8_t{0});

        auto q_inp     = add_quantize_op(m2, "quantizelinear", input, inp_scale, zero);
        auto c1        = m2.add_instruction(migraphx::make_op("quant_convolution",
                                                              {{"padding", {0, 0, 0, 0}},
                                                               {"stride", {1, 1}},
                                                               {"dilation", {1, 1}},
                                                               {"group", 1},
                                                               {"padding_mode", 0}}),
                                     q_inp,
                                     weights);
        auto out_scale = add_scale_mul(m2, inp_scale, w_scale, 1, 1, c1->get_shape().lens());
        auto d1        = add_quantize_op(m2, "dequantizelinear", c1, out_scale);
        m2.add_return({d1});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(conv_multi_scale_unsupported_axis)
{
    migraphx::shape s4{migraphx::shape::int8_type, {1280, 320, 1, 1}};
    migraphx::shape s7{migraphx::shape::float_type, {1, 320, 7, 7}};
    migraphx::shape s8{migraphx::shape::float_type, {320}};

    migraphx::module m1;
    {
        auto input   = m1.add_parameter("input", s7);
        auto weights = m1.add_parameter("weights", s4);
        auto scale   = m1.add_literal(migraphx::generate_literal(s8, 0));
        auto zero    = m1.add_literal(std::int8_t{0});

        auto d1 = add_quantize_op(m1, "dequantizelinear", weights, scale, zero);
        auto q1 = add_quantize_op(m1, "quantizelinear", input, scale, zero);
        auto d5 = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto c1 = m1.add_instruction(migraphx::make_op("convolution",
                                                       {{"padding", {0, 0, 0, 0}},
                                                        {"stride", {1, 1}},
                                                        {"dilation", {1, 1}},
                                                        {"group", 1},
                                                        {"padding_mode", 0}}),
                                     d5,
                                     d1);
        m1.add_return({c1});
    }

    migraphx::module m2;
    {
        auto input   = m2.add_parameter("input", s7);
        auto weights = m2.add_parameter("weights", s4);
        auto scale   = m2.add_literal(migraphx::generate_literal(s8, 0));
        auto zero    = m2.add_literal(std::int8_t{0});

        // The convolution is not quantized, so it computes on the rounded and clipped input
        auto d1 = add_quantize_op(m2, "dequantizelinear", weights, scale);
        auto q1 = add_quantize_op(m2, "quantizelinear", input, scale, zero);
        auto d5 = add_quantize_op(m2, "dequantizelinear", q1, scale);
        auto c1 = m2.add_instruction(migraphx::make_op("convolution",
                                                       {{"padding", {0, 0, 0, 0}},
                                                        {"stride", {1, 1}},
                                                        {"dilation", {1, 1}},
                                                        {"group", 1},
                                                        {"padding_mode", 0}}),
                                     d5,
                                     d1);
        m2.add_return({c1});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(conv_bias_add)
{
    migraphx::shape s4{migraphx::shape::int8_type, {1280, 320, 1, 1}};
    migraphx::shape s6{migraphx::shape::int32_type, {1280}};
    migraphx::shape s7{migraphx::shape::float_type, {1, 320, 7, 7}};

    migraphx::module m1;
    {
        auto input   = m1.add_parameter("input", s7);
        auto weights = m1.add_parameter("weights", s4);
        auto bias    = m1.add_parameter("bias", s6);
        auto scale   = m1.add_literal(0.5f);
        auto zero    = m1.add_literal(std::int8_t{0});
        auto zero32  = m1.add_literal(std::int32_t{0});

        auto d1 = add_quantize_op(m1, "dequantizelinear", weights, scale, zero);
        auto d2 = add_quantize_op(m1, "dequantizelinear", bias, scale, zero32);
        auto q1 = add_quantize_op(m1, "quantizelinear", input, scale, zero);
        auto d5 = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto c1 = m1.add_instruction(migraphx::make_op("convolution",
                                                       {{"padding", {0, 0, 0, 0}},
                                                        {"stride", {1, 1}},
                                                        {"dilation", {1, 1}},
                                                        {"group", 1},
                                                        {"padding_mode", 0}}),
                                     d5,
                                     d1);
        auto b1 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 1280, 7, 7}}}), d2);
        auto a1 = m1.add_instruction(migraphx::make_op("add"), c1, b1);
        m1.add_return({a1});
    }

    migraphx::module m2;
    {
        auto input   = m2.add_parameter("input", s7);
        auto weights = m2.add_parameter("weights", s4);
        auto bias    = m2.add_parameter("bias", s6);
        auto scale   = m2.add_literal(0.5f);
        auto zero    = m2.add_literal(std::int8_t{0});

        auto d2        = add_quantize_op(m2, "dequantizelinear", bias, scale);
        auto q1        = add_quantize_op(m2, "quantizelinear", input, scale, zero);
        auto c1        = m2.add_instruction(migraphx::make_op("quant_convolution",
                                                              {{"padding", {0, 0, 0, 0}},
                                                               {"stride", {1, 1}},
                                                               {"dilation", {1, 1}},
                                                               {"group", 1},
                                                               {"padding_mode", 0}}),
                                     q1,
                                     weights);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, c1->get_shape().lens());
        auto d6        = add_quantize_op(m2, "dequantizelinear", c1, out_scale);
        auto b1        = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 1280, 7, 7}}}), d2);
        auto a1 = m2.add_instruction(migraphx::make_op("add"), d6, b1);
        m2.add_return({a1});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(conv_pooling_dot)
{
    migraphx::shape s2{migraphx::shape::int8_type, {1280, 1000}};
    migraphx::shape s3{migraphx::shape::int8_type, {1000}};
    migraphx::shape s4{migraphx::shape::int8_type, {1280, 320, 1, 1}};
    migraphx::shape s6{migraphx::shape::int32_type, {1280}};
    migraphx::shape s7{migraphx::shape::float_type, {1, 320, 7, 7}};

    migraphx::module m1;
    {
        auto db      = m1.add_parameter("db", s2); // dot input b
        auto ab      = m1.add_parameter("ab", s3); // add input b
        auto weights = m1.add_parameter("weights", s4);
        auto bias    = m1.add_parameter("bias", s6);
        auto input   = m1.add_parameter("input", s7);
        auto scale   = m1.add_literal(0.5f);
        auto zero    = m1.add_literal(std::int8_t{0});
        auto zero32  = m1.add_literal(std::int32_t{0});

        auto d1  = add_quantize_op(m1, "dequantizelinear", weights, scale, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", bias, scale, zero32);
        auto d3  = add_quantize_op(m1, "dequantizelinear", ab, scale, zero);
        auto d4  = add_quantize_op(m1, "dequantizelinear", db, scale, zero);
        auto q1  = add_quantize_op(m1, "quantizelinear", input, scale, zero);
        auto d5  = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto c1  = m1.add_instruction(migraphx::make_op("convolution",
                                                        {{"padding", {0, 0, 0, 0}},
                                                         {"stride", {1, 1}},
                                                         {"dilation", {1, 1}},
                                                         {"group", 1},
                                                         {"padding_mode", 0}}),
                                     d5,
                                     d1);
        auto bc1 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 1280, 7, 7}}}), d2);
        auto a1 = m1.add_instruction(migraphx::make_op("add"), c1, bc1);
        auto ap =
            m1.add_instruction(migraphx::make_op("pooling",
                                                 {{"mode", migraphx::op::pooling_mode::average},
                                                  {"padding", {0, 0, 0, 0}},
                                                  {"stride", {1, 1}},
                                                  {"lengths", {7, 7}},
                                                  {"dilations", {1, 1}},
                                                  {"ceil_mode", 0}}),
                               a1);
        auto fl  = m1.add_instruction(migraphx::make_op("flatten", {{"axis", 1}}), ap);
        auto q4  = add_quantize_op(m1, "quantizelinear", fl, scale, zero);
        auto d8  = add_quantize_op(m1, "dequantizelinear", q4, scale, zero);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), d8, d4);
        auto q5  = add_quantize_op(m1, "quantizelinear", dot, scale, zero);
        auto d9  = add_quantize_op(m1, "dequantizelinear", q5, scale, zero);
        auto mb1 =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 1000}}}), d3);
        auto a2 = m1.add_instruction(migraphx::make_op("add"), d9, mb1);
        m1.add_return({a2});
    }

    migraphx::module m2;
    {
        auto db      = m2.add_parameter("db", s2); // dot input b
        auto ab      = m2.add_parameter("ab", s3); // add input b
        auto weights = m2.add_parameter("weights", s4);
        auto bias    = m2.add_parameter("bias", s6);
        auto input   = m2.add_parameter("input", s7);
        auto scale   = m2.add_literal(0.5f);
        auto zero    = m2.add_literal(std::int8_t{0});

        auto d2         = add_quantize_op(m2, "dequantizelinear", bias, scale);
        auto d3         = add_quantize_op(m2, "dequantizelinear", ab, scale);
        auto q1         = add_quantize_op(m2, "quantizelinear", input, scale, zero);
        auto c1         = m2.add_instruction(migraphx::make_op("quant_convolution",
                                                               {{"padding", {0, 0, 0, 0}},
                                                                {"stride", {1, 1}},
                                                                {"dilation", {1, 1}},
                                                                {"group", 1},
                                                                {"padding_mode", 0}}),
                                     q1,
                                     weights);
        auto out_scale1 = add_scale_mul(m2, scale, scale, 1, 1, c1->get_shape().lens());
        auto d5         = add_quantize_op(m2, "dequantizelinear", c1, out_scale1);
        auto bc1        = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 1280, 7, 7}}}), d2);
        auto a1 = m2.add_instruction(migraphx::make_op("add"), d5, bc1);
        auto ap =
            m2.add_instruction(migraphx::make_op("pooling",
                                                 {{"mode", migraphx::op::pooling_mode::average},
                                                  {"padding", {0, 0, 0, 0}},
                                                  {"stride", {1, 1}},
                                                  {"lengths", {7, 7}},
                                                  {"dilations", {1, 1}},
                                                  {"ceil_mode", 0}}),
                               a1);
        auto fl         = m2.add_instruction(migraphx::make_op("flatten", {{"axis", 1}}), ap);
        auto q4         = add_quantize_op(m2, "quantizelinear", fl, scale, zero);
        auto dot        = m2.add_instruction(migraphx::make_op("quant_dot"), q4, db);
        auto out_scale2 = add_scale_mul(m2, scale, scale, 1, 0, dot->get_shape().lens());
        auto d9         = add_quantize_op(m2, "dequantizelinear", dot, out_scale2);
        // The final add is not quantized, so it computes on the rounded and clipped dot output
        auto q5  = add_quantize_op(m2, "quantizelinear", d9, scale, zero);
        auto d10 = add_quantize_op(m2, "dequantizelinear", q5, scale);
        auto mb1 =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 1000}}}), d3);
        auto a2 = m2.add_instruction(migraphx::make_op("add"), d10, mb1);
        m2.add_return({a2});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(mobilenet_snippet)
{
    migraphx::shape s2{migraphx::shape::int8_type, {1280, 1000}};
    migraphx::shape s3{migraphx::shape::int8_type, {1000}};
    migraphx::shape s4{migraphx::shape::int8_type, {1280, 320, 1, 1}};
    migraphx::shape s6{migraphx::shape::int32_type, {1280}};
    migraphx::shape s7{migraphx::shape::float_type, {1, 320, 7, 7}};

    auto create_module = [&]() {
        migraphx::module mm;
        auto db      = mm.add_parameter("db", s2); // dot input b
        auto ab      = mm.add_parameter("ab", s3); // add input b
        auto weights = mm.add_parameter("weights", s4);
        auto bias    = mm.add_parameter("bias", s6);
        auto input   = mm.add_parameter("input", s7);
        auto scale   = mm.add_literal(0.5f);
        auto zero    = mm.add_literal(std::int8_t{0});
        auto zero32  = mm.add_literal(std::int32_t{0});

        auto d1  = add_quantize_op(mm, "dequantizelinear", weights, scale, zero);
        auto d2  = add_quantize_op(mm, "dequantizelinear", bias, scale, zero32);
        auto d3  = add_quantize_op(mm, "dequantizelinear", ab, scale, zero);
        auto d4  = add_quantize_op(mm, "dequantizelinear", db, scale, zero);
        auto q1  = add_quantize_op(mm, "quantizelinear", input, scale, zero);
        auto d5  = add_quantize_op(mm, "dequantizelinear", q1, scale, zero);
        auto c1  = mm.add_instruction(migraphx::make_op("convolution",
                                                        {{"padding", {0, 0, 0, 0}},
                                                         {"stride", {1, 1}},
                                                         {"dilation", {1, 1}},
                                                         {"group", 1},
                                                         {"padding_mode", 0}}),
                                     d5,
                                     d1);
        auto bc1 = mm.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 1280, 7, 7}}}), d2);
        auto a1 = mm.add_instruction(migraphx::make_op("add"), c1, bc1);
        auto q2 = add_quantize_op(mm, "quantizelinear", a1, scale, zero);
        auto d6 = add_quantize_op(mm, "dequantizelinear", q2, scale, zero);
        auto ap =
            mm.add_instruction(migraphx::make_op("pooling",
                                                 {{"mode", migraphx::op::pooling_mode::average},
                                                  {"padding", {0, 0, 0, 0}},
                                                  {"stride", {1, 1}},
                                                  {"lengths", {7, 7}},
                                                  {"dilations", {1, 1}},
                                                  {"ceil_mode", 0}}),
                               d6);
        auto q3  = add_quantize_op(mm, "quantizelinear", ap, scale, zero);
        auto d7  = add_quantize_op(mm, "dequantizelinear", q3, scale, zero);
        auto rs  = mm.add_instruction(migraphx::make_op("reshape", {{"dims", {1, -1}}}), d7);
        auto q4  = add_quantize_op(mm, "quantizelinear", rs, scale, zero);
        auto d8  = add_quantize_op(mm, "dequantizelinear", q4, scale, zero);
        auto dot = mm.add_instruction(migraphx::make_op("dot"), d8, d4);
        auto q5  = add_quantize_op(mm, "quantizelinear", dot, scale, zero);
        auto d9  = add_quantize_op(mm, "dequantizelinear", q5, scale, zero);
        auto mb1 =
            mm.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 1000}}}), d3);
        auto a2 = mm.add_instruction(migraphx::make_op("add"), d9, mb1);
        mm.add_return({a2});

        return mm;
    };

    auto mod1 = create_module();
    auto mod2 = create_module();
    run_pass(mod2);

    auto is_qdq = [](const migraphx::instruction& ins) {
        return ins.name() == "dequantizelinear" and
               ins.inputs().front()->name() == "quantizelinear";
    };
    // Only the pairs around the average pooling and before the final, unquantized add are kept
    auto is_kept_pair = [](const migraphx::instruction& ins) {
        auto outputs = ins.outputs();
        return ins.inputs().front()->inputs().front()->name() == "pooling" or
               std::any_of(outputs.begin(), outputs.end(), [](auto out) {
                   return migraphx::contains({"pooling", "add"}, out->name());
               });
    };
    EXPECT(std::any_of(mod1.begin(), mod1.end(), is_qdq));
    EXPECT(std::count_if(mod2.begin(), mod2.end(), is_qdq) == 3);
    EXPECT(std::all_of(mod2.begin(), mod2.end(), [&](const auto& ins) {
        return not is_qdq(ins) or is_kept_pair(ins);
    }));
    EXPECT(any_of(mod1, &is_convolution));
    EXPECT(none_of(mod2, &is_convolution));
    EXPECT(any_of(mod1, &is_dot));
    EXPECT(none_of(mod2, &is_dot));
}

TEST_CASE(conv_correctness)
{
    migraphx::shape si{migraphx::shape::float_type, {2, 3, 4, 4}};
    migraphx::shape sw{migraphx::shape::int8_type, {2, 3, 3, 3}};

    migraphx::program p1;
    {
        auto* m1     = p1.get_main_module();
        auto input   = m1->add_parameter("input", si);
        auto weights = m1->add_parameter("weights", sw);
        auto scale_i = m1->add_literal(0.5f);
        auto scale_w = m1->add_literal(0.1f);
        auto zero    = m1->add_literal(std::int8_t{0});

        auto d1 = add_quantize_op(*m1, "dequantizelinear", weights, scale_w, zero);
        auto q1 = add_quantize_op(*m1, "quantizelinear", input, scale_i, zero);
        auto d5 = add_quantize_op(*m1, "dequantizelinear", q1, scale_i, zero);
        auto c1 = m1->add_instruction(migraphx::make_op("convolution",
                                                        {{"padding", {0, 0, 0, 0}},
                                                         {"stride", {1, 1}},
                                                         {"dilation", {1, 1}},
                                                         {"group", 1},
                                                         {"padding_mode", 0}}),
                                      d5,
                                      d1);
        m1->add_return({c1});
        run_pass(*m1);
    }

    migraphx::program p2;
    {
        auto* m2     = p2.get_main_module();
        auto input   = m2->add_parameter("input", si);
        auto weights = m2->add_parameter("weights", sw);
        auto scale   = m2->add_literal(0.1f);
        auto zero    = m2->add_literal(std::int8_t{0});

        auto d1 = add_quantize_op(*m2, "dequantizelinear", weights, scale, zero);
        auto c1 = m2->add_instruction(migraphx::make_op("convolution",
                                                        {{"padding", {0, 0, 0, 0}},
                                                         {"stride", {1, 1}},
                                                         {"dilation", {1, 1}},
                                                         {"group", 1},
                                                         {"padding_mode", 0}}),
                                      input,
                                      d1);
        m2->add_return({c1});
    }

    std::vector<float> iv(si.elements(), 4);
    auto input = migraphx::argument(si, iv.data());
    std::vector<float> wv(sw.elements(), 10);
    auto weights = migraphx::argument(sw, wv.data());
    p1.compile(migraphx::target(migraphx::make_target("ref")));
    p2.compile(migraphx::target(migraphx::make_target("ref")));

    auto result1 = p1.eval({{"input", input}, {"weights", weights}}).back();
    std::vector<float> rv1(16);
    result1.visit([&](auto output) { rv1.assign(output.begin(), output.end()); });
    auto result2 = p2.eval({{"input", input}, {"weights", weights}}).back();
    std::vector<float> rv2(16);
    result2.visit([&](auto output) { rv2.assign(output.begin(), output.end()); });
    EXPECT(migraphx::verify::verify_rms_range(rv1, rv2));
}

TEST_CASE(conv_asymmetric_correctness)
{
    migraphx::shape si{migraphx::shape::float_type, {2, 3, 4, 4}};
    migraphx::shape sw{migraphx::shape::int8_type, {2, 3, 3, 3}};

    migraphx::program p1;
    {
        auto* m1     = p1.get_main_module();
        auto input   = m1->add_parameter("input", si);
        auto weights = m1->add_parameter("weights", sw);
        auto scale_i = m1->add_literal(0.5f);
        auto scale_w = m1->add_literal(0.1f);
        auto zp_i    = m1->add_literal(std::int8_t{25});
        auto zp_w    = m1->add_literal(std::int8_t{-5});

        auto d1 = add_quantize_op(*m1, "dequantizelinear", weights, scale_w, zp_w);
        auto q1 = add_quantize_op(*m1, "quantizelinear", input, scale_i, zp_i);
        auto d5 = add_quantize_op(*m1, "dequantizelinear", q1, scale_i, zp_i);
        auto c1 = m1->add_instruction(migraphx::make_op("convolution",
                                                        {{"padding", {0, 0, 0, 0}},
                                                         {"stride", {1, 1}},
                                                         {"dilation", {1, 1}},
                                                         {"group", 1},
                                                         {"padding_mode", 0}}),
                                      d5,
                                      d1);
        m1->add_return({c1});
        run_pass(*m1);
    }

    migraphx::program p2;
    {
        auto* m2     = p2.get_main_module();
        auto input   = m2->add_parameter("input", si);
        auto weights = m2->add_parameter("weights", sw);
        auto scale   = m2->add_literal(0.1f);
        auto zp_w    = m2->add_literal(std::int8_t{-5});

        auto d1 = add_quantize_op(*m2, "dequantizelinear", weights, scale, zp_w);
        auto c1 = m2->add_instruction(migraphx::make_op("convolution",
                                                        {{"padding", {0, 0, 0, 0}},
                                                         {"stride", {1, 1}},
                                                         {"dilation", {1, 1}},
                                                         {"group", 1},
                                                         {"padding_mode", 0}}),
                                      input,
                                      d1);
        m2->add_return({c1});
    }

    std::vector<float> iv(si.elements(), 4);
    auto input = migraphx::argument(si, iv.data());
    std::vector<float> wv(sw.elements(), 10);
    auto weights = migraphx::argument(sw, wv.data());
    p1.compile(migraphx::target(migraphx::make_target("ref")));
    p2.compile(migraphx::target(migraphx::make_target("ref")));

    auto result1 = p1.eval({{"input", input}, {"weights", weights}}).back();
    std::vector<float> rv1(16);
    result1.visit([&](auto output) { rv1.assign(output.begin(), output.end()); });
    auto result2 = p2.eval({{"input", input}, {"weights", weights}}).back();
    std::vector<float> rv2(16);
    result2.visit([&](auto output) { rv2.assign(output.begin(), output.end()); });
    EXPECT(migraphx::verify::verify_rms_range(rv1, rv2));
}

TEST_CASE(dot_correctness)
{
    migraphx::shape sh1{migraphx::shape::float_type, {10, 4}};
    migraphx::shape sh2{migraphx::shape::float_type, {4, 12}};
    migraphx::shape sh3{migraphx::shape::float_type, {10, 12}};

    migraphx::program p1;
    {
        auto* m1     = p1.get_main_module();
        auto a       = m1->add_parameter("a", sh1);
        auto b       = m1->add_parameter("b", sh2);
        auto scale_a = m1->add_literal(0.4f);
        auto scale_b = m1->add_literal(0.5f);
        auto zero    = m1->add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(*m1, "quantizelinear", a, scale_a, zero);
        auto d1  = add_quantize_op(*m1, "dequantizelinear", q1, scale_a, zero);
        auto q2  = add_quantize_op(*m1, "quantizelinear", b, scale_b, zero);
        auto d2  = add_quantize_op(*m1, "dequantizelinear", q2, scale_b, zero);
        auto dot = m1->add_instruction(migraphx::make_op("dot"), d1, d2);
        m1->add_return({dot});

        run_pass(*m1);
    }

    migraphx::program p2;
    {
        auto* m2 = p2.get_main_module();
        auto a   = m2->add_parameter("a", sh1);
        auto b   = m2->add_parameter("b", sh2);
        auto dot = m2->add_instruction(migraphx::make_op("dot"), a, b);
        m2->add_return({dot});
    }

    std::vector<float> av(sh1.elements(), 10);
    auto a = migraphx::argument(sh1, av.data());
    std::vector<float> bv(sh2.elements(), 10);
    auto b = migraphx::argument(sh2, bv.data());
    p1.compile(migraphx::target(migraphx::make_target("ref")));
    p2.compile(migraphx::target(migraphx::make_target("ref")));

    auto result1 = p1.eval({{"a", a}, {"b", b}}).back();
    std::vector<float> rv1(sh3.elements());
    result1.visit([&](auto output) { rv1.assign(output.begin(), output.end()); });
    auto result2 = p2.eval({{"a", a}, {"b", b}}).back();
    std::vector<float> rv2(sh3.elements());
    result2.visit([&](auto output) { rv2.assign(output.begin(), output.end()); });
    EXPECT(migraphx::verify::verify_rms_range(rv1, rv2));
}

TEST_CASE(dot_reused)
{
    migraphx::shape sh{migraphx::shape::float_type, {256, 256}};

    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", sh);
        auto y     = m1.add_parameter("y", sh);
        auto w1    = m1.add_parameter("w1", sh);
        auto w2    = m1.add_parameter("w2", sh);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q1   = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d1   = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2   = add_quantize_op(m1, "quantizelinear", w1, scale, zero);
        auto d2   = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto dot1 = m1.add_instruction(migraphx::make_op("dot"), d1, d2);
        auto add1 = m1.add_instruction(migraphx::make_op("add"), dot1, y);

        auto q3   = add_quantize_op(m1, "quantizelinear", add1, scale, zero);
        auto d3   = add_quantize_op(m1, "dequantizelinear", q3, scale, zero);
        auto q4   = add_quantize_op(m1, "quantizelinear", w2, scale, zero);
        auto d4   = add_quantize_op(m1, "dequantizelinear", q4, scale, zero);
        auto dot2 = m1.add_instruction(migraphx::make_op("dot"), d3, d4);
        auto add2 = m1.add_instruction(migraphx::make_op("add"), dot2, add1);
        m1.add_return({add2});
    }

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", sh);
        auto y     = m2.add_parameter("y", sh);
        auto w1    = m2.add_parameter("w1", sh);
        auto w2    = m2.add_parameter("w2", sh);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto q1 = add_quantize_op(m2, "quantizelinear", x, scale, zero);
        auto q2 = add_quantize_op(m2, "quantizelinear", w1, scale, zero);

        auto dot1       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2);
        auto out_scale1 = add_scale_mul(m2, scale, scale, 1, 1, sh.lens());
        auto d1         = add_quantize_op(m2, "dequantizelinear", dot1, out_scale1);
        auto add1       = m2.add_instruction(migraphx::make_op("add"), d1, y);

        auto q3         = add_quantize_op(m2, "quantizelinear", add1, scale, zero);
        auto q4         = add_quantize_op(m2, "quantizelinear", w2, scale, zero);
        auto dot2       = m2.add_instruction(migraphx::make_op("quant_dot"), q3, q4);
        auto out_scale2 = add_scale_mul(m2, scale, scale, 1, 1, sh.lens());
        auto d2         = add_quantize_op(m2, "dequantizelinear", dot2, out_scale2);
        auto d3         = add_quantize_op(m2, "dequantizelinear", q3, q3->inputs()[1]);
        auto add2       = m2.add_instruction(migraphx::make_op("add"), d2, d3);
        m2.add_return({add2});
    }

    run_pass(m1);
    run_cse(m1);
    run_cse(m2);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_asymmetric_correctness)
{
    migraphx::shape sh1{migraphx::shape::float_type, {10, 4}};
    migraphx::shape sh2{migraphx::shape::float_type, {4, 12}};
    migraphx::shape sh3{migraphx::shape::float_type, {10, 12}};

    migraphx::program p1;
    {
        auto* m1     = p1.get_main_module();
        auto a       = m1->add_parameter("a", sh1);
        auto b       = m1->add_parameter("b", sh2);
        auto scale_a = m1->add_literal(0.4f);
        auto scale_b = m1->add_literal(0.5f);
        auto zp_a    = m1->add_literal(std::int8_t{50});
        auto zp_b    = m1->add_literal(std::int8_t{-20});

        auto q1  = add_quantize_op(*m1, "quantizelinear", a, scale_a, zp_a);
        auto d1  = add_quantize_op(*m1, "dequantizelinear", q1, scale_a, zp_a);
        auto q2  = add_quantize_op(*m1, "quantizelinear", b, scale_b, zp_b);
        auto d2  = add_quantize_op(*m1, "dequantizelinear", q2, scale_b, zp_b);
        auto dot = m1->add_instruction(migraphx::make_op("dot"), d1, d2);
        m1->add_return({dot});

        run_pass(*m1);
    }

    migraphx::program p2;
    {
        auto* m2 = p2.get_main_module();
        auto a   = m2->add_parameter("a", sh1);
        auto b   = m2->add_parameter("b", sh2);
        auto dot = m2->add_instruction(migraphx::make_op("dot"), a, b);
        m2->add_return({dot});
    }

    std::vector<float> av(sh1.elements(), 10);
    auto a = migraphx::argument(sh1, av.data());
    std::vector<float> bv(sh2.elements(), 10);
    auto b = migraphx::argument(sh2, bv.data());
    p1.compile(migraphx::target(migraphx::make_target("ref")));
    p2.compile(migraphx::target(migraphx::make_target("ref")));

    auto result1 = p1.eval({{"a", a}, {"b", b}}).back();
    std::vector<float> rv1(sh3.elements());
    result1.visit([&](auto output) { rv1.assign(output.begin(), output.end()); });
    auto result2 = p2.eval({{"a", a}, {"b", b}}).back();
    std::vector<float> rv2(sh3.elements());
    result2.visit([&](auto output) { rv2.assign(output.begin(), output.end()); });
    EXPECT(migraphx::verify::verify_rms_range(rv1, rv2));
}

TEST_CASE(int4_simplify_qdq_pass_test)
{
    migraphx::module m1;
    {
        auto x        = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto scale    = m1.add_parameter("sc", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto zp       = m1.add_parameter("zp", {migraphx::shape::int8_type, {1, 8, 16, 8}});
        auto un_pk_zp = m1.add_instruction(migraphx::make_op("unpack_int4"), zp);
        auto q        = m1.add_instruction(migraphx::make_op("quantizelinear"), x, scale, un_pk_zp);
        auto dq = m1.add_instruction(migraphx::make_op("dequantizelinear"), q, scale, un_pk_zp);
        m1.add_return({dq});
    }

    migraphx::run_passes(m1, {migraphx::simplify_qdq{}});

    auto chk_1 = match::name("quantizelinear")(
                     match::output(match::name("pack_int4")(match::output(match::name(
                         "unpack_int4")(match::output(match::name("dequantizelinear")))))))
                     .bind("q");
    auto res_1 = find_match(m1, chk_1);
    EXPECT(migraphx::contains(res_1.instructions, "q"));
}

TEST_CASE(pointwise_concat_quant_per_tensor)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 4, 28, 28}};
    migraphx::shape s2{migraphx::shape::float_type, {1, 2, 28, 28}};

    migraphx::module m1;
    {
        auto i1    = m1.add_parameter("i1", s1);
        auto i2    = m1.add_parameter("i2", s2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto relu = m1.add_instruction(migraphx::make_op("relu"), i2);
        auto cat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), i1, relu);
        auto q    = add_quantize_op(m1, "quantizelinear", cat, scale, zero);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        std::vector<std::size_t> cat_lens{1, 6, 28, 28};
        auto i1    = m2.add_parameter("i1", s1);
        auto i2    = m2.add_parameter("i2", s2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto relu     = m2.add_instruction(migraphx::make_op("relu"), i2);
        auto scale_mb = broadcast_scale(m2, scale, cat_lens, 1);
        auto zero_mb  = broadcast_shift(m2, zero, cat_lens);

        auto sc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), scale_mb);
        auto zp1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), zero_mb);
        auto q1 = add_quantize_op(m2, "quantizelinear", i1, sc1, zp1);

        auto sc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), scale_mb);
        auto zp2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), zero_mb);
        auto q2 = add_quantize_op(m2, "quantizelinear", relu, sc2, zp2);

        auto cat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), q1, q2);
        m2.add_return({cat});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(pointwise_concat_quant_split_two_pointwise_inputs)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 3}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 5}};

    migraphx::module m1;
    {
        auto i1    = m1.add_parameter("i1", s1);
        auto i2    = m1.add_parameter("i2", s2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), i1);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), i2);
        auto cat   = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), relu1, relu2);
        auto q     = add_quantize_op(m1, "quantizelinear", cat, scale, zero);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        std::vector<std::size_t> cat_lens{2, 8};
        auto i1    = m2.add_parameter("i1", s1);
        auto i2    = m2.add_parameter("i2", s2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto relu1    = m2.add_instruction(migraphx::make_op("relu"), i1);
        auto relu2    = m2.add_instruction(migraphx::make_op("relu"), i2);
        auto scale_mb = broadcast_scale(m2, scale, cat_lens, 1);
        auto zero_mb  = broadcast_shift(m2, zero, cat_lens);

        auto sc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), scale_mb);
        auto zp1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), zero_mb);
        auto q1 = add_quantize_op(m2, "quantizelinear", relu1, sc1, zp1);

        auto sc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {8}}}), scale_mb);
        auto zp2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {8}}}), zero_mb);
        auto q2 = add_quantize_op(m2, "quantizelinear", relu2, sc2, zp2);

        auto cat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), q1, q2);
        m2.add_return({cat});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(pointwise_concat_quant_per_channel)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 4, 28, 28}};
    migraphx::shape s2{migraphx::shape::float_type, {1, 2, 28, 28}};
    migraphx::shape s3{migraphx::shape::float_type, {6}};

    migraphx::module m1;
    {
        auto i1    = m1.add_parameter("i1", s1);
        auto i2    = m1.add_parameter("i2", s2);
        auto scale = m1.add_literal(migraphx::generate_literal(s3, 0));
        auto zero  = m1.add_literal(std::int8_t{0});

        auto relu = m1.add_instruction(migraphx::make_op("relu"), i2);
        auto cat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), i1, relu);
        auto q    = add_quantize_op(m1, "quantizelinear", cat, scale, zero);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        std::vector<std::size_t> cat_lens{1, 6, 28, 28};
        auto i1    = m2.add_parameter("i1", s1);
        auto i2    = m2.add_parameter("i2", s2);
        auto scale = m2.add_literal(migraphx::generate_literal(s3, 0));
        auto zero  = m2.add_literal(std::int8_t{0});

        auto relu     = m2.add_instruction(migraphx::make_op("relu"), i2);
        auto scale_mb = broadcast_scale(m2, scale, cat_lens, 1);
        auto zero_mb  = broadcast_shift(m2, zero, cat_lens);

        auto sc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), scale_mb);
        auto zp1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), zero_mb);
        auto q1 = add_quantize_op(m2, "quantizelinear", i1, sc1, zp1);

        auto sc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), scale_mb);
        auto zp2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), zero_mb);
        auto q2 = add_quantize_op(m2, "quantizelinear", relu, sc2, zp2);

        auto cat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), q1, q2);
        m2.add_return({cat});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

// TODO Disabled till rocMLIR support added
// TEST_CASE(fp4x2_quant_conv_even)
//{
//    migraphx::shape shape_packed_input{migraphx::shape::fp4x2_type, {1, 3, 24, 12}};
//    migraphx::shape shape_packed_weights{migraphx::shape::fp4x2_type, {1, 3, 4, 2}};
//    migraphx::shape shape_scale_input{migraphx::shape::float_type, {1, 3, 24, 24}};
//    migraphx::shape shape_scale_weights{migraphx::shape::float_type, {1, 3, 4, 4}};
//
//    migraphx::module m1;
//    {
//        auto packed_input   = m1.add_parameter("input", shape_packed_input);
//        auto packed_weights = m1.add_parameter("weights", shape_packed_weights);
//        auto scale_input    = m1.add_parameter("scale_input", shape_scale_input);
//        auto scale_weights  = m1.add_parameter("scale_weights", shape_scale_weights);
//
//        auto unpack_input =
//            m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_input);
//        auto unpack_weights =
//            m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_weights);
//        auto dq_input =
//            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_input, scale_input);
//        auto dq_weights = m1.add_instruction(
//            migraphx::make_op("dequantizelinear"), unpack_weights, scale_weights);
//        auto conv = m1.add_instruction(migraphx::make_op("convolution",
//                                                         {{"padding", {0, 0, 0, 0}},
//                                                          {"stride", {1, 1}},
//                                                          {"dilation", {1, 1}},
//                                                          {"group", 1},
//                                                          {"padding_mode", 0}}),
//                                       dq_input,
//                                       dq_weights);
//        m1.add_return({conv});
//    }
//
//    migraphx::module m2;
//    {
//        auto packed_input   = m2.add_parameter("input", shape_packed_input);
//        auto packed_weights = m2.add_parameter("weights", shape_packed_weights);
//        auto scale_input    = m2.add_parameter("scale_input", shape_scale_input);
//        auto scale_weights  = m2.add_parameter("scale_weights", shape_scale_weights);
//
//        auto unpack_input =
//            m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_input);
//        auto unpack_weights =
//            m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_weights);
//        auto quant_conv = m2.add_instruction(migraphx::make_op("quant_convolution",
//                                                               {{"padding", {0, 0, 0, 0}},
//                                                                {"stride", {1, 1}},
//                                                                {"dilation", {1, 1}},
//                                                                {"group", 1},
//                                                                {"padding_mode", 0}}),
//                                             unpack_input,
//                                             unpack_weights,
//                                             scale_input,
//                                             scale_weights);
//        m2.add_return({quant_conv});
//    }
//
//    run_pass(m1);
//    EXPECT(m1 == m2);
//}
//
//// odd number of elements in input (shape = [1, 3, 21, 21]) that was padded by 1
// TEST_CASE(fp4x2_quant_conv_odd)
//{
//     migraphx::shape shape_packed_input{migraphx::shape::fp4x2_type, {1, 3, 21, 11}};
//     migraphx::shape shape_packed_weights{migraphx::shape::fp4x2_type, {1, 3, 4, 2}};
//     migraphx::shape shape_scale_input{migraphx::shape::float_type, {1, 3, 21, 21}};
//     migraphx::shape shape_scale_weights{migraphx::shape::float_type, {1, 3, 4, 4}};
//
//     migraphx::module m1;
//     {
//         auto packed_input   = m1.add_parameter("input", shape_packed_input);
//         auto packed_weights = m1.add_parameter("weights", shape_packed_weights);
//         auto scale_input    = m1.add_parameter("scale_input", shape_scale_input);
//         auto scale_weights  = m1.add_parameter("scale_weights", shape_scale_weights);
//
//         auto unpack_input =
//             m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_input);
//         auto unpack_weights =
//             m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_weights);
//         auto slice_input = m1.add_instruction(
//             migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {21}}}),
//             unpack_input);
//         auto dq_input =
//             m1.add_instruction(migraphx::make_op("dequantizelinear"), slice_input, scale_input);
//         auto dq_weights = m1.add_instruction(
//             migraphx::make_op("dequantizelinear"), unpack_weights, scale_weights);
//         auto conv = m1.add_instruction(migraphx::make_op("convolution",
//                                                          {{"padding", {0, 0, 0, 0}},
//                                                           {"stride", {1, 1}},
//                                                           {"dilation", {1, 1}},
//                                                           {"group", 1},
//                                                           {"padding_mode", 0}}),
//                                        dq_input,
//                                        dq_weights);
//         m1.add_return({conv});
//     }
//
//     migraphx::module m2;
//     {
//         auto packed_input   = m2.add_parameter("input", shape_packed_input);
//         auto packed_weights = m2.add_parameter("weights", shape_packed_weights);
//         auto scale_input    = m2.add_parameter("scale_input", shape_scale_input);
//         auto scale_weights  = m2.add_parameter("scale_weights", shape_scale_weights);
//
//         auto unpack_input =
//             m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_input);
//         auto unpack_weights =
//             m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_weights);
//         auto slice_input = m2.add_instruction(
//             migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {21}}}),
//             unpack_input);
//         auto quant_conv = m2.add_instruction(migraphx::make_op("quant_convolution",
//                                                                {{"padding", {0, 0, 0, 0}},
//                                                                 {"stride", {1, 1}},
//                                                                 {"dilation", {1, 1}},
//                                                                 {"group", 1},
//                                                                 {"padding_mode", 0}}),
//                                              slice_input,
//                                              unpack_weights,
//                                              scale_input,
//                                              scale_weights);
//         m2.add_return({quant_conv});
//     }
//
//     run_pass(m1);
//     EXPECT(m1 == m2);
// }

// TODO add with NHWC format

TEST_CASE(fp4x2_quant_dot_even)
{
    migraphx::shape shape_packed_a{migraphx::shape::fp4x2_type, {1, 3, 6, 32}};
    migraphx::shape shape_packed_b{migraphx::shape::fp4x2_type, {1, 3, 64, 4}};
    migraphx::shape shape_scales_a{migraphx::shape::float_type, {1, 3, 6, 2}};
    migraphx::shape shape_scales_b{migraphx::shape::float_type, {1, 3, 2, 8}};

    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", shape_packed_a);
        auto packed_b = m1.add_parameter("weights", shape_packed_b);
        auto scale_a  = m1.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m1.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {4}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 6, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2, 32, 8}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 64, 8}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", shape_packed_a);
        auto packed_b = m2.add_parameter("weights", shape_packed_b);
        auto scale_a  = m2.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m2.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {4}}}), scale_a);
        auto mbcast_a = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 6, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), scale_b);
        auto mbcast_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2, 32, 8}}}), unsqueeze_b);
        auto block_scale_b =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 64, 8}}}), mbcast_b);
        auto quant_dot = m2.add_instruction(
            migraphx::make_op("quant_dot"), unpack_a, unpack_b, block_scale_a, block_scale_b);
        m2.add_return({quant_dot});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fp4x2_quant_dot_trans_b)
{
    migraphx::shape shape_packed_a{migraphx::shape::fp4x2_type, {1, 3, 6, 32}};
    migraphx::shape shape_packed_b{migraphx::shape::fp4x2_type, {1, 3, 8, 32}};
    migraphx::shape shape_scales_a{migraphx::shape::float_type, {1, 3, 6, 2}};
    migraphx::shape shape_scales_b{migraphx::shape::float_type, {1, 3, 8, 2}};

    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", shape_packed_a);
        auto packed_b = m1.add_parameter("weights", shape_packed_b);
        auto scale_a  = m1.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m1.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {4}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 6, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {4}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 8, 2, 32}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 8, 64}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto trans_b = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), dq_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, trans_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", shape_packed_a);
        auto packed_b = m2.add_parameter("weights", shape_packed_b);
        auto scale_a  = m2.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m2.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {4}}}), scale_a);
        auto mbcast_a = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 6, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {4}}}), scale_b);
        auto mbcast_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 8, 2, 32}}}), unsqueeze_b);
        auto block_scale_b =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 8, 64}}}), mbcast_b);
        auto trans_b = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), unpack_b);
        auto trans_scale_b = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), block_scale_b);
        auto quant_dot = m2.add_instruction(
            migraphx::make_op("quant_dot"), unpack_a, trans_b, block_scale_a, trans_scale_b);
        m2.add_return({quant_dot});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fp4x2_quant_dot_const_b)
{
    migraphx::shape shape_packed_a{migraphx::shape::fp4x2_type, {1, 3, 6, 32}};
    migraphx::shape shape_packed_b{migraphx::shape::fp4x2_type, {1, 3, 64, 4}};
    migraphx::shape shape_packed_b_gen{migraphx::shape::uint8_type, {1, 3, 64, 4}};
    migraphx::shape shape_scales_a{migraphx::shape::float_type, {1, 3, 6, 2}};
    migraphx::shape shape_scales_b{migraphx::shape::float_type, {1, 3, 2, 8}};
    unsigned long seed            = 826;
    migraphx::literal b_lit       = generate_literal(shape_packed_b_gen, seed);
    migraphx::literal scale_b_lit = generate_literal(shape_scales_b, seed);
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", shape_packed_a);
        // avoiding visit fp4x2_type
        auto packed_b =
            m1.add_literal(migraphx::literal::from_raw_buffer(shape_packed_b, b_lit.data()));
        auto scale_a = m1.add_parameter("scale_a", shape_scales_a);
        auto scale_b = m1.add_literal(scale_b_lit);

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {4}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 6, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2, 32, 8}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 64, 8}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", shape_packed_a);
        auto packed_b =
            m2.add_literal(migraphx::literal::from_raw_buffer(shape_packed_b, b_lit.data()));
        auto scale_a = m2.add_parameter("scale_a", shape_scales_a);
        auto scale_b = m2.add_literal(scale_b_lit);

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {4}}}), scale_a);
        auto mbcast_a = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 6, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), scale_b);
        auto mbcast_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2, 32, 8}}}), unsqueeze_b);
        auto block_scale_b =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 64, 8}}}), mbcast_b);
        auto quant_dot = m2.add_instruction(
            migraphx::make_op("quant_dot"), unpack_a, unpack_b, block_scale_a, block_scale_b);
        m2.add_return({quant_dot});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// The default block sizes are those of gfx950 ({32}): scales shared by 16 values stay dequantized
TEST_CASE(fp4x2_quant_dot_block16_unsupported)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 4}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {4, 16}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 4, 16}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 16, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fp4x2_quant_dot_block16)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 4}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {4, 16}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 4, 16}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 16, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m2.add_parameter("weights", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m2.add_parameter("scale_a", {migraphx::shape::float_type, {8, 4}});
        auto scale_b  = m2.add_parameter("scale_b", {migraphx::shape::float_type, {4, 16}});

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 4, 16}}}), unsqueeze_a);
        auto block_scale_a =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 16, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto quant_dot = m2.add_instruction(
            migraphx::make_op("quant_dot"), unpack_a, unpack_b, block_scale_a, block_scale_b);
        m2.add_return({quant_dot});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.remove_qdq_only = false,
                                                 .use_mx_quant    = true,
                                                 .mx_block_sizes  = {16, 32}},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// A repeats its scales over 32 values and B over 16, so the GEMM reads them in blocks of 16
TEST_CASE(fp4x2_quant_dot_block32_and_block16)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {4, 16}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 16, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m2.add_parameter("weights", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m2.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b  = m2.add_parameter("scale_b", {migraphx::shape::float_type, {4, 16}});

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 16, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto quant_dot = m2.add_instruction(
            migraphx::make_op("quant_dot"), unpack_a, unpack_b, block_scale_a, block_scale_b);
        m2.add_return({quant_dot});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.remove_qdq_only = false,
                                                 .use_mx_quant    = true,
                                                 .mx_block_sizes  = {16, 32}},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// Scales repeated as s0 s1 s2 s3 s0 s1 ... along K are not blocks of consecutive values
TEST_CASE(fp4x2_quant_dot_interleaved_scales)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {2, 16}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 32, 2}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

// One scale per value is not a block quantization the scaled GEMM can read
TEST_CASE(fp4x2_quant_dot_elementwise_scales)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 64}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {64, 16}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, scale_a);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, scale_b);
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

// A weight stored [K, N] is packed along N; with mx_pack_along_k it is repacked along K
TEST_CASE(fp4x2_quant_dot_pack_b_along_k)
{
    migraphx::shape shape_packed_a{migraphx::shape::fp4x2_type, {2, 32}};
    migraphx::shape shape_packed_b{migraphx::shape::fp4x2_type, {64, 4}};
    migraphx::shape shape_scales_a{migraphx::shape::float_type, {2, 2}};
    migraphx::shape shape_scales_b{migraphx::shape::float_type, {2, 8}};

    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", shape_packed_a);
        auto packed_b = m1.add_parameter("weights", shape_packed_b);
        auto scale_a  = m1.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m1.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 32}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 8}}}), sb);
        sb        = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 8}}}), sb);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, sa);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, sb);
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", shape_packed_a);
        auto packed_b = m2.add_parameter("weights", shape_packed_b);
        auto scale_a  = m2.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m2.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 32}}}), sa);
        sa      = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64}}}), sa);
        auto sb = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        sb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 8}}}), sb);
        sb = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 8}}}), sb);
        auto b =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), unpack_b);
        b = m2.add_instruction(migraphx::make_op("contiguous"), b);
        b = m2.add_instruction(migraphx::make_op("pack_fp4", {{"axis", 1}}), b);
        b = m2.add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 1}}), b);
        b = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), b);
        auto quant_dot = m2.add_instruction(migraphx::make_op("quant_dot"), unpack_a, b, sa, sb);
        m2.add_return({quant_dot});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.use_mx_quant = true, .mx_pack_along_k = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// A weight stored [K, N] and packed along K (axis 0) has K as the slow axis, so it is repacked too
TEST_CASE(fp4x2_quant_dot_pack_b_axis0_along_k)
{
    migraphx::shape shape_packed_a{migraphx::shape::fp4x2_type, {2, 32}};
    migraphx::shape shape_packed_b{migraphx::shape::fp4x2_type, {32, 8}};
    migraphx::shape shape_scales_a{migraphx::shape::float_type, {2, 2}};
    migraphx::shape shape_scales_b{migraphx::shape::float_type, {2, 8}};

    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", shape_packed_a);
        auto packed_b = m1.add_parameter("weights", shape_packed_b);
        auto scale_a  = m1.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m1.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b =
            m1.add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 0}}), packed_b);
        auto sa = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 32}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 8}}}), sb);
        sb        = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 8}}}), sb);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, sa);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, sb);
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", shape_packed_a);
        auto packed_b = m2.add_parameter("weights", shape_packed_b);
        auto scale_a  = m2.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m2.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b =
            m2.add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 0}}), packed_b);
        auto sa = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 32}}}), sa);
        sa      = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64}}}), sa);
        auto sb = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        sb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 8}}}), sb);
        sb = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 8}}}), sb);
        auto b =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), unpack_b);
        b = m2.add_instruction(migraphx::make_op("contiguous"), b);
        b = m2.add_instruction(migraphx::make_op("pack_fp4", {{"axis", 1}}), b);
        b = m2.add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 1}}), b);
        b = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), b);
        auto quant_dot = m2.add_instruction(migraphx::make_op("quant_dot"), unpack_a, b, sa, sb);
        m2.add_return({quant_dot});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.use_mx_quant = true, .mx_pack_along_k = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// A weight stored [N, K] and transposed is already packed along K, so it is left as it is
TEST_CASE(fp4x2_quant_dot_b_already_packed_along_k)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {2, 32}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {8, 32}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {2, 2}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {8, 2}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 32}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_b);
        sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sb);
        sb        = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sb);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, sa);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, sb);
        auto trans_b =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), dq_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, trans_b);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.use_mx_quant = true, .mx_pack_along_k = true},
                          migraphx::dead_code_elimination{}});
    run_pass(m2);
    EXPECT(m1 == m2);
    EXPECT(std::any_of(
        m1.begin(), m1.end(), [](const auto& ins) { return ins.name() == "quant_dot"; }));
}

// An activation given transposed, with M fastest, is copied so K is fastest and packed along it
TEST_CASE(fp4x2_quant_dot_pack_a_along_k)
{
    migraphx::shape shape_packed_a{migraphx::shape::fp4x2_type, {64, 1}};
    migraphx::shape shape_packed_b{migraphx::shape::fp4x2_type, {8, 32}};
    migraphx::shape shape_scales_a{migraphx::shape::float_type, {2, 2}};
    migraphx::shape shape_scales_b{migraphx::shape::float_type, {8, 2}};
    auto trans = migraphx::make_op("transpose", {{"permutation", {1, 0}}});

    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", shape_packed_a);
        auto packed_b = m1.add_parameter("weights", shape_packed_b);
        auto scale_a  = m1.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m1.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_a);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 2}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 2}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_b);
        sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sb);
        sb           = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sb);
        auto dq_a    = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, sa);
        auto trans_a = m1.add_instruction(trans, dq_a);
        auto dq_b    = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, sb);
        auto trans_b = m1.add_instruction(trans, dq_b);
        auto dot     = m1.add_instruction(migraphx::make_op("dot"), trans_a, trans_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", shape_packed_a);
        auto packed_b = m2.add_parameter("weights", shape_packed_b);
        auto scale_a  = m2.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m2.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_a);
        sa =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 2}}}), sa);
        sa      = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 2}}}), sa);
        auto sb = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_b);
        sb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sb);
        sb             = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sb);
        auto a         = m2.add_instruction(trans, unpack_a);
        auto t_scale_a = m2.add_instruction(trans, sa);
        auto b         = m2.add_instruction(trans, unpack_b);
        auto t_scale_b = m2.add_instruction(trans, sb);
        a              = m2.add_instruction(migraphx::make_op("contiguous"), a);
        a              = m2.add_instruction(migraphx::make_op("pack_fp4", {{"axis", 1}}), a);
        a              = m2.add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 1}}), a);
        auto quant_dot =
            m2.add_instruction(migraphx::make_op("quant_dot"), a, b, t_scale_a, t_scale_b);
        m2.add_return({quant_dot});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.use_mx_quant = true, .mx_pack_along_k = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// The packed axis of an unpack_fp4 is not the fastest one here, so K stride 1 does not mean the
// nibbles are packed along K: A is repacked
TEST_CASE(fp4x2_quant_dot_a_packed_along_m)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {4, 64}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {8, 32}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {8, 2}});

        auto unpack_a =
            m1.add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 0}}), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_b);
        sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sb);
        sb        = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sb);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, sa);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, sb);
        auto trans_b =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), dq_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, trans_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", {migraphx::shape::fp4x2_type, {4, 64}});
        auto packed_b = m2.add_parameter("weights", {migraphx::shape::fp4x2_type, {8, 32}});
        auto scale_a  = m2.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b  = m2.add_parameter("scale_b", {migraphx::shape::float_type, {8, 2}});

        auto unpack_a =
            m2.add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 0}}), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sa);
        sa      = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sa);
        auto sb = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_b);
        sb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sb);
        sb = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sb);
        auto b =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), unpack_b);
        auto t_scale_b =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), sb);
        auto a         = m2.add_instruction(migraphx::make_op("contiguous"), unpack_a);
        a              = m2.add_instruction(migraphx::make_op("pack_fp4", {{"axis", 1}}), a);
        a              = m2.add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 1}}), a);
        auto quant_dot = m2.add_instruction(migraphx::make_op("quant_dot"), a, b, sa, t_scale_b);
        m2.add_return({quant_dot});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.use_mx_quant = true, .mx_pack_along_k = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// A transpose between the unpack_fp4 and the dequantizelinear moves the packed axis to M
TEST_CASE(fp4x2_quant_dot_a_packed_along_m_through_transpose)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {64, 4}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {8, 32}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {8, 2}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto a =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), unpack_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_b);
        sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sb);
        sb        = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sb);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), a, sa);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, sb);
        auto trans_b =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), dq_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, trans_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", {migraphx::shape::fp4x2_type, {64, 4}});
        auto packed_b = m2.add_parameter("weights", {migraphx::shape::fp4x2_type, {8, 32}});
        auto scale_a  = m2.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b  = m2.add_parameter("scale_b", {migraphx::shape::float_type, {8, 2}});

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto a =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), unpack_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sa);
        sa      = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sa);
        auto sb = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_b);
        sb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sb);
        sb = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sb);
        auto b =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), unpack_b);
        auto t_scale_b =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), sb);
        a              = m2.add_instruction(migraphx::make_op("contiguous"), a);
        a              = m2.add_instruction(migraphx::make_op("pack_fp4", {{"axis", 1}}), a);
        a              = m2.add_instruction(migraphx::make_op("unpack_fp4", {{"axis", 1}}), a);
        auto quant_dot = m2.add_instruction(migraphx::make_op("quant_dot"), a, b, sa, t_scale_b);
        m2.add_return({quant_dot});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.use_mx_quant = true, .mx_pack_along_k = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// The scaled quant_dot only takes fp4 operands, so block scales on other data stay dequantized
TEST_CASE(fp8_block_scales_not_quant_dot)
{
    migraphx::module m1;
    {
        auto a       = m1.add_parameter("input", {migraphx::shape::fp8e4m3fn_type, {8, 64}});
        auto b       = m1.add_parameter("weights", {migraphx::shape::fp8e4m3fn_type, {64, 8}});
        auto scale_a = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b = m1.add_parameter("scale_b", {migraphx::shape::float_type, {2, 8}});

        auto sa = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 8}}}), sb);
        sb        = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 8}}}), sb);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), a, sa);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), b, sb);
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

// The scale is the one the dequantizelinear reads, including a broadcast over the batch
TEST_CASE(fp4x2_quant_dot_batch_broadcast_scale)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {2, 8, 32}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {2, 8, 32}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {1, 8, 2}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {2, 8, 2}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), scale_a);
        sa = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 8, 2, 32}}}),
                                sa);
        sa = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 8, 64}}}), sa);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 64}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), scale_b);
        sb = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 2, 32}}}),
                                sb);
        sb = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 8, 64}}}), sb);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, sa);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, sb);
        auto trans_b =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), dq_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, trans_b);
        m1.add_return({dot});
    }

    run_pass(m1);
    auto it = std::find_if(
        m1.begin(), m1.end(), [](const auto& ins) { return ins.name() == "quant_dot"; });
    EXPECT(it != m1.end());
    EXPECT(it->inputs().at(2)->get_shape().lens() == std::vector<std::size_t>{2, 8, 64});
}

// A scale that goes through transpose, contiguous and reshape_lazy is still analyzed: the
// reshape_lazy needs the packed layout that contiguous makes
TEST_CASE(fp4x2_quant_dot_scale_transposed_contiguous_reshape_lazy)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", {migraphx::shape::fp4x2_type, {4, 32}});
        auto packed_b = m1.add_parameter("weights", {migraphx::shape::fp4x2_type, {64, 2}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {2, 2, 2}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {2, 4}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}),
                                     scale_a);
        sa      = m1.add_instruction(migraphx::make_op("contiguous"), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape_lazy", {{"dims", {4, 2}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), sa);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 2, 32}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 64}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 4}}}), sb);
        sb        = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 4}}}), sb);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, sa);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, sb);
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    run_pass(m1);
    EXPECT(std::any_of(
        m1.begin(), m1.end(), [](const auto& ins) { return ins.name() == "quant_dot"; }));
}

// The E4M3 bytes go to the scaled GEMM, and their per-tensor scale multiplies its output
TEST_CASE(fp8_quant_dot_fp4_e4m3_scales)
{
    migraphx::module m1;
    {
        auto a        = m1.add_parameter("a", {migraphx::shape::fp8e4m3fn_type, {8, 64}});
        auto packed_b = m1.add_parameter("b", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto e4m3_b   = m1.add_parameter("scale_b", {migraphx::shape::fp8e4m3fn_type, {2, 16}});
        auto g_b      = m1.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.5f}});

        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto mbcast_g_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 16}}}), g_b);
        auto scale_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), e4m3_b, mbcast_g_b);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto a        = m2.add_parameter("a", {migraphx::shape::fp8e4m3fn_type, {8, 64}});
        auto packed_b = m2.add_parameter("b", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m2.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto e4m3_b   = m2.add_parameter("scale_b", {migraphx::shape::fp8e4m3fn_type, {2, 16}});
        auto g_b      = m2.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.5f}});

        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), e4m3_b);
        auto mbcast_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto quant_dot = m2.add_instruction(
            migraphx::make_op("quant_dot"), a, unpack_b, block_scale_a, block_scale_b);
        auto mbcast_g_b =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 16}}}), g_b);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), quant_dot, mbcast_g_b);
        m2.add_return({mul});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.remove_qdq_only = false,
                                                 .use_mx_quant    = true,
                                                 .mx_fp8_and_e4m3 = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// A per-tensor scale of 1 needs no multiply
TEST_CASE(fp4_e4m3_scales_quant_dot_fp8)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("a", {migraphx::shape::fp4x2_type, {8, 32}});
        auto b        = m1.add_parameter("b", {migraphx::shape::fp8e4m3fn_type, {64, 16}});
        auto e4m3_a   = m1.add_parameter("scale_a", {migraphx::shape::fp8e4m3fn_type, {8, 2}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {2, 16}});
        auto g_a      = m1.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto mbcast_g_a =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2}}}), g_a);
        auto scale_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), e4m3_a, mbcast_g_a);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), b, block_scale_b);
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("a", {migraphx::shape::fp4x2_type, {8, 32}});
        auto b        = m2.add_parameter("b", {migraphx::shape::fp8e4m3fn_type, {64, 16}});
        auto e4m3_a   = m2.add_parameter("scale_a", {migraphx::shape::fp8e4m3fn_type, {8, 2}});
        auto scale_b  = m2.add_parameter("scale_b", {migraphx::shape::float_type, {2, 16}});

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unsqueeze_b =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto unsqueeze_a =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), e4m3_a);
        auto mbcast_a = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto quant_dot = m2.add_instruction(
            migraphx::make_op("quant_dot"), unpack_a, b, block_scale_a, block_scale_b);
        m2.add_return({quant_dot});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.remove_qdq_only = false,
                                                 .use_mx_quant    = true,
                                                 .mx_fp8_and_e4m3 = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

TEST_CASE(fp4x2_quant_dot_e4m3_scales)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("a", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m1.add_parameter("b", {migraphx::shape::fp4x2_type, {64, 8}});
        auto e4m3_a   = m1.add_parameter("scale_a", {migraphx::shape::fp8e4m3fn_type, {8, 2}});
        auto e4m3_b   = m1.add_parameter("scale_b", {migraphx::shape::fp8e4m3fn_type, {2, 16}});
        auto g_a      = m1.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.25f}});
        auto g_b = m1.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {2.0f}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto mbcast_g_a =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2}}}), g_a);
        auto scale_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), e4m3_a, mbcast_g_a);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto mbcast_g_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 16}}}), g_b);
        auto scale_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), e4m3_b, mbcast_g_b);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("a", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m2.add_parameter("b", {migraphx::shape::fp4x2_type, {64, 8}});
        auto e4m3_a   = m2.add_parameter("scale_a", {migraphx::shape::fp8e4m3fn_type, {8, 2}});
        auto e4m3_b   = m2.add_parameter("scale_b", {migraphx::shape::fp8e4m3fn_type, {2, 16}});
        auto g_a      = m2.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.25f}});
        auto g_b = m2.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {2.0f}});

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), e4m3_a);
        auto mbcast_a = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), e4m3_b);
        auto mbcast_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto quant_dot = m2.add_instruction(
            migraphx::make_op("quant_dot"), unpack_a, unpack_b, block_scale_a, block_scale_b);
        auto mbcast_g_a =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 16}}}), g_a);
        auto mul_a = m2.add_instruction(migraphx::make_op("mul"), quant_dot, mbcast_g_a);
        auto mbcast_g_b =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 16}}}), g_b);
        auto mul_b = m2.add_instruction(migraphx::make_op("mul"), mul_a, mbcast_g_b);
        m2.add_return({mul_b});
    }

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.remove_qdq_only = false,
                                                 .use_mx_quant    = true,
                                                 .mx_fp8_and_e4m3 = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// Without E4M3 support the scale would be truncated to E8M0, so the dot stays a float dot
TEST_CASE(fp4x2_quant_dot_e4m3_scales_unsupported)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("a", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m1.add_parameter("b", {migraphx::shape::fp4x2_type, {64, 8}});
        auto e4m3_a   = m1.add_parameter("scale_a", {migraphx::shape::fp8e4m3fn_type, {8, 2}});
        auto e4m3_b   = m1.add_parameter("scale_b", {migraphx::shape::fp8e4m3fn_type, {2, 16}});
        auto g        = m1.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto mbcast_g_a =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 2}}}), g);
        auto scale_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), e4m3_a, mbcast_g_a);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto mbcast_g_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 16}}}), g);
        auto scale_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), e4m3_b, mbcast_g_b);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

// fp4 times fp4 takes E4M3 scales on both sides or on neither
TEST_CASE(fp4x2_quant_dot_e8m0_and_e4m3_scales)
{
    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("a", {migraphx::shape::fp4x2_type, {8, 32}});
        auto packed_b = m1.add_parameter("b", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto e4m3_b   = m1.add_parameter("scale_b", {migraphx::shape::fp8e4m3fn_type, {2, 16}});
        auto g_b      = m1.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.5f}});

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto mbcast_g_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 16}}}), g_b);
        auto scale_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), e4m3_b, mbcast_g_b);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.remove_qdq_only = false,
                                                 .use_mx_quant    = true,
                                                 .mx_fp8_and_e4m3 = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

// A per-channel scale on the E4M3 scales does not factor out of the GEMM
TEST_CASE(fp8_quant_dot_fp4_e4m3_scales_per_channel_scale)
{
    migraphx::module m1;
    {
        auto a        = m1.add_parameter("a", {migraphx::shape::fp8e4m3fn_type, {8, 64}});
        auto packed_b = m1.add_parameter("b", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto e4m3_b   = m1.add_parameter("scale_b", {migraphx::shape::fp8e4m3fn_type, {2, 16}});
        auto g_b      = m1.add_parameter("g_b", {migraphx::shape::float_type, {16}});

        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto bcast_g_b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 16}}}), g_b);
        auto scale_b = m1.add_instruction(migraphx::make_op("dequantizelinear"), e4m3_b, bcast_g_b);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }
    migraphx::module m2 = m1;

    migraphx::run_passes(m1,
                         {migraphx::simplify_qdq{.remove_qdq_only = false,
                                                 .use_mx_quant    = true,
                                                 .mx_fp8_and_e4m3 = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1 == m2);
}

TEST_CASE(fp8_quant_dot_fp4)
{
    migraphx::module m1;
    {
        auto a        = m1.add_parameter("a", {migraphx::shape::fp8e4m3fn_type, {8, 64}});
        auto packed_b = m1.add_parameter("b", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m1.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b  = m1.add_parameter("scale_b", {migraphx::shape::float_type, {2, 16}});

        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto dq_a = m1.add_instruction(migraphx::make_op("dequantizelinear"), a, block_scale_a);
        auto dq_b =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_b, block_scale_b);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }
    migraphx::module m_unsupported = m1;

    migraphx::module m2;
    {
        auto a        = m2.add_parameter("a", {migraphx::shape::fp8e4m3fn_type, {8, 64}});
        auto packed_b = m2.add_parameter("b", {migraphx::shape::fp4x2_type, {64, 8}});
        auto scale_a  = m2.add_parameter("scale_a", {migraphx::shape::float_type, {8, 2}});
        auto scale_b  = m2.add_parameter("scale_b", {migraphx::shape::float_type, {2, 16}});

        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto unsqueeze_a =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        auto mbcast_a = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {8, 2, 32}}}), unsqueeze_a);
        auto block_scale_a =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 64}}}), mbcast_a);
        auto unsqueeze_b =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        auto mbcast_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 16}}}), unsqueeze_b);
        auto block_scale_b =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 16}}}), mbcast_b);
        auto quant_dot = m2.add_instruction(
            migraphx::make_op("quant_dot"), a, unpack_b, block_scale_a, block_scale_b);
        m2.add_return({quant_dot});
    }

    migraphx::module m_supported = m1;
    migraphx::run_passes(m_supported,
                         {migraphx::simplify_qdq{.remove_qdq_only = false,
                                                 .use_mx_quant    = true,
                                                 .mx_fp8_and_e4m3 = true},
                          migraphx::dead_code_elimination{}});
    EXPECT(m_supported == m2);

    run_pass(m1);
    EXPECT(m1 == m_unsupported);
}

// Test that unused qdq with pack_fp4, unpack_fp4 are removed
TEST_CASE(fp4x2_even_remove_qdq)
{

    migraphx::shape shape_input{migraphx::shape::float_type, {8, 8}};
    migraphx::module m1;
    {
        auto a = m1.add_parameter("a", shape_input);
        auto b = m1.add_parameter("b", shape_input);
        // simulate scales calc with just abs()
        auto scale_a = m1.add_instruction(migraphx::make_op("abs"), a);
        auto quant   = m1.add_instruction(
            migraphx::make_op("quantizelinear", {{"out_type", migraphx::shape::float_type}}),
            a,
            scale_a);
        auto pack_fp4   = m1.add_instruction(migraphx::make_op("pack_fp4"), quant);
        auto unpack_fp4 = m1.add_instruction(migraphx::make_op("unpack_fp4"), pack_fp4);
        auto dequant =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack_fp4, scale_a);
        auto add = m1.add_instruction(migraphx::make_op("add"), dequant, b);
        m1.add_return({add});
    }

    migraphx::module m2;
    {
        auto a   = m2.add_parameter("a", shape_input);
        auto b   = m2.add_parameter("b", shape_input);
        auto add = m2.add_instruction(migraphx::make_op("add"), a, b);
        m2.add_return({add});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fp4x2_odd_remove_qdq)
{

    migraphx::shape shape_input{migraphx::shape::float_type, {7, 7}};
    migraphx::module m1;
    {
        auto a = m1.add_parameter("a", shape_input);
        auto b = m1.add_parameter("b", shape_input);
        // simulate scales calc with just abs()
        auto scale_a = m1.add_instruction(migraphx::make_op("abs"), a);
        auto quant   = m1.add_instruction(
            migraphx::make_op("quantizelinear", {{"out_type", migraphx::shape::float_type}}),
            a,
            scale_a);
        auto pad = m1.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 0, 1}}}), quant);
        auto pack_fp4   = m1.add_instruction(migraphx::make_op("pack_fp4"), pad);
        auto unpack_fp4 = m1.add_instruction(migraphx::make_op("unpack_fp4"), pack_fp4);
        auto slice      = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {7}}}),
            unpack_fp4);
        auto dequant = m1.add_instruction(migraphx::make_op("dequantizelinear"), slice, scale_a);
        auto add     = m1.add_instruction(migraphx::make_op("add"), dequant, b);
        m1.add_return({add});
    }

    migraphx::module m2;
    {
        auto a   = m2.add_parameter("a", shape_input);
        auto b   = m2.add_parameter("b", shape_input);
        auto add = m2.add_instruction(migraphx::make_op("add"), a, b);
        m2.add_return({add});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_computed_scale)
{
    migraphx::shape sh{migraphx::shape::float_type, {2, 2}};

    migraphx::module m1;
    {
        auto a = m1.add_parameter("a", sh);
        auto b = m1.add_parameter("b", sh);

        auto scale = m1.add_instruction(
            migraphx::make_op("add"), m1.add_literal(0.5f), m1.add_literal(0.0f));
        auto zero = m1.add_literal(std::int8_t{0});

        auto qa = add_quantize_op(m1, "quantizelinear", a, scale, zero);
        auto da = add_quantize_op(m1, "dequantizelinear", qa, scale, zero);
        auto qb = add_quantize_op(m1, "quantizelinear", b, scale, zero);
        auto db = add_quantize_op(m1, "dequantizelinear", qb, scale, zero);

        auto add = m1.add_instruction(migraphx::make_op("add"), da, db);
        m1.add_return({add});
    }

    migraphx::module m2;
    {
        auto a   = m2.add_parameter("a", sh);
        auto b   = m2.add_parameter("b", sh);
        auto add = m2.add_instruction(migraphx::make_op("add"), a, b);
        m2.add_return({add});
    }

    // remove_qdq_only drops the pair even though its user is not quantized
    migraphx::run_passes(m1, {migraphx::simplify_qdq{.remove_qdq_only = true}});
    EXPECT(m1 == m2);
}

TEST_CASE(add_quantized)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::uint8_t{5});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q   = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", sh);
        auto x2     = m2.add_parameter("x2", sh);
        auto scale1 = m2.add_literal(0.02f);
        auto zp1    = m2.add_literal(std::uint8_t{10});
        auto scale2 = m2.add_literal(0.05f);
        auto zp2    = m2.add_literal(std::uint8_t{5});
        auto scale3 = m2.add_literal(0.03f);
        auto zp3    = m2.add_literal(std::uint8_t{20});
        auto one    = m2.add_literal(1.0f);

        auto zp1_b  = broadcast_shift(m2, zp1, sh.lens());
        auto ratio1 = m2.add_instruction(migraphx::make_op("div"), scale1, scale3);
        auto d1     = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b  = broadcast_shift(m2, zp2, sh.lens());
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale2, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, sh.lens());
        auto sum    = m2.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q      = add_quantize_op(m2, "quantizelinear", sum, one, zp3_b);
        m2.add_return({q});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(add_quantized_per_channel_scale)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};
    migraphx::shape ss{migraphx::shape::float_type, {4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale1 = m1.add_literal(migraphx::literal{ss, {0.01f, 0.02f, 0.03f, 0.04f}});
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::uint8_t{5});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q   = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", sh);
        auto x2     = m2.add_parameter("x2", sh);
        auto scale1 = m2.add_literal(migraphx::literal{ss, {0.01f, 0.02f, 0.03f, 0.04f}});
        auto zp1    = m2.add_literal(std::uint8_t{10});
        auto scale2 = m2.add_literal(0.05f);
        auto zp2    = m2.add_literal(std::uint8_t{5});
        auto scale3 = m2.add_literal(0.03f);
        auto zp3    = m2.add_literal(std::uint8_t{20});
        auto one    = m2.add_literal(1.0f);

        auto zp1_b    = broadcast_shift(m2, zp1, sh.lens());
        auto scale3_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", ss.lens()}}), scale3);
        auto ratio1 = m2.add_instruction(migraphx::make_op("div"), scale1, scale3_b);
        auto d1     = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b  = broadcast_shift(m2, zp2, sh.lens());
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale2, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, sh.lens());
        auto sum    = m2.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q      = add_quantize_op(m2, "quantizelinear", sum, one, zp3_b);
        m2.add_return({q});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(add_quantized_broadcast)
{
    migraphx::shape sh1{migraphx::shape::uint8_type, {2, 4}};
    migraphx::shape sh2{migraphx::shape::uint8_type, {4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh1);
        auto x2     = m1.add_parameter("x2", sh2);
        auto scale1 = m1.add_literal(0.05f);
        auto zp1    = m1.add_literal(std::uint8_t{2});
        auto scale2 = m1.add_literal(0.02f);
        auto zp2    = m1.add_literal(std::uint8_t{10});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1 = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2 = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto d2_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", sh1.lens()}}), d2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2_b);
        auto q   = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", sh1);
        auto x2     = m2.add_parameter("x2", sh2);
        auto scale1 = m2.add_literal(0.05f);
        auto zp1    = m2.add_literal(std::uint8_t{2});
        auto scale2 = m2.add_literal(0.02f);
        auto zp2    = m2.add_literal(std::uint8_t{10});
        auto scale3 = m2.add_literal(0.03f);
        auto zp3    = m2.add_literal(std::uint8_t{20});
        auto one    = m2.add_literal(1.0f);

        auto zp1_b  = broadcast_shift(m2, zp1, sh1.lens());
        auto ratio1 = m2.add_instruction(migraphx::make_op("div"), scale1, scale3);
        auto d1     = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b  = broadcast_shift(m2, zp2, sh2.lens());
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale2, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto d2_b =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", sh1.lens()}}), d2);
        auto zp3_b = broadcast_shift(m2, zp3, sh1.lens());
        auto sum   = m2.add_instruction(migraphx::make_op("add"), d1, d2_b);
        auto q     = add_quantize_op(m2, "quantizelinear", sum, one, zp3_b);
        m2.add_return({q});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(add_quantized_fp16)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};
    migraphx::literal half_scale{migraphx::shape{migraphx::shape::half_type}, {0.25f}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale  = m1.add_literal(0.5f);
        auto zp1    = m1.add_literal(std::uint8_t{3});
        auto zp2    = m1.add_literal(std::uint8_t{4});
        auto scale3 = m1.add_literal(half_scale);
        auto zp3    = m1.add_literal(std::uint8_t{8});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale, zp2);
        auto d1h = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), d1);
        auto d2h = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), d2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1h, d2h);
        auto q   = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", sh);
        auto x2     = m2.add_parameter("x2", sh);
        auto scale  = m2.add_literal(0.5f);
        auto zp1    = m2.add_literal(std::uint8_t{3});
        auto zp2    = m2.add_literal(std::uint8_t{4});
        auto scale3 = m2.add_literal(half_scale);
        auto zp3    = m2.add_literal(std::uint8_t{8});
        auto one    = m2.add_literal(1.0f);

        // float scales: the add runs in float, the fp16 converts before it are dropped
        auto zp1_b    = broadcast_shift(m2, zp1, sh.lens());
        auto scale3_1 = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale3);
        auto ratio1   = m2.add_instruction(migraphx::make_op("div"), scale, scale3_1);
        auto d1       = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b    = broadcast_shift(m2, zp2, sh.lens());
        auto scale3_2 = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale3);
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale, scale3_2);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, sh.lens());
        auto sum    = m2.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q      = add_quantize_op(m2, "quantizelinear", sum, one, zp3_b);
        m2.add_return({q});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(add_quantized_fp16_scales)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};
    migraphx::literal half_scale1{migraphx::shape{migraphx::shape::half_type}, {0.5f}};
    migraphx::literal half_scale2{migraphx::shape{migraphx::shape::half_type}, {0.125f}};
    migraphx::literal half_scale3{migraphx::shape{migraphx::shape::half_type}, {0.25f}};
    migraphx::literal half_one{migraphx::shape{migraphx::shape::half_type}, {1}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale1 = m1.add_literal(half_scale1);
        auto zp1    = m1.add_literal(std::uint8_t{3});
        auto scale2 = m1.add_literal(half_scale2);
        auto zp2    = m1.add_literal(std::uint8_t{4});
        auto scale3 = m1.add_literal(half_scale3);
        auto zp3    = m1.add_literal(std::uint8_t{8});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q   = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", sh);
        auto x2     = m2.add_parameter("x2", sh);
        auto scale1 = m2.add_literal(half_scale1);
        auto zp1    = m2.add_literal(std::uint8_t{3});
        auto scale2 = m2.add_literal(half_scale2);
        auto zp2    = m2.add_literal(std::uint8_t{4});
        auto scale3 = m2.add_literal(half_scale3);
        auto zp3    = m2.add_literal(std::uint8_t{8});
        auto one    = m2.add_literal(half_one);

        // fp16 scales: the rewritten add runs in fp16 too
        auto zp1_b  = broadcast_shift(m2, zp1, sh.lens());
        auto ratio1 = m2.add_instruction(migraphx::make_op("div"), scale1, scale3);
        auto d1     = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b  = broadcast_shift(m2, zp2, sh.lens());
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale2, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, sh.lens());
        auto sum    = m2.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q      = add_quantize_op(m2, "quantizelinear", sum, one, zp3_b);
        m2.add_return({q});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(add_quantized_mixed_scale_types)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};
    migraphx::literal half_scale{migraphx::shape{migraphx::shape::half_type}, {0.125f}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale1 = m1.add_literal(0.5f);
        auto zp1    = m1.add_literal(std::uint8_t{3});
        auto scale2 = m1.add_literal(half_scale);
        auto zp2    = m1.add_literal(std::uint8_t{4});
        auto scale3 = m1.add_literal(0.25f);
        auto zp3    = m1.add_literal(std::uint8_t{8});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto d2f = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), d2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2f);
        auto q   = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", sh);
        auto x2     = m2.add_parameter("x2", sh);
        auto scale1 = m2.add_literal(0.5f);
        auto zp1    = m2.add_literal(std::uint8_t{3});
        auto scale2 = m2.add_literal(half_scale);
        auto zp2    = m2.add_literal(std::uint8_t{4});
        auto scale3 = m2.add_literal(0.25f);
        auto zp3    = m2.add_literal(std::uint8_t{8});
        auto one    = m2.add_literal(1.0f);

        // common type of float and half scales is float: the half scale is converted
        auto zp1_b    = broadcast_shift(m2, zp1, sh.lens());
        auto ratio1   = m2.add_instruction(migraphx::make_op("div"), scale1, scale3);
        auto d1       = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b    = broadcast_shift(m2, zp2, sh.lens());
        auto scale2_f = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale2);
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale2_f, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, sh.lens());
        auto sum    = m2.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q      = add_quantize_op(m2, "quantizelinear", sum, one, zp3_b);
        m2.add_return({q});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(add_quantized_idempotent)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::uint8_t{5});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q   = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }
    run_pass(m1);

    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(add_quantized_no_output_quantize)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::uint8_t{5});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        m1.add_return({add});
    }

    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(add_quantized_int32_inputs)
{
    migraphx::shape sh{migraphx::shape::int32_type, {2, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::int32_t{10});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::int32_t{5});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q   = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(add_correctness)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 4, 4}};

    auto create_program = [&] {
        migraphx::program p;
        auto* mm    = p.get_main_module();
        auto x1     = mm->add_parameter("x1", s);
        auto x2     = mm->add_parameter("x2", s);
        auto scale1 = mm->add_literal(0.02f);
        auto zp1    = mm->add_literal(std::uint8_t{10});
        auto scale2 = mm->add_literal(0.05f);
        auto zp2    = mm->add_literal(std::uint8_t{5});
        auto scale3 = mm->add_literal(0.03f);
        auto zp3    = mm->add_literal(std::uint8_t{20});

        auto q1  = add_quantize_op(*mm, "quantizelinear", x1, scale1, zp1);
        auto d1  = add_quantize_op(*mm, "dequantizelinear", q1, scale1, zp1);
        auto q2  = add_quantize_op(*mm, "quantizelinear", x2, scale2, zp2);
        auto d2  = add_quantize_op(*mm, "dequantizelinear", q2, scale2, zp2);
        auto add = mm->add_instruction(migraphx::make_op("add"), d1, d2);
        auto q3  = add_quantize_op(*mm, "quantizelinear", add, scale3, zp3);
        mm->add_return({q3});
        return p;
    };

    auto p1 = create_program();
    run_pass(*p1.get_main_module());
    auto p2 = create_program();

    // Inputs inside the quantized ranges that do not land on rounding ties
    std::vector<float> v1(s.elements());
    std::iota(v1.begin(), v1.end(), 0);
    std::vector<float> v2 = v1;
    std::transform(v1.begin(), v1.end(), v1.begin(), [](float x) { return 0.13f * x + 0.007f; });
    std::transform(v2.begin(), v2.end(), v2.begin(), [](float x) { return 0.1f * x - 0.19f; });
    auto x1 = migraphx::argument(s, v1.data());
    auto x2 = migraphx::argument(s, v2.data());
    p1.compile(migraphx::target(migraphx::make_target("ref")));
    p2.compile(migraphx::target(migraphx::make_target("ref")));

    auto result1 = p1.eval({{"x1", x1}, {"x2", x2}}).back();
    std::vector<float> rv1;
    result1.visit([&](auto output) { rv1.assign(output.begin(), output.end()); });
    auto result2 = p2.eval({{"x1", x1}, {"x2", x2}}).back();
    std::vector<float> rv2;
    result2.visit([&](auto output) { rv2.assign(output.begin(), output.end()); });
    EXPECT(migraphx::verify::verify_rms_range(rv1, rv2));
}

// yolov3 shortcuts multiply one branch by 1
TEST_CASE(add_quantized_unit_ops)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::uint8_t{5});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1   = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2   = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto zero = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}), m1.add_literal(0.0f));
        auto one = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}), m1.add_literal(1.0f));
        auto add0 = m1.add_instruction(migraphx::make_op("add"), zero, d1);
        auto mul1 = m1.add_instruction(migraphx::make_op("mul"), d2, one);
        auto add  = m1.add_instruction(migraphx::make_op("add"), add0, mul1);
        auto q    = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", sh);
        auto x2     = m2.add_parameter("x2", sh);
        auto scale1 = m2.add_literal(0.02f);
        auto zp1    = m2.add_literal(std::uint8_t{10});
        auto scale2 = m2.add_literal(0.05f);
        auto zp2    = m2.add_literal(std::uint8_t{5});
        auto scale3 = m2.add_literal(0.03f);
        auto zp3    = m2.add_literal(std::uint8_t{20});
        auto one    = m2.add_literal(1.0f);

        auto zp1_b  = broadcast_shift(m2, zp1, sh.lens());
        auto ratio1 = m2.add_instruction(migraphx::make_op("div"), scale1, scale3);
        auto d1     = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b  = broadcast_shift(m2, zp2, sh.lens());
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale2, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, sh.lens());
        auto sum    = m2.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q      = add_quantize_op(m2, "quantizelinear", sum, one, zp3_b);
        m2.add_return({q});
    }

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_unit_ops)
{
    migraphx::shape sh1{migraphx::shape::float_type, {2, 4}};
    migraphx::shape sh2{migraphx::shape::float_type, {4, 3}};

    migraphx::module m1;
    {
        auto t1    = m1.add_parameter("t1", sh1);
        auto t2    = m1.add_parameter("t2", sh2);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{0});

        auto q1  = add_quantize_op(m1, "quantizelinear", t1, scale, zero);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2  = add_quantize_op(m1, "quantizelinear", t2, scale, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto one = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", sh1.lens()}}), m1.add_literal(1.0f));
        auto mul = m1.add_instruction(migraphx::make_op("mul"), d1, one);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), mul, d2);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto t1    = m2.add_parameter("t1", sh1);
        auto t2    = m2.add_parameter("t2", sh2);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{0});

        auto q1 = add_quantize_op(m2, "quantizelinear", t1, scale, zero);
        auto q2 = add_quantize_op(m2, "quantizelinear", t2, scale, zero);

        auto dot       = m2.add_instruction(migraphx::make_op("quant_dot"), q1, q2);
        auto out_scale = add_scale_mul(m2, scale, scale, 1, 1, dot->get_shape().lens());
        auto d3        = add_quantize_op(m2, "dequantizelinear", dot, out_scale);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dq_unit_ops_div_sub)
{
    migraphx::shape sh{migraphx::shape::int8_type, {2, 4}};

    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", sh);
        auto scale = m1.add_literal(0.5f);
        auto zp    = m1.add_literal(std::int8_t{1});
        auto dq    = add_quantize_op(m1, "dequantizelinear", x, scale, zp);
        auto one   = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}), m1.add_literal(1.0f));
        auto zero = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}), m1.add_literal(0.0f));
        auto div = m1.add_instruction(migraphx::make_op("div"), dq, one);
        auto sub = m1.add_instruction(migraphx::make_op("sub"), dq, zero);
        auto add = m1.add_instruction(migraphx::make_op("add"), div, sub);
        m1.add_return({add});
    }

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", sh);
        auto scale = m2.add_literal(0.5f);
        auto zp    = m2.add_literal(std::int8_t{1});
        auto dq    = add_quantize_op(m2, "dequantizelinear", x, scale, zp);
        auto add   = m2.add_instruction(migraphx::make_op("add"), dq, dq);
        m2.add_return({add});
    }

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

// 1 / dq and 0 - dq are not unit ops
TEST_CASE(dq_unit_ops_div_sub_reversed)
{
    migraphx::shape sh{migraphx::shape::int8_type, {2, 4}};

    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", sh);
        auto scale = m1.add_literal(0.5f);
        auto zp    = m1.add_literal(std::int8_t{1});
        auto dq    = add_quantize_op(m1, "dequantizelinear", x, scale, zp);
        auto one   = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}), m1.add_literal(1.0f));
        auto zero = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}), m1.add_literal(0.0f));
        auto div = m1.add_instruction(migraphx::make_op("div"), one, dq);
        auto sub = m1.add_instruction(migraphx::make_op("sub"), zero, dq);
        auto add = m1.add_instruction(migraphx::make_op("add"), div, sub);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

// Only unit ops directly on the dq are removed
TEST_CASE(dq_unit_ops_after_transpose)
{
    migraphx::shape sh{migraphx::shape::int8_type, {4, 4}};

    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", sh);
        auto scale = m1.add_literal(0.5f);
        auto zp    = m1.add_literal(std::int8_t{1});
        auto dq    = add_quantize_op(m1, "dequantizelinear", x, scale, zp);
        auto dq_t =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), dq);
        auto dq_c = m1.add_instruction(migraphx::make_op("contiguous"), dq_t);
        auto one  = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}), m1.add_literal(1.0f));
        auto mul = m1.add_instruction(migraphx::make_op("mul"), dq_c, one);
        m1.add_return({mul});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

// The mul is standard, the dq transposed
TEST_CASE(dq_unit_ops_layout_change)
{
    migraphx::shape sh{migraphx::shape::int8_type, {4, 4}, {1, 4}};

    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", sh);
        auto scale = m1.add_literal(0.5f);
        auto zp    = m1.add_literal(std::int8_t{1});
        auto dq    = add_quantize_op(m1, "dequantizelinear", x, scale, zp);
        auto one   = m1.add_literal(
            migraphx::literal{{migraphx::shape::float_type, {4, 4}}, std::vector<float>(16, 1.0f)});
        auto mul = m1.add_instruction(migraphx::make_op("mul"), one, dq);
        m1.add_return({mul});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

// float scales with an fp16 add: if the rewrite kept the fp16 converts, the folded scale
// (0.1 / 1e-5) would saturate (or overflow to inf) the rescaled inputs, and they would cancel to
// the output zero point even where the true sum is not zero
TEST_CASE(add_fp16_overflow)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};
    migraphx::literal half_scale{migraphx::shape{migraphx::shape::half_type}, {1e-5f}};

    auto create_program = [&] {
        migraphx::program p;
        auto* mm    = p.get_main_module();
        auto x1     = mm->add_parameter("x1", sh);
        auto x2     = mm->add_parameter("x2", sh);
        auto scale  = mm->add_literal(0.1f);
        auto zp1    = mm->add_literal(std::uint8_t{0});
        auto zp2    = mm->add_literal(std::uint8_t{255});
        auto scale3 = mm->add_literal(half_scale);
        auto zp3    = mm->add_literal(std::uint8_t{20});

        auto d1  = add_quantize_op(*mm, "dequantizelinear", x1, scale, zp1);
        auto d2  = add_quantize_op(*mm, "dequantizelinear", x2, scale, zp2);
        auto d1h = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), d1);
        auto d2h = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), d2);
        auto add = mm->add_instruction(migraphx::make_op("add"), d1h, d2h);
        auto q   = add_quantize_op(*mm, "quantizelinear", add, scale3, zp3);
        mm->add_return({q});
        return p;
    };

    auto p1 = create_program();
    run_pass(*p1.get_main_module());
    auto p2 = create_program();
    p1.compile(migraphx::target(migraphx::make_target("ref")));
    p2.compile(migraphx::target(migraphx::make_target("ref")));

    // x1 dequantizes to +25.5 everywhere; x2 ranges from -25.5 (cancels) up to 0
    std::vector<std::uint8_t> v1(sh.elements(), 255);
    std::vector<std::uint8_t> v2(sh.elements());
    std::iota(v2.begin(), v2.end(), 0);
    std::transform(v2.begin(), v2.end(), v2.begin(), [](std::uint8_t x) { return 36 * x; });
    auto x1 = migraphx::argument(sh, v1.data());
    auto x2 = migraphx::argument(sh, v2.data());

    std::vector<std::uint8_t> rv1;
    p1.eval({{"x1", x1}, {"x2", x2}}).back().visit([&](auto output) {
        rv1.assign(output.begin(), output.end());
    });
    std::vector<std::uint8_t> rv2;
    p2.eval({{"x1", x1}, {"x2", x2}}).back().visit([&](auto output) {
        rv2.assign(output.begin(), output.end());
    });
    EXPECT(rv1 == rv2);
}

template <std::size_t Rank, std::size_t Channels>
static void conv_expanded_qparams()
{
    migraphx::module m1;
    {
        std::vector<std::size_t> input_lens(Rank, 2);
        input_lens[0] = 1;
        std::vector<std::size_t> weight_lens(Rank, 1);
        weight_lens[0] = Channels;
        weight_lens[1] = 2;
        migraphx::shape input_shape{migraphx::shape::int8_type, input_lens};
        migraphx::shape weight_shape{migraphx::shape::int8_type, weight_lens};
        auto input  = m1.add_parameter("input", input_shape);
        auto weight = m1.add_parameter("weight", weight_shape);
        std::vector<std::size_t> qlens(Rank, 1);
        qlens[0] = Channels;
        std::vector<float> scales(Channels, 0.25f);
        std::vector<std::int8_t> zeros(Channels, -2);
        auto scale =
            m1.add_literal(migraphx::literal{{migraphx::shape::float_type, qlens}, scales});
        auto zero = m1.add_literal(migraphx::literal{{migraphx::shape::int8_type, qlens}, zeros});
        auto si   = m1.add_literal(0.5f);
        auto zi   = m1.add_literal(std::int8_t{2});
        auto di   = add_quantize_op(m1, "dequantizelinear", input, si, zi);
        auto sb   = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", weight_lens}}), scale);
        auto zb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", weight_lens}}), zero);
        auto dw = m1.add_instruction(migraphx::make_op("dequantizelinear"), weight, sb, zb);
        std::vector<int64_t> padding(Rank - 2, 0);
        std::vector<int64_t> stride(Rank - 2, 1);
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", padding}, {"stride", stride}, {"dilation", stride}}),
            di,
            dw);
        m1.add_return({conv});
    }

    migraphx::module m2;
    {
        std::vector<std::size_t> input_lens(Rank, 2);
        input_lens[0] = 1;
        std::vector<std::size_t> weight_lens(Rank, 1);
        weight_lens[0] = Channels;
        weight_lens[1] = 2;
        auto input     = m2.add_parameter("input", {migraphx::shape::int8_type, input_lens});
        auto weight    = m2.add_parameter("weight", {migraphx::shape::int8_type, weight_lens});
        std::vector<std::size_t> qlens(Rank, 1);
        qlens[0]   = Channels;
        auto scale = m2.add_literal(migraphx::literal{{migraphx::shape::float_type, qlens},
                                                      std::vector<float>(Channels, 0.25f)});
        auto zero  = m2.add_literal(migraphx::literal{{migraphx::shape::int8_type, qlens},
                                                      std::vector<std::int8_t>(Channels, -2)});
        auto si    = m2.add_literal(0.5f);
        auto zi    = m2.add_literal(std::int8_t{2});
        std::vector<int64_t> padding(Rank - 2, 0);
        std::vector<int64_t> stride(Rank - 2, 1);
        auto op = migraphx::make_op(
            "quant_convolution", {{"padding", padding}, {"stride", stride}, {"dilation", stride}});
        auto conv            = m2.add_instruction(op, input, weight);
        const auto& out_lens = conv->get_shape().lens();
        auto si_bc =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", out_lens}}), si);
        auto sw    = m2.add_instruction(migraphx::make_op("squeeze"), scale);
        auto sw_bc = m2.add_instruction(
            migraphx::make_op(Channels == 1 ? "multibroadcast" : "broadcast",
                              Channels == 1 ? migraphx::value{{"out_lens", out_lens}}
                                            : migraphx::value{{"out_lens", out_lens}, {"axis", 1}}),
            sw);
        auto out_scale = m2.add_instruction(migraphx::make_op("mul"), si_bc, sw_bc);
        auto zero32    = m2.add_literal(std::int32_t{0});
        auto out_zero  = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", out_lens}}), zero32);
        auto zi_bc =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", input_lens}}), zi);
        auto zw    = m2.add_instruction(migraphx::make_op("squeeze"), zero);
        auto zw_bc = m2.add_instruction(
            migraphx::make_op(Channels == 1 ? "multibroadcast" : "broadcast",
                              Channels == 1
                                  ? migraphx::value{{"out_lens", weight_lens}}
                                  : migraphx::value{{"out_lens", weight_lens}, {"axis", 0}}),
            zw);
        auto correction1 = m2.add_instruction(op, zi_bc, weight);
        out_zero         = m2.add_instruction(migraphx::make_op("add"), out_zero, correction1);
        auto correction2 = m2.add_instruction(op, input, zw_bc);
        out_zero         = m2.add_instruction(migraphx::make_op("add"), out_zero, correction2);
        auto correction3 = m2.add_instruction(op, zi_bc, zw_bc);
        out_zero         = m2.add_instruction(migraphx::make_op("sub"), out_zero, correction3);
        auto result =
            m2.add_instruction(migraphx::make_op("dequantizelinear"), conv, out_scale, out_zero);
        m2.add_return({result});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}
TEST_CASE_REGISTER(conv_expanded_qparams<3, 1>);
TEST_CASE_REGISTER(conv_expanded_qparams<3, 2>);
TEST_CASE_REGISTER(conv_expanded_qparams<4, 1>);
TEST_CASE_REGISTER(conv_expanded_qparams<4, 2>);
TEST_CASE_REGISTER(conv_expanded_qparams<5, 1>);
TEST_CASE_REGISTER(conv_expanded_qparams<5, 2>);

template <bool Transposed, bool MaterializeScale = false, bool MaterializeZero = false>
static void dot_expanded_qparams()
{
    migraphx::module m1;
    {
        migraphx::shape ashape{migraphx::shape::int8_type, {2, 4}};
        migraphx::shape bshape{migraphx::shape::int8_type,
                               Transposed ? std::vector<std::size_t>{3, 4}
                                          : std::vector<std::size_t>{4, 3}};
        auto a = m1.add_parameter("a", ashape);
        auto b = m1.add_parameter("b", bshape);
        auto sa =
            m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {2, 1}}, {0.25f, 0.5f}});
        auto za = m1.add_literal(migraphx::literal{{migraphx::shape::int8_type, {2, 1}}, {2, -3}});
        auto qlens = Transposed ? std::vector<std::size_t>{3, 1} : std::vector<std::size_t>{1, 3};
        auto sb    = m1.add_literal(
            migraphx::literal{{migraphx::shape::float_type, qlens}, {0.5f, 0.25f, 0.125f}});
        auto zb =
            m1.add_literal(migraphx::literal{{migraphx::shape::int8_type, qlens}, {-2, 1, 3}});
        auto sa_bc = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", ashape.lens()}}), sa);
        auto za_bc = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", ashape.lens()}}), za);
        auto sb_bc = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", bshape.lens()}}), sb);
        auto zb_bc = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", bshape.lens()}}), zb);
        if(MaterializeScale)
        {
            sa_bc = m1.add_instruction(migraphx::make_op("contiguous"), sa_bc);
            sb_bc = m1.add_instruction(migraphx::make_op("contiguous"), sb_bc);
        }
        if(MaterializeZero)
        {
            za_bc = m1.add_instruction(migraphx::make_op("contiguous"), za_bc);
            zb_bc = m1.add_instruction(migraphx::make_op("contiguous"), zb_bc);
        }
        auto da = m1.add_instruction(migraphx::make_op("dequantizelinear"), a, sa_bc, za_bc);
        auto db = m1.add_instruction(migraphx::make_op("dequantizelinear"), b, sb_bc, zb_bc);
        if(Transposed)
            db = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), db);
        if(MaterializeScale or MaterializeZero)
            da = m1.add_instruction(migraphx::make_op("contiguous"), da);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), da, db);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto a = m2.add_parameter("a", {migraphx::shape::int8_type, {2, 4}});
        auto b = m2.add_parameter(
            "b",
            {migraphx::shape::int8_type,
             Transposed ? std::vector<std::size_t>{3, 4} : std::vector<std::size_t>{4, 3}});
        auto sa =
            m2.add_literal(migraphx::literal{{migraphx::shape::float_type, {2, 1}}, {0.25f, 0.5f}});
        auto za = m2.add_literal(migraphx::literal{{migraphx::shape::int8_type, {2, 1}}, {2, -3}});
        auto qlens = Transposed ? std::vector<std::size_t>{3, 1} : std::vector<std::size_t>{1, 3};
        auto sb    = m2.add_literal(
            migraphx::literal{{migraphx::shape::float_type, qlens}, {0.5f, 0.25f, 0.125f}});
        auto zb =
            m2.add_literal(migraphx::literal{{migraphx::shape::int8_type, qlens}, {-2, 1, 3}});
        if(MaterializeScale or MaterializeZero)
            a = m2.add_instruction(migraphx::make_op("contiguous"), a);
        if(Transposed)
            b = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), b);
        auto dot   = m2.add_instruction(migraphx::make_op("quant_dot"), a, b);
        auto sa_sq = m2.add_instruction(migraphx::make_op("squeeze"), sa);
        auto sa_bc = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {2, 3}}}), sa_sq);
        auto sb_sq = m2.add_instruction(migraphx::make_op("squeeze"), sb);
        auto sb_bc = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 3}}}), sb_sq);
        auto out_scale = m2.add_instruction(migraphx::make_op("mul"), sa_bc, sb_bc);
        auto zero32    = m2.add_literal(std::int32_t{0});
        auto out_zero =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3}}}), zero32);
        auto za_sq = m2.add_instruction(migraphx::make_op("squeeze"), za);
        auto za_bc = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {2, 4}}}), za_sq);
        auto zb_sq = m2.add_instruction(migraphx::make_op("squeeze"), zb);
        auto zb_bc = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {4, 3}}}), zb_sq);
        auto correction1 = m2.add_instruction(migraphx::make_op("quant_dot"), za_bc, b);
        out_zero         = m2.add_instruction(migraphx::make_op("add"), out_zero, correction1);
        auto correction2 = m2.add_instruction(migraphx::make_op("quant_dot"), a, zb_bc);
        out_zero         = m2.add_instruction(migraphx::make_op("add"), out_zero, correction2);
        auto correction3 = m2.add_instruction(migraphx::make_op("quant_dot"), za_bc, zb_bc);
        out_zero         = m2.add_instruction(migraphx::make_op("sub"), out_zero, correction3);
        auto result =
            m2.add_instruction(migraphx::make_op("dequantizelinear"), dot, out_scale, out_zero);
        m2.add_return({result});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}
TEST_CASE_REGISTER(dot_expanded_qparams<false>);
TEST_CASE_REGISTER(dot_expanded_qparams<true>);
TEST_CASE_REGISTER(dot_expanded_qparams<false, true, false>);
TEST_CASE_REGISTER(dot_expanded_qparams<false, false, true>);
TEST_CASE_REGISTER(dot_expanded_qparams<false, true, true>);
TEST_CASE_REGISTER(dot_expanded_qparams<true, true, false>);
TEST_CASE_REGISTER(dot_expanded_qparams<true, false, true>);
TEST_CASE_REGISTER(dot_expanded_qparams<true, true, true>);

template <bool Multidimensional>
static void conv_unsupported_qparam_layout()
{
    migraphx::module m1;
    {
        auto input  = m1.add_parameter("input",
                                       {migraphx::shape::int8_type,
                                        Multidimensional ? std::vector<std::size_t>{1, 2, 3, 2}
                                                         : std::vector<std::size_t>{1, 4, 2, 2}});
        auto weight = m1.add_parameter("weight",
                                       {migraphx::shape::int8_type,
                                        Multidimensional ? std::vector<std::size_t>{4, 2, 2, 1}
                                                         : std::vector<std::size_t>{4, 4, 1, 1}});
        auto si     = m1.add_literal(0.5f);
        auto zi     = m1.add_literal(std::int8_t{0});
        auto si_bc  = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", input->get_shape().lens()}}), si);
        auto zi_bc = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", input->get_shape().lens()}}), zi);
        auto di    = m1.add_instruction(migraphx::make_op("dequantizelinear"), input, si_bc, zi_bc);
        auto scale = m1.add_literal(
            migraphx::literal{{migraphx::shape::float_type,
                               Multidimensional ? std::vector<std::size_t>{2, 2, 1, 1}
                                                : std::vector<std::size_t>{1, 4, 1, 1}},
                              {0.25f, 0.25f, 0.25f, 0.25f}});
        if(Multidimensional)
            scale =
                m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 2, 1}}}), scale);
        auto sb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", weight->get_shape().lens()}}), scale);
        auto zb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", weight->get_shape().lens()}}), zi);
        auto dw   = m1.add_instruction(migraphx::make_op("dequantizelinear"), weight, sb, zb);
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), di, dw);
        m1.add_return({conv});
    }
    migraphx::module m2;
    {
        auto input  = m2.add_parameter("input",
                                       {migraphx::shape::int8_type,
                                        Multidimensional ? std::vector<std::size_t>{1, 2, 3, 2}
                                                         : std::vector<std::size_t>{1, 4, 2, 2}});
        auto weight = m2.add_parameter("weight",
                                       {migraphx::shape::int8_type,
                                        Multidimensional ? std::vector<std::size_t>{4, 2, 2, 1}
                                                         : std::vector<std::size_t>{4, 4, 1, 1}});
        auto si     = m2.add_literal(0.5f);
        auto si_bc  = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", input->get_shape().lens()}}), si);
        auto di    = m2.add_instruction(migraphx::make_op("dequantizelinear"), input, si_bc);
        auto scale = m2.add_literal(
            migraphx::literal{{migraphx::shape::float_type,
                               Multidimensional ? std::vector<std::size_t>{2, 2, 1, 1}
                                                : std::vector<std::size_t>{1, 4, 1, 1}},
                              {0.25f, 0.25f, 0.25f, 0.25f}});
        if(Multidimensional)
            scale =
                m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 2, 1}}}), scale);
        auto sb = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", weight->get_shape().lens()}}), scale);
        auto dw   = m2.add_instruction(migraphx::make_op("dequantizelinear"), weight, sb);
        auto conv = m2.add_instruction(migraphx::make_op("convolution"), di, dw);
        m2.add_return({conv});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}
TEST_CASE_REGISTER(conv_unsupported_qparam_layout<false>);
TEST_CASE_REGISTER(conv_unsupported_qparam_layout<true>);

template <std::size_t SingletonAxis, bool RestoreSingletons>
static void dot_singleton_reshape_qparams()
{
    std::vector<std::size_t> input_lens{2, 4};
    input_lens.insert(input_lens.begin() + SingletonAxis, 1);
    const auto reshaped_lens =
        RestoreSingletons ? std::vector<std::size_t>{1, 1, 2, 4} : std::vector<std::size_t>{2, 4};
    const auto b_lens =
        RestoreSingletons ? std::vector<std::size_t>{1, 1, 4, 3} : std::vector<std::size_t>{4, 3};
    const auto out_lens =
        RestoreSingletons ? std::vector<std::size_t>{1, 1, 2, 3} : std::vector<std::size_t>{2, 3};
    migraphx::module m1;
    {
        auto a = m1.add_parameter("a", {migraphx::shape::int8_type, input_lens});
        auto b = m1.add_parameter("b", {migraphx::shape::int8_type, b_lens});
        auto sa =
            m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {2}}, {0.25f, 0.5f}});
        auto sb    = m1.add_literal(0.125f);
        auto zero  = m1.add_literal(std::int8_t{0});
        auto sa_bc = m1.add_instruction(
            migraphx::make_op("broadcast",
                              {{"axis", SingletonAxis == 0 ? 1 : 0}, {"out_lens", input_lens}}),
            sa);
        auto za_bc = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", input_lens}}), zero);
        auto sb_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", b_lens}}), sb);
        auto zb_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", b_lens}}), zero);
        auto da  = m1.add_instruction(migraphx::make_op("dequantizelinear"), a, sa_bc, za_bc);
        auto db  = m1.add_instruction(migraphx::make_op("dequantizelinear"), b, sb_bc, zb_bc);
        da       = m1.add_instruction(migraphx::make_op("reshape", {{"dims", reshaped_lens}}), da);
        da       = m1.add_instruction(migraphx::make_op("contiguous"), da);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), da, db);
        m1.add_return({dot});
    }
    migraphx::module m2;
    {
        auto a = m2.add_parameter("a", {migraphx::shape::int8_type, input_lens});
        auto b = m2.add_parameter("b", {migraphx::shape::int8_type, b_lens});
        auto sa =
            m2.add_literal(migraphx::literal{{migraphx::shape::float_type, {2}}, {0.25f, 0.5f}});
        auto sb    = m2.add_literal(0.125f);
        a          = m2.add_instruction(migraphx::make_op("reshape", {{"dims", reshaped_lens}}), a);
        a          = m2.add_instruction(migraphx::make_op("contiguous"), a);
        auto dot   = m2.add_instruction(migraphx::make_op("quant_dot"), a, b);
        auto sa_bc = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", out_lens.size() - 2}, {"out_lens", out_lens}}),
            sa);
        auto sb_bc =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", out_lens}}), sb);
        auto out_scale = m2.add_instruction(migraphx::make_op("mul"), sa_bc, sb_bc);
        auto result    = m2.add_instruction(migraphx::make_op("dequantizelinear"), dot, out_scale);
        m2.add_return({result});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}
TEST_CASE_REGISTER(dot_singleton_reshape_qparams<0, false>);
TEST_CASE_REGISTER(dot_singleton_reshape_qparams<1, false>);
TEST_CASE_REGISTER(dot_singleton_reshape_qparams<2, false>);
TEST_CASE_REGISTER(dot_singleton_reshape_qparams<0, true>);
TEST_CASE_REGISTER(dot_singleton_reshape_qparams<1, true>);
TEST_CASE_REGISTER(dot_singleton_reshape_qparams<2, true>);

TEST_CASE(dot_mixed_axis_reshape_qparams)
{
    migraphx::module m1;
    {
        auto a = m1.add_parameter("a", {migraphx::shape::int8_type, {2, 4}});
        auto b = m1.add_parameter("b", {migraphx::shape::int8_type, {4, 3}});
        auto sa =
            m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {2}}, {0.25f, 0.5f}});
        auto sb    = m1.add_literal(0.125f);
        auto zero  = m1.add_literal(std::int8_t{0});
        auto sa_bc = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {2, 4}}}), sa);
        auto za_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), zero);
        auto sb_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 3}}}), sb);
        auto zb_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 3}}}), zero);
        auto da = m1.add_instruction(migraphx::make_op("dequantizelinear"), a, sa_bc, za_bc);
        auto db = m1.add_instruction(migraphx::make_op("dequantizelinear"), b, sb_bc, zb_bc);
        da      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 2}}}), da);
        da      = m1.add_instruction(migraphx::make_op("contiguous"), da);
        da      = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), da);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), da, db);
        m1.add_return({dot});
    }
    migraphx::module m2;
    {
        auto a = m2.add_parameter("a", {migraphx::shape::int8_type, {2, 4}});
        auto b = m2.add_parameter("b", {migraphx::shape::int8_type, {4, 3}});
        auto sa =
            m2.add_literal(migraphx::literal{{migraphx::shape::float_type, {2}}, {0.25f, 0.5f}});
        auto sb    = m2.add_literal(0.125f);
        auto sa_bc = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {2, 4}}}), sa);
        auto sb_bc =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 3}}}), sb);
        auto da = m2.add_instruction(migraphx::make_op("dequantizelinear"), a, sa_bc);
        auto db = m2.add_instruction(migraphx::make_op("dequantizelinear"), b, sb_bc);
        da      = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 2}}}), da);
        da      = m2.add_instruction(migraphx::make_op("contiguous"), da);
        da      = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), da);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), da, db);
        m2.add_return({dot});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

// The output scale is computed after the branches, where the folded scales are inserted, so the
// rewrite uses its value
TEST_CASE(add_quantized_late_output_scale)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};

    migraphx::module m1;
    {
        auto x1      = m1.add_parameter("x1", sh);
        auto x2      = m1.add_parameter("x2", sh);
        auto scale1  = m1.add_literal(0.5f);
        auto zp1     = m1.add_literal(std::uint8_t{3});
        auto zp2     = m1.add_literal(std::uint8_t{4});
        auto zp3     = m1.add_literal(std::uint8_t{8});
        auto half    = m1.add_literal(0.125f);
        auto quarter = m1.add_literal(0.25f);

        auto d1     = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2     = add_quantize_op(m1, "dequantizelinear", x2, scale1, zp2);
        auto add    = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        auto scale3 = m1.add_instruction(migraphx::make_op("mul"), half, quarter);
        auto q      = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", sh);
        auto x2     = m2.add_parameter("x2", sh);
        auto scale1 = m2.add_literal(0.5f);
        auto zp1    = m2.add_literal(std::uint8_t{3});
        auto zp2    = m2.add_literal(std::uint8_t{4});
        auto zp3    = m2.add_literal(std::uint8_t{8});
        auto scale3 = m2.add_literal(0.03125f);
        auto one    = m2.add_literal(1.0f);

        auto zp1_b  = broadcast_shift(m2, zp1, sh.lens());
        auto ratio1 = m2.add_instruction(migraphx::make_op("div"), scale1, scale3);
        auto d1     = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b  = broadcast_shift(m2, zp2, sh.lens());
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale1, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, sh.lens());
        auto sum    = m2.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q      = add_quantize_op(m2, "quantizelinear", sum, one, zp3_b);
        m2.add_return({q});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// The output scale is float and the branch scales are half: the folded scales are float too, so
// the output scale is not narrowed to half
TEST_CASE(add_quantized_float_output_scale_half_branches)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {2, 4}};
    migraphx::literal half_scale{migraphx::shape{migraphx::shape::half_type}, {0.5f}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh);
        auto x2     = m1.add_parameter("x2", sh);
        auto scale1 = m1.add_literal(half_scale);
        auto zp1    = m1.add_literal(std::uint8_t{3});
        auto zp2    = m1.add_literal(std::uint8_t{4});
        auto scale3 = m1.add_literal(0.25f);
        auto zp3    = m1.add_literal(std::uint8_t{8});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale1, zp2);
        auto d1f = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), d1);
        auto d2f = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), d2);
        auto add = m1.add_instruction(migraphx::make_op("add"), d1f, d2f);
        auto q   = add_quantize_op(m1, "quantizelinear", add, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", sh);
        auto x2     = m2.add_parameter("x2", sh);
        auto scale1 = m2.add_literal(half_scale);
        auto zp1    = m2.add_literal(std::uint8_t{3});
        auto zp2    = m2.add_literal(std::uint8_t{4});
        auto scale3 = m2.add_literal(0.25f);
        auto zp3    = m2.add_literal(std::uint8_t{8});
        auto one    = m2.add_literal(1.0f);

        auto zp1_b     = broadcast_shift(m2, zp1, sh.lens());
        auto scale1_f1 = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale1);
        auto ratio1    = m2.add_instruction(migraphx::make_op("div"), scale1_f1, scale3);
        auto d1        = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b     = broadcast_shift(m2, zp2, sh.lens());
        auto scale1_f2 = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale1);
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale1_f2, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, sh.lens());
        auto sum    = m2.add_instruction(migraphx::make_op("add"), d1, d2);
        auto q      = add_quantize_op(m2, "quantizelinear", sum, one, zp3_b);
        m2.add_return({q});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// Quantize x with rows [start, end) of the broadcast scale and zero point
static migraphx::instruction_ref add_quantize_slice(migraphx::module& m,
                                                    migraphx::instruction_ref x,
                                                    migraphx::instruction_ref scale,
                                                    migraphx::instruction_ref zp,
                                                    std::size_t start,
                                                    std::size_t end)
{
    auto slice = migraphx::make_op("slice", {{"axes", {0}}, {"starts", {start}}, {"ends", {end}}});
    auto s     = m.add_instruction(slice, scale);
    auto z     = m.add_instruction(slice, zp);
    return add_quantize_op(m, "quantizelinear", x, s, z);
}

template <bool Concat>
static void quantized_fp16_scale_overflow()
{
    // For concat the ratio itself overflows. For add the ratio is finite,
    // but opposite inputs can produce inf - inf after folding.
    migraphx::shape sh{migraphx::shape::uint8_type, {1, 4}};
    auto out_scale = migraphx::half{Concat ? 1e-5f : 1.0f / 300};
    auto op        = Concat ? migraphx::make_op("concat", {{"axis", 0}}) : migraphx::make_op("add");
    migraphx::module m1;
    {
        auto x1 = m1.add_parameter("x1", sh);
        auto x2 = m1.add_parameter("x2", sh);
        auto s1 = m1.add_literal(migraphx::half{1});
        auto s2 = m1.add_literal(Concat ? out_scale : migraphx::half{1});
        auto s3 = m1.add_literal(out_scale);
        auto z1 = m1.add_literal(std::uint8_t{0});
        auto z2 = m1.add_literal(std::uint8_t{255});
        auto z3 = m1.add_literal(std::uint8_t{20});
        auto d1 = add_quantize_op(m1, "dequantizelinear", x1, s1, z1);
        auto d2 = add_quantize_op(m1, "dequantizelinear", x2, s2, z2);
        auto y  = m1.add_instruction(op, d1, d2);
        m1.add_return({add_quantize_op(m1, "quantizelinear", y, s3, z3)});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x1  = m2.add_parameter("x1", sh);
        auto x2  = m2.add_parameter("x2", sh);
        auto s1  = m2.add_literal(migraphx::half{1});
        auto s2  = m2.add_literal(Concat ? out_scale : migraphx::half{1});
        auto s3  = m2.add_literal(out_scale);
        auto z2  = m2.add_literal(std::uint8_t{255});
        auto z3  = m2.add_literal(std::uint8_t{20});
        auto one = m2.add_literal(1.0f);
        auto d1  = add_quantize_op(m2, "dequantizelinear", x1, s1);
        auto d2  = add_quantize_op(m2, "dequantizelinear", x2, s2, z2);
        auto z3b = broadcast_shift(m2, z3, Concat ? std::vector<std::size_t>{2, 4} : sh.lens());
        auto cvt = migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}});
        auto div = migraphx::make_op("div");
        auto v1  = m2.add_instruction(cvt, d1);
        auto o1  = m2.add_instruction(cvt, s3);
        auto o1b = broadcast_shift(m2, o1, sh.lens());
        auto b1  = m2.add_instruction(div, v1, o1b);
        auto v2  = m2.add_instruction(cvt, d2);
        auto o2  = m2.add_instruction(cvt, s3);
        auto o2b = broadcast_shift(m2, o2, sh.lens());
        auto b2  = m2.add_instruction(div, v2, o2b);
        if constexpr(Concat)
        {
            auto unit = broadcast_shift(m2, one, {2, 4});
            auto q1   = add_quantize_slice(m2, b1, unit, z3b, 0, 1);
            auto q2   = add_quantize_slice(m2, b2, unit, z3b, 1, 2);
            m2.add_return({m2.add_instruction(op, q1, q2)});
        }
        else
        {
            auto sum = m2.add_instruction(op, b1, b2);
            m2.add_return({add_quantize_op(m2, "quantizelinear", sum, one, z3b)});
        }
    }
    EXPECT(m1 == m2);
}
TEST_CASE_REGISTER(quantized_fp16_scale_overflow<false>);
TEST_CASE_REGISTER(quantized_fp16_scale_overflow<true>);

TEST_CASE(quantized_fp16_broadcast_scale_safe)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {4096, 4096}};
    auto s_bcast = migraphx::literal{
        migraphx::shape{migraphx::shape::half_type, {4096, 4096}, {0, 0}}, {migraphx::half{1}}};
    auto s_float = migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}};
    migraphx::module m1;
    {
        auto x1 = m1.add_parameter("x1", sh);
        auto x2 = m1.add_parameter("x2", sh);
        auto s1 = m1.add_literal(s_bcast);
        auto s2 = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}),
                               m1.add_literal(s_float)));
        auto s3  = m1.add_literal(migraphx::half{1.0f / 8});
        auto z1  = m1.add_literal(std::uint8_t{0});
        auto z2  = m1.add_literal(std::uint8_t{0});
        auto z3  = m1.add_literal(std::uint8_t{20});
        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, s1, z1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, s2, z2);
        auto sum = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        m1.add_return({add_quantize_op(m1, "quantizelinear", sum, s3, z3)});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x1 = m2.add_parameter("x1", sh);
        auto x2 = m2.add_parameter("x2", sh);
        auto s1 = m2.add_literal(s_bcast);
        auto s2 = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}),
                               m2.add_literal(s_float)));
        auto s3  = m2.add_literal(migraphx::half{1.0f / 8});
        auto z3  = m2.add_literal(std::uint8_t{20});
        auto one = m2.add_literal(migraphx::half{1});
        auto s3b1 =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}), s3);
        auto r1 = m2.add_instruction(migraphx::make_op("div"), s1, s3b1);
        auto d1 = add_quantize_op(m2, "dequantizelinear", x1, r1);
        auto s3b2 =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", sh.lens()}}), s3);
        auto r2  = m2.add_instruction(migraphx::make_op("div"), s2, s3b2);
        auto d2  = add_quantize_op(m2, "dequantizelinear", x2, r2);
        auto z3b = broadcast_shift(m2, z3, sh.lens());
        auto sum = m2.add_instruction(migraphx::make_op("add"), d1, d2);
        m2.add_return({add_quantize_op(m2, "quantizelinear", sum, one, z3b)});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_quantized)
{
    migraphx::shape sh1{migraphx::shape::uint8_type, {2, 4}};
    migraphx::shape sh2{migraphx::shape::uint8_type, {3, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh1);
        auto x2     = m1.add_parameter("x2", sh2);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::uint8_t{5});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), d1, d2);
        auto q   = add_quantize_op(m1, "quantizelinear", cat, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        std::vector<std::size_t> cat_lens{5, 4};
        auto x1     = m2.add_parameter("x1", sh1);
        auto x2     = m2.add_parameter("x2", sh2);
        auto scale1 = m2.add_literal(0.02f);
        auto zp1    = m2.add_literal(std::uint8_t{10});
        auto scale2 = m2.add_literal(0.05f);
        auto zp2    = m2.add_literal(std::uint8_t{5});
        auto scale3 = m2.add_literal(0.03f);
        auto zp3    = m2.add_literal(std::uint8_t{20});
        auto one    = m2.add_literal(1.0f);

        auto zp1_b  = broadcast_shift(m2, zp1, sh1.lens());
        auto ratio1 = m2.add_instruction(migraphx::make_op("div"), scale1, scale3);
        auto d1     = add_quantize_op(m2, "dequantizelinear", x1, ratio1, zp1_b);
        auto zp2_b  = broadcast_shift(m2, zp2, sh2.lens());
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale2, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", x2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, cat_lens);
        auto one_b  = broadcast_shift(m2, one, cat_lens);
        // The unit scale quantize is then pushed through the concat
        auto q1  = add_quantize_slice(m2, d1, one_b, zp3_b, 0, 2);
        auto q2  = add_quantize_slice(m2, d2, one_b, zp3_b, 2, 5);
        auto cat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), q1, q2);
        m2.add_return({cat});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// Fake quantized branches into a requantizing concat: the folded scales keep each branch's Q/DQ
// rounding, which remove_qdq_pairs would otherwise drop along with the output pair
TEST_CASE(concat_quantized_requant)
{
    migraphx::shape sh1{migraphx::shape::float_type, {2, 4}};
    migraphx::shape sh2{migraphx::shape::float_type, {3, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh1);
        auto x2     = m1.add_parameter("x2", sh2);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::int8_t{-128});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::int8_t{-128});
        auto scale3 = m1.add_literal(0.02f);
        auto zp3    = m1.add_literal(std::int8_t{-128});

        auto q1  = add_quantize_op(m1, "quantizelinear", x1, scale1, zp1);
        auto d1  = add_quantize_op(m1, "dequantizelinear", q1, scale1, zp1);
        auto q2  = add_quantize_op(m1, "quantizelinear", x2, scale2, zp2);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale2, zp2);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), d1, d2);
        auto q3  = add_quantize_op(m1, "quantizelinear", cat, scale3, zp3);
        auto d3  = add_quantize_op(m1, "dequantizelinear", q3, scale3, zp3);
        m1.add_return({d3});
    }

    migraphx::module m2;
    {
        std::vector<std::size_t> cat_lens{5, 4};
        auto x1     = m2.add_parameter("x1", sh1);
        auto x2     = m2.add_parameter("x2", sh2);
        auto scale1 = m2.add_literal(0.02f);
        auto zp1    = m2.add_literal(std::int8_t{-128});
        auto scale2 = m2.add_literal(0.05f);
        auto zp2    = m2.add_literal(std::int8_t{-128});
        auto scale3 = m2.add_literal(0.02f);
        auto zp3    = m2.add_literal(std::int8_t{-128});
        auto one    = m2.add_literal(1.0f);

        auto q1     = add_quantize_op(m2, "quantizelinear", x1, scale1, zp1);
        auto zp1_b  = broadcast_shift(m2, zp1, sh1.lens());
        auto ratio1 = m2.add_instruction(migraphx::make_op("div"), scale1, scale3);
        auto d1     = add_quantize_op(m2, "dequantizelinear", q1, ratio1, zp1_b);
        auto q2     = add_quantize_op(m2, "quantizelinear", x2, scale2, zp2);
        auto zp2_b  = broadcast_shift(m2, zp2, sh2.lens());
        auto ratio2 = m2.add_instruction(migraphx::make_op("div"), scale2, scale3);
        auto d2     = add_quantize_op(m2, "dequantizelinear", q2, ratio2, zp2_b);
        auto zp3_b  = broadcast_shift(m2, zp3, cat_lens);
        auto one_b  = broadcast_shift(m2, one, cat_lens);
        auto rq1    = add_quantize_slice(m2, d1, one_b, zp3_b, 0, 2);
        auto rq2    = add_quantize_slice(m2, d2, one_b, zp3_b, 2, 5);
        auto cat    = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), rq1, rq2);
        auto d3     = add_quantize_op(m2, "dequantizelinear", cat, scale3, zp3);
        m2.add_return({d3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_quantized_idempotent)
{
    migraphx::shape sh1{migraphx::shape::uint8_type, {2, 4}};
    migraphx::shape sh2{migraphx::shape::uint8_type, {3, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh1);
        auto x2     = m1.add_parameter("x2", sh2);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::uint8_t{5});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), d1, d2);
        auto q   = add_quantize_op(m1, "quantizelinear", cat, scale3, zp3);
        m1.add_return({q});
    }
    run_pass(m1);

    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

// A branch that is not dequantized leaves the scales alone; only the quantize is pushed through
TEST_CASE(concat_quantized_unquantized_input)
{
    migraphx::shape sh1{migraphx::shape::uint8_type, {2, 4}};
    migraphx::shape sh2{migraphx::shape::float_type, {3, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh1);
        auto x2     = m1.add_parameter("x2", sh2);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), d1, x2);
        auto q   = add_quantize_op(m1, "quantizelinear", cat, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        std::vector<std::size_t> cat_lens{5, 4};
        auto x1     = m2.add_parameter("x1", sh1);
        auto x2     = m2.add_parameter("x2", sh2);
        auto scale1 = m2.add_literal(0.02f);
        auto zp1    = m2.add_literal(std::uint8_t{10});
        auto scale3 = m2.add_literal(0.03f);
        auto zp3    = m2.add_literal(std::uint8_t{20});

        auto d1       = add_quantize_op(m2, "dequantizelinear", x1, scale1, zp1);
        auto scale3_b = broadcast_scale(m2, scale3, cat_lens, 0);
        auto zp3_b    = broadcast_shift(m2, zp3, cat_lens);
        auto q1       = add_quantize_slice(m2, d1, scale3_b, zp3_b, 0, 2);
        auto q2       = add_quantize_slice(m2, x2, scale3_b, zp3_b, 2, 5);
        auto cat      = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), q1, q2);
        m2.add_return({cat});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_quantized_int32_inputs)
{
    migraphx::shape sh1{migraphx::shape::int32_type, {2, 4}};
    migraphx::shape sh2{migraphx::shape::int32_type, {3, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", sh1);
        auto x2     = m1.add_parameter("x2", sh2);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::int32_t{10});
        auto scale2 = m1.add_literal(0.05f);
        auto zp2    = m1.add_literal(std::int32_t{5});
        auto scale3 = m1.add_literal(0.03f);
        auto zp3    = m1.add_literal(std::uint8_t{20});

        auto d1  = add_quantize_op(m1, "dequantizelinear", x1, scale1, zp1);
        auto d2  = add_quantize_op(m1, "dequantizelinear", x2, scale2, zp2);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), d1, d2);
        auto q   = add_quantize_op(m1, "quantizelinear", cat, scale3, zp3);
        m1.add_return({q});
    }

    migraphx::module m2;
    {
        std::vector<std::size_t> cat_lens{5, 4};
        auto x1     = m2.add_parameter("x1", sh1);
        auto x2     = m2.add_parameter("x2", sh2);
        auto scale1 = m2.add_literal(0.02f);
        auto zp1    = m2.add_literal(std::int32_t{10});
        auto scale2 = m2.add_literal(0.05f);
        auto zp2    = m2.add_literal(std::int32_t{5});
        auto scale3 = m2.add_literal(0.03f);
        auto zp3    = m2.add_literal(std::uint8_t{20});

        auto d1       = add_quantize_op(m2, "dequantizelinear", x1, scale1, zp1);
        auto d2       = add_quantize_op(m2, "dequantizelinear", x2, scale2, zp2);
        auto scale3_b = broadcast_scale(m2, scale3, cat_lens, 0);
        auto zp3_b    = broadcast_shift(m2, zp3, cat_lens);
        auto q1       = add_quantize_slice(m2, d1, scale3_b, zp3_b, 0, 2);
        auto q2       = add_quantize_slice(m2, d2, scale3_b, zp3_b, 2, 5);
        auto cat      = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), q1, q2);
        m2.add_return({cat});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

static migraphx::program concat_qdq_program(const migraphx::shape& sh1, const migraphx::shape& sh2)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x1     = mm->add_parameter("x1", sh1);
    auto x2     = mm->add_parameter("x2", sh2);
    auto scale1 = mm->add_literal(0.02f);
    auto zp1    = mm->add_literal(std::uint8_t{10});
    auto scale2 = mm->add_literal(0.05f);
    auto zp2    = mm->add_literal(std::uint8_t{5});
    auto scale3 = mm->add_literal(0.03f);
    auto zp3    = mm->add_literal(std::uint8_t{20});

    auto q1  = add_quantize_op(*mm, "quantizelinear", x1, scale1, zp1);
    auto d1  = add_quantize_op(*mm, "dequantizelinear", q1, scale1, zp1);
    auto q2  = add_quantize_op(*mm, "quantizelinear", x2, scale2, zp2);
    auto d2  = add_quantize_op(*mm, "dequantizelinear", q2, scale2, zp2);
    auto cat = mm->add_instruction(migraphx::make_op("concat", {{"axis", 0}}), d1, d2);
    auto q3  = add_quantize_op(*mm, "quantizelinear", cat, scale3, zp3);
    mm->add_return({q3});
    return p;
}

TEST_CASE(concat_correctness)
{
    migraphx::shape sh1{migraphx::shape::float_type, {2, 4}};
    migraphx::shape sh2{migraphx::shape::float_type, {3, 4}};

    auto p1 = concat_qdq_program(sh1, sh2);
    run_pass(*p1.get_main_module());
    auto p2 = concat_qdq_program(sh1, sh2);

    // Inputs inside the quantized ranges that do not land on rounding ties
    std::vector<float> v1(sh1.elements());
    std::iota(v1.begin(), v1.end(), 0);
    std::transform(v1.begin(), v1.end(), v1.begin(), [](float x) { return 0.13f * x + 0.007f; });
    std::vector<float> v2(sh2.elements());
    std::iota(v2.begin(), v2.end(), 0);
    std::transform(v2.begin(), v2.end(), v2.begin(), [](float x) { return 0.1f * x - 0.19f; });
    auto x1 = migraphx::argument(sh1, v1.data());
    auto x2 = migraphx::argument(sh2, v2.data());
    p1.compile(migraphx::make_target("ref"));
    p2.compile(migraphx::make_target("ref"));

    auto rv1 = p1.eval({{"x1", x1}, {"x2", x2}}).back().to_vector<std::uint8_t>();
    auto rv2 = p2.eval({{"x1", x1}, {"x2", x2}}).back().to_vector<std::uint8_t>();
    EXPECT(rv1 == rv2);
}

TEST_CASE(pooling_quantized)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 2, 4, 4}};
    migraphx::shape so{migraphx::shape::uint8_type, {1, 2, 1, 1}};

    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", sx);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.03f);
        auto zp2    = m1.add_literal(std::uint8_t{20});

        auto q1   = add_quantize_op(m1, "quantizelinear", x, scale1, zp1);
        auto d1   = add_quantize_op(m1, "dequantizelinear", q1, scale1, zp1);
        auto pool = m1.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::average}, {"lengths", {4, 4}}}),
            d1);
        auto q2 = add_quantize_op(m1, "quantizelinear", pool, scale2, zp2);
        m1.add_return({q2});
    }

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", sx);
        auto scale1 = m2.add_literal(0.02f);
        auto zp1    = m2.add_literal(std::uint8_t{10});
        auto scale2 = m2.add_literal(0.03f);
        auto zp2    = m2.add_literal(std::uint8_t{20});
        auto one    = m2.add_literal(1.0f);

        auto q1    = add_quantize_op(m2, "quantizelinear", x, scale1, zp1);
        auto zp1_b = broadcast_shift(m2, zp1, sx.lens());
        auto ratio = m2.add_instruction(migraphx::make_op("div"), scale1, scale2);
        auto d1    = add_quantize_op(m2, "dequantizelinear", q1, ratio, zp1_b);
        auto zp2_b = broadcast_shift(m2, zp2, so.lens());
        auto pool  = m2.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::average}, {"lengths", {4, 4}}}),
            d1);
        auto q2 = add_quantize_op(m2, "quantizelinear", pool, one, zp2_b);
        m2.add_return({q2});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// fp16 scales: the folded scale s1/s (1024 here) would overflow fp16 inputs before the averaging,
// so the rewritten pooling runs in float
TEST_CASE(pooling_quantized_fp16_scales)
{
    migraphx::shape sx{migraphx::shape::half_type, {1, 2, 4, 4}};
    migraphx::shape so{migraphx::shape::uint8_type, {1, 2, 1, 1}};
    migraphx::literal half_scale1{migraphx::shape{migraphx::shape::half_type}, {1.0f}};
    migraphx::literal half_scale2{migraphx::shape{migraphx::shape::half_type}, {1.0f / 1024}};

    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", sx);
        auto scale1 = m1.add_literal(half_scale1);
        auto zp1    = m1.add_literal(std::uint8_t{128});
        auto scale2 = m1.add_literal(half_scale2);
        auto zp2    = m1.add_literal(std::uint8_t{20});

        auto q1   = add_quantize_op(m1, "quantizelinear", x, scale1, zp1);
        auto d1   = add_quantize_op(m1, "dequantizelinear", q1, scale1, zp1);
        auto pool = m1.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::average}, {"lengths", {4, 4}}}),
            d1);
        auto q2 = add_quantize_op(m1, "quantizelinear", pool, scale2, zp2);
        m1.add_return({q2});
    }

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", sx);
        auto scale1 = m2.add_literal(half_scale1);
        auto zp1    = m2.add_literal(std::uint8_t{128});
        auto scale2 = m2.add_literal(half_scale2);
        auto zp2    = m2.add_literal(std::uint8_t{20});
        auto one    = m2.add_literal(1.0f);

        auto q1       = add_quantize_op(m2, "quantizelinear", x, scale1, zp1);
        auto zp1_b    = broadcast_shift(m2, zp1, sx.lens());
        auto scale1_f = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale1);
        auto scale2_f = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale2);
        auto ratio = m2.add_instruction(migraphx::make_op("div"), scale1_f, scale2_f);
        auto d1    = add_quantize_op(m2, "dequantizelinear", q1, ratio, zp1_b);
        auto zp2_b = broadcast_shift(m2, zp2, so.lens());
        auto pool  = m2.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::average}, {"lengths", {4, 4}}}),
            d1);
        auto q2 = add_quantize_op(m2, "quantizelinear", pool, one, zp2_b);
        m2.add_return({q2});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// The output scale is computed after the dequantizelinear, where the folded scale is inserted, so
// the rewrite uses its value
TEST_CASE(pooling_quantized_late_output_scale)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 2, 4, 4}};
    migraphx::shape so{migraphx::shape::uint8_type, {1, 2, 1, 1}};

    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", sx);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.03);
        auto zp2    = m1.add_literal(std::uint8_t{20});

        auto q1       = add_quantize_op(m1, "quantizelinear", x, scale1, zp1);
        auto d1       = add_quantize_op(m1, "dequantizelinear", q1, scale1, zp1);
        auto scale2_f = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scale2);
        auto pool = m1.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::average}, {"lengths", {4, 4}}}),
            d1);
        auto q2 = add_quantize_op(m1, "quantizelinear", pool, scale2_f, zp2);
        m1.add_return({q2});
    }

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", sx);
        auto scale1 = m2.add_literal(0.02f);
        auto zp1    = m2.add_literal(std::uint8_t{10});
        auto zp2    = m2.add_literal(std::uint8_t{20});
        auto scale2 = m2.add_literal(0.03f);
        auto one    = m2.add_literal(1.0f);

        auto q1    = add_quantize_op(m2, "quantizelinear", x, scale1, zp1);
        auto zp1_b = broadcast_shift(m2, zp1, sx.lens());
        auto ratio = m2.add_instruction(migraphx::make_op("div"), scale1, scale2);
        auto d1    = add_quantize_op(m2, "dequantizelinear", q1, ratio, zp1_b);
        auto zp2_b = broadcast_shift(m2, zp2, so.lens());
        auto pool  = m2.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::average}, {"lengths", {4, 4}}}),
            d1);
        auto q2 = add_quantize_op(m2, "quantizelinear", pool, one, zp2_b);
        m2.add_return({q2});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// Two pools in a row with the same scale: rewriting the second pool too would make the pair
// between them q(1) -> dq(1), which remove_qdq_pairs would remove with its rounding. Only the
// first pool is rewritten; the pair q(1) -> dq(0.5) between them stays.
TEST_CASE(pooling_quantized_consecutive)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 1, 4, 4}};
    migraphx::shape s1{migraphx::shape::uint8_type, {1, 1, 2, 2}};

    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", sx);
        auto scale = m1.add_literal(0.5f);
        auto zp    = m1.add_literal(std::uint8_t{10});

        auto q1 = add_quantize_op(m1, "quantizelinear", x, scale, zp);
        auto d1 = add_quantize_op(m1, "dequantizelinear", q1, scale, zp);
        auto pool1 =
            m1.add_instruction(migraphx::make_op("pooling",
                                                 {{"mode", migraphx::op::pooling_mode::average},
                                                  {"lengths", {2, 2}},
                                                  {"stride", {2, 2}}}),
                               d1);
        auto q2    = add_quantize_op(m1, "quantizelinear", pool1, scale, zp);
        auto d2    = add_quantize_op(m1, "dequantizelinear", q2, scale, zp);
        auto pool2 = m1.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::average}, {"lengths", {2, 2}}}),
            d2);
        auto q3 = add_quantize_op(m1, "quantizelinear", pool2, scale, zp);
        m1.add_return({q3});
    }

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", sx);
        auto scale = m2.add_literal(0.5f);
        auto zp    = m2.add_literal(std::uint8_t{10});
        auto one   = m2.add_literal(1.0f);

        auto q1    = add_quantize_op(m2, "quantizelinear", x, scale, zp);
        auto zp_b1 = broadcast_shift(m2, zp, sx.lens());
        auto ratio = m2.add_instruction(migraphx::make_op("div"), scale, scale);
        auto d1    = add_quantize_op(m2, "dequantizelinear", q1, ratio, zp_b1);
        auto zp_b2 = broadcast_shift(m2, zp, s1.lens());
        auto pool1 =
            m2.add_instruction(migraphx::make_op("pooling",
                                                 {{"mode", migraphx::op::pooling_mode::average},
                                                  {"lengths", {2, 2}},
                                                  {"stride", {2, 2}}}),
                               d1);
        auto q2    = add_quantize_op(m2, "quantizelinear", pool1, one, zp_b2);
        auto d2    = add_quantize_op(m2, "dequantizelinear", q2, scale, zp);
        auto pool2 = m2.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::average}, {"lengths", {2, 2}}}),
            d2);
        auto q3 = add_quantize_op(m2, "quantizelinear", pool2, scale, zp);
        m2.add_return({q3});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// Max pooling commutes with the quantize rounding and clamp, so it is left to remove_qdq_pairs.
TEST_CASE(pooling_max_not_rewritten)
{
    migraphx::shape sh{migraphx::shape::uint8_type, {1, 2, 4, 4}};

    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", sh);
        auto scale1 = m1.add_literal(0.02f);
        auto zp1    = m1.add_literal(std::uint8_t{10});
        auto scale2 = m1.add_literal(0.03f);
        auto zp2    = m1.add_literal(std::uint8_t{20});

        auto d1   = add_quantize_op(m1, "dequantizelinear", x, scale1, zp1);
        auto pool = m1.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::max}, {"lengths", {4, 4}}}),
            d1);
        auto q = add_quantize_op(m1, "quantizelinear", pool, scale2, zp2);
        m1.add_return({q});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_lrn_keeps_pair)
{
    // lrn is not quantized, so the pair rounds and clips the values that lrn computes on
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 3, 3}};

    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto scale1 = m1.add_literal(0.5f);
        auto zero1  = m1.add_literal(std::uint8_t{3});
        auto scale2 = m1.add_literal(0.25f);
        auto zero2  = m1.add_literal(std::uint8_t{5});
        auto q1     = add_quantize_op(m1, "quantizelinear", x, scale1, zero1);
        auto d1     = add_quantize_op(m1, "dequantizelinear", q1, scale1, zero1);
        auto lrn    = m1.add_instruction(
            migraphx::make_op("lrn",
                              {{"alpha", 0.0001}, {"beta", 0.75}, {"bias", 1.0}, {"size", 3}}),
            d1);
        auto q2 = add_quantize_op(m1, "quantizelinear", lrn, scale2, zero2);
        auto d2 = add_quantize_op(m1, "dequantizelinear", q2, scale2, zero2);
        m1.add_return({d2});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_reduce_mean_keeps_pair)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 3, 3}};

    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto scale1 = m1.add_literal(0.5f);
        auto zero1  = m1.add_literal(std::uint8_t{3});
        auto scale2 = m1.add_literal(0.25f);
        auto zero2  = m1.add_literal(std::uint8_t{5});
        auto q1     = add_quantize_op(m1, "quantizelinear", x, scale1, zero1);
        auto d1     = add_quantize_op(m1, "dequantizelinear", q1, scale1, zero1);
        auto rm     = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {2, 3}}}), d1);
        auto q2     = add_quantize_op(m1, "quantizelinear", rm, scale2, zero2);
        auto d2     = add_quantize_op(m1, "dequantizelinear", q2, scale2, zero2);
        m1.add_return({d2});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_add_relu_keeps_pairs)
{
    // The add is not quantized (relu comes before the quantizelinear), and the uint8 clip of
    // each input is part of the result
    migraphx::shape s{migraphx::shape::float_type, {2, 4}};

    migraphx::module m1;
    {
        auto x1     = m1.add_parameter("x1", s);
        auto x2     = m1.add_parameter("x2", s);
        auto scale1 = m1.add_literal(0.5f);
        auto scale2 = m1.add_literal(0.25f);
        auto scale3 = m1.add_literal(0.125f);
        auto zero   = m1.add_literal(std::uint8_t{1});
        auto q1     = add_quantize_op(m1, "quantizelinear", x1, scale1, zero);
        auto d1     = add_quantize_op(m1, "dequantizelinear", q1, scale1, zero);
        auto q2     = add_quantize_op(m1, "quantizelinear", x2, scale2, zero);
        auto d2     = add_quantize_op(m1, "dequantizelinear", q2, scale2, zero);
        auto add    = m1.add_instruction(migraphx::make_op("add"), d1, d2);
        auto relu   = m1.add_instruction(migraphx::make_op("relu"), add);
        auto q3     = add_quantize_op(m1, "quantizelinear", relu, scale3, zero);
        auto d3     = add_quantize_op(m1, "dequantizelinear", q3, scale3, zero);
        m1.add_return({d3});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_max_pool_keeps_pair)
{
    // Max pooling does more than move data, so the pair before it stays
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 4, 4}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q1    = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d1    = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto pool = m1.add_instruction(migraphx::make_op("pooling",
                                                         {{"mode", migraphx::op::pooling_mode::max},
                                                          {"padding", {0, 0, 0, 0}},
                                                          {"stride", {2, 2}},
                                                          {"lengths", {2, 2}},
                                                          {"dilations", {1, 1}}}),
                                       d1);
        auto q2   = add_quantize_op(m1, "quantizelinear", pool, scale, zero);
        auto d2   = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        m1.add_return({d2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_channel_shuffle_removes_pair)
{
    // A channel shuffle followed by a concat and a quantizelinear with the same scale
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};

    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto y     = m1.add_parameter("y", s);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q1    = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d1    = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 2, 2, 2}}}), d1);
        auto t  = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3, 4}}}), r1);
        auto r2  = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 2, 2}}}), t);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), r2, y);
        auto q2  = add_quantize_op(m1, "quantizelinear", cat, scale, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        m1.add_return({d2});
    }

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", s);
        auto y     = m2.add_parameter("y", s);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{1});
        auto r1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 2, 2, 2}}}), x);
        auto t  = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3, 4}}}), r1);
        auto r2  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 2, 2}}}), t);
        auto cat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), r2, y);
        auto q2  = add_quantize_op(m2, "quantizelinear", cat, scale, zero);
        auto d2  = add_quantize_op(m2, "dequantizelinear", q2, scale, zero);
        m2.add_return({d2});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_per_channel_transpose_keeps_pair)
{
    // After the transpose the per-channel scales no longer line up element by element
    migraphx::shape s{migraphx::shape::float_type, {1, 2, 2, 2}};

    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto scale =
            m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {2}}, {0.5f, 0.25f}});
        auto zero = m1.add_literal(migraphx::literal{{migraphx::shape::int8_type, {2}}, {1, 1}});
        auto q1   = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d1   = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto t =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), d1);
        auto q2 = add_quantize_op(m1, "quantizelinear", t, scale, zero, 3);
        auto d2 = add_quantize_op(m1, "dequantizelinear", q2, scale, zero, 3);
        m1.add_return({d2});
    }
    migraphx::module m2 = m1;

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_kept_pair_not_reused)
{
    // The returned pair is kept, and relu(x) must still read x unrounded
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q     = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d     = add_quantize_op(m1, "dequantizelinear", q, scale, zero);
        auto relu  = m1.add_instruction(migraphx::make_op("relu"), x);
        m1.add_return({d, relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_kept_concat_pair_no_zero_point)
{
    // The kept quantizelinear after the concat has no zero point
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto y     = m1.add_parameter("y", s);
        auto scale = m1.add_literal(0.5f);
        auto relu  = m1.add_instruction(migraphx::make_op("relu"), y);
        auto cat   = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, relu);
        auto q     = add_quantize_op(m1, "quantizelinear", cat, scale);
        auto d     = add_quantize_op(m1, "dequantizelinear", q, scale);
        m1.add_return({d});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_implicit_return_keeps_pair)
{
    // The last instruction is an output even without a return
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", {migraphx::shape::float_type, {1, 4, 2, 2}});
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q     = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d     = add_quantize_op(m1, "dequantizelinear", q, scale, zero);
        m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 16}}}), d);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_requantized_different_scale_keeps_pair)
{
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", {migraphx::shape::float_type, {1, 4, 2, 2}});
        auto scale1 = m1.add_literal(0.5f);
        auto scale2 = m1.add_literal(0.25f);
        auto zero   = m1.add_literal(std::int8_t{1});
        auto q1     = add_quantize_op(m1, "quantizelinear", x, scale1, zero);
        auto d1     = add_quantize_op(m1, "dequantizelinear", q1, scale1, zero);
        auto q2     = add_quantize_op(m1, "quantizelinear", d1, scale2, zero);
        auto d2     = add_quantize_op(m1, "dequantizelinear", q2, scale2, zero);
        m1.add_return({d2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_requantized_one_use_keeps_pair)
{
    // Only one of the two uses is requantized
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", {migraphx::shape::float_type, {1, 4, 2, 2}});
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q1    = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d1    = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto q2    = add_quantize_op(m1, "quantizelinear", d1, scale, zero);
        auto d2    = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        auto relu  = m1.add_instruction(migraphx::make_op("relu"), d1);
        m1.add_return({d2, relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_per_channel_other_axis_keeps_pair)
{
    // The same scale values on axis 1 and on axis 2 scale different elements
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", {migraphx::shape::float_type, {1, 2, 2}});
        auto scale = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {2}}, {1, 2}});
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q1    = add_quantize_op(m1, "quantizelinear", x, scale, zero, 1);
        auto d1    = add_quantize_op(m1, "dequantizelinear", q1, scale, zero, 1);
        auto q2    = add_quantize_op(m1, "quantizelinear", d1, scale, zero, 2);
        auto d2    = add_quantize_op(m1, "dequantizelinear", q2, scale, zero, 2);
        m1.add_return({d2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_zero_point_other_axis_keeps_pair)
{
    // The same zero point values on axis 1 and on axis 2 shift different elements
    migraphx::shape s{migraphx::shape::float_type, {1, 2, 2}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto scale = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), m1.add_literal(1.0f));
        auto zero = m1.add_literal(migraphx::literal{{migraphx::shape::uint8_type, {2}}, {0, 100}});
        auto zero1 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", s.lens()}}), zero);
        auto zero2 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", s.lens()}}), zero);
        auto q1 = m1.add_instruction(migraphx::make_op("quantizelinear"), x, scale, zero1);
        auto d1 = m1.add_instruction(migraphx::make_op("dequantizelinear"), q1, scale, zero1);
        auto q2 = m1.add_instruction(migraphx::make_op("quantizelinear"), d1, scale, zero2);
        auto d2 = m1.add_instruction(migraphx::make_op("dequantizelinear"), q2, scale, zero2);
        m1.add_return({d2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_kept_split_pair_not_reused)
{
    // The kept pair's quantizelinear forks through skip ops to two dequantizelinears
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto scale = m1.add_literal(1.0f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q     = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto r     = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 16}}}), q);
        std::vector<migraphx::instruction_ref> outs;
        for(int i : {0, 8})
        {
            auto sl = m1.add_instruction(
                migraphx::make_op("slice", {{"axes", {1}}, {"starts", {i}}, {"ends", {i + 8}}}), r);
            outs.push_back(m1.add_instruction(
                migraphx::make_op("dequantizelinear"),
                sl,
                m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 8}}}),
                                   scale),
                m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 8}}}),
                                   zero)));
        }
        outs.push_back(m1.add_instruction(migraphx::make_op("relu"), x));
        m1.add_return(outs);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_kept_reshaped_pair_not_reused)
{
    // A reshape between the kept pair's quantizelinear and dequantizelinear
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q     = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto r     = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 16}}}), q);
        auto d     = m1.add_instruction(
            migraphx::make_op("dequantizelinear"),
            r,
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 16}}}), scale),
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 16}}}), zero));
        auto relu = m1.add_instruction(migraphx::make_op("relu"), x);
        m1.add_return({d, relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_where_condition_keeps_pair)
{
    // The dequantized value selects; it is not the data
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto a     = m1.add_parameter("a", s);
        auto b     = m1.add_parameter("b", s);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q1    = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d1    = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto w     = m1.add_instruction(migraphx::make_op("where"), d1, a, b);
        auto q2    = add_quantize_op(m1, "quantizelinear", w, scale, zero);
        auto d2    = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        m1.add_return({d2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_moved_then_computed_keeps_pair)
{
    // The flatten moves data, but the relu after it is not requantized
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q     = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d     = add_quantize_op(m1, "dequantizelinear", q, scale, zero);
        auto f     = m1.add_instruction(migraphx::make_op("flatten", {{"axis", 1}}), d);
        auto relu  = m1.add_instruction(migraphx::make_op("relu"), f);
        m1.add_return({relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_gather_pad_removes_pair)
{
    // gather and pad copy their data input, and the quantizelinear after them repeats the rounding
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto idx   = m1.add_literal(migraphx::literal{{migraphx::shape::int32_type, {2}}, {3, 1}});
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q1    = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d1    = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto g     = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), d1, idx);
        auto pad =
            m1.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 1, 1, 0, 0, 1, 1}}}), g);
        auto q2 = add_quantize_op(m1, "quantizelinear", pad, scale, zero);
        auto d2 = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        m1.add_return({d2});
    }

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", s);
        auto idx   = m2.add_literal(migraphx::literal{{migraphx::shape::int32_type, {2}}, {3, 1}});
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{1});
        auto g     = m2.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), x, idx);
        auto pad =
            m2.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 1, 1, 0, 0, 1, 1}}}), g);
        auto q2 = add_quantize_op(m2, "quantizelinear", pad, scale, zero);
        auto d2 = add_quantize_op(m2, "dequantizelinear", q2, scale, zero);
        m2.add_return({d2});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_slice_concat_diamond_removes_pair)
{
    // Both halves of the split reach the same quantizelinear
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q1    = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d1    = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto s1    = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), d1);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), d1);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), s2, s1);
        auto q2  = add_quantize_op(m1, "quantizelinear", cat, scale, zero);
        auto d2  = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        m1.add_return({d2});
    }

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", s);
        auto scale = m2.add_literal(0.5f);
        auto zero  = m2.add_literal(std::int8_t{1});
        auto s1    = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), x);
        auto s2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), x);
        auto cat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), s2, s1);
        auto q2  = add_quantize_op(m2, "quantizelinear", cat, scale, zero);
        auto d2  = add_quantize_op(m2, "dequantizelinear", q2, scale, zero);
        m2.add_return({d2});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(qdq_scatter_updates_keeps_pair)
{
    // Only input 0 of a data movement op is followed
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", s);
        auto data = m1.add_parameter("data", s);
        auto indices =
            m1.add_literal(migraphx::literal{{migraphx::shape::int32_type, {1, 4, 2, 2}},
                                             {1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1}});
        auto scale = m1.add_literal(0.5f);
        auto zero  = m1.add_literal(std::int8_t{1});
        auto q1    = add_quantize_op(m1, "quantizelinear", x, scale, zero);
        auto d1    = add_quantize_op(m1, "dequantizelinear", q1, scale, zero);
        auto sc =
            m1.add_instruction(migraphx::make_op("scatter_none", {{"axis", 3}}), data, indices, d1);
        auto q2 = add_quantize_op(m1, "quantizelinear", sc, scale, zero);
        auto d2 = add_quantize_op(m1, "dequantizelinear", q2, scale, zero);
        m1.add_return({d2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// E8M0 scales expanded to blocks of 32 as the dequantizelinear builder does reach quant_dot as
// e8m0, with no conversion in between
TEST_CASE(fp4x2_quant_dot_e8m0_scales)
{
    migraphx::shape shape_packed_a{migraphx::shape::fp4x2_type, {2, 32}};
    migraphx::shape shape_packed_b{migraphx::shape::fp4x2_type, {64, 4}};
    migraphx::shape shape_scales_a{migraphx::shape::fp8e8m0fnu_type, {2, 2}};
    migraphx::shape shape_scales_b{migraphx::shape::fp8e8m0fnu_type, {2, 8}};
    auto dequantize =
        migraphx::make_op("dequantizelinear", {{"out_type", migraphx::shape::float_type}});

    migraphx::module m1;
    {
        auto packed_a = m1.add_parameter("input", shape_packed_a);
        auto packed_b = m1.add_parameter("weights", shape_packed_b);
        auto scale_a  = m1.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m1.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m1.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 32}}}), sa);
        sa      = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64}}}), sa);
        auto sb = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 8}}}), sb);
        sb        = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 8}}}), sb);
        auto dq_a = m1.add_instruction(dequantize, unpack_a, sa);
        auto dq_b = m1.add_instruction(dequantize, unpack_b, sb);
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), dq_a, dq_b);
        m1.add_return({dot});
    }

    migraphx::module m2;
    {
        auto packed_a = m2.add_parameter("input", shape_packed_a);
        auto packed_b = m2.add_parameter("weights", shape_packed_b);
        auto scale_a  = m2.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m2.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m2.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 32}}}), sa);
        sa      = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64}}}), sa);
        auto sb = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        sb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 8}}}), sb);
        sb = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 8}}}), sb);
        auto quant_dot =
            m2.add_instruction(migraphx::make_op("quant_dot"), unpack_a, unpack_b, sa, sb);
        m2.add_return({quant_dot});
    }

    run_pass(m1);
    EXPECT(m1 == m2);
}

// quant_dot needs both scales of one type, so an e8m0 scale next to a float one is converted
static void check_fp4x2_quant_dot_mixed_scales(migraphx::shape::type_t type_a,
                                               migraphx::shape::type_t type_b)
{
    migraphx::shape shape_packed_a{migraphx::shape::fp4x2_type, {2, 32}};
    migraphx::shape shape_packed_b{migraphx::shape::fp4x2_type, {64, 4}};
    migraphx::shape shape_scales_a{type_a, {2, 2}};
    migraphx::shape shape_scales_b{type_b, {2, 8}};
    auto to_float = migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}});
    auto make_dq  = [](migraphx::shape::type_t t) {
        if(t == migraphx::shape::fp8e8m0fnu_type)
            return migraphx::make_op("dequantizelinear",
                                     {{"out_type", migraphx::shape::float_type}});
        return migraphx::make_op("dequantizelinear");
    };

    auto build = [&](migraphx::module& m, bool quantized) {
        auto packed_a = m.add_parameter("input", shape_packed_a);
        auto packed_b = m.add_parameter("weights", shape_packed_b);
        auto scale_a  = m.add_parameter("scale_a", shape_scales_a);
        auto scale_b  = m.add_parameter("scale_b", shape_scales_b);

        auto unpack_a = m.add_instruction(migraphx::make_op("unpack_fp4"), packed_a);
        auto unpack_b = m.add_instruction(migraphx::make_op("unpack_fp4"), packed_b);
        auto sa       = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), scale_a);
        sa = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 32}}}), sa);
        sa = m.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64}}}), sa);
        auto sb = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), scale_b);
        sb = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 8}}}), sb);
        sb = m.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 8}}}), sb);
        if(not quantized)
        {
            auto dq_a = m.add_instruction(make_dq(type_a), unpack_a, sa);
            auto dq_b = m.add_instruction(make_dq(type_b), unpack_b, sb);
            m.add_return({m.add_instruction(migraphx::make_op("dot"), dq_a, dq_b)});
            return;
        }
        if(type_a == migraphx::shape::fp8e8m0fnu_type)
            sa = m.add_instruction(to_float, sa);
        if(type_b == migraphx::shape::fp8e8m0fnu_type)
            sb = m.add_instruction(to_float, sb);
        m.add_return(
            {m.add_instruction(migraphx::make_op("quant_dot"), unpack_a, unpack_b, sa, sb)});
    };

    migraphx::module m1;
    build(m1, false);
    migraphx::module m2;
    build(m2, true);

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fp4x2_quant_dot_mixed_scales)
{
    check_fp4x2_quant_dot_mixed_scales(migraphx::shape::fp8e8m0fnu_type,
                                       migraphx::shape::float_type);
}

TEST_CASE(fp4x2_quant_dot_mixed_scales_e8m0_second)
{
    check_fp4x2_quant_dot_mixed_scales(migraphx::shape::float_type,
                                       migraphx::shape::fp8e8m0fnu_type);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
