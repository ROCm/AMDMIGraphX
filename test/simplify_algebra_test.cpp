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
#include <migraphx/simplify_algebra.hpp>
#include <migraphx/rewrite_convolution.hpp>
#include <migraphx/fuse_pointwise.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/instruction.hpp>
#include <basic_ops.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/normalize_ops.hpp>
#include <test.hpp>
#include <pointwise.hpp>

static void run_pass(migraphx::module& m)
{
    migraphx::run_passes(m, {migraphx::simplify_algebra{}, migraphx::dead_code_elimination{}});
}

TEST_CASE(simplify_add1)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m1.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto one  = m1.add_literal(1);
        auto two  = m1.add_literal(2);
        auto sum1 = m1.add_instruction(migraphx::make_op("add"), x, one);
        auto sum2 = m1.add_instruction(migraphx::make_op("add"), y, two);
        auto sum3 = m1.add_instruction(migraphx::make_op("add"), sum1, sum2);
        m1.add_instruction(pass_op{}, sum3);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto one  = m2.add_literal(1);
        auto two  = m2.add_literal(2);
        auto sum1 = m2.add_instruction(migraphx::make_op("add"), one, two);
        auto sum2 = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto sum3 = m2.add_instruction(migraphx::make_op("add"), sum2, sum1);
        m2.add_instruction(pass_op{}, sum3);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add2)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m1.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto one  = m1.add_literal(1);
        auto two  = m1.add_literal(2);
        auto sum1 = m1.add_instruction(migraphx::make_op("add"), one, x);
        auto sum2 = m1.add_instruction(migraphx::make_op("add"), two, y);
        auto sum3 = m1.add_instruction(migraphx::make_op("add"), sum1, sum2);
        m1.add_instruction(pass_op{}, sum3);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto one  = m2.add_literal(1);
        auto two  = m2.add_literal(2);
        auto sum1 = m2.add_instruction(migraphx::make_op("add"), one, two);
        auto sum2 = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto sum3 = m2.add_instruction(migraphx::make_op("add"), sum2, sum1);
        m2.add_instruction(pass_op{}, sum3);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add3)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto one  = m1.add_literal(1);
        auto two  = m1.add_literal(2);
        auto sum1 = m1.add_instruction(migraphx::make_op("add"), one, x);
        auto sum2 = m1.add_instruction(migraphx::make_op("add"), one, two);
        auto sum3 = m1.add_instruction(migraphx::make_op("add"), sum1, sum2);
        m1.add_instruction(pass_op{}, sum3);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto one  = m2.add_literal(1);
        auto two  = m2.add_literal(2);
        auto sum1 = m2.add_instruction(migraphx::make_op("add"), one, two);
        auto sum2 = m2.add_instruction(migraphx::make_op("add"), one, sum1);
        auto sum3 = m2.add_instruction(migraphx::make_op("add"), x, sum2);
        m2.add_instruction(pass_op{}, sum3);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_zero_add_constant)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero = m1.add_literal(0);
        m1.add_instruction(migraphx::make_op("add"), zero, x);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        m2.add_instruction(migraphx::make_op("identity"), x);
    }

    migraphx::module m3;
    {
        auto x    = m3.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero = m3.add_literal(0);
        m3.add_instruction(migraphx::make_op("add"), x, zero);
    }
    run_pass(m3);

    EXPECT((m1 == m2) and (m2 == m3));
}

TEST_CASE(simplify_add_broadcast1)
{
    migraphx::shape inner{migraphx::shape::int32_type, {2}};
    migraphx::shape outer{migraphx::shape::int32_type, {1, 2, 3, 3}};
    auto b = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}});
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", outer);
        auto y    = m1.add_parameter("y", outer);
        auto one  = m1.add_literal({inner, {1, 1}});
        auto oneb = m1.add_instruction(b, one);
        auto two  = m1.add_literal({inner, {2, 2}});
        auto twob = m1.add_instruction(b, two);
        auto sum1 = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto sum2 = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto sum3 = m1.add_instruction(migraphx::make_op("add"), sum1, sum2);
        m1.add_instruction(pass_op{}, sum3);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", outer);
        auto y     = m2.add_parameter("y", outer);
        auto one   = m2.add_literal({inner, {1, 1}});
        auto two   = m2.add_literal({inner, {2, 2}});
        auto sum1  = m2.add_instruction(migraphx::make_op("add"), one, two);
        auto sum1b = m2.add_instruction(b, sum1);
        auto sum2  = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto sum3  = m2.add_instruction(migraphx::make_op("add"), sum2, sum1b);
        m2.add_instruction(pass_op{}, sum3);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add_broadcast2)
{
    migraphx::shape inner{migraphx::shape::int32_type, {2}};
    migraphx::shape outer{migraphx::shape::int32_type, {1, 2, 3, 3}};
    auto b              = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}});
    auto create_program = [&] {
        migraphx::module m;
        auto x    = m.add_parameter("x", outer);
        auto y    = m.add_parameter("y", outer);
        auto one  = m.add_literal({inner, {1, 1}});
        auto oneb = m.add_instruction(b, one);
        auto two  = m.add_literal({outer, {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}});
        auto sum1 = m.add_instruction(migraphx::make_op("add"), x, y);
        auto sum2 = m.add_instruction(migraphx::make_op("add"), oneb, two);
        auto sum3 = m.add_instruction(migraphx::make_op("add"), sum2, sum1);
        m.add_instruction(pass_op{}, sum3);
        return m;
    };
    migraphx::module m1 = create_program();
    run_pass(m1);

    migraphx::module m2 = create_program();
    EXPECT(m1 == m2);
}

// TODO: Add test case
// TEST_CASE(simplify_add4)
[[maybe_unused]] static void simplify_add4()
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m1.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto one  = m1.add_literal(1);
        auto two  = m1.add_literal(2);
        auto sum1 = m1.add_instruction(migraphx::make_op("add"), one, x);
        auto sum2 = m1.add_instruction(migraphx::make_op("add"), sum1, y);
        auto sum3 = m1.add_instruction(migraphx::make_op("add"), sum2, two);
        m1.add_instruction(pass_op{}, sum3);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto one  = m2.add_literal(1);
        auto two  = m2.add_literal(2);
        auto sum1 = m2.add_instruction(migraphx::make_op("add"), one, two);
        auto sum2 = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto sum3 = m2.add_instruction(migraphx::make_op("add"), sum2, sum1);
        m2.add_instruction(pass_op{}, sum3);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_mul_conv1)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::int32_type, {1, 128, 28, 28}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {256, 128, 3, 3}}));
    auto conv = m.add_instruction(
        migraphx::make_op("convolution",
                          {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
        x,
        w);
    auto a = m.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {256}}));
    auto b = m.add_instruction(
        migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 256, 14, 14}}}), a);
    auto mul = m.add_instruction(migraphx::make_op("mul"), conv, b);
    m.add_instruction(pass_op{}, mul);
    EXPECT(conv->outputs().front()->name() == "mul");
    run_pass(m);
    auto new_conv =
        std::find_if(m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; });
    EXPECT(new_conv->outputs().front()->name() != "mul");
}

TEST_CASE(simplify_mul_conv2)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::int32_type, {1, 128, 28, 28}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {256, 128, 3, 3}}));
    auto conv = m.add_instruction(
        migraphx::make_op("convolution",
                          {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
        x,
        w);
    auto a      = m.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {256}}));
    auto unsq_a = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1, 2}}}), a);
    auto b      = m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", {1, 256, 14, 14}}}), unsq_a);
    auto mul = m.add_instruction(migraphx::make_op("mul"), conv, b);
    m.add_instruction(pass_op{}, mul);
    EXPECT(conv->outputs().front()->name() == "mul");
    run_pass(m);
    auto new_conv =
        std::find_if(m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; });
    EXPECT(new_conv->outputs().front()->name() != "mul");
}

// len = 1 case
TEST_CASE(simplify_mul_conv3)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::int32_type, {1, 128, 28, 28}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {256, 128, 3, 3}}));
    auto conv = m.add_instruction(
        migraphx::make_op("convolution",
                          {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
        x,
        w);
    auto a = m.add_literal(
        migraphx::generate_literal({migraphx::shape::int32_type, {256, 1, 1}, {1, 18, 1}}));
    auto b =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 256, 14, 14}}}), a);
    auto mul = m.add_instruction(migraphx::make_op("mul"), conv, b);
    m.add_instruction(pass_op{}, mul);
    EXPECT(conv->outputs().front()->name() == "mul");
    run_pass(m);
    auto new_conv =
        std::find_if(m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; });
    EXPECT(new_conv->outputs().front()->name() != "mul");
}

// Previously broadcasted literal case, should skip
TEST_CASE(simplify_mul_conv_skip1)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::int32_type, {1, 128, 28, 28}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {256, 128, 3, 3}}));
    auto conv = m.add_instruction(
        migraphx::make_op("convolution",
                          {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
        x,
        w);
    auto a = m.add_literal(
        migraphx::generate_literal({migraphx::shape::int32_type, {256, 14, 14}, {1, 0, 0}}));
    auto b = m.add_instruction(
        migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 256, 14, 14}}}), a);
    auto mul = m.add_instruction(migraphx::make_op("mul"), conv, b);
    m.add_instruction(pass_op{}, mul);
    EXPECT(conv->outputs().front()->name() == "mul");
    run_pass(m);
    auto new_conv =
        std::find_if(m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; });
    EXPECT(new_conv->outputs().front()->name() == "mul");
}

// Another previously broadcasted literal case, should skip
TEST_CASE(simplify_mul_conv_skip2)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::int32_type, {1, 128, 28, 28}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {256, 128, 3, 3}}));
    auto conv = m.add_instruction(
        migraphx::make_op("convolution",
                          {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
        x,
        w);
    auto a = m.add_literal(
        migraphx::generate_literal({migraphx::shape::int32_type, {256, 14, 14}, {1, 0, 0}}));
    auto b =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 256, 14, 14}}}), a);
    auto mul = m.add_instruction(migraphx::make_op("mul"), conv, b);
    m.add_instruction(pass_op{}, mul);
    EXPECT(conv->outputs().front()->name() == "mul");
    run_pass(m);
    auto new_conv =
        std::find_if(m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; });
    EXPECT(new_conv->outputs().front()->name() == "mul");
}

TEST_CASE(simplify_mul_slice_conv1)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 1024, 17, 17}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::int32_type, {768, 1024, 1, 1}}));
        auto conv   = m1.add_instruction(migraphx::make_op("convolution"), x, w);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {384}}}), conv);
        auto a = m1.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}));
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 384, 17, 17}}}), a);
        auto mul    = m1.add_instruction(migraphx::make_op("mul"), slice1, b);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {384}}, {"ends", {768}}}), conv);
        auto add = m1.add_instruction(migraphx::make_op("add"), mul, slice2);
        m1.add_instruction(pass_op{}, add);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1, 1024, 17, 17}});
        auto w = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::int32_type, {768, 1024, 1, 1}}));
        auto wslice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {384}}}), w);
        auto a = m2.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}));
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {384, 1024, 1, 1}}}), a);
        auto mul     = m2.add_instruction(migraphx::make_op("mul"), b, wslice1);
        auto wslice2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {384}}, {"ends", {768}}}), w);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), mul, wslice2);
        auto conv   = m2.add_instruction(migraphx::make_op("convolution"), x, concat);
        auto slice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {384}}}), conv);
        auto slice2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {384}}, {"ends", {768}}}), conv);
        auto add = m2.add_instruction(migraphx::make_op("add"), slice1, slice2);
        m2.add_instruction(pass_op{}, add);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_mul_slice_conv_overlapping_slice)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 1024, 17, 17}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::int32_type, {768, 1024, 1, 1}}));
        auto conv   = m1.add_instruction(migraphx::make_op("convolution"), x, w);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {384}}}), conv);
        auto a = m1.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}));
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 384, 17, 17}}}), a);
        auto mul    = m1.add_instruction(migraphx::make_op("mul"), slice1, b);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {383}}, {"ends", {767}}}), conv);
        auto add = m1.add_instruction(migraphx::make_op("add"), mul, slice2);
        m1.add_instruction(pass_op{}, add);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_mul_slice_conv_not_all_slice)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 1024, 17, 17}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::int32_type, {768, 1024, 1, 1}}));
        auto conv   = m1.add_instruction(migraphx::make_op("convolution"), x, w);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {384}}}), conv);
        auto a = m1.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}));
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 384, 17, 17}}}), a);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), slice1, b);
        auto c   = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::int32_type, {1, 768, 17, 17}}));
        auto add    = m1.add_instruction(migraphx::make_op("add"), conv, c);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), mul, add);
        m1.add_instruction(pass_op{}, concat);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_mul_add)
{
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto one = m1.add_literal(3);
        auto two = m1.add_literal(2);
        auto sum = m1.add_instruction(migraphx::make_op("add"), one, x);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), sum, two);
        m1.add_instruction(pass_op{}, mul);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto one  = m2.add_literal(3);
        auto two  = m2.add_literal(2);
        auto mul1 = m2.add_instruction(migraphx::make_op("mul"), two, x);
        auto mul2 = m2.add_instruction(migraphx::make_op("mul"), two, one);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), mul1, mul2);
        m2.add_instruction(pass_op{}, sum);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_dot_add)
{
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one = m1.add_literal(get_2x2());
        auto two = m1.add_literal(get_2x2(1));
        auto sum = m1.add_instruction(migraphx::make_op("add"), one, x);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), sum, two);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one  = m2.add_literal(get_2x2());
        auto two  = m2.add_literal(get_2x2(1));
        auto dot1 = m2.add_instruction(migraphx::make_op("dot"), x, two);
        auto dot2 = m2.add_instruction(migraphx::make_op("dot"), one, two);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m2.add_instruction(pass_op{}, sum);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add_dot_common_left)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one  = m1.add_literal(get_2x2());
        auto two  = m1.add_literal(get_2x2(1));
        auto dot1 = m1.add_instruction(migraphx::make_op("dot"), x, one);
        auto dot2 = m1.add_instruction(migraphx::make_op("dot"), x, two);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one = m2.add_literal(get_2x2());
        auto two = m2.add_literal(get_2x2(1));
        auto sum = m2.add_instruction(migraphx::make_op("add"), one, two);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), x, sum);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add_dot_common_right)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one  = m1.add_literal(get_2x2());
        auto two  = m1.add_literal(get_2x2(1));
        auto dot1 = m1.add_instruction(migraphx::make_op("dot"), one, x);
        auto dot2 = m1.add_instruction(migraphx::make_op("dot"), two, x);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one = m2.add_literal(get_2x2());
        auto two = m2.add_literal(get_2x2(1));
        auto sum = m2.add_instruction(migraphx::make_op("add"), one, two);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), sum, x);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add_dot_common_non_const)
{
    // Factoring only pays when the other operands fold into one constant
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto y    = m1.add_parameter("y", {migraphx::shape::float_type, {2, 2}});
        auto one  = m1.add_literal(get_2x2());
        auto dot1 = m1.add_instruction(migraphx::make_op("dot"), x, one);
        auto dot2 = m1.add_instruction(migraphx::make_op("dot"), x, y);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m1.add_instruction(pass_op{}, sum);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add_dot_common_different_input)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto y    = m1.add_parameter("y", {migraphx::shape::float_type, {2, 2}});
        auto one  = m1.add_literal(get_2x2());
        auto two  = m1.add_literal(get_2x2(1));
        auto dot1 = m1.add_instruction(migraphx::make_op("dot"), x, one);
        auto dot2 = m1.add_instruction(migraphx::make_op("dot"), y, two);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m1.add_instruction(pass_op{}, sum);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add_dot_common_multi_use)
{
    // dot1 has a second user, so the dots are fused horizontally instead
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one  = m1.add_literal(get_2x2());
        auto two  = m1.add_literal(get_2x2(1));
        auto dot1 = m1.add_instruction(migraphx::make_op("dot"), x, one);
        auto dot2 = m1.add_instruction(migraphx::make_op("dot"), x, two);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m1.add_instruction(pass_op{}, sum, dot1);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one    = m2.add_literal(get_2x2());
        auto two    = m2.add_literal(get_2x2(1));
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), one, two);
        auto dot    = m2.add_instruction(migraphx::make_op("dot"), x, concat);
        auto dot1   = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), dot);
        auto dot2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), dot);
        auto sum = m2.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m2.add_instruction(pass_op{}, sum, dot1);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_add_dot_common_transposed)
{
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one = m1.add_literal(get_2x2());
        auto two = m1.add_literal(get_2x2(1));
        auto two_t =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), two);
        auto dot1 = m1.add_instruction(migraphx::make_op("dot"), x, one);
        auto dot2 = m1.add_instruction(migraphx::make_op("dot"), x, two_t);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one = m2.add_literal(get_2x2());
        auto two = m2.add_literal(get_2x2(1));
        auto two_t =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), two);
        auto sum = m2.add_instruction(migraphx::make_op("add"), one, two_t);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), x, sum);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add_dot_common_half)
{
    migraphx::shape s{migraphx::shape::half_type, {2, 2}};
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", s);
        auto one  = m1.add_literal(migraphx::literal{s, {1, 2, 3, 4}});
        auto two  = m1.add_literal(migraphx::literal{s, {5, 6, 7, 8}});
        auto dot1 = m1.add_instruction(migraphx::make_op("dot"), x, one);
        auto dot2 = m1.add_instruction(migraphx::make_op("dot"), x, two);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", s);
        auto one = m2.add_literal(migraphx::literal{s, {1, 2, 3, 4}});
        auto two = m2.add_literal(migraphx::literal{s, {5, 6, 7, 8}});
        auto sum = m2.add_instruction(migraphx::make_op("add"), one, two);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), x, sum);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add_dot_common_debug_symbols)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one  = m1.add_literal(get_2x2());
        auto two  = m1.add_literal(get_2x2(1));
        auto dot1 = m1.add_instruction(migraphx::make_op("dot"), x, one);
        m1.add_debug_symbols(dot1, {"gemm1"});
        auto dot2 = m1.add_instruction(migraphx::make_op("dot"), x, two);
        m1.add_debug_symbols(dot2, {"gemm2"});
        auto sum = m1.add_instruction(migraphx::make_op("add"), dot1, dot2);
        m1.add_debug_symbols(sum, {"sum"});
        m1.add_return({sum});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::float_type, {2, 2}});
        auto one = m2.add_literal(get_2x2());
        auto two = m2.add_literal(get_2x2(1));
        auto sum = m2.add_instruction(migraphx::make_op("add"), one, two);
        m2.add_debug_symbols(sum, {"gemm1", "gemm2", "sum"});
        auto dot = m2.add_instruction(migraphx::make_op("dot"), x, sum);
        m2.add_debug_symbols(dot, {"gemm1", "gemm2", "sum"});
        m2.add_return({dot});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_conv_add)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 32, 32}};
    migraphx::shape ws{migraphx::shape::float_type, {4, 3, 3, 3}};
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", s);
        auto c    = m1.add_literal(migraphx::generate_literal(s, 1));
        auto w    = m1.add_literal(migraphx::generate_literal(ws, 2));
        auto sum  = m1.add_instruction(migraphx::make_op("add"), c, x);
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), sum, w);
        m1.add_instruction(pass_op{}, conv);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", s);
        auto c     = m2.add_literal(migraphx::generate_literal(s, 1));
        auto w     = m2.add_literal(migraphx::generate_literal(ws, 2));
        auto conv1 = m2.add_instruction(migraphx::make_op("convolution"), c, w);
        auto conv2 = m2.add_instruction(migraphx::make_op("convolution"), x, w);
        auto sum   = m2.add_instruction(migraphx::make_op("add"), conv1, conv2);
        m2.add_instruction(pass_op{}, sum);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_conv_add_broadcast)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 8, 8}};
    migraphx::shape bs{migraphx::shape::float_type, {3}};
    migraphx::shape ws{migraphx::shape::float_type, {4, 3, 3, 3}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto b  = m1.add_literal(migraphx::generate_literal(bs, 1));
        auto w  = m1.add_literal(migraphx::generate_literal(ws, 2));
        auto bb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", s.lens()}}), b);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), x, bb);
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), sum, w);
        m1.add_instruction(pass_op{}, conv);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", s);
        auto b   = m2.add_literal(migraphx::generate_literal(bs, 1));
        auto w   = m2.add_literal(migraphx::generate_literal(ws, 2));
        auto wr  = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3}}}), w);
        auto w2d = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 3}}}), wr);
        auto wt =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), w2d);
        auto b2d  = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), b);
        auto dr   = m2.add_instruction(migraphx::make_op("dot"), b2d, wt);
        auto dr4  = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2, 3}}}), dr);
        auto bias = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 6, 6}}}), dr4);
        auto conv = m2.add_instruction(migraphx::make_op("convolution"), x, w);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), bias, conv);
        m2.add_instruction(pass_op{}, sum);
    }
    EXPECT(m1.sort() == m2.sort());
}

// With padding conv(b, w) is not spatially uniform, so splitting the add would
// constant fold into a full-size literal
TEST_CASE(simplify_conv_add_broadcast_padded)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 8, 8}};
    migraphx::shape bs{migraphx::shape::float_type, {3}};
    migraphx::shape ws{migraphx::shape::float_type, {4, 3, 3, 3}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto b  = m1.add_literal(migraphx::generate_literal(bs, 1));
        auto w  = m1.add_literal(migraphx::generate_literal(ws, 2));
        auto bb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", s.lens()}}), b);
        auto sum = m1.add_instruction(migraphx::make_op("add"), x, bb);
        auto conv =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), sum, w);
        m1.add_instruction(pass_op{}, conv);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_inner_broadcast1)
{
    auto b = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 1, 4, 5}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto xb  = m1.add_instruction(b, x);
        auto yb  = m1.add_instruction(b, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto sum  = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto sumb = m2.add_instruction(b, sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast2)
{
    auto b = migraphx::make_op("multibroadcast", {{"out_lens", {2, 1, 4, 5}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 1, 1, 1}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {1, 1, 1, 1}});
        auto xb  = m1.add_instruction(b, x);
        auto yb  = m1.add_instruction(b, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1, 1, 1, 1}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {1, 1, 1, 1}});
        auto sum  = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto sumb = m2.add_instruction(b, sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_scalar)
{
    auto b = migraphx::make_op("multibroadcast", {{"out_lens", {32, 384}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 384}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {1, 1}});
        auto xb  = m1.add_instruction(b, x);
        auto yb  = m1.add_instruction(b, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1, 384}});
        auto y = m2.add_parameter("y", {migraphx::shape::int32_type, {1, 1}});
        auto yb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 384}}}), y);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), x, yb);
        auto sumb = m2.add_instruction(b, sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_different_dims)
{
    auto b = migraphx::make_op("multibroadcast", {{"out_lens", {2, 384, 768}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {384, 768}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {768}});
        auto xb  = m1.add_instruction(b, x);
        auto yb  = m1.add_instruction(b, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::int32_type, {384, 768}});
        auto y  = m2.add_parameter("y", {migraphx::shape::int32_type, {768}});
        auto yb = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {384, 768}}}), y);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), x, yb);
        auto sumb = m2.add_instruction(b, sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_different_dims_single_element)
{
    auto b = migraphx::make_op("multibroadcast", {{"out_lens", {2, 1, 4, 5}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 1, 1}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {1, 1, 1, 1}});
        auto xb  = m1.add_instruction(b, x);
        auto yb  = m1.add_instruction(b, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::int32_type, {1, 1, 1}});
        auto y  = m2.add_parameter("y", {migraphx::shape::int32_type, {1, 1, 1, 1}});
        auto xs = m2.add_instruction(migraphx::make_op("squeeze"), x);
        auto xb = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 1, 1}}}), xs);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), xb, y);
        auto sumb = m2.add_instruction(b, sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_different_dims_single_element_no_squeeze)
{
    auto b = migraphx::make_op("multibroadcast", {{"out_lens", {2, 1, 4, 5}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {1, 1, 1, 5}});
        auto z   = m1.add_parameter("z", {migraphx::shape::int32_type, {1, 1, 5}});
        auto xb  = m1.add_instruction(b, x);
        auto yb  = m1.add_instruction(b, y);
        auto zb  = m1.add_instruction(b, z);
        auto sum = m1.add_instruction(migraphx::make_op("where"), xb, yb, zb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {1, 1, 1, 5}});
        auto z    = m2.add_parameter("z", {migraphx::shape::int32_type, {1, 1, 5}});
        auto ys   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 1, 2}}}), y);
        auto zs   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 1}}}), z);
        auto xb   = m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {5}}}), x);
        auto sum  = m2.add_instruction(migraphx::make_op("where"), xb, ys, zs);
        auto sumb = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 3}, {"out_lens", {2, 1, 4, 5}}}), sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_different_dims_broadcasted)
{
    auto b = migraphx::make_op("multibroadcast", {{"out_lens", {2, 384, 768}}});
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 768}});
        auto y = m1.add_parameter("y", {migraphx::shape::int32_type, {1, 768}});
        auto xb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {384, 768}}}), x);
        auto xbb = m1.add_instruction(b, xb);
        auto yb  = m1.add_instruction(b, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xbb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1, 768}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {1, 768}});
        auto sum  = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto sumb = m2.add_instruction(b, sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_different_dims_broadcasted_scalar)
{
    auto b = migraphx::make_op("multibroadcast", {{"out_lens", {2, 384}}});
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y = m1.add_parameter("y", {migraphx::shape::int32_type, {1, 384}});
        auto xb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 1}}}), x);
        auto xbb = m1.add_instruction(b, xb);
        auto yb  = m1.add_instruction(b, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xbb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y = m2.add_parameter("y", {migraphx::shape::int32_type, {1, 384}});
        auto xb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 384}}}), x);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), xb, y);
        auto sumb = m2.add_instruction(b, sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_different_broadcasts)
{
    auto b  = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 24, 112, 112}}});
    auto mb = migraphx::make_op("multibroadcast", {{"out_lens", {1, 24, 112, 112}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {24}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {24, 1, 1}});
        auto xb  = m1.add_instruction(b, x);
        auto yb  = m1.add_instruction(mb, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {24}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {24, 1, 1}});
        auto ys   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1, 2}}}), y);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), x, ys);
        auto sumb = m2.add_instruction(b, sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_different_broadcasts_scalar_vector)
{
    auto b  = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 24, 112, 112}}});
    auto mb = migraphx::make_op("multibroadcast", {{"out_lens", {1, 24, 112, 112}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {24}});
        auto xb  = m1.add_instruction(mb, x);
        auto yb  = m1.add_instruction(b, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y   = m2.add_parameter("y", {migraphx::shape::int32_type, {24}});
        auto xb  = m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {24}}}), x);
        auto sum = m2.add_instruction(migraphx::make_op("add"), xb, y);
        auto sumb = m2.add_instruction(b, sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_different_broadcasts_diff_axis)
{
    auto b  = migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {1, 64, 112, 112}}});
    auto mb = migraphx::make_op("multibroadcast", {{"out_lens", {1, 64, 112, 112}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 64}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {64, 1, 1}});
        auto xb  = m1.add_instruction(b, x);
        auto yb  = m1.add_instruction(mb, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1, 64}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {64, 1, 1}});
        auto xs   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), x);
        auto ys   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1, 2}}}), y);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), xs, ys);
        auto sumb = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 64, 112, 112}}}), sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_different_broadcasts_diff_dims)
{
    auto b = migraphx::make_op("multibroadcast", {{"out_lens", {1, 5, 10}}});
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::int32_type, {256}});
        auto y  = m1.add_parameter("y", {migraphx::shape::int32_type, {1, 256, 31, 31}});
        auto xb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {64, 256, 31, 31}}}), x);
        auto yb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {64, 256, 31, 31}}}), y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::int32_type, {256}});
        auto y  = m2.add_parameter("y", {migraphx::shape::int32_type, {1, 256, 31, 31}});
        auto xb = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {256, 31, 31}}}), x);
        auto ys   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), y);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), xb, ys);
        auto sumb = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {64, 256, 31, 31}}}), sum);
        m2.add_instruction(pass_op{}, sumb);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_inner_broadcast_no_common_axis)
{
    auto b = migraphx::make_op("multibroadcast", {{"out_lens", {1, 5, 10}}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {5, 10}});
        auto y   = m1.add_parameter("y", {migraphx::shape::int32_type, {1, 5, 1}});
        auto xb  = m1.add_instruction(b, x);
        auto yb  = m1.add_instruction(b, y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), xb, yb);
        m1.add_instruction(pass_op{}, sum);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_add_conv1)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::float_type, {1, 128, 28, 28}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 3, 3}}));
    auto y = m.add_parameter("y", {migraphx::shape::float_type, {1, 128, 28, 28}});
    auto v =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 3, 3}}));
    auto conv1 = m.add_instruction(migraphx::make_op("convolution"), x, w);
    auto conv2 = m.add_instruction(migraphx::make_op("convolution"), y, v);
    auto sum   = m.add_instruction(migraphx::make_op("add"), conv1, conv2);
    m.add_instruction(pass_op{}, sum);
    auto s = m.get_output_shapes().back();
    run_pass(m);
    EXPECT(s == m.get_output_shapes().back());
    EXPECT(std::count_if(
               m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; }) == 1);
}

TEST_CASE(simplify_add_conv_no_fusion_mismatched_spatial)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 128, 15, 15}});
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {1, 128, 39, 39}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 3, 3}}));
        auto v = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 3, 3}}));
        auto conv1 = m1.add_instruction(migraphx::make_op("convolution"), x, w);
        auto conv2 = m1.add_instruction(
            migraphx::make_op("convolution", {{"padding", {0, 0}}, {"stride", {3, 3}}}), y, v);
        auto sum = m1.add_instruction(migraphx::make_op("add"), conv1, conv2);
        m1.add_return({sum});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_add_conv_no_fusion_same_op_mismatched_spatial)
{
    migraphx::module m1;
    {
        auto conv_params = migraphx::value{{"padding", {1, 1}}, {"stride", {2, 2}}};
        auto x           = m1.add_parameter("x", {migraphx::shape::float_type, {1, 128, 15, 15}});
        auto y           = m1.add_parameter("y", {migraphx::shape::float_type, {1, 128, 16, 16}});
        auto w           = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 3, 3}}));
        auto v = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 3, 3}}));
        auto conv1 = m1.add_instruction(migraphx::make_op("convolution", conv_params), x, w);
        auto conv2 = m1.add_instruction(migraphx::make_op("convolution", conv_params), y, v);
        auto sum   = m1.add_instruction(migraphx::make_op("add"), conv1, conv2);
        m1.add_return({sum});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_add_conv_no_fusion_7x7_diff_strides)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::float_type, {1, 128, 14, 14}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 7, 7}}));
    auto y = m.add_parameter("y", {migraphx::shape::float_type, {1, 128, 28, 28}});
    auto v =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 7, 7}}));
    auto conv1 = m.add_instruction(migraphx::make_op("convolution"), x, w);
    auto conv2 = m.add_instruction(
        migraphx::make_op("convolution", {{"padding", {0, 0}}, {"stride", {3, 3}}}), y, v);
    auto sum = m.add_instruction(migraphx::make_op("add"), conv1, conv2);
    m.add_instruction(pass_op{}, sum);
    auto s = m.get_output_shapes().back();
    run_pass(m);
    EXPECT(s == m.get_output_shapes().back());
    // No fusion
    EXPECT(std::count_if(
               m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; }) == 2);
}

TEST_CASE(simplify_add_conv_1x1_diff_strides1)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::float_type, {1, 128, 14, 14}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
    auto y = m.add_parameter("y", {migraphx::shape::float_type, {1, 128, 28, 28}});
    auto v =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
    auto conv1 = m.add_instruction(migraphx::make_op("convolution"), x, w);
    auto conv2 = m.add_instruction(
        migraphx::make_op("convolution", {{"padding", {0, 0}}, {"stride", {2, 2}}}), y, v);
    auto sum = m.add_instruction(migraphx::make_op("add"), conv1, conv2);
    m.add_instruction(pass_op{}, sum);
    auto s = m.get_output_shapes().back();
    run_pass(m);
    EXPECT(s == m.get_output_shapes().back());
    EXPECT(std::count_if(
               m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; }) == 1);
}

TEST_CASE(simplify_add_conv_1x1_diff_strides2)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::float_type, {1, 128, 28, 28}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
    auto y = m.add_parameter("y", {migraphx::shape::float_type, {1, 128, 14, 14}});
    auto v =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
    auto conv1 = m.add_instruction(
        migraphx::make_op("convolution", {{"padding", {0, 0}}, {"stride", {2, 2}}}), x, w);
    auto conv2 = m.add_instruction(migraphx::make_op("convolution"), y, v);
    auto sum   = m.add_instruction(migraphx::make_op("add"), conv1, conv2);
    m.add_instruction(pass_op{}, sum);
    auto s = m.get_output_shapes().back();
    run_pass(m);
    EXPECT(s == m.get_output_shapes().back());
    EXPECT(std::count_if(
               m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; }) == 1);
}

TEST_CASE(simplify_add_conv_1x1_diff_strides_odd)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::float_type, {1, 54, 83, 83}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {54, 54, 1, 1}}));
    auto y = m.add_parameter("y", {migraphx::shape::float_type, {1, 54, 165, 165}});
    auto v =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {54, 54, 1, 1}}));
    auto conv1 = m.add_instruction(migraphx::make_op("convolution"), x, w);
    auto conv2 = m.add_instruction(
        migraphx::make_op("convolution", {{"padding", {0, 0}}, {"stride", {2, 2}}}), y, v);
    auto sum = m.add_instruction(migraphx::make_op("add"), conv1, conv2);
    m.add_instruction(pass_op{}, sum);
    auto s = m.get_output_shapes().back();
    run_pass(m);
    EXPECT(s == m.get_output_shapes().back());
    EXPECT(std::count_if(
               m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; }) == 1);
}

TEST_CASE(simplify_add_conv_no_fusion_asymetrical_strides1)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::float_type, {1, 128, 28, 14}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
    auto y = m.add_parameter("y", {migraphx::shape::float_type, {1, 128, 14, 14}});
    auto v =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
    auto conv1 = m.add_instruction(
        migraphx::make_op("convolution", {{"padding", {0, 0}}, {"stride", {2, 1}}}), x, w);
    auto conv2 = m.add_instruction(migraphx::make_op("convolution"), y, v);
    auto sum   = m.add_instruction(migraphx::make_op("add"), conv1, conv2);
    m.add_instruction(pass_op{}, sum);
    auto s = m.get_output_shapes().back();
    run_pass(m);
    EXPECT(s == m.get_output_shapes().back());
    // No fusion
    EXPECT(std::count_if(
               m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; }) == 2);
}

TEST_CASE(simplify_add_conv_no_fusion_asymetrical_strides2)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::float_type, {1, 128, 14, 14}});
    auto w =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
    auto y = m.add_parameter("y", {migraphx::shape::float_type, {1, 128, 28, 14}});
    auto v =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
    auto conv1 = m.add_instruction(migraphx::make_op("convolution"), x, w);
    auto conv2 = m.add_instruction(
        migraphx::make_op("convolution", {{"padding", {0, 0}}, {"stride", {2, 1}}}), y, v);
    auto sum = m.add_instruction(migraphx::make_op("add"), conv1, conv2);
    m.add_instruction(pass_op{}, sum);
    auto s = m.get_output_shapes().back();
    run_pass(m);
    EXPECT(s == m.get_output_shapes().back());
    // No fusion
    EXPECT(std::count_if(
               m.begin(), m.end(), [](auto&& ins) { return ins.name() == "convolution"; }) == 2);
}

TEST_CASE(simplify_concat_unpack_int4)
{
    auto s = migraphx::shape{migraphx::shape::int8_type, {11008, 2048}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s);
        auto y       = m1.add_parameter("y", s);
        auto unpack1 = m1.add_instruction(migraphx::make_op("unpack_int4"), x);
        auto unpack2 = m1.add_instruction(migraphx::make_op("unpack_int4"), y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), unpack1, unpack2);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto unpack = m2.add_instruction(migraphx::make_op("unpack_int4"), concat);
        m2.add_return({unpack});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_add_relu)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {1}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto one    = m1.add_literal({s, {1}});
        auto two    = m1.add_literal({s, {2}});
        auto sum1   = m1.add_instruction(migraphx::make_op("add"), x, one);
        auto relu1  = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2   = m1.add_instruction(migraphx::make_op("add"), y, two);
        auto relu2  = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), relu1, relu2);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x       = m2.add_parameter("x", s);
        auto y       = m2.add_parameter("y", s);
        auto one     = m2.add_literal({s, {1}});
        auto two     = m2.add_literal({s, {2}});
        auto concat1 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto concat2 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto sum     = m2.add_instruction(migraphx::make_op("add"), concat1, concat2);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), sum);
        m2.add_instruction(pass_op{}, relu);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_add_relu_partial)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {1}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto y     = m1.add_parameter("y", s);
        auto one   = m1.add_literal({s, {1}});
        auto two   = m1.add_literal({s, {2}});
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), x, one);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), y, two);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto sum3  = m1.add_instruction(migraphx::make_op("add"), x, y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), sum3, relu1, relu2);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x       = m2.add_parameter("x", s);
        auto y       = m2.add_parameter("y", s);
        auto one     = m2.add_literal({s, {1}});
        auto two     = m2.add_literal({s, {2}});
        auto concat1 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto concat2 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto sum1    = m2.add_instruction(migraphx::make_op("add"), concat1, concat2);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2    = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto concat  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), sum2, relu);
        m2.add_instruction(pass_op{}, concat);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_concat_add_relu_partial_broadcast)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {2, 1, 4, 5}};
    migraphx::module m1;
    {
        auto b    = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 1, 4, 5}}});
        auto x    = m1.add_parameter("x", s);
        auto y    = m1.add_parameter("y", s);
        auto one  = m1.add_literal(1);
        auto oneb = m1.add_instruction(b, one);
        auto two  = m1.add_literal(2);
        auto twob = m1.add_instruction(b, two);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), x, y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), sum, oneb, twob);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b       = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 2, 4, 5}}});
        auto x       = m2.add_parameter("x", s);
        auto y       = m2.add_parameter("y", s);
        auto one     = m2.add_literal(1);
        auto two     = m2.add_literal(2);
        auto concat1 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto concatb = m2.add_instruction(b, concat1);
        auto sum     = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto concat2 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), sum, concatb);
        m2.add_instruction(pass_op{}, concat2);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_concat_add_relu_broadcast_different_axis)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {2, 1, 4, 5}};
    migraphx::module m1;
    {
        auto b      = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 1, 4, 5}}});
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto one    = m1.add_literal(1);
        auto oneb   = m1.add_instruction(b, one);
        auto two    = m1.add_literal(2);
        auto twob   = m1.add_instruction(b, two);
        auto sum1   = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1  = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2   = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2  = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), relu1, relu2);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b        = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 2, 4, 5}}});
        auto x        = m2.add_parameter("x", s);
        auto y        = m2.add_parameter("y", s);
        auto one      = m2.add_literal(1);
        auto two      = m2.add_literal(2);
        auto concat1  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto concat2  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto concat2b = m2.add_instruction(b, concat2);
        auto sum      = m2.add_instruction(migraphx::make_op("add"), concat1, concat2b);
        auto relu     = m2.add_instruction(migraphx::make_op("relu"), sum);
        m2.add_instruction(pass_op{}, relu);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_add_relu_broadcast_same_axis)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {2, 1, 4, 5}};
    migraphx::module m1;
    {
        auto b      = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 1, 4, 5}}});
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto one    = m1.add_literal(1);
        auto oneb   = m1.add_instruction(b, one);
        auto two    = m1.add_literal(2);
        auto twob   = m1.add_instruction(b, two);
        auto sum1   = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1  = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2   = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2  = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), relu1, relu2);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b       = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 1, 4, 5}}});
        auto x       = m2.add_parameter("x", s);
        auto y       = m2.add_parameter("y", s);
        auto one     = m2.add_literal(1);
        auto oneb    = m2.add_instruction(b, one);
        auto two     = m2.add_literal(2);
        auto twob    = m2.add_instruction(b, two);
        auto concat1 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto concat2 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), oneb, twob);
        auto sum     = m2.add_instruction(migraphx::make_op("add"), concat1, concat2);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), sum);
        m2.add_instruction(pass_op{}, relu);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_mul_broadcast_diff_size)
{
    auto s1 = migraphx::shape{migraphx::shape::int32_type, {1, 38, 154, 64}};
    auto s2 = migraphx::shape{migraphx::shape::int32_type, {1, 38, 4096, 64}};
    auto s3 = migraphx::shape{migraphx::shape::int32_type, {64}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s1);
        auto y     = m1.add_parameter("y", s2);
        auto lit1  = m1.add_literal(migraphx::generate_literal(s3, 1));
        auto lit2  = m1.add_literal(migraphx::generate_literal(s3, 2));
        auto lit1b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), lit1);
        auto lit2b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), lit2);
        auto mul1   = m1.add_instruction(migraphx::make_op("mul"), x, lit1b);
        auto mul2   = m1.add_instruction(migraphx::make_op("mul"), y, lit2b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), mul1, mul2);
        m1.add_return({concat});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_multibroadcast_diff_rank)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {4, 2, 2, 1}};
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", s);
        auto lit1 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::int32_type, {4, 1, 1, 1}}, 1));
        auto lit2 =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {2, 1, 1}}, 2));
        auto lit3 =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {2, 1}}, 3));
        auto lit1b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), lit1);
        auto lit2b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), lit2);
        auto lit3b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), lit3);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), lit1b, lit2b, lit3b, x);
        m1.add_return({concat});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_clip)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {1}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto min    = m1.add_literal({s, {0}});
        auto max    = m1.add_literal({s, {10}});
        auto clip1  = m1.add_instruction(migraphx::make_op("clip"), x, min, max);
        auto clip2  = m1.add_instruction(migraphx::make_op("clip"), y, min, max);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), clip1, clip2);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x       = m2.add_parameter("x", s);
        auto y       = m2.add_parameter("y", s);
        auto min     = m2.add_literal({s, {0}});
        auto max     = m2.add_literal({s, {10}});
        auto concat1 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto mb_a =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2}}}), min);
        auto mb_b =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2}}}), max);
        auto clip = m2.add_instruction(migraphx::make_op("clip"), concat1, mb_a, mb_b);
        m2.add_instruction(pass_op{}, clip);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_relu_multi_use)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 3}};
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", s);
        auto b      = m1.add_parameter("b", s);
        auto ra     = m1.add_instruction(migraphx::make_op("relu"), a);
        auto rb     = m1.add_instruction(migraphx::make_op("relu"), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), ra, rb);
        auto neg    = m1.add_instruction(migraphx::make_op("neg"), ra);
        m1.add_return({concat, neg});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a        = m2.add_parameter("a", s);
        auto b        = m2.add_parameter("b", s);
        auto cat_ab   = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto fused    = m2.add_instruction(migraphx::make_op("relu"), cat_ab);
        auto slice_ra = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), fused);
        auto neg = m2.add_instruction(migraphx::make_op("neg"), slice_ra);
        m2.add_return({fused, neg});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_concat_relu_multi_use_both)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 3}};
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", s);
        auto b      = m1.add_parameter("b", s);
        auto ra     = m1.add_instruction(migraphx::make_op("relu"), a);
        auto rb     = m1.add_instruction(migraphx::make_op("relu"), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), ra, rb);
        m1.add_return({concat, ra, rb});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a        = m2.add_parameter("a", s);
        auto b        = m2.add_parameter("b", s);
        auto cat_ab   = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto fused    = m2.add_instruction(migraphx::make_op("relu"), cat_ab);
        auto slice_ra = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), fused);
        auto slice_rb = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {4}}}), fused);
        m2.add_return({fused, slice_ra, slice_rb});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_concat_add_relu_multi_use)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {1}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto one    = m1.add_literal({s, {1}});
        auto two    = m1.add_literal({s, {2}});
        auto sum1   = m1.add_instruction(migraphx::make_op("add"), x, one);
        auto relu1  = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2   = m1.add_instruction(migraphx::make_op("add"), y, two);
        auto relu2  = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), relu1, relu2);
        auto neg    = m1.add_instruction(migraphx::make_op("neg"), relu1);
        m1.add_return({concat, neg});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x        = m2.add_parameter("x", s);
        auto y        = m2.add_parameter("y", s);
        auto one      = m2.add_literal({s, {1}});
        auto two      = m2.add_literal({s, {2}});
        auto concat1  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto concat2  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto sum      = m2.add_instruction(migraphx::make_op("add"), concat1, concat2);
        auto relu     = m2.add_instruction(migraphx::make_op("relu"), sum);
        auto slice_r1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), relu);
        auto neg = m2.add_instruction(migraphx::make_op("neg"), slice_r1);
        m2.add_return({relu, neg});
    }
    EXPECT(m1.sort() == m2.sort());
}

// DenseNet-like pattern: a feeds into cat1, which feeds into b.
// Both a and b are concat inputs. Fusing would redundantly recompute a
// since a can't be replaced with a slice (interdependency). Skip the group.
TEST_CASE(simplify_concat_multi_use_dependency)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", s);
        auto a    = m1.add_instruction(migraphx::make_op("relu"), x);
        auto cat1 = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, a);
        auto b    = m1.add_instruction(migraphx::make_op("sqrt"), cat1); // shape {1, 8, 2, 2}
        auto cat2 = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), a, b);
        m1.add_return({cat2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    // Module unchanged — fusion skipped due to interdependency
    EXPECT(m1.sort() == m2.sort());
}

// Multi-use input has an output (neg) before the concat in instruction
// order, but that output is independent of the other group members.
// The pass should move neg after the fused result and replace with a slice.
TEST_CASE(simplify_concat_multi_use_move)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 3}};
    migraphx::module m1;
    {
        auto a   = m1.add_parameter("a", s);
        auto b   = m1.add_parameter("b", s);
        auto ra  = m1.add_instruction(migraphx::make_op("relu"), a);
        auto neg = m1.add_instruction(migraphx::make_op("neg"), ra); // before rb and concat
        auto rb  = m1.add_instruction(migraphx::make_op("relu"), b);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), ra, rb);
        m1.add_return({cat, neg});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a        = m2.add_parameter("a", s);
        auto b        = m2.add_parameter("b", s);
        auto cat_ab   = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto fused    = m2.add_instruction(migraphx::make_op("relu"), cat_ab);
        auto slice_ra = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), fused);
        auto neg = m2.add_instruction(migraphx::make_op("neg"), slice_ra);
        m2.add_return({fused, neg});
    }
    EXPECT(m1.sort() == m2.sort());
}

// Cascading DenseNet pattern: x -> a -> cat1 -> b -> cat2 -> c -> cat3.
// Each concat reuses earlier results. Verify no invalid module is produced.
TEST_CASE(simplify_concat_densenet_cascade)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 4, 2, 2}};
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", s);
        auto a    = m1.add_instruction(migraphx::make_op("relu"), x);
        auto cat1 = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, a);
        auto b    = m1.add_instruction(migraphx::make_op("relu"), cat1);
        auto cat2 = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, a, b);
        auto c    = m1.add_instruction(migraphx::make_op("relu"), cat2);
        auto cat3 = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, a, b, c);
        m1.add_return({cat3});
    }
    // Verify the pass does not crash and produces a valid module.
    // The exact optimization depends on which groups form and which slices
    // are safe, so just check the module is valid by running the pass.
    run_pass(m1);

    EXPECT(m1.validate() == m1.end());
}

TEST_CASE(concat_convert_fusion)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {64}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto y  = m1.add_parameter("y", s);
        auto xh = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::half_type)}}),
            x);
        auto yh = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::half_type)}}),
            y);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), xh, yh);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x       = m2.add_parameter("x", s);
        auto y       = m2.add_parameter("y", s);
        auto concat  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto concath = m2.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::half_type)}}),
            concat);
        m2.add_instruction(pass_op{}, concath);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_convert_mismatched_input_types)
{
    auto sx = migraphx::shape{migraphx::shape::float_type, {1, 128}};
    auto sy = migraphx::shape{migraphx::shape::int32_type, {1, 64}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", sx);
        auto y  = m1.add_parameter("y", sy);
        auto xc = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bf16_type}}), x);
        auto yc = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bf16_type}}), y);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), xc, yc);
        m1.add_instruction(pass_op{}, concat);
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_div_const)
{
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::float_type, {1}});
        auto two = m1.add_literal(2.0f);
        m1.add_instruction(migraphx::make_op("div"), x, two);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", {migraphx::shape::float_type, {1}});
        auto two   = m2.add_literal(2.0f);
        auto recip = m2.insert_instruction(std::next(two), migraphx::make_op("recip"), two);
        m2.add_instruction(migraphx::make_op("mul"), x, recip);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_div_integral_const)
{
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto two = m1.add_literal(2);
        m1.add_instruction(migraphx::make_op("div"), x, two);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_unit_mult_const)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto unit = m1.add_literal(1);
        m1.add_instruction(migraphx::make_op("mul"), x, unit);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        m2.add_instruction(migraphx::make_op("identity"), x);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_unit_mult_const2)
{
    migraphx::module m1;
    {
        auto unit = m1.add_literal(1);
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        m1.add_instruction(migraphx::make_op("mul"), unit, x);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        m2.add_instruction(migraphx::make_op("identity"), x);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_unit_mult_const_vec)
{
    migraphx::shape unit_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto unit  = m1.add_literal({unit_shape, {1, 1}});
        auto x     = m1.add_parameter("x", x_shape);
        auto unitb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), unit);
        m1.add_instruction(migraphx::make_op("mul"), x, unitb);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", x_shape);
        m2.add_instruction(migraphx::make_op("identity"), x);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_unit_mult_const_vec2)
{
    migraphx::shape unit_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto unit  = m1.add_literal({unit_shape, {1, 1}});
        auto x     = m1.add_parameter("x", x_shape);
        auto unitb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), unit);
        m1.add_instruction(migraphx::make_op("mul"), unitb, x);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", x_shape);
        m2.add_instruction(migraphx::make_op("identity"), x);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_unit_div_const)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto unit = m1.add_literal(1);
        auto div  = m1.add_instruction(migraphx::make_op("div"), x, unit);
        m1.add_return({div});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        m2.add_return({x});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_unit_div_const_vec)
{
    migraphx::shape unit_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto unit  = m1.add_literal({unit_shape, {1, 1}});
        auto x     = m1.add_parameter("x", x_shape);
        auto unitb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), unit);
        m1.add_instruction(migraphx::make_op("div"), x, unitb);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", x_shape);
        m2.add_instruction(migraphx::make_op("identity"), x);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_unit_mult_bf16_near_one_preserved)
{
    migraphx::shape s{migraphx::shape::bf16_type, {1}};
    for(float val : {1.0507f, 1.0078125f, 0.99609375f})
    {
        migraphx::module m_mul;
        {
            auto x = m_mul.add_parameter("x", s);
            auto c = m_mul.add_literal(migraphx::literal{s, {val}});
            m_mul.add_instruction(migraphx::make_op("mul"), x, c);
        }
        migraphx::module m_mul_expected = m_mul;
        run_pass(m_mul);
        EXPECT(m_mul == m_mul_expected);

        migraphx::module m_div;
        {
            auto x = m_div.add_parameter("x", s);
            auto c = m_div.add_literal(migraphx::literal{s, {val}});
            m_div.add_instruction(migraphx::make_op("div"), x, c);
        }
        run_pass(m_div);

        migraphx::module m_div_expected;
        {
            auto x = m_div_expected.add_parameter("x", s);
            auto c = m_div_expected.add_literal(migraphx::literal{s, {val}});
            auto r = m_div_expected.insert_instruction(std::next(c), migraphx::make_op("recip"), c);
            m_div_expected.add_instruction(migraphx::make_op("mul"), x, r);
        }
        EXPECT(m_div == m_div_expected);
    }
}

TEST_CASE(simplify_unit_mult_bf16_exact_one)
{
    migraphx::shape s{migraphx::shape::bf16_type, {1}};
    for(const std::string& op : {"mul", "div"})
    {
        migraphx::module m1;
        {
            auto x = m1.add_parameter("x", s);
            auto c = m1.add_literal(migraphx::literal{s, {1.0f}});
            m1.add_instruction(migraphx::make_op(op), x, c);
        }
        run_pass(m1);

        migraphx::module m2;
        {
            auto x = m2.add_parameter("x", s);
            m2.add_instruction(migraphx::make_op("identity"), x);
        }
        EXPECT(m1 == m2);
    }
}

TEST_CASE(simplify_unit_mult_half_near_one_preserved)
{
    migraphx::shape s{migraphx::shape::half_type, {1}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto c = m1.add_literal(migraphx::literal{s, {1.0009765625f}});
        m1.add_instruction(migraphx::make_op("mul"), x, c);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_neg_unit_mult_bf16_near_neg_one_preserved)
{
    migraphx::shape s{migraphx::shape::bf16_type, {1}};
    migraphx::module m_mul;
    {
        auto x = m_mul.add_parameter("x", s);
        auto c = m_mul.add_literal(migraphx::literal{s, {-1.0507f}});
        m_mul.add_instruction(migraphx::make_op("mul"), x, c);
    }
    migraphx::module m_mul_expected = m_mul;
    run_pass(m_mul);
    EXPECT(m_mul == m_mul_expected);

    migraphx::module m_div;
    {
        auto x = m_div.add_parameter("x", s);
        auto c = m_div.add_literal(migraphx::literal{s, {-1.0507f}});
        m_div.add_instruction(migraphx::make_op("div"), x, c);
    }
    run_pass(m_div);

    migraphx::module m_div_expected;
    {
        auto x = m_div_expected.add_parameter("x", s);
        auto c = m_div_expected.add_literal(migraphx::literal{s, {-1.0507f}});
        auto r = m_div_expected.insert_instruction(std::next(c), migraphx::make_op("recip"), c);
        m_div_expected.add_instruction(migraphx::make_op("mul"), x, r);
    }
    EXPECT(m_div == m_div_expected);

    migraphx::module m_exact;
    {
        auto x = m_exact.add_parameter("x", s);
        auto c = m_exact.add_literal(migraphx::literal{s, {-1.0f}});
        m_exact.add_instruction(migraphx::make_op("mul"), x, c);
    }
    run_pass(m_exact);

    migraphx::module m_expected;
    {
        auto x  = m_expected.add_parameter("x", s);
        auto x2 = m_expected.add_instruction(migraphx::make_op("neg"), x);
        m_expected.add_instruction(migraphx::make_op("identity"), x2);
    }
    EXPECT(m_exact == m_expected);
}

template <class T, migraphx::shape::type_t DType>
static void simplify_unit_float_adjacent_and_exact()
{
    const T adj_pos = std::is_same<T, float>{} ? static_cast<T>(1.0000001192092896f)
                                               : static_cast<T>(1.0000000000000002);
    migraphx::shape s{DType, {1}};
    for(T val : {adj_pos, static_cast<T>(-adj_pos)})
    {
        migraphx::module m_mul;
        {
            auto x = m_mul.add_parameter("x", s);
            auto c = m_mul.add_literal(migraphx::literal{s, {val}});
            m_mul.add_instruction(migraphx::make_op("mul"), x, c);
        }
        migraphx::module m_mul_expected = m_mul;
        run_pass(m_mul);
        EXPECT(m_mul == m_mul_expected);

        migraphx::module m_div;
        {
            auto x = m_div.add_parameter("x", s);
            auto c = m_div.add_literal(migraphx::literal{s, {val}});
            m_div.add_instruction(migraphx::make_op("div"), x, c);
        }
        run_pass(m_div);

        migraphx::module m_div_expected;
        {
            auto x = m_div_expected.add_parameter("x", s);
            auto c = m_div_expected.add_literal(migraphx::literal{s, {val}});
            auto r = m_div_expected.insert_instruction(std::next(c), migraphx::make_op("recip"), c);
            m_div_expected.add_instruction(migraphx::make_op("mul"), x, r);
        }
        EXPECT(m_div == m_div_expected);
    }

    for(const std::string& op : {"mul", "div"})
    {
        migraphx::module m_pos;
        {
            auto x = m_pos.add_parameter("x", s);
            auto c = m_pos.add_literal(migraphx::literal{s, {T{1}}});
            m_pos.add_instruction(migraphx::make_op(op), x, c);
        }
        run_pass(m_pos);

        migraphx::module m_pos_expected;
        {
            auto x = m_pos_expected.add_parameter("x", s);
            m_pos_expected.add_instruction(migraphx::make_op("identity"), x);
        }
        EXPECT(m_pos == m_pos_expected);

        migraphx::module m_neg;
        {
            auto x = m_neg.add_parameter("x", s);
            auto c = m_neg.add_literal(migraphx::literal{s, {T{-1}}});
            m_neg.add_instruction(migraphx::make_op(op), x, c);
        }
        run_pass(m_neg);

        migraphx::module m_neg_expected;
        {
            auto x  = m_neg_expected.add_parameter("x", s);
            auto x2 = m_neg_expected.add_instruction(migraphx::make_op("neg"), x);
            m_neg_expected.add_instruction(migraphx::make_op("identity"), x2);
        }
        EXPECT(m_neg == m_neg_expected);
    }
}
TEST_CASE_REGISTER(simplify_unit_float_adjacent_and_exact<float, migraphx::shape::float_type>);
TEST_CASE_REGISTER(simplify_unit_float_adjacent_and_exact<double, migraphx::shape::double_type>);

TEST_CASE(simplify_neg_unit_mult_const)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 6}});
        auto unit = m1.add_literal(
            migraphx::literal{{migraphx::shape::int32_type, {1, 6}}, std::vector<int>(6, -1)});
        m1.add_instruction(migraphx::make_op("mul"), x, unit);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::int32_type, {1, 6}});
        auto x2 = m2.add_instruction(migraphx::make_op("neg"), x);
        m2.add_instruction(migraphx::make_op("identity"), x2);
    }

    EXPECT((m1 == m2));
}

TEST_CASE(simplify_neg_unit_mult_const2)
{
    migraphx::module m1;
    {
        auto unit = m1.add_literal(-1);
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        m1.add_instruction(migraphx::make_op("mul"), unit, x);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto x2 = m2.add_instruction(migraphx::make_op("neg"), x);
        m2.add_instruction(migraphx::make_op("identity"), x2);
    }

    EXPECT((m1 == m2));
}

TEST_CASE(simplify_neg_unit_mult_const_add)
{
    migraphx::module m1;
    {
        auto unit = m1.add_literal(-1);
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto x2   = m1.add_instruction(migraphx::make_op("mul"), unit, x);
        m1.add_instruction(migraphx::make_op("add"), x2, x2);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto x2 = m2.add_instruction(migraphx::make_op("neg"), x);
        m2.add_instruction(migraphx::make_op("add"), x2, x2);
    }

    EXPECT((m1 == m2));
}

TEST_CASE(simplify_neg_unit_mul_const_vec)
{
    migraphx::shape unit_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto unit  = m1.add_literal({unit_shape, {-1, -1}});
        auto x     = m1.add_parameter("x", x_shape);
        auto unitb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), unit);
        m1.add_instruction(migraphx::make_op("mul"), x, unitb);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", x_shape);
        auto x2 = m2.add_instruction(migraphx::make_op("neg"), x);
        m2.add_instruction(migraphx::make_op("identity"), x2);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_neg_unit_mul_const_vec2)
{
    migraphx::shape zero_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto unit  = m1.add_literal({zero_shape, {-1, -1}});
        auto x     = m1.add_parameter("x", x_shape);
        auto unitb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), unit);
        m1.add_instruction(migraphx::make_op("mul"), unitb, x);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", x_shape);
        auto x2 = m2.add_instruction(migraphx::make_op("neg"), x);
        m2.add_instruction(migraphx::make_op("identity"), x2);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_neg_unit_div_const)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto unit = m1.add_literal(-1);
        m1.add_instruction(migraphx::make_op("div"), x, unit);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto x2 = m2.add_instruction(migraphx::make_op("neg"), x);
        m2.add_instruction(migraphx::make_op("identity"), x2);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_neg_unit_div_const_vec)
{
    migraphx::shape unit_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto unit  = m1.add_literal({unit_shape, {-1, -1}});
        auto x     = m1.add_parameter("x", x_shape);
        auto unitb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), unit);
        m1.add_instruction(migraphx::make_op("div"), x, unitb);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", x_shape);
        auto x2 = m2.add_instruction(migraphx::make_op("neg"), x);
        m2.add_instruction(migraphx::make_op("identity"), x2);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_sub_zero_const)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero = m1.add_literal(0);
        m1.add_instruction(migraphx::make_op("sub"), x, zero);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        m2.add_instruction(migraphx::make_op("identity"), x);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_sub_zero_const_vec)
{
    migraphx::shape zero_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto zero  = m1.add_literal({zero_shape, {0, 0}});
        auto x     = m1.add_parameter("x", x_shape);
        auto zerob = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), zero);
        m1.add_instruction(migraphx::make_op("sub"), x, zerob);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", x_shape);
        m2.add_instruction(migraphx::make_op("identity"), x);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_sub_neg_zero_const)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero = m1.add_literal(0);
        m1.add_instruction(migraphx::make_op("sub"), zero, x);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto x2 = m2.add_instruction(migraphx::make_op("neg"), x);
        m2.add_instruction(migraphx::make_op("identity"), x2);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_sub_neg_zero_const_vec)
{
    migraphx::shape zero_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto zero  = m1.add_literal({zero_shape, {0, 0}});
        auto x     = m1.add_parameter("x", x_shape);
        auto zerob = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), zero);
        m1.add_instruction(migraphx::make_op("sub"), zerob, x);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", x_shape);
        auto x2 = m2.add_instruction(migraphx::make_op("neg"), x);
        m2.add_instruction(migraphx::make_op("identity"), x2);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_sub_const)
{
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto two = m1.add_literal(2);
        m1.add_instruction(migraphx::make_op("sub"), x, two);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto two = m2.add_literal(2);
        auto neg = m2.insert_instruction(std::next(two), migraphx::make_op("neg"), two);
        m2.add_instruction(migraphx::make_op("add"), x, neg);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_zero_mult_const)
{
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero    = m1.add_literal(0);
        auto mul_ins = m1.add_instruction(migraphx::make_op("mul"), x, zero);
        m1.add_return({mul_ins});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x            = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero         = m2.add_literal(0);
        auto reshape_zero = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", x->get_shape().lens()}}), zero);
        m2.add_return({reshape_zero});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_zero_mult_const2)
{
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero    = m1.add_literal(0);
        auto mul_ins = m1.add_instruction(migraphx::make_op("mul"), zero, x);
        m1.add_return({mul_ins});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x            = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero         = m2.add_literal(0);
        auto reshape_zero = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", x->get_shape().lens()}}), zero);
        m2.add_return({reshape_zero});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_zero_mult_unsqueeze)
{

    // unsqueeze axis 0
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero       = m1.add_literal(0);
        auto mul_x_zero = m1.add_instruction(migraphx::make_op("mul"), x, zero);
        auto unsqueeze_ins =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), mul_x_zero);
        m1.add_return({unsqueeze_ins});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x            = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero         = m2.add_literal(0);
        auto reshape_zero = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", x->get_shape().lens()}}), zero);
        auto unsqueeze_ins =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), reshape_zero);
        m2.add_return({unsqueeze_ins});
    }

    EXPECT(m1 == m2);

    // unsqueeze axis 1
    migraphx::module m3;
    {
        auto x          = m3.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero       = m3.add_literal(0);
        auto mul_x_zero = m3.add_instruction(migraphx::make_op("mul"), x, zero);
        auto unsqueeze_ins =
            m3.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), mul_x_zero);
        m3.add_return({unsqueeze_ins});
    }
    run_pass(m3);

    migraphx::module m4;
    {
        auto x            = m4.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto zero         = m4.add_literal(0);
        auto reshape_zero = m4.add_instruction(
            migraphx::make_op("reshape", {{"dims", x->get_shape().lens()}}), zero);
        auto unsqueeze_ins =
            m4.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), reshape_zero);
        m4.add_return({unsqueeze_ins});
    }

    EXPECT(m3 == m4);
}

TEST_CASE(simplify_zero_mul_const_vec)
{
    migraphx::shape zero_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto zero  = m1.add_literal({zero_shape, {0, 0}});
        auto x     = m1.add_parameter("x", x_shape);
        auto zerob = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), zero);
        auto mul_ins = m1.add_instruction(migraphx::make_op("mul"), x, zerob);
        m1.add_return({mul_ins});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto zero = m2.add_literal({zero_shape, {0, 0}});
        m2.add_parameter("x", x_shape);
        auto zerob = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), zero);
        m2.add_return({zerob});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_zero_mul_const_vec2)
{
    migraphx::shape zero_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto zero  = m1.add_literal({zero_shape, {0, 0}});
        auto x     = m1.add_parameter("x", x_shape);
        auto zerob = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), zero);
        auto mul_ins = m1.add_instruction(migraphx::make_op("mul"), zerob, x);
        m1.add_return({mul_ins});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto zero = m2.add_literal({zero_shape, {0, 0}});
        m2.add_parameter("x", x_shape);
        auto zerob = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), zero);
        m2.add_return({zerob});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_zero_div_const)
{
    migraphx::module m1;
    {
        auto zero    = m1.add_literal(0);
        auto x       = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto div_ins = m1.add_instruction(migraphx::make_op("div"), zero, x);
        m1.add_return({div_ins});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto zero        = m2.add_literal(0);
        auto x           = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto reshape_ins = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", x->get_shape().lens()}}), zero);
        m2.add_return({reshape_ins});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_zero_div_const_vec)
{
    migraphx::shape zero_shape{migraphx::shape::int32_type, {2}};
    migraphx::shape x_shape{migraphx::shape::int32_type, {1, 2, 3, 3}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", x_shape);
        auto zero  = m1.add_literal({zero_shape, {0, 0}});
        auto zerob = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), zero);
        auto div_ins = m1.add_instruction(migraphx::make_op("div"), zerob, x);
        m1.add_return({div_ins});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        m2.add_parameter("x", x_shape);
        auto zero  = m2.add_literal({zero_shape, {0, 0}});
        auto zerob = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 2, 3, 3}}}), zero);
        m2.add_return({zerob});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_rsqrt)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto sqrt = m1.add_instruction(migraphx::make_op("sqrt"), x);
        m1.add_instruction(migraphx::make_op("recip"), sqrt);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        m2.add_instruction(migraphx::make_op("rsqrt"), x);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_rsqrt_multi_use)
{
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto sqrt  = m1.add_instruction(migraphx::make_op("sqrt"), x);
        auto add   = m1.add_instruction(migraphx::make_op("add"), sqrt, sqrt);
        auto rsqrt = m1.add_instruction(migraphx::make_op("recip"), sqrt);
        m1.add_instruction(migraphx::make_op("add"), rsqrt, add);
    }
    migraphx::module m2{m1};

    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_slice_concat)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {256}};

    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s);
        auto y       = m1.add_parameter("y", s);
        auto xslice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {128}}}), x);
        auto xslice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {128}}, {"ends", {256}}}), x);
        auto yslice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {128}}}), y);
        auto yslice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {128}}, {"ends", {256}}}), y);
        auto concat = m1.add_instruction(
            migraphx::make_op("concat", {{"axis", 0}}), xslice1, xslice2, yslice1, yslice2);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        m2.add_instruction(pass_op{}, concat);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_slice_concat_non_uniform)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {256}};

    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s);
        auto y       = m1.add_parameter("y", s);
        auto xslice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {64}}}), x);
        auto xslice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {64}}, {"ends", {192}}}), x);
        auto xslice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {192}}, {"ends", {256}}}), x);
        auto yslice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {64}}}), y);
        auto yslice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {64}}, {"ends", {192}}}), y);
        auto yslice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {192}}, {"ends", {256}}}), y);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}),
                                         xslice1,
                                         xslice2,
                                         xslice3,
                                         yslice1,
                                         yslice2,
                                         yslice3);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        m2.add_instruction(pass_op{}, concat);
    }

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_slice_concat_flipped)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {256}};

    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s);
        auto y       = m1.add_parameter("y", s);
        auto xslice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {64}}}), x);
        auto xslice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {192}}, {"ends", {256}}}), x);
        auto xslice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {64}}, {"ends", {192}}}), x);
        auto yslice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {64}}}), y);
        auto yslice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {192}}, {"ends", {256}}}), y);
        auto yslice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {64}}, {"ends", {192}}}), y);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}),
                                         xslice1,
                                         xslice2,
                                         xslice3,
                                         yslice1,
                                         yslice2,
                                         yslice3);
        m1.add_instruction(pass_op{}, concat);
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_slice_concat_interleaved_non_slice)
{
    // Matched by matcher find_split_concat, but no substitution because the "slice"
    // instructions in the input list have a different instruction mixed in
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {4, 3, 3, 3}};
        auto x      = m1.add_parameter("x", s);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {1}}}), x);
        auto relu   = m1.add_instruction(migraphx::make_op("relu"), x);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {1}}, {"ends", {3}}}), x);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), slice1, relu, slice2);
        m1.add_instruction(pass_op{}, concat);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_slice_concat_interleaved_mixed_source)
{
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {256}};
        auto x       = m1.add_parameter("x", s);
        auto y       = m1.add_parameter("y", s);
        auto xslice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {128}}}), x);
        auto xslice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {128}}, {"ends", {256}}}), x);
        auto yslice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {128}}}), y);
        auto yslice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {128}}, {"ends", {256}}}), y);
        auto concat = m1.add_instruction(
            migraphx::make_op("concat", {{"axis", 0}}), xslice1, yslice1, xslice2, yslice2);
        m1.add_instruction(pass_op{}, concat);
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_split_group_reading_dependent_group)
{
    // The adds read each other (a0 reads a2) and the muls read the adds, so neither group can be
    // fused: the muls would need the adds moved before the split input
    migraphx::module m1;
    {
        std::vector<float> data(12);
        std::iota(data.begin(), data.end(), 0.0f);
        auto r = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {3, 4}}, data});
        std::vector<migraphx::instruction_ref> s;
        s.reserve(3);
        for(int64_t i = 0; i < 3; i++)
            s.push_back(m1.add_instruction(
                migraphx::make_op("slice", {{"axes", {0}}, {"starts", {i}}, {"ends", {i + 1}}}),
                r));
        migraphx::shape cs{migraphx::shape::float_type, {1, 4}};
        auto c1  = m1.add_literal(migraphx::literal{cs, std::vector<float>(4, 1.0f)});
        auto c2  = m1.add_literal(migraphx::literal{cs, std::vector<float>(4, 2.0f)});
        auto a2  = m1.add_instruction(migraphx::make_op("add"), s[2], c2);
        auto a1  = m1.add_instruction(migraphx::make_op("add"), s[1], c1);
        auto a0  = m1.add_instruction(migraphx::make_op("add"), s[0], a2);
        auto m0  = m1.add_instruction(migraphx::make_op("mul"), s[0], a0);
        auto mm1 = m1.add_instruction(migraphx::make_op("mul"), s[1], a1);
        auto m2  = m1.add_instruction(migraphx::make_op("mul"), s[2], a2);
        m1.add_return({m0, mm1, m2});
    }
    run_pass(m1);
    EXPECT(m1.validate() == m1.end());
}

TEST_CASE(simplify_split_dependent_group_members)
{
    // a1 reads a3 and a0 reads a2 through their constant argument, as in the TensorFlow box
    // decoder, so fusing the four adds would make the fused add depend on itself
    migraphx::module m1;
    {
        std::vector<float> data(16);
        std::iota(data.begin(), data.end(), 0.0f);
        auto x = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {16}}, data});
        std::vector<migraphx::instruction_ref> s;
        s.reserve(4);
        for(int64_t i = 0; i < 4; i++)
            s.push_back(m1.add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {0}}, {"starts", {i * 4}}, {"ends", {i * 4 + 4}}}),
                x));
        auto half = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4}}}),
                                       m1.add_literal(0.5f));
        auto neg1 = m1.add_instruction(migraphx::make_op("neg"), s[1]);
        auto a3   = m1.add_instruction(migraphx::make_op("add"), s[3], neg1);
        auto h3   = m1.add_instruction(migraphx::make_op("mul"), a3, half);
        auto a1   = m1.add_instruction(migraphx::make_op("add"), s[1], h3);
        auto neg0 = m1.add_instruction(migraphx::make_op("neg"), s[0]);
        auto a2   = m1.add_instruction(migraphx::make_op("add"), s[2], neg0);
        auto h2   = m1.add_instruction(migraphx::make_op("mul"), a2, half);
        auto a0   = m1.add_instruction(migraphx::make_op("add"), s[0], h2);
        m1.add_return({a0, a1, a2, a3});
    }
    run_pass(m1);
    EXPECT(m1.validate() == m1.end());
}

TEST_CASE(simplify_split_add_relu)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto one   = m1.add_literal(1);
        auto oneb  = m1.add_instruction(b, one);
        auto two   = m1.add_literal(2);
        auto twob  = m1.add_instruction(b, two);
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto add   = m1.add_instruction(migraphx::make_op("add"), relu1, relu2);
        m1.add_instruction(pass_op{}, add);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b       = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 2, 4}}});
        auto input   = m2.add_parameter("input", s);
        auto one     = m2.add_literal(1);
        auto two     = m2.add_literal(2);
        auto concat  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto concatb = m2.add_instruction(b, concat);
        auto sum     = m2.add_instruction(migraphx::make_op("add"), input, concatb);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), sum);
        auto x       = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), relu);
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), relu);
        auto add = m2.add_instruction(migraphx::make_op("add"), x, y);
        m2.add_instruction(pass_op{}, add);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_add_flipped_input)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto one   = m1.add_literal(1);
        auto oneb  = m1.add_instruction(b, one);
        auto two   = m1.add_literal(2);
        auto twob  = m1.add_instruction(b, two);
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), twob, y);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto add   = m1.add_instruction(migraphx::make_op("add"), relu1, relu2);
        m1.add_instruction(pass_op{}, add);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b       = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 2, 4}}});
        auto input   = m2.add_parameter("input", s);
        auto one     = m2.add_literal(1);
        auto two     = m2.add_literal(2);
        auto concat  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto concatb = m2.add_instruction(b, concat);
        auto sum     = m2.add_instruction(migraphx::make_op("add"), input, concatb);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), sum);
        auto x       = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), relu);
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), relu);
        auto add = m2.add_instruction(migraphx::make_op("add"), x, y);
        m2.add_instruction(pass_op{}, add);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_non_comm_flipped_input)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto one   = m1.add_literal(1);
        auto oneb  = m1.add_instruction(b, one);
        auto two   = m1.add_literal(2);
        auto twob  = m1.add_instruction(b, two);
        auto sum1  = m1.add_instruction(migraphx::make_op("sub"), x, oneb);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("sub"), twob, y);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto add   = m1.add_instruction(migraphx::make_op("sub"), relu1, relu2);
        m1.add_instruction(pass_op{}, add);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m2.add_parameter("input", s);
        auto x     = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto one     = m2.add_literal(1);
        auto neg_one = m2.add_instruction(migraphx::make_op("neg"), one);
        auto oneb    = m2.add_instruction(b, neg_one);
        auto two     = m2.add_literal(2);
        auto twob    = m2.add_instruction(b, two);
        auto sum1    = m2.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1   = m2.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2    = m2.add_instruction(migraphx::make_op("sub"), twob, y);
        auto relu2   = m2.add_instruction(migraphx::make_op("relu"), sum2);
        auto add     = m2.add_instruction(migraphx::make_op("sub"), relu1, relu2);
        m2.add_instruction(pass_op{}, add);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_reduce0)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);

        auto one = m1.add_literal(1);
        auto two = m1.add_literal(2);

        auto arx   = m1.add_instruction(migraphx::make_op("contiguous"), x);
        auto ary   = m1.add_instruction(migraphx::make_op("contiguous"), y);
        auto rmax0 = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 1}}}), x);
        auto rmin0 = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0, 1}}}), x);
        auto rmax1 = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), arx, one);
        auto rmin1 = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), ary, two);
        auto rmax2 = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 1}}}), y);
        auto rmin2 = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0, 1}}}), y);
        m1.add_return({rmax0, rmin0, rmax1, rmin1, rmax2, rmin2});
    }

    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_reduce1)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);

        auto rmax0 = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 2}}}), x);
        auto rmin0 = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0, 2}}}), x);
        auto rmax2 = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 2}}}), y);
        auto rmin2 = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0, 2}}}), y);
        m1.add_return({rmax0, rmin0, rmax2, rmin2});
    }

    migraphx::module m2;
    {
        auto input = m2.add_parameter("input", s);

        auto rmn  = m2.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0, 2}}}), input);
        auto slc0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), rmn);
        auto rmx  = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 2}}}), input);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), rmx);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), rmn);
        auto slc3 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), rmx);
        m2.add_return({slc3, slc2, slc1, slc0});
    }

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_reduce2)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto rmax0 = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 2}}}), x);
        auto rmin0 = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0, 1}}}), x);
        auto rmax2 = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 2}}}), y);
        auto rmin2 = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0, 1}}}), y);
        m1.add_return({rmax0, rmin0, rmax2, rmin2});
    }

    migraphx::module m2;
    {
        auto input = m2.add_parameter("input", s);
        auto x     = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto rmn1 = m2.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0, 1}}}), x);
        auto y    = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto rmn2 = m2.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0, 1}}}), y);
        auto rms  = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 2}}}), input);
        auto slc0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), rms);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), rms);
        m2.add_return({slc1, rmn2, slc0, rmn1});
    }

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_add_broadcast_constant)
{
    auto s  = migraphx::shape{migraphx::shape::float_type, {4, 2, 3}};
    auto bs = migraphx::shape{migraphx::shape::float_type, {3}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> outs;
        for(int64_t i = 0; i < 4; ++i)
        {
            auto sl = m1.add_instruction(
                migraphx::make_op("slice", {{"axes", {0}}, {"starts", {i}}, {"ends", {i + 1}}}), x);
            auto b  = m1.add_literal(migraphx::generate_literal(bs, i));
            auto bb = m1.add_instruction(
                migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", {1, 2, 3}}}), b);
            outs.push_back(m1.add_instruction(migraphx::make_op("add"), sl, bb));
        }
        m1.add_return(outs);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> biases;
        for(int64_t i = 0; i < 4; ++i)
        {
            auto b = m2.add_literal(migraphx::generate_literal(bs, i));
            biases.push_back(
                m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 1}}}), b));
        }
        auto c = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), biases);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), c);
        auto add = m2.add_instruction(migraphx::make_op("add"), x, mb);
        std::vector<migraphx::instruction_ref> outs;
        outs.reserve(4);
        for(int64_t i = 0; i < 4; ++i)
        {
            outs.push_back(m2.add_instruction(
                migraphx::make_op("slice", {{"axes", {0}}, {"starts", {i}}, {"ends", {i + 1}}}),
                add));
        }
        m2.add_return(outs);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_add_unexpanded_broadcast_constant)
{
    // The biases are broadcast only on the length 1 concat axis, so nothing is expanded and
    // they are concatenated as is
    auto s  = migraphx::shape{migraphx::shape::float_type, {4, 3}};
    auto bs = migraphx::shape{migraphx::shape::float_type, {3}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> outs;
        for(int64_t i = 0; i < 4; ++i)
        {
            auto sl = m1.add_instruction(
                migraphx::make_op("slice", {{"axes", {0}}, {"starts", {i}}, {"ends", {i + 1}}}), x);
            auto b = m1.add_literal(migraphx::generate_literal(bs, i));
            auto bb =
                m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 3}}}), b);
            outs.push_back(m1.add_instruction(migraphx::make_op("add"), sl, bb));
        }
        m1.add_return(outs);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> biases;
        for(int64_t i = 0; i < 4; ++i)
        {
            auto b = m2.add_literal(migraphx::generate_literal(bs, i));
            biases.push_back(
                m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 3}}}), b));
        }
        auto c   = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), biases);
        auto add = m2.add_instruction(migraphx::make_op("add"), x, c);
        std::vector<migraphx::instruction_ref> outs;
        outs.reserve(4);
        for(int64_t i = 0; i < 4; ++i)
        {
            outs.push_back(m2.add_instruction(
                migraphx::make_op("slice", {{"axes", {0}}, {"starts", {i}}, {"ends", {i + 1}}}),
                add));
        }
        m2.add_return(outs);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_add_broadcast_constant_wide_slice)
{
    // Each slice spans 2 rows of the broadcast axis, so the biases aren't length 1 on the
    // concat axis and aren't concatenated
    auto s  = migraphx::shape{migraphx::shape::float_type, {4, 3}};
    auto bs = migraphx::shape{migraphx::shape::float_type, {3}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> outs;
        for(int64_t i = 0; i < 2; ++i)
        {
            auto sl = m1.add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {0}}, {"starts", {2 * i}}, {"ends", {2 * i + 2}}}),
                x);
            auto b  = m1.add_literal(migraphx::generate_literal(bs, i));
            auto bb = m1.add_instruction(
                migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 3}}}), b);
            outs.push_back(m1.add_instruction(migraphx::make_op("add"), sl, bb));
        }
        m1.add_return(outs);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_mul_same_split)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 4}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto a = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), x);
        auto b = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), x);
        auto ma = m1.add_instruction(migraphx::make_op("mul"), a, a);
        auto mb = m1.add_instruction(migraphx::make_op("mul"), b, b);
        m1.add_return({ma, mb});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", s);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), x, x);
        auto a   = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), mul);
        auto b = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), mul);
        m2.add_return({a, b});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_reduce_chunked)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 8}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto a = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), x);
        auto b = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {8}}}), x);
        auto ra = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), a);
        auto rb = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), b);
        m1.add_return({ra, rb});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", s);
        auto r  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 4}}}), x);
        auto rs = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), r);
        auto rr = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2}}}), rs);
        auto a  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), rr);
        auto b = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), rr);
        m2.add_return({a, b});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_add_relu_reshape)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto r     = migraphx::make_op("reshape", {{"dims", {3, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto one      = m1.add_literal(1);
        auto oneb     = m1.add_instruction(b, one);
        auto two      = m1.add_literal(2);
        auto twob     = m1.add_instruction(b, two);
        auto sum1     = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1    = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto reshape1 = m1.add_instruction(r, relu1);
        auto sum2     = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2    = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto reshape2 = m1.add_instruction(r, relu2);
        auto add      = m1.add_instruction(migraphx::make_op("add"), reshape1, reshape2);
        m1.add_instruction(pass_op{}, add);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b       = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 2, 4}}});
        auto input   = m2.add_parameter("input", s);
        auto one     = m2.add_literal(1);
        auto two     = m2.add_literal(2);
        auto concat  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto concatb = m2.add_instruction(b, concat);
        auto sum     = m2.add_instruction(migraphx::make_op("add"), input, concatb);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), sum);
        auto rsp     = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 8}}}), relu);
        auto slc1    = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), rsp);

        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {8}}}), rsp);

        auto add = m2.add_instruction(migraphx::make_op("add"), slc1, slc2);
        m2.add_instruction(pass_op{}, add);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_mul_broadcast_diff_size)
{
    auto s1 = migraphx::shape{migraphx::shape::int32_type, {1, 38, 4250, 64}};
    auto s2 = migraphx::shape{migraphx::shape::int32_type, {64}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s1);
        auto lit1   = m1.add_literal(migraphx::generate_literal(s2, 1));
        auto lit2   = m1.add_literal(migraphx::generate_literal(s2, 2));
        auto split1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {154}}}), x);
        auto split2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {154}}, {"ends", {4250}}}), x);
        auto lit1b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 38, 154, 64}}}), lit1);
        auto lit2b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 38, 4096, 64}}}), lit2);
        auto mul1 = m1.add_instruction(migraphx::make_op("mul"), split1, lit1b);
        auto mul2 = m1.add_instruction(migraphx::make_op("mul"), split2, lit2b);
        m1.add_return({mul1, mul2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// Do not fuse with inter split group dependency
TEST_CASE(find_splits_inter_group_dependency)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), x);
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), relu1, x);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), y);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), y, relu2);
        m1.add_return({sum1, sum2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(find_splits_for_pointwise0)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {3, 2, 4}};
    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto input = mm->add_parameter("input", s);
        auto x     = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto relu_x = add_pointwise(p1, "main:pointwise0", {x}, single_pointwise("relu"));
        auto relu_y = add_pointwise(p1, "main:pointwise1", {y}, single_pointwise("relu"));
        mm->add_return({relu_x, relu_y});
    }
    migraphx::run_passes(p1, {migraphx::simplify_algebra{}, migraphx::dead_code_elimination{}});

    migraphx::program p2;
    {
        auto* mm    = p2.get_main_module();
        auto input  = mm->add_parameter("input", s);
        auto relu   = add_pointwise(p2, "main:pointwise0", {input}, single_pointwise("relu"));
        auto relu_x = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), relu);
        auto relu_y = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), relu);
        mm->add_return({relu_x, relu_y});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(find_splits_for_pointwise1)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {3, 2, 4}};
    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto input = mm->add_parameter("input", s);
        auto x     = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto sig_add_x =
            add_pointwise(p1, "main:pointwise0", {x}, [=](auto* pm, const auto& inputs) {
                auto sig = pm->add_instruction(migraphx::make_op("sigmoid"), inputs[0]);
                return pm->add_instruction(migraphx::make_op("add"), sig, inputs[0]);
            });
        auto sig_add_y =
            add_pointwise(p1, "main:pointwise1", {y}, [=](auto* pm, const auto& inputs) {
                auto sig = pm->add_instruction(migraphx::make_op("sigmoid"), inputs[0]);
                return pm->add_instruction(migraphx::make_op("add"), sig, inputs[0]);
            });
        mm->add_return({sig_add_x, sig_add_y});
    }
    migraphx::run_passes(p1, {migraphx::simplify_algebra{}, migraphx::dead_code_elimination{}});

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto input = mm->add_parameter("input", s);
        auto sig_add =
            add_pointwise(p2, "main:pointwise0", {input}, [=](auto* pm, const auto& inputs) {
                auto sig = pm->add_instruction(migraphx::make_op("sigmoid"), inputs[0]);
                return pm->add_instruction(migraphx::make_op("add"), sig, inputs[0]);
            });
        auto relu_x = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), sig_add);
        auto relu_y = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), sig_add);
        mm->add_return({relu_x, relu_y});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(find_splits_for_pointwise2)
{
    // Note: has inter-split dependency with sigmoid(x) + x so first simplify_algebra should be a
    // noop
    auto s = migraphx::shape{migraphx::shape::float_type, {3, 2, 4}};
    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto input = mm->add_parameter("input", s);
        auto x     = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto sig_x = mm->add_instruction(migraphx::make_op("sigmoid"), x);
        auto add_x = mm->add_instruction(migraphx::make_op("add"), sig_x, x);
        auto sig_y = mm->add_instruction(migraphx::make_op("sigmoid"), y);
        auto add_y = mm->add_instruction(migraphx::make_op("add"), sig_y, y);
        mm->add_return({add_x, add_y});
    }
    migraphx::run_passes(p1,
                         {migraphx::simplify_algebra{},
                          migraphx::dead_code_elimination{},
                          migraphx::fuse_pointwise{},
                          migraphx::dead_code_elimination{},
                          migraphx::simplify_algebra{},
                          migraphx::dead_code_elimination{}});

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto input = mm->add_parameter("input", s);
        auto sig_add =
            add_pointwise(p2, "main:pointwise0", {input}, [=](auto* pm, const auto& inputs) {
                auto sig = pm->add_instruction(migraphx::make_op("sigmoid"), inputs[0]);
                return pm->add_instruction(migraphx::make_op("add"), sig, inputs[0]);
            });
        auto relu_x = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), sig_add);
        auto relu_y = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), sig_add);
        mm->add_return({relu_x, relu_y});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(hoist_pointwise_above_slices_relu)
{
    // Two sibling unit slices of the same tensor, each feeding an identical
    // relu, do not fully tile their tensor so the constant-folding split fusion
    // does not apply.  find_splits should instead hoist the relu above the
    // slices: relu runs once on the bounding slice and each consumer reads its
    // sub-range back.
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {3, 4}});
        auto s0 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), x);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), x);
        auto r0 = m1.add_instruction(migraphx::make_op("relu"), s0);
        auto r1 = m1.add_instruction(migraphx::make_op("relu"), s1);
        m1.add_return({r0, r1});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::float_type, {3, 4}});
        auto big = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), x);
        auto rb   = m2.add_instruction(migraphx::make_op("relu"), big);
        auto sub0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), rb);
        auto sub1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), rb);
        m2.add_return({sub0, sub1});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(hoist_no_tile_gap_unchanged)
{
    // Slices leave a gap in the bounding range ([0,1) and [2,3) over [0,3)),
    // so hoisting would compute the chain over elements no consumer needs.
    // find_splits must leave the module unchanged.
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {4, 4}});
        auto s0 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), x);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), x);
        auto r0 = m1.add_instruction(migraphx::make_op("relu"), s0);
        auto r1 = m1.add_instruction(migraphx::make_op("relu"), s1);
        m1.add_return({r0, r1});
    }
    migraphx::module before = m1;
    run_pass(m1);

    EXPECT(m1.sort() == before.sort());
}

TEST_CASE(hoist_different_chains_unchanged)
{
    // Sibling slices feed different pointwise chains (relu vs sigmoid), so they
    // do not group and nothing is hoisted.
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {3, 4}});
        auto s0 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), x);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), x);
        auto r0 = m1.add_instruction(migraphx::make_op("relu"), s0);
        auto r1 = m1.add_instruction(migraphx::make_op("sigmoid"), s1);
        m1.add_return({r0, r1});
    }
    migraphx::module before = m1;
    run_pass(m1);

    EXPECT(m1.sort() == before.sort());
}

TEST_CASE(simplify_slice_different_axis)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4, 2}};
    migraphx::module m1;
    {
        auto r     = migraphx::make_op("reshape", {{"dims", {3, 2, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto one  = m1.add_literal(1);
        auto oneb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4, 2}}}), one);
        auto two  = m1.add_literal(2);
        auto twob = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 3}, {"out_lens", {3, 2, 4, 1}}}), two);
        auto sum1     = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1    = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto reshape1 = m1.add_instruction(r, relu1);
        auto sum2     = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2    = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto reshape2 = m1.add_instruction(r, relu2);
        auto add      = m1.add_instruction(migraphx::make_op("add"), reshape1, reshape2);
        m1.add_instruction(pass_op{}, add);
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_slice_missing_begining_slice)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 3, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto one   = m1.add_literal(1);
        auto oneb  = m1.add_instruction(b, one);
        auto two   = m1.add_literal(2);
        auto twob  = m1.add_instruction(b, two);
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto add   = m1.add_instruction(migraphx::make_op("add"), relu1, relu2);
        m1.add_instruction(pass_op{}, add);
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_slice_missing_middle_slice)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 3, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto one   = m1.add_literal(1);
        auto oneb  = m1.add_instruction(b, one);
        auto two   = m1.add_literal(2);
        auto twob  = m1.add_instruction(b, two);
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto add   = m1.add_instruction(migraphx::make_op("add"), relu1, relu2);
        m1.add_instruction(pass_op{}, add);
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_slice_missing_end_slice)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 3, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto one   = m1.add_literal(1);
        auto oneb  = m1.add_instruction(b, one);
        auto two   = m1.add_literal(2);
        auto twob  = m1.add_instruction(b, two);
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto add   = m1.add_instruction(migraphx::make_op("add"), relu1, relu2);
        m1.add_instruction(pass_op{}, add);
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_add_relu_concat_same_axis)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto one    = m1.add_literal(1);
        auto oneb   = m1.add_instruction(b, one);
        auto two    = m1.add_literal(2);
        auto twob   = m1.add_instruction(b, two);
        auto sum1   = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1  = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2   = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2  = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), relu1, relu2);
        m1.add_instruction(pass_op{}, concat);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b       = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 2, 4}}});
        auto input   = m2.add_parameter("input", s);
        auto one     = m2.add_literal(1);
        auto two     = m2.add_literal(2);
        auto concat  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto concatb = m2.add_instruction(b, concat);
        auto sum     = m2.add_instruction(migraphx::make_op("add"), input, concatb);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), sum);
        m2.add_instruction(pass_op{}, relu);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_add_relu_multi_axes)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4, 6}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4, 3}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 3}}, {"starts", {0, 0}}, {"ends", {1, 3}}}),
            input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 3}}, {"starts", {1, 3}}, {"ends", {2, 6}}}),
            input);
        auto one   = m1.add_literal(1);
        auto oneb  = m1.add_instruction(b, one);
        auto two   = m1.add_literal(2);
        auto twob  = m1.add_instruction(b, two);
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto add   = m1.add_instruction(migraphx::make_op("add"), relu1, relu2);
        m1.add_instruction(pass_op{}, add);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_add_relu_used_multiple_split1)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto one   = m1.add_literal(1);
        auto oneb  = m1.add_instruction(b, one);
        auto two   = m1.add_literal(2);
        auto twob  = m1.add_instruction(b, two);
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto add1  = m1.add_instruction(migraphx::make_op("add"), relu1, relu2);
        auto add2  = m1.add_instruction(migraphx::make_op("add"), x, add1);
        m1.add_instruction(pass_op{}, add2);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 2, 4}}});
        auto input = m2.add_parameter("input", s);
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto one     = m2.add_literal(1);
        auto two     = m2.add_literal(2);
        auto concat  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto concatb = m2.add_instruction(b, concat);
        auto sum     = m2.add_instruction(migraphx::make_op("add"), input, concatb);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), sum);
        auto x       = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), relu);
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), relu);
        auto add1 = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto add2 = m2.add_instruction(migraphx::make_op("add"), slice, add1);
        m2.add_instruction(pass_op{}, add2);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_add_relu_used_multiple_split2)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 1, 4}}});
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto z     = m1.add_instruction(migraphx::make_op("relu"), x);
        auto one   = m1.add_literal(1);
        auto oneb  = m1.add_instruction(b, one);
        auto two   = m1.add_literal(2);
        auto twob  = m1.add_instruction(b, two);
        auto sum1  = m1.add_instruction(migraphx::make_op("add"), x, oneb);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), sum1);
        auto sum2  = m1.add_instruction(migraphx::make_op("add"), y, twob);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), sum2);
        auto add1  = m1.add_instruction(migraphx::make_op("add"), relu1, relu2);
        auto add2  = m1.add_instruction(migraphx::make_op("add"), z, add1);
        m1.add_instruction(pass_op{}, add2);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto b     = migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {3, 2, 4}}});
        auto input = m2.add_parameter("input", s);
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto z       = m2.add_instruction(migraphx::make_op("relu"), slice);
        auto one     = m2.add_literal(1);
        auto two     = m2.add_literal(2);
        auto concat  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), one, two);
        auto concatb = m2.add_instruction(b, concat);
        auto sum     = m2.add_instruction(migraphx::make_op("add"), input, concatb);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), sum);
        auto x       = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), relu);
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), relu);
        auto add1 = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto add2 = m2.add_instruction(migraphx::make_op("add"), z, add1);
        m2.add_instruction(pass_op{}, add2);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_split_between_add)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto x     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto y = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto sum = m1.add_instruction(migraphx::make_op("add"), x, y);
        m1.add_instruction(pass_op{}, sum);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

static void test_dot_horiz(migraphx::shape::type_t type, const std::string& dot_type)
{
    auto s = migraphx::shape{type, {3, 2, 2}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto a     = m1.add_literal(migraphx::generate_literal(s, 0));
        auto b     = m1.add_literal(migraphx::generate_literal(s, 1));
        auto x     = m1.add_instruction(migraphx::make_op(dot_type), input, a);
        auto y     = m1.add_instruction(migraphx::make_op(dot_type), input, b);
        m1.add_instruction(pass_op{}, x, y);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto input  = m2.add_parameter("input", s);
        auto a      = m2.add_literal(migraphx::generate_literal(s, 0));
        auto b      = m2.add_literal(migraphx::generate_literal(s, 1));
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), a, b);
        auto dot    = m2.add_instruction(migraphx::make_op(dot_type), input, concat);
        auto x      = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {2}}}), dot);
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {2}}, {"ends", {4}}}), dot);
        m2.add_instruction(pass_op{}, x, y);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_dot_horiz) { test_dot_horiz(migraphx::shape::int32_type, "dot"); }

TEST_CASE(simplify_quant_dot_horiz) { test_dot_horiz(migraphx::shape::int8_type, "quant_dot"); }

TEST_CASE(simplify_dot_horiz_same_constant)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 2}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto a     = m1.add_literal(migraphx::generate_literal(s, 0));
        auto x     = m1.add_instruction(migraphx::make_op("dot"), input, a);
        auto y     = m1.add_instruction(migraphx::make_op("dot"), input, a);
        m1.add_instruction(pass_op{}, x, y);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto input     = m2.add_parameter("input", s);
        auto a         = m2.add_literal(migraphx::generate_literal(s, 0));
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), a);
        auto bcast     = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {3, 2, 2, 2}}}), unsqueeze);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 2, 4}}}), bcast);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), input, reshape);
        auto x   = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {2}}}), dot);
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {2}}, {"ends", {4}}}), dot);
        m2.add_instruction(pass_op{}, x, y);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_dot_horiz_flipped)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 2, 2}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto a     = m1.add_literal(migraphx::generate_literal(s, 0));
        auto b     = m1.add_literal(migraphx::generate_literal(s, 1));
        auto x     = m1.add_instruction(migraphx::make_op("dot"), input, a);
        auto y     = m1.add_instruction(migraphx::make_op("dot"), b, input);
        auto sum   = m1.add_instruction(migraphx::make_op("add"), x, y);
        m1.add_instruction(pass_op{}, sum);
    }

    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_dot_horiz_reshape)
{
    auto s = migraphx::shape{migraphx::shape::int32_type, {3, 4, 4}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto a     = m1.add_literal(migraphx::generate_literal(s, 0));
        auto b     = m1.add_literal(migraphx::generate_literal(s, 1));
        auto x     = m1.add_instruction(migraphx::make_op("dot"), input, a);
        auto y     = m1.add_instruction(migraphx::make_op("dot"), input, b);
        auto x_rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 4, 2, 2}}}), x);
        auto y_rsp =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}, {"steps", {2}}}), y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), {x_rsp, y_rsp});
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto input  = m2.add_parameter("input", s);
        auto a      = m2.add_literal(migraphx::generate_literal(s, 0));
        auto b      = m2.add_literal(migraphx::generate_literal(s, 1));
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), a, b);
        auto dot    = m2.add_instruction(migraphx::make_op("dot"), input, concat);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 4, 4, 2}}}), dot);
        auto x   = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {2}}}), rsp);
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {2}}, {"ends", {4}}}), rsp);
        auto sum = m2.add_instruction(migraphx::make_op("add"), {x, y});
        m2.add_instruction(pass_op{}, sum);
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_conv_horiz)
{
    auto s  = migraphx::shape{migraphx::shape::int32_type, {8, 3, 64, 64}};
    auto ws = migraphx::shape{migraphx::shape::int32_type, {12, 3, 3, 3}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto a     = m1.add_literal(migraphx::generate_literal(ws, 0));
        auto b     = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto x     = m1.add_instruction(migraphx::make_op("convolution"), input, a);
        auto y     = m1.add_instruction(migraphx::make_op("convolution"), input, b);
        auto sum   = m1.add_instruction(migraphx::make_op("add"), x, y);
        m1.add_instruction(pass_op{}, sum);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto input  = m2.add_parameter("input", s);
        auto a      = m2.add_literal(migraphx::generate_literal(ws, 0));
        auto b      = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto conv   = m2.add_instruction(migraphx::make_op("convolution"), input, concat);
        auto x      = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {12}}}), conv);
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {12}}, {"ends", {24}}}), conv);
        auto sum = m2.add_instruction(migraphx::make_op("add"), x, y);
        m2.add_instruction(pass_op{}, sum);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_group_conv_horiz)
{
    auto s  = migraphx::shape{migraphx::shape::int32_type, {1, 32, 111, 111}};
    auto ws = migraphx::shape{migraphx::shape::int32_type, {32, 1, 7, 7}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto w1    = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto w2    = m1.add_literal(migraphx::generate_literal(ws, 2));
        auto conv1 = m1.add_instruction(
            migraphx::make_op(
                "convolution",
                {{"padding", {3, 3}}, {"stride", {2, 2}}, {"dilation", {1, 1}}, {"group", 32}}),
            x,
            w1);
        auto conv2 = m1.add_instruction(
            migraphx::make_op(
                "convolution",
                {{"padding", {3, 3}}, {"stride", {2, 2}}, {"dilation", {1, 1}}, {"group", 32}}),
            x,
            w2);
        m1.add_instruction(pass_op{}, conv1, conv2);
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_conv_horiz_grouped)
{
    auto s   = migraphx::shape{migraphx::shape::int32_type, {8, 6, 64, 64}};
    auto ws1 = migraphx::shape{migraphx::shape::int32_type, {6, 6, 3, 3}};
    auto ws2 = migraphx::shape{migraphx::shape::int32_type, {8, 6, 64, 64}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto a     = m1.add_literal(migraphx::generate_literal(ws1, 0));
        auto b     = m1.add_literal(migraphx::generate_literal(ws1, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(ws2, 2));
        auto d     = m1.add_literal(migraphx::generate_literal(ws2, 3));
        auto convx =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, a);
        auto convy =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, b);
        auto dotx = m1.add_instruction(migraphx::make_op("dot"), input, c);
        auto doty = m1.add_instruction(migraphx::make_op("dot"), input, d);
        auto max1 = m1.add_instruction(migraphx::make_op("max"), convx, convy);
        auto max2 = m1.add_instruction(migraphx::make_op("max"), dotx, doty);
        auto sum3 = m1.add_instruction(migraphx::make_op("add"), max1, max2);

        m1.add_instruction(pass_op{}, sum3);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto input   = m2.add_parameter("input", s);
        auto a       = m2.add_literal(migraphx::generate_literal(ws1, 0));
        auto b       = m2.add_literal(migraphx::generate_literal(ws1, 1));
        auto c       = m2.add_literal(migraphx::generate_literal(ws2, 2));
        auto d       = m2.add_literal(migraphx::generate_literal(ws2, 3));
        auto concat1 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto concat2 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), c, d);
        auto conv    = m2.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, concat1);
        auto convx = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {6}}}), conv);
        auto convy = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {6}}, {"ends", {12}}}), conv);
        auto max1 = m2.add_instruction(migraphx::make_op("max"), convx, convy);
        auto dot  = m2.add_instruction(migraphx::make_op("dot"), input, concat2);
        auto dotx = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {64}}}), dot);
        auto doty = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {64}}, {"ends", {128}}}), dot);
        auto max2 = m2.add_instruction(migraphx::make_op("max"), dotx, doty);
        auto sum3 = m2.add_instruction(migraphx::make_op("add"), max1, max2);
        m2.add_instruction(pass_op{}, sum3);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_conv_horiz_grouped_extra1)
{
    auto s   = migraphx::shape{migraphx::shape::int32_type, {8, 6, 64, 64}};
    auto ws1 = migraphx::shape{migraphx::shape::int32_type, {6, 6, 3, 3}};
    auto ws2 = migraphx::shape{migraphx::shape::int32_type, {8, 6, 64, 64}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto a     = m1.add_literal(migraphx::generate_literal(ws1, 0));
        auto b     = m1.add_literal(migraphx::generate_literal(ws1, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(ws2, 2));
        auto d     = m1.add_literal(migraphx::generate_literal(ws2, 3));
        auto e     = m1.add_literal(migraphx::generate_literal(s, 4));
        auto convx =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, a);
        auto convy =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, b);
        auto dotx    = m1.add_instruction(migraphx::make_op("dot"), input, c);
        auto doty    = m1.add_instruction(migraphx::make_op("dot"), input, d);
        auto sqdiffx = m1.add_instruction(migraphx::make_op("sqdiff"), input, e);
        auto max1    = m1.add_instruction(migraphx::make_op("max"), convx, convy);
        auto max2    = m1.add_instruction(migraphx::make_op("max"), dotx, doty);
        auto sum3    = sqdiffx;
        auto sum4    = m1.add_instruction(migraphx::make_op("add"), max1, max2);
        auto sum5    = m1.add_instruction(migraphx::make_op("add"), sum4, sum3);
        m1.add_instruction(pass_op{}, sum5);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto input   = m2.add_parameter("input", s);
        auto a       = m2.add_literal(migraphx::generate_literal(ws1, 0));
        auto b       = m2.add_literal(migraphx::generate_literal(ws1, 1));
        auto c       = m2.add_literal(migraphx::generate_literal(ws2, 2));
        auto d       = m2.add_literal(migraphx::generate_literal(ws2, 3));
        auto e       = m2.add_literal(migraphx::generate_literal(s, 4));
        auto concat1 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto concat2 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), c, d);
        auto conv    = m2.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, concat1);
        auto convx = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {6}}}), conv);
        auto convy = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {6}}, {"ends", {12}}}), conv);
        auto max1 = m2.add_instruction(migraphx::make_op("max"), convx, convy);
        auto dot  = m2.add_instruction(migraphx::make_op("dot"), input, concat2);
        auto dotx = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {64}}}), dot);
        auto doty = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {64}}, {"ends", {128}}}), dot);
        auto max2    = m2.add_instruction(migraphx::make_op("max"), dotx, doty);
        auto sqdiffx = m2.add_instruction(migraphx::make_op("sqdiff"), input, e);
        auto sum3    = sqdiffx;
        auto sum4    = m2.add_instruction(migraphx::make_op("add"), max1, max2);
        auto sum5    = m2.add_instruction(migraphx::make_op("add"), sum4, sum3);
        m2.add_instruction(pass_op{}, sum5);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_conv_horiz_grouped_extra2)
{
    auto s   = migraphx::shape{migraphx::shape::int32_type, {8, 6, 64, 64}};
    auto ws1 = migraphx::shape{migraphx::shape::int32_type, {6, 6, 3, 3}};
    auto ws2 = migraphx::shape{migraphx::shape::int32_type, {8, 6, 64, 64}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto a     = m1.add_literal(migraphx::generate_literal(ws1, 0));
        auto b     = m1.add_literal(migraphx::generate_literal(ws1, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(ws2, 2));
        auto d     = m1.add_literal(migraphx::generate_literal(ws2, 3));
        auto e     = m1.add_literal(migraphx::generate_literal(s, 4));
        auto f     = m1.add_literal(migraphx::generate_literal(s, 5));
        auto convx =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, a);
        auto convy =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, b);
        auto dotx    = m1.add_instruction(migraphx::make_op("dot"), input, c);
        auto doty    = m1.add_instruction(migraphx::make_op("dot"), input, d);
        auto sqdiffx = m1.add_instruction(migraphx::make_op("sqdiff"), input, e);
        auto sqdiffy = m1.add_instruction(migraphx::make_op("sqdiff"), input, f);
        auto max1    = m1.add_instruction(migraphx::make_op("max"), convx, convy);
        auto max2    = m1.add_instruction(migraphx::make_op("max"), dotx, doty);
        auto sum3    = m1.add_instruction(migraphx::make_op("add"), sqdiffx, sqdiffy);
        auto sum4    = m1.add_instruction(migraphx::make_op("add"), max1, max2);
        auto sum5    = m1.add_instruction(migraphx::make_op("add"), sum4, sum3);
        m1.add_instruction(pass_op{}, sum5);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto input   = m2.add_parameter("input", s);
        auto a       = m2.add_literal(migraphx::generate_literal(ws1, 0));
        auto b       = m2.add_literal(migraphx::generate_literal(ws1, 1));
        auto c       = m2.add_literal(migraphx::generate_literal(ws2, 2));
        auto d       = m2.add_literal(migraphx::generate_literal(ws2, 3));
        auto e       = m2.add_literal(migraphx::generate_literal(s, 4));
        auto f       = m2.add_literal(migraphx::generate_literal(s, 5));
        auto concat1 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto concat2 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), c, d);
        auto conv    = m2.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, concat1);
        auto convx = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {6}}}), conv);
        auto convy = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {6}}, {"ends", {12}}}), conv);
        auto max1 = m2.add_instruction(migraphx::make_op("max"), convx, convy);
        auto dot  = m2.add_instruction(migraphx::make_op("dot"), input, concat2);
        auto dotx = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {64}}}), dot);
        auto doty = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {64}}, {"ends", {128}}}), dot);
        auto max2    = m2.add_instruction(migraphx::make_op("max"), dotx, doty);
        auto sqdiffx = m2.add_instruction(migraphx::make_op("sqdiff"), input, e);
        auto sqdiffy = m2.add_instruction(migraphx::make_op("sqdiff"), input, f);
        auto sum3    = m2.add_instruction(migraphx::make_op("add"), sqdiffx, sqdiffy);
        auto sum4    = m2.add_instruction(migraphx::make_op("add"), max1, max2);
        auto sum5    = m2.add_instruction(migraphx::make_op("add"), sum4, sum3);
        m2.add_instruction(pass_op{}, sum5);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_mul_slice_conv_horiz_fusion)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::int32_type, {1, 1024, 17, 17}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::int32_type, {768, 1024, 1, 1}}));
        auto conv   = m1.add_instruction(migraphx::make_op("convolution"), x, w);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {384}}}), conv);
        auto a1 =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}, 1));
        auto b1 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 384, 17, 17}}}), a1);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), slice1, b1);
        auto a2 =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}, 2));
        auto b2 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 384, 17, 17}}}), a2);
        auto add1 = m1.add_instruction(migraphx::make_op("add"), mul, b2);
        auto a3 =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}, 3));
        auto b3 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 384, 17, 17}}}), a3);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {384}}, {"ends", {768}}}), conv);
        auto add2 = m1.add_instruction(migraphx::make_op("add"), slice2, b3);
        m1.add_instruction(pass_op{}, add1, add2);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int32_type, {1, 1024, 17, 17}});
        auto w = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::int32_type, {768, 1024, 1, 1}}));
        auto wslice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {384}}}), w);
        auto a1 =
            m2.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}, 1));
        auto b1 = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {384, 1024, 1, 1}}}), a1);
        auto mul     = m2.add_instruction(migraphx::make_op("mul"), b1, wslice1);
        auto wslice2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {384}}, {"ends", {768}}}), w);
        auto concat1 = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), mul, wslice2);
        auto conv    = m2.add_instruction(migraphx::make_op("convolution"), x, concat1);
        auto a2 =
            m2.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}, 2));
        auto a3 =
            m2.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {384}}, 3));
        auto concat2 = m2.add_instruction(migraphx::make_op("concat"), a2, a3);
        auto b4      = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 768, 17, 17}}}), concat2);
        auto add    = m2.add_instruction(migraphx::make_op("add"), conv, b4);
        auto slice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {384}}}), add);
        auto slice2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {384}}, {"ends", {768}}}), add);
        m2.add_instruction(pass_op{}, slice1, slice2);
    }
    EXPECT(m1.sort() == m2.sort());
}

template <std::size_t BS, bool TransposeInput>
static void reorder_reshape_slice()
{
    std::vector<int64_t> perm0 = {0, 2, 1, 3};
    std::vector<int64_t> perm1 = {0, 2, 3, 1};
    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::float_type, {BS, 128, 1920}};
        if(TransposeInput)
        {
            s = migraphx::shape{migraphx::shape::float_type, {BS, 128, 1920}, {165120, 1, 128}};
        }
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {640}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {640}}, {"ends", {1280}}}),
            input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {1280}}, {"ends", {1920}}}),
            input);

        std::vector<int64_t> lens = {static_cast<int64_t>(BS), 128, 10, 64};
        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc1);
        auto r2 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc2);

        auto t0 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), r0);
        auto t1 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), r1);
        auto t2 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm1}}), r2);

        auto sum = m1.add_instruction(migraphx::make_op("add"), t0, t1);
        auto ret = m1.add_instruction(migraphx::make_op("dot"), sum, t2);
        m1.add_return({ret});
    };

    migraphx::module m2;
    {
        auto s = migraphx::shape{migraphx::shape::float_type, {BS, 128, 1920}};
        if(TransposeInput)
        {
            s = migraphx::shape{migraphx::shape::float_type, {BS, 128, 1920}, {165120, 1, 128}};
        }
        auto input                = m2.add_parameter("input", s);
        auto rsp_input            = input;
        std::vector<int64_t> lens = {static_cast<int64_t>(BS), 128, 30, 64};
        auto r = m2.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), rsp_input);

        auto slc0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {10}}}), r);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {10}}, {"ends", {20}}}), r);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {20}}, {"ends", {30}}}), r);

        auto t0 =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), slc0);
        auto t1 =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), slc1);
        auto t2 =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", perm1}}), slc2);

        auto sum = m2.add_instruction(migraphx::make_op("add"), t0, t1);
        auto ret = m2.add_instruction(migraphx::make_op("dot"), sum, t2);
        m2.add_return({ret});
    };
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE_REGISTER(reorder_reshape_slice<1, true>); // test if contiguous is added as necessary if
                                                    // input is transposed
TEST_CASE_REGISTER(reorder_reshape_slice<4, true>);
TEST_CASE_REGISTER(reorder_reshape_slice<8, true>);
TEST_CASE_REGISTER(reorder_reshape_slice<1, false>);
TEST_CASE_REGISTER(reorder_reshape_slice<4, false>);
TEST_CASE_REGISTER(reorder_reshape_slice<8, false>);

template <std::size_t BS>
static void reorder_reshape_slice_move_axis1()
{
    migraphx::module m1;
    {
        auto s                     = migraphx::shape{migraphx::shape::float_type, {BS, 256, 96}};
        std::vector<int64_t> perm0 = {0, 2, 1, 3};
        std::vector<int64_t> perm1 = {0, 2, 3, 1};
        auto input                 = m1.add_parameter("input", s);
        auto slc0                  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {32}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {32}}, {"ends", {64}}}), input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {64}}, {"ends", {96}}}), input);

        std::vector<int64_t> lens = {static_cast<int64_t>(BS), 64, 4, 32};
        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc1);
        auto r2 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc2);

        auto t0 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), r0);
        auto t1 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), r1);
        auto t2 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm1}}), r2);

        auto sum = m1.add_instruction(migraphx::make_op("add"), t0, t1);
        auto ret = m1.add_instruction(migraphx::make_op("dot"), sum, t2);
        m1.add_return({ret});
    };

    migraphx::module m2;
    {
        auto s                     = migraphx::shape{migraphx::shape::float_type, {BS, 256, 96}};
        std::vector<int64_t> perm0 = {0, 2, 1, 3};
        std::vector<int64_t> perm1 = {0, 2, 3, 1};
        auto input                 = m2.add_parameter("input", s);
        std::vector<int64_t> lens  = {static_cast<int64_t>(BS), 64, 4, 96};
        auto rsp  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), input);
        auto slc0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {32}}}), rsp);
        auto t0 =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), slc0);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {32}}, {"ends", {64}}}), rsp);
        auto t1 =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), slc1);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {64}}, {"ends", {96}}}), rsp);
        auto t2 =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", perm1}}), slc2);

        auto sum = m2.add_instruction(migraphx::make_op("add"), t0, t1);
        auto ret = m2.add_instruction(migraphx::make_op("dot"), sum, t2);
        m2.add_return({ret});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE_REGISTER(reorder_reshape_slice_move_axis1<4>);
TEST_CASE_REGISTER(reorder_reshape_slice_move_axis1<8>);

TEST_CASE(reorder_reshape_slice_move_axis2)
{
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {128, 96}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {32}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {32}}, {"ends", {64}}}), input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {64}}, {"ends", {96}}}), input);

        std::vector<int64_t> lens = {1, 16, 8, 32};
        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc1);
        auto r2 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc2);

        auto sum = m1.add_instruction(migraphx::make_op("add"), r0, r1);
        auto ret = m1.add_instruction(migraphx::make_op("mul"), sum, r2);
        m1.add_return({ret});
    };

    migraphx::module m2;
    {
        auto s                    = migraphx::shape{migraphx::shape::float_type, {128, 96}};
        auto input                = m2.add_parameter("input", s);
        std::vector<int64_t> lens = {1, 16, 8, 96};
        auto rsp  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), input);
        auto slc0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {32}}}), rsp);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {32}}, {"ends", {64}}}), rsp);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {64}}, {"ends", {96}}}), rsp);

        auto sum = m2.add_instruction(migraphx::make_op("add"), slc0, slc1);
        auto ret = m2.add_instruction(migraphx::make_op("mul"), sum, slc2);
        m2.add_return({ret});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_reshape_slice_len_1)
{
    // Sliced axis (2) is an inner subdimension in the merged destination
    // dimension so the transformation must not apply.
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {1, 128, 3}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {2}}, {"ends", {3}}}), input);

        std::vector<int64_t> lens = {1, 128};
        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc1);
        auto r2 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc2);

        auto sum = m1.add_instruction(migraphx::make_op("add"), r0, r1);
        auto ret = m1.add_instruction(migraphx::make_op("mul"), sum, r2);
        m1.add_return({ret});
    };

    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_reshape_slice_move_axis3)
{
    // Sliced axis (1) maps to a destination dimension where another axis's
    // subdimension with len > 1 precedes it, so the transformation must
    // not apply.
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {128, 96}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {32}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {32}}, {"ends", {64}}}), input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {64}}, {"ends", {96}}}), input);

        std::vector<int64_t> lens = {1, 16, 16, 16};
        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc1);
        auto r2 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc2);

        auto sum = m1.add_instruction(migraphx::make_op("add"), r0, r1);
        auto ret = m1.add_instruction(migraphx::make_op("mul"), sum, r2);
        m1.add_return({ret});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_reshape_slice_multi_axes)
{
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {6, 8, 5}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 1}}, {"starts", {0, 0}}, {"ends", {3, 4}}}),
            input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 1}}, {"starts", {3, 4}}, {"ends", {6, 8}}}),
            input);

        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 2, 2, 5}}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 2, 2, 5}}}), slc1);

        auto sum = m1.add_instruction(migraphx::make_op("add"), r0, r1);
        m1.add_return({sum});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        migraphx::shape s{migraphx::shape::float_type, {6, 8, 5}};
        auto input = m2.add_parameter("input", s);
        auto rsp =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {6, 4, 2, 5}}}), input);
        auto slc0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 1}}, {"starts", {0, 0}}, {"ends", {3, 2}}}),
            rsp);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 1}}, {"starts", {3, 2}}, {"ends", {6, 4}}}),
            rsp);

        auto sum = m2.add_instruction(migraphx::make_op("add"), slc0, slc1);
        m2.add_return({sum});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_reshape_slice_multi_axes_not_apply)
{
    // Two sliced axes map to the same dst axis — cannot optimize
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {4, 6}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 1}}, {"starts", {0, 0}}, {"ends", {2, 3}}}),
            input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 1}}, {"starts", {2, 3}}, {"ends", {4, 6}}}),
            input);

        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {6}}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {6}}}), slc1);

        auto sum = m1.add_instruction(migraphx::make_op("add"), r0, r1);
        m1.add_return({sum});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_reshape_slice_squeeze_inner_axis)
{
    // Slice on innermost axis followed by squeeze (gridsample-like pattern).
    // The sliced axis is an inner subdimension in the merged destination
    // dimension so the transformation must not apply.
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {1, 2, 4, 2}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {1}}, {"ends", {2}}}), input);

        auto sq0 = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {3}}}), slc0);
        auto sq1 = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {3}}}), slc1);

        auto sum = m1.add_instruction(migraphx::make_op("add"), sq0, sq1);
        auto ret = m1.add_instruction(migraphx::make_op("mul"), sum, sq0);
        m1.add_return({ret});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_reshape_slice_inner_axis_non_unit)
{
    // Slice on innermost axis (len > 1) followed by reshape that merges it
    // with an outer axis.  The sliced axis is still an inner subdimension
    // so the transformation must not apply.
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {1, 2, 4, 4}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {2}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {2}}, {"ends", {4}}}), input);

        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 8}}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 8}}}), slc1);

        auto sum = m1.add_instruction(migraphx::make_op("add"), r0, r1);
        auto ret = m1.add_instruction(migraphx::make_op("mul"), sum, r0);
        m1.add_return({ret});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_reshape_slice_multi_rsp)
{
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {4, 128, 3, 32, 80}};
        auto input = m1.add_parameter("input", s);
        auto t1    = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {2, 0, 3, 1, 4}}}), input);
        auto slc0 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), t1);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), t1);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), t1);

        auto c1_1 = m1.add_instruction(migraphx::make_op("contiguous"), slc1);
        auto c2_1 = m1.add_instruction(migraphx::make_op("contiguous"), slc2);

        auto c1 = m1.add_instruction(migraphx::make_op("contiguous"), slc1);
        auto r1 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 32, 128, 80}}}), c1);

        auto c2 = m1.add_instruction(migraphx::make_op("contiguous"), slc2);
        auto r2 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 32, 128, 80}}}), c2);

        auto r1_1 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {128, 128, 80}}}), c1_1);
        auto r2_1 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {128, 128, 80}}}), c2_1);

        auto c0 = m1.add_instruction(migraphx::make_op("contiguous"), slc0);
        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {128, 128, 80}}}), c0);

        auto t2 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), r1_1);
        auto c_t2 = m1.add_instruction(migraphx::make_op("contiguous"), t2);

        auto dot = m1.add_instruction(migraphx::make_op("dot"), r0, c_t2);

        m1.add_return({r1, r2, dot, r2_1});
    };

    migraphx::module m2;
    {
        migraphx::shape s{migraphx::shape::float_type, {4, 128, 3, 32, 80}};
        auto input = m2.add_parameter("input", s);
        auto t1    = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {2, 0, 3, 1, 4}}}), input);
        auto rsp1 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {384, 128, 80}}}), t1);
        auto slc0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {256}}, {"ends", {384}}}), rsp1);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {128}}, {"ends", {256}}}), rsp1);

        auto t_slc1 =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), slc1);
        auto c_t_slc1 = m2.add_instruction(migraphx::make_op("contiguous"), t_slc1);

        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {128}}}), rsp1);

        auto dot = m2.add_instruction(migraphx::make_op("dot"), slc2, c_t_slc1);

        auto rsp2 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {12, 32, 128, 80}}}), t1);

        auto slc2_1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {4}}, {"ends", {8}}}), rsp2);

        auto slc2_2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {8}}, {"ends", {12}}}), rsp2);

        m2.add_return({slc2_1, slc2_2, dot, slc0});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_reshape_slice_partial)
{
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {128, 96}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {8}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {8}}, {"ends", {16}}}), input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {16}}, {"ends", {24}}}), input);
        auto slc3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {24}}, {"ends", {128}}}), input);

        std::vector<int64_t> lens = {2, 4, 96};
        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc1);
        auto r2 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc2);

        auto sum = m1.add_instruction(migraphx::make_op("add"), r0, r1);
        auto ret = m1.add_instruction(migraphx::make_op("mul"), sum, r2);
        m1.add_return({ret, slc3});
    };

    migraphx::module m2;
    {
        migraphx::shape s{migraphx::shape::float_type, {128, 96}};
        auto input = m2.add_parameter("input", s);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {32, 4, 96}}}), input);
        auto slc3 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {24}}, {"ends", {128}}}), input);

        auto slc0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), rsp);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {4}}}), rsp);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {4}}, {"ends", {6}}}), rsp);

        auto sum = m2.add_instruction(migraphx::make_op("add"), slc0, slc1);
        auto ret = m2.add_instruction(migraphx::make_op("mul"), sum, slc2);
        m2.add_return({ret, slc3});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_reshape_slice_uneven_slice)
{
    auto create_p = [] {
        migraphx::module m;
        migraphx::shape s{migraphx::shape::float_type, {128, 96}};
        auto input = m.add_parameter("input", s);
        auto slc0  = m.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {31}}}), input);
        auto slc1 = m.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {31}}, {"ends", {62}}}), input);
        auto slc2 = m.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {62}}, {"ends", {93}}}), input);
        auto slc3 = m.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {93}}, {"ends", {128}}}), input);

        std::vector<int64_t> lens = {1, 31, 96};
        auto r0 = m.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc0);
        auto r1 = m.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc1);
        auto r2 = m.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc2);

        auto sum = m.add_instruction(migraphx::make_op("add"), r0, r1);
        auto ret = m.add_instruction(migraphx::make_op("mul"), sum, r2);
        m.add_return({ret, slc3});

        return m;
    };

    auto m1 = create_p();
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

template <std::size_t BS>
static void reorder_reshape_slice_diff_dims()
{
    migraphx::module m1;
    {
        auto s     = migraphx::shape{migraphx::shape::float_type, {BS, 96, 96}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {32}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {32}}, {"ends", {64}}}), input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {64}}, {"ends", {96}}}), input);

        std::vector<int64_t> lens  = {static_cast<int64_t>(BS), 32, 3, 32};
        std::vector<int64_t> lens1 = {static_cast<int64_t>(BS), 48, 2, 32};
        auto r0 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc0);
        auto r1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens1}}), slc1);
        auto r2 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), slc2);

        m1.add_return({r0, r1, r2});
    };

    migraphx::module m2;
    {
        auto s     = migraphx::shape{migraphx::shape::float_type, {BS, 96, 96}};
        auto input = m2.add_parameter("input", s);
        auto slc1  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {32}}, {"ends", {64}}}), input);
        std::vector<int64_t> lens1 = {static_cast<int64_t>(BS), 48, 2, 32};
        auto r1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", lens1}}), slc1);

        std::vector<int64_t> lens = {static_cast<int64_t>(BS), 32, 3, 96};
        auto r_new = m2.add_instruction(migraphx::make_op("reshape", {{"dims", lens}}), input);
        auto slc0  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {32}}}), r_new);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {64}}, {"ends", {96}}}), r_new);

        m2.add_return({slc0, r1, slc2});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE_REGISTER(reorder_reshape_slice_diff_dims<4>);
TEST_CASE_REGISTER(reorder_reshape_slice_diff_dims<8>);

template <std::size_t BS>
static void reorder_slice_trans()
{
    std::vector<int64_t> perm = {0, 2, 1};

    migraphx::module m1;
    {
        auto s     = migraphx::shape{migraphx::shape::float_type, {BS, 128, 1920}};
        auto input = m1.add_parameter("input", s);
        auto slc0  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {640}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {640}}, {"ends", {1280}}}),
            input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {1280}}, {"ends", {1920}}}),
            input);

        auto t0 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm}}), slc0);
        auto t1 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm}}), slc1);
        auto t2 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm}}), slc2);

        auto sum = m1.add_instruction(migraphx::make_op("add"), t0, t1);
        auto ret = m1.add_instruction(migraphx::make_op("mul"), sum, t2);
        m1.add_return({ret});
    };

    migraphx::module m2;
    {
        auto s     = migraphx::shape{migraphx::shape::float_type, {BS, 128, 1920}};
        auto input = m2.add_parameter("input", s);
        auto r = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", perm}}), input);

        auto slc0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {640}}}), r);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {640}}, {"ends", {1280}}}), r);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1280}}, {"ends", {1920}}}), r);

        auto sum = m2.add_instruction(migraphx::make_op("add"), slc0, slc1);
        auto ret = m2.add_instruction(migraphx::make_op("mul"), sum, slc2);
        m2.add_return({ret});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE_REGISTER(reorder_slice_trans<1>);
TEST_CASE_REGISTER(reorder_slice_trans<8>);

template <std::size_t BS>
static void reorder_slice_trans_diff_perm()
{
    migraphx::module m1;
    {
        auto s                     = migraphx::shape{migraphx::shape::float_type, {BS, 128, 1920}};
        std::vector<int64_t> perm0 = {0, 2, 1};
        std::vector<int64_t> perm1 = {0, 1, 2};
        auto input                 = m1.add_parameter("input", s);
        auto slc0                  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {640}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {640}}, {"ends", {1280}}}),
            input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {1280}}, {"ends", {1920}}}),
            input);

        auto t0 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), slc0);
        auto t1 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm0}}), slc1);
        auto t2 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm1}}), slc2);

        auto sum = m1.add_instruction(migraphx::make_op("add"), t0, t1);
        auto ret = m1.add_instruction(migraphx::make_op("dot"), sum, t2);
        m1.add_return({ret});
    };

    run_pass(m1);
    auto m2 = m1;
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE_REGISTER(reorder_slice_trans_diff_perm<1>);
TEST_CASE_REGISTER(reorder_slice_trans_diff_perm<4>);

TEST_CASE(reorder_slice_trans_multi_outputs)
{
    migraphx::module m1;
    {
        auto s                    = migraphx::shape{migraphx::shape::float_type, {8, 128, 1920}};
        auto input                = m1.add_parameter("input", s);
        std::vector<int64_t> perm = {0, 2, 1};
        auto slc0                 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {640}}}), input);
        auto slc1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {640}}, {"ends", {1280}}}),
            input);
        auto slc2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {1280}}, {"ends", {1920}}}),
            input);

        auto t0 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm}}), slc0);
        auto t1 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm}}), slc1);
        auto t2 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", perm}}), slc2);

        auto sum      = m1.add_instruction(migraphx::make_op("add"), t0, t1);
        auto dot      = m1.add_instruction(migraphx::make_op("mul"), sum, t2);
        auto slc_cont = m1.add_instruction(migraphx::make_op("contiguous"), slc1);
        m1.add_return({slc_cont, dot});
    };
    run_pass(m1);
    auto m2 = m1;
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reorder_slice_ins_deps)
{
    auto create_module = [] {
        migraphx::module m;
        migraphx::shape sx{migraphx::shape::float_type, {4, 2}};
        migraphx::shape sy{migraphx::shape::float_type, {2, 2}};
        std::vector<float> datax = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<float> datay = {0, 1, 2, 3};
        auto inx                 = m.add_literal(migraphx::literal(sx, datax));
        auto iny                 = m.add_literal(migraphx::literal(sy, datay));
        auto slc0                = m.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), inx);
        auto slc1 = m.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {4}}}), inx);
        auto n0 = m.add_instruction(migraphx::make_op("neg"), slc0);
        auto a0 = m.add_instruction(migraphx::make_op("add"), n0, slc1);
        auto m0 = m.add_instruction(migraphx::make_op("mul"), a0, iny);
        auto r  = m.add_instruction(migraphx::make_op("add"), m0, slc0);
        m.add_return({r});

        return m;
    };

    auto m = create_module();
    run_pass(m);
    EXPECT(m == create_module());
}

TEST_CASE(dot_broadcast_different_broadcast1)
{
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {64}});
        auto y  = m1.add_parameter("y", {migraphx::shape::float_type, {64, 64}});
        auto xb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 3}, {"out_lens", {2, 4, 4, 64}}}), x);
        auto yb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 64, 64}}}), y);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), xb, yb);
        m1.add_return({dot});
    };

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::float_type, {64}});
        auto y   = m2.add_parameter("y", {migraphx::shape::float_type, {64, 64}});
        auto row = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), row, y);
        auto rows =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 64}}}), dot);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4, 64}}}), rows);
        m2.add_return({broadcast});
    };
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_broadcast_different_broadcast2)
{
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {384}});
        auto y  = m1.add_parameter("y", {migraphx::shape::float_type, {768, 3072}});
        auto xb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 384, 768}}}), x);
        auto yb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 768, 3072}}}), y);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), xb, yb);
        m1.add_return({dot});
    };

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::float_type, {384}});
        auto y  = m2.add_parameter("y", {migraphx::shape::float_type, {768, 3072}});
        auto xb = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {384, 768}}}), x);
        auto dot       = m2.add_instruction(migraphx::make_op("dot"), xb, y);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 384, 3072}}}), dot);
        m2.add_return({broadcast});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_broadcast_different_rank)
{
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {768}});
        auto y  = m1.add_parameter("y", {migraphx::shape::float_type, {768, 3072}});
        auto xb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 384, 768}}}), x);
        auto yb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 768, 3072}}}), y);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), xb, yb);
        m1.add_return({dot});
    };

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::float_type, {768}});
        auto y    = m2.add_parameter("y", {migraphx::shape::float_type, {768, 3072}});
        auto row  = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto dot  = m2.add_instruction(migraphx::make_op("dot"), row, y);
        auto rows = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {384, 3072}}}), dot);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 384, 3072}}}), rows);
        m2.add_return({broadcast});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_broadcast_unsqueezed_input)
{
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {1, 1, 1, 8}});
        auto y  = m1.add_parameter("y", {migraphx::shape::float_type, {8, 8}});
        auto xb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 8, 8}}}), x);
        auto yb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 8, 8}}}), y);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), xb, yb);
        m1.add_return({dot});
    };

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::float_type, {1, 1, 1, 8}});
        auto y    = m2.add_parameter("y", {migraphx::shape::float_type, {8, 8}});
        auto x_sq = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 1}}}), x);
        auto xb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 8}}}), x_sq);
        auto dot       = m2.add_instruction(migraphx::make_op("dot"), xb, y);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 8, 8}}}), dot);
        m2.add_return({broadcast});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

// A zero stride view has a zero stride on its non-unit batch axis, which
// cannot be squeezed away
TEST_CASE(dot_broadcast_scalar_view_nonunit_axis)
{
    auto create_module = [] {
        migraphx::module m;
        auto x = m.add_parameter("x", {migraphx::shape::float_type, {3, 1, 1}, {0, 0, 0}});
        auto y = m.add_parameter("y", {migraphx::shape::float_type, {2, 2}});
        auto xb =
            m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 2, 2}}}), x);
        auto yb =
            m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 2, 2}}}), y);
        auto dot = m.add_instruction(migraphx::make_op("dot"), xb, yb);
        m.add_return({dot});
        return m;
    };
    auto m = create_module();
    run_pass(m);
    EXPECT(m.sort() == create_module().sort());
}

TEST_CASE(dot_broadcast_rows)
{
    std::vector<float> weights(24);
    std::iota(weights.begin(), weights.end(), 0.0f);

    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {4}});
        auto xb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 4}}}), x);
        auto matrix =
            m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {4, 6}}, weights});
        auto dot = m1.add_instruction(migraphx::make_op("dot"), xb, matrix);
        m1.add_return({dot});
    };

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::float_type, {4}});
        auto row = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto matrix =
            m2.add_literal(migraphx::literal{{migraphx::shape::float_type, {4, 6}}, weights});
        auto dot = m2.add_instruction(migraphx::make_op("dot"), row, matrix);
        auto broadcast =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 6}}}), dot);
        m2.add_return({broadcast});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_broadcast_rows_rank2_input)
{
    migraphx::module m1;
    auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {1, 4}});
    auto xb = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 4}}}), x);
    auto matrix = m1.add_parameter("matrix", {migraphx::shape::float_type, {4, 6}});
    auto dot    = m1.add_instruction(migraphx::make_op("dot"), xb, matrix);
    m1.add_return({dot});

    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(dot_fusion_reshape)
{
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {2, 4096, 320}};
        auto input = m1.add_parameter("input", s);

        auto p0 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {2, 320, 320}}, 0));
        auto p1 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {2, 320, 320}}, 1));

        auto d0 = m1.add_instruction(migraphx::make_op("dot"), input, p0);
        auto d1 = m1.add_instruction(migraphx::make_op("dot"), input, p1);

        auto r0 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4096, 8, 40}}}), d0);
        m1.add_return({r0, d1});
    };

    migraphx::module m2;
    {
        migraphx::shape s{migraphx::shape::float_type, {2, 4096, 320}};
        auto input = m2.add_parameter("input", s);

        auto p0 = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {2, 320, 320}}, 0));
        auto p1 = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {2, 320, 320}}, 1));

        auto c = m2.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), p0, p1);
        auto d = m2.add_instruction(migraphx::make_op("dot"), input, c);

        auto s0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {320}}}), d);
        auto s1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {320}}, {"ends", {640}}}), d);

        auto r0 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4096, 8, 40}}}), s0);

        m2.add_return({r0, s1});
    };

    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(mul_dot_a)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a = m1.add_parameter("input", as);

        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 32}}));
        auto litb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", as.lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), a, litb);

        auto b   = m1.add_literal(migraphx::generate_literal(bs));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), mul, b);

        m1.add_return({dot});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto a = m2.add_parameter("input", as);

        auto lit =
            m2.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 32}}));
        auto litb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", as.lens()}}), lit);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 1}}, {"starts", {0, 0}}, {"ends", {1, 1}}}),
            litb);
        auto sq   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 1}}}), slc);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 2}}}), sq);
        auto litk = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", bs.lens()}}), unsq);

        auto b   = m2.add_literal(migraphx::generate_literal(bs));
        auto mul = m2.add_instruction(migraphx::make_op("mul"), b, litk);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), a, mul);

        m2.add_return({dot});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(mul_dot_b)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto b = m1.add_parameter("input", bs);

        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 32, 1}}));
        auto litb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", bs.lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), b, litb);

        auto a   = m1.add_literal(migraphx::generate_literal(as));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), a, mul);

        m1.add_return({dot});
    };
    run_pass(m1);

    migraphx::module m2;
    {

        auto b = m2.add_parameter("input", bs);

        auto lit =
            m2.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 32, 1}}));
        auto litb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", bs.lens()}}), lit);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 2}}, {"starts", {0, 0}}, {"ends", {1, 1}}}),
            litb);
        auto sq   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 2}}}), slc);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 1}}}), sq);
        auto litk = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", as.lens()}}), unsq);

        auto a   = m2.add_literal(migraphx::generate_literal(as));
        auto mul = m2.add_instruction(migraphx::make_op("mul"), a, litk);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), mul, b);

        m2.add_return({dot});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(mul_dot_a_not_k_broadcast)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a = m1.add_parameter("input", as);

        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 256, 1}}));
        auto litb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", as.lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), a, litb);

        auto b   = m1.add_literal(migraphx::generate_literal(bs));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), mul, b);

        m1.add_return({dot});
    };
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(mul_dot_b_not_k_broadcast)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto b = m1.add_parameter("input", bs);

        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 128}}));
        auto litb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", bs.lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), b, litb);

        auto a   = m1.add_literal(migraphx::generate_literal(as));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), a, mul);

        m1.add_return({dot});
    };
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(mul_dot_a_int4_dq)
{
    migraphx::shape as{migraphx::shape::float_type, {1, 32, 4096}};
    migraphx::shape bs{migraphx::shape::int8_type, {22016, 2048}};
    migraphx::shape cs{migraphx::shape::float_type, {22016, 4096}};
    migraphx::module m1;
    {
        auto a = m1.add_parameter("input", as);

        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4096}}));
        auto litb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", as.lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), a, litb);

        auto b         = m1.add_literal(migraphx::generate_literal(bs));
        auto unpack    = m1.add_instruction(migraphx::make_op("unpack_int4"), b);
        auto scales    = m1.add_literal(migraphx::generate_literal(cs));
        auto dq        = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack, scales);
        auto unsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), dq);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), unsqueeze);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), mul, transpose);
        m1.add_return({dot});
    };
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(mul_dot_a_int4_dq_concat)
{
    migraphx::shape as{migraphx::shape::float_type, {1, 32, 4096}};
    migraphx::shape bs{migraphx::shape::int8_type, {4096, 5504}};
    migraphx::shape cs{migraphx::shape::float_type, {4096, 11008}};
    migraphx::module m1;
    {
        auto a = m1.add_parameter("input", as);

        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4096}}));
        auto litb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", as.lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), a, litb);

        std::vector<migraphx::instruction_ref> concats;
        for(int i = 0; i < 2; i++)
        {
            auto b      = m1.add_literal(migraphx::generate_literal(bs));
            auto unpack = m1.add_instruction(migraphx::make_op("unpack_int4"), b);
            auto scales = m1.add_literal(migraphx::generate_literal(cs));
            auto dq     = m1.add_instruction(migraphx::make_op("dequantizelinear"), unpack, scales);
            concats.push_back(
                m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), dq));
        }
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), concats);
        auto dot    = m1.add_instruction(migraphx::make_op("dot"), mul, concat);
        m1.add_return({dot});
    };
    run_pass(m1);

    // The mul stays on the A side, while the concat is moved below the
    // unsqueeze/dequantizelinear/unpack_int4 onto the packed weights.
    migraphx::module m2;
    {
        auto a = m2.add_parameter("input", as);

        auto lit =
            m2.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4096}}));
        auto litb = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", as.lens()}}), lit);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), a, litb);

        auto b1      = m2.add_literal(migraphx::generate_literal(bs));
        auto b2      = m2.add_literal(migraphx::generate_literal(bs));
        auto bconcat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), b1, b2);
        auto unpack  = m2.add_instruction(migraphx::make_op("unpack_int4"), bconcat);
        auto s1      = m2.add_literal(migraphx::generate_literal(cs));
        auto s2      = m2.add_literal(migraphx::generate_literal(cs));
        auto sconcat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), s1, s2);
        auto dq      = m2.add_instruction(migraphx::make_op("dequantizelinear"), unpack, sconcat);
        auto unsq    = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), dq);
        auto dot     = m2.add_instruction(migraphx::make_op("dot"), mul, unsq);
        m2.add_return({dot});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_mul_a)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a   = m1.add_parameter("input", as);
        auto b   = m1.add_literal(migraphx::generate_literal(bs));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 128}}));
        auto litb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", dot->get_shape().lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), dot, litb);
        m1.add_return({mul});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto a = m2.add_parameter("input", as);
        auto b = m2.add_literal(migraphx::generate_literal(bs));
        auto lit =
            m2.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 128}}));
        auto litb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", bs.lens()}}), lit);

        auto mul = m2.add_instruction(migraphx::make_op("mul"), b, litb);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), a, mul);
        m2.add_return({dot});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_mul_a_used_twice)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a   = m1.add_parameter("input", as);
        auto b   = m1.add_literal(migraphx::generate_literal(bs));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 128}}));
        auto litb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", dot->get_shape().lens()}}), lit);
        auto mul  = m1.add_instruction(migraphx::make_op("mul"), dot, litb);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), mul);
        auto add  = m1.add_instruction(migraphx::make_op("add"), dot, relu);
        m1.add_return({add});
    };
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_mul_a_non_const)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a   = m1.add_parameter("input", as);
        auto b   = m1.add_literal(migraphx::generate_literal(bs));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 256, 1}}));
        auto litb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", dot->get_shape().lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), dot, litb);
        m1.add_return({mul});
    };
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_mul_b)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a   = m1.add_literal(migraphx::generate_literal(as));
        auto b   = m1.add_parameter("input", bs);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 256, 1}}));
        auto litb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", dot->get_shape().lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), dot, litb);
        m1.add_return({mul});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto a = m2.add_literal(migraphx::generate_literal(as));
        auto b = m2.add_parameter("input", bs);
        auto lit =
            m2.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 256, 1}}));
        auto litb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", as.lens()}}), lit);

        auto mul = m2.add_instruction(migraphx::make_op("mul"), a, litb);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), mul, b);
        m2.add_return({dot});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_mul_b_non_const)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a   = m1.add_literal(migraphx::generate_literal(as));
        auto b   = m1.add_parameter("input", bs);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto lit =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 128}}));
        auto litb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", dot->get_shape().lens()}}), lit);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), dot, litb);
        m1.add_return({mul});
    };
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_slice_b)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a     = m1.add_parameter("a", as);
        auto b     = m1.add_parameter("b", bs);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto slice = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {64}}, {"ends", {128}}}), dot);
        m1.add_return({slice});
    };
    run_pass(m1);
    migraphx::module m2;
    {
        auto a       = m2.add_parameter("a", as);
        auto b       = m2.add_parameter("b", bs);
        auto b_slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {64}}, {"ends", {128}}}), b);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), a, b_slice);
        m2.add_return({dot});
    };
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_slice_a)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a     = m1.add_parameter("a", as);
        auto b     = m1.add_parameter("b", bs);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto slice = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {64}}, {"ends", {128}}}), dot);
        m1.add_return({slice});
    };
    run_pass(m1);
    migraphx::module m2;
    {
        auto a       = m2.add_parameter("a", as);
        auto b       = m2.add_parameter("b", bs);
        auto a_slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {64}}, {"ends", {128}}}), a);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), a_slice, b);
        m2.add_return({dot});
    };
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_slice_ab)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a     = m1.add_parameter("a", as);
        auto b     = m1.add_parameter("b", bs);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto slice = m1.add_instruction(
            migraphx::make_op("slice",
                              {{"axes", {1, 2}}, {"starts", {64, 64}}, {"ends", {128, 128}}}),
            dot);
        m1.add_return({slice});
    };
    run_pass(m1);
    migraphx::module m2;
    {
        auto a       = m2.add_parameter("a", as);
        auto b       = m2.add_parameter("b", bs);
        auto a_slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {64}}, {"ends", {128}}}), a);
        auto b_slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {64}}, {"ends", {128}}}), b);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), a_slice, b_slice);
        m2.add_return({dot});
    };
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_slice_batch_dims)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a     = m1.add_parameter("a", as);
        auto b     = m1.add_parameter("b", bs);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto slice = m1.add_instruction(
            migraphx::make_op(
                "slice", {{"axes", {0, 1, 2}}, {"starts", {0, 64, 64}}, {"ends", {1, 128, 128}}}),
            dot);
        m1.add_return({slice});
    };
    run_pass(m1);
    migraphx::module m2;
    {
        auto a       = m2.add_parameter("a", as);
        auto b       = m2.add_parameter("b", bs);
        auto a_slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 1}}, {"starts", {0, 64}}, {"ends", {1, 128}}}),
            a);
        auto b_slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 2}}, {"starts", {0, 64}}, {"ends", {1, 128}}}),
            b);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), a_slice, b_slice);
        m2.add_return({dot});
    };
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_slice_not_applicable_1)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", as);
        auto b      = m1.add_parameter("b", bs);
        auto dot    = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice",
                              {{"axes", {1, 2}}, {"starts", {64, 64}}, {"ends", {128, 128}}}),
            dot);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), dot);

        m1.add_return({slice1, slice2});
    };
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(dot_slice_not_applicable_2)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 256, 32}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 32, 128}};
    migraphx::module m1;
    {
        auto a     = m1.add_parameter("a", as);
        auto b     = m1.add_parameter("b", bs);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), a, b);
        auto slice = m1.add_instruction(
            migraphx::make_op("slice",
                              {{"axes", {-2, -1}}, {"starts", {64, 64}}, {"ends", {128, 128}}}),
            dot);
        m1.add_return({slice});
    };
    run_pass(m1);
    migraphx::module m2;
    {
        auto a       = m2.add_parameter("a", as);
        auto b       = m2.add_parameter("b", bs);
        auto a_slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {64}}, {"ends", {128}}}), a);
        auto b_slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {64}}, {"ends", {128}}}), b);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), a_slice, b_slice);
        m2.add_return({dot});
    };
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_concat)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 8, 4, 4}};
    migraphx::shape ws{migraphx::shape::float_type, {2, 8, 3, 3}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", xs);
        auto w      = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto y      = m1.add_parameter("y", xs);
        auto v      = m1.add_literal(migraphx::generate_literal(ws, 2));
        auto conv1  = m1.add_instruction(migraphx::make_op("convolution"), x, w);
        auto conv2  = m1.add_instruction(migraphx::make_op("convolution"), y, v);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), conv1, conv2);
        m1.add_instruction(migraphx::make_op("exp"), concat);
    };
    migraphx::module m2;
    {
        auto x       = m2.add_parameter("x", xs);
        auto w       = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto y       = m2.add_parameter("y", xs);
        auto v       = m2.add_literal(migraphx::generate_literal(ws, 2));
        auto xconcat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto wconcat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), w, v);
        auto conv =
            m2.add_instruction(migraphx::make_op("convolution", {{"group", 2}}), xconcat, wconcat);
        m2.add_instruction(migraphx::make_op("exp"), conv);
    }
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_concat_group)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 8, 4, 4}};
    migraphx::shape ws{migraphx::shape::float_type, {2, 4, 3, 3}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", xs);
        auto w      = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto y      = m1.add_parameter("y", xs);
        auto v      = m1.add_literal(migraphx::generate_literal(ws, 2));
        auto conv1  = m1.add_instruction(migraphx::make_op("convolution", {{"group", 2}}), x, w);
        auto conv2  = m1.add_instruction(migraphx::make_op("convolution", {{"group", 2}}), y, v);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), conv1, conv2);
        m1.add_instruction(migraphx::make_op("exp"), concat);
    };
    migraphx::module m2;
    {
        auto x       = m2.add_parameter("x", xs);
        auto w       = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto y       = m2.add_parameter("y", xs);
        auto v       = m2.add_literal(migraphx::generate_literal(ws, 2));
        auto xconcat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto wconcat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), w, v);
        auto conv =
            m2.add_instruction(migraphx::make_op("convolution", {{"group", 4}}), xconcat, wconcat);
        m2.add_instruction(migraphx::make_op("exp"), conv);
    }
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// conv_a(X) and conv_b(concat(X, extra)) can be horizontally fused:
// fused = conv(X, concat(w_a, slice(w_b, prefix)))
// conv_b = slice(fused, b_part) + conv(extra, slice(w_b, suffix))
TEST_CASE(conv_horizontal_fuse)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 8, 4, 4}};
    migraphx::shape w1s{migraphx::shape::float_type, {4, 8, 3, 3}};
    migraphx::shape w2s{migraphx::shape::float_type, {4, 12, 3, 3}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", xs);
        auto w1 = m1.add_literal(migraphx::generate_literal(w1s, 1));
        auto w2 = m1.add_literal(migraphx::generate_literal(w2s, 2));
        auto conv1 =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), x, w1);
        auto act1 = m1.add_instruction(migraphx::make_op("relu"), conv1);
        auto cat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, act1);
        auto conv2 =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), cat, w2);
        m1.add_return({conv2});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", xs);
        auto w1 = m2.add_literal(migraphx::generate_literal(w1s, 1));
        auto w2 = m2.add_literal(migraphx::generate_literal(w2s, 2));
        // conv2's weights are split along the input-channel axis: the prefix (the
        // channels that consume x) is concatenated with conv1's weights so both
        // convolutions run as a single fused convolution, while the suffix (the
        // channels that consume act1) stays as a separate convolution.
        auto w2_prefix = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {8}}}), w2);
        auto wcat   = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), w1, w2_prefix);
        auto wcat_c = m2.add_instruction(migraphx::make_op("contiguous"), wcat);
        auto fused_conv =
            m2.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), x, wcat_c);
        auto conv1_out = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}),
            fused_conv);
        auto conv2_prefix = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {8}}}),
            fused_conv);
        auto act1      = m2.add_instruction(migraphx::make_op("relu"), conv1_out);
        auto w2_suffix = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {8}}, {"ends", {12}}}), w2);
        auto w2_suffix_c  = m2.add_instruction(migraphx::make_op("contiguous"), w2_suffix);
        auto conv2_suffix = m2.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), act1, w2_suffix_c);
        auto sum = m2.add_instruction(migraphx::make_op("add"), conv2_prefix, conv2_suffix);
        m2.add_return({sum});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_horizontal_fuse_diff_out_channels)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 8, 4, 4}};
    migraphx::shape w1s{migraphx::shape::float_type, {6, 8, 3, 3}};
    migraphx::shape w2s{migraphx::shape::float_type, {4, 14, 3, 3}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", xs);
        auto w1 = m1.add_literal(migraphx::generate_literal(w1s, 1));
        auto w2 = m1.add_literal(migraphx::generate_literal(w2s, 2));
        auto conv1 =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), x, w1);
        auto act1 = m1.add_instruction(migraphx::make_op("relu"), conv1);
        auto cat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, act1);
        auto conv2 =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), cat, w2);
        m1.add_return({conv2});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x         = m2.add_parameter("x", xs);
        auto w1        = m2.add_literal(migraphx::generate_literal(w1s, 1));
        auto w2        = m2.add_literal(migraphx::generate_literal(w2s, 2));
        auto w2_prefix = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {8}}}), w2);
        auto wcat   = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), w1, w2_prefix);
        auto wcat_c = m2.add_instruction(migraphx::make_op("contiguous"), wcat);
        auto fused_conv =
            m2.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), x, wcat_c);
        auto conv1_out = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {6}}}),
            fused_conv);
        auto conv2_prefix = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {6}}, {"ends", {10}}}),
            fused_conv);
        auto act1      = m2.add_instruction(migraphx::make_op("relu"), conv1_out);
        auto w2_suffix = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {8}}, {"ends", {14}}}), w2);
        auto w2_suffix_c  = m2.add_instruction(migraphx::make_op("contiguous"), w2_suffix);
        auto conv2_suffix = m2.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), act1, w2_suffix_c);
        auto sum = m2.add_instruction(migraphx::make_op("add"), conv2_prefix, conv2_suffix);
        m2.add_return({sum});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_concat_split_fuse_no_fusion_mismatched_weights)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 8, 4, 4}};
    migraphx::shape w1s{migraphx::shape::float_type, {4, 8, 3, 3}};
    migraphx::shape w2s{migraphx::shape::float_type, {4, 12, 5, 5}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", xs);
        auto w1 = m1.add_literal(migraphx::generate_literal(w1s, 1));
        auto w2 = m1.add_literal(migraphx::generate_literal(w2s, 2));
        auto conv1 =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), x, w1);
        auto act1 = m1.add_instruction(migraphx::make_op("relu"), conv1);
        auto cat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, act1);
        auto conv2 =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), cat, w2);
        m1.add_return({conv2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_concat_split_fuse_prefix_concat_candidate)
{
    // Exercises find_conv_concat_split_fuse's prefix-concat branch: the first input of the
    // matched concat also feeds a *different* concat whose input list is a strict prefix of
    // the matched one. That candidate path is otherwise unreached by the suite.
    migraphx::shape xs{migraphx::shape::float_type, {1, 8, 4, 4}};
    migraphx::shape ws{migraphx::shape::float_type, {4, 8, 3, 3}};
    migraphx::shape w3s{migraphx::shape::float_type, {4, 16, 3, 3}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", xs);
        auto w1 = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto w2 = m1.add_literal(migraphx::generate_literal(ws, 2));
        auto w3 = m1.add_literal(migraphx::generate_literal(w3s, 3));
        auto conv1 =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), x, w1);
        auto act1 = m1.add_instruction(migraphx::make_op("relu"), conv1);
        auto conv2 =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), x, w2);
        auto act2 = m1.add_instruction(migraphx::make_op("relu"), conv2);
        // Strict prefix of the matched concat's inputs, and also an output of x
        auto prefix_cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, act1);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, act1, act2);
        auto conv3 =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), cat, w3);
        m1.add_return({conv3, prefix_cat});
    }
    run_pass(m1);

    // The two convolutions on x fuse into one with concatenated weights; the result is
    // sliced back apart, and the prefix concat is rewired onto the matching slice.
    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", xs);
        auto w1   = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto w2   = m2.add_literal(migraphx::generate_literal(ws, 2));
        auto wcat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), w1, w2);
        auto conv =
            m2.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), x, wcat);
        auto act = m2.add_instruction(migraphx::make_op("relu"), conv);
        auto s1  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), act);
        auto s2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {8}}}), act);
        auto cat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, s1, s2);
        auto w3  = m2.add_literal(migraphx::generate_literal(w3s, 3));
        auto conv3 =
            m2.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), cat, w3);
        auto prefix_cat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, s1);
        m2.add_return({conv3, prefix_cat});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_concat_split_fuse_after_rewrite_convolution)
{
    const migraphx::shape::type_t dt = migraphx::shape::half_type;
    migraphx::shape dec_s{dt, {1, 4, 7, 7}};
    migraphx::shape skip_s{dt, {1, 4, 15, 15}};
    migraphx::shape w_dec_s{dt, {4, 4, 3, 3}};
    migraphx::shape w_gate_s{dt, {1, 4, 3, 3}};
    migraphx::shape w_deconv_s{dt, {5, 4, 3, 3}};
    migraphx::shape w_cat_s{dt, {4, 8, 3, 3}};

    migraphx::module m1;
    {
        auto dec         = m1.add_parameter("dec", dec_s);
        auto skip        = m1.add_parameter("skip", skip_s);
        auto w_dec       = m1.add_literal(migraphx::generate_literal(w_dec_s, 1));
        auto w_gate      = m1.add_literal(migraphx::generate_literal(w_gate_s, 2));
        auto w_deconv    = m1.add_literal(migraphx::generate_literal(w_deconv_s, 3));
        auto w_cat       = m1.add_literal(migraphx::generate_literal(w_cat_s, 4));
        auto conv_params = migraphx::value{{"padding", {1, 1}}};
        auto deconv_params =
            migraphx::value{{"padding", {0, 0}}, {"stride", {2, 2}}, {"dilation", {1, 1}}};

        auto gate_conv =
            m1.add_instruction(migraphx::make_op("convolution", conv_params), dec, w_gate);
        auto cat1 = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), dec, gate_conv);
        auto deconv = m1.add_instruction(
            migraphx::make_op("convolution_backwards", deconv_params), cat1, w_deconv);
        auto conv_a =
            m1.add_instruction(migraphx::make_op("convolution", conv_params), deconv, w_dec);
        auto cat2 = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), deconv, skip);
        auto conv_b =
            m1.add_instruction(migraphx::make_op("convolution", conv_params), cat2, w_cat);
        m1.add_return({conv_a, conv_b});
    }

    migraphx::run_passes(m1,
                         {migraphx::rewrite_convolution{},
                          migraphx::dead_code_elimination{},
                          migraphx::simplify_algebra{},
                          migraphx::dead_code_elimination{}});
    EXPECT(m1.get_output_shapes().size() == 2);
}

TEST_CASE(find_concat_different_broadcast_axes)
{
    migraphx::shape s1{migraphx::shape::float_type, {128, 1, 1, 1, 1}};
    migraphx::shape s2{migraphx::shape::float_type, {1, 3, 1, 1, 1}};
    migraphx::module m1;
    {
        auto l1  = m1.add_literal(migraphx::generate_literal(s1, 1));
        auto l2  = m1.add_literal(migraphx::generate_literal(s2, 2));
        auto bc1 = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {128, 3, 224, 224, 1}}}), l1);
        auto bc2 = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {128, 3, 224, 224, 1}}}), l2);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 4}}), bc1, bc2);
        m1.add_return({cat});
    };

    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_broadcast_input)
{
    migraphx::shape xs{migraphx::shape::float_type, {64}};
    migraphx::shape ws{migraphx::shape::float_type, {64, 64, 3, 3}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", xs);
        auto bcast = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 64, 4, 4}}}), x);
        auto w    = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), bcast, w);
        m1.add_instruction(pass_op{}, conv);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", xs);
        auto w   = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto wr  = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3}}}), w);
        auto w2d = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 64}}}), wr);
        auto wt =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), w2d);
        auto x2d = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto dr  = m2.add_instruction(migraphx::make_op("dot"), x2d, wt);
        auto dr4 = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2, 3}}}), dr);
        auto r   = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 64, 2, 2}}}), dr4);
        m2.add_instruction(pass_op{}, r);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_multibroadcast_input)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 64, 1, 1}};
    migraphx::shape ws{migraphx::shape::float_type, {64, 64, 3, 3}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", xs);
        auto bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 64, 4, 4}}}), x);
        auto w    = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), bcast, w);
        m1.add_instruction(pass_op{}, conv);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", xs);
        auto w   = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto wr  = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3}}}), w);
        auto w2d = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 64}}}), wr);
        auto wt =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), w2d);
        auto x2d = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 64}}}), x);
        auto dr  = m2.add_instruction(migraphx::make_op("dot"), x2d, wt);
        auto dr4 = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2, 3}}}), dr);
        auto r   = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 64, 2, 2}}}), dr4);
        m2.add_instruction(pass_op{}, r);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_broadcast_input_padded)
{
    migraphx::shape xs{migraphx::shape::float_type, {3}};
    migraphx::shape ws{migraphx::shape::float_type, {4, 3, 3, 3}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", xs);
        auto bcast = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 3, 8, 8}}}), x);
        auto w = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto conv =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), bcast, w);
        m1.add_instruction(pass_op{}, conv);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", xs);
        auto w = m2.add_literal(migraphx::generate_literal(ws, 1));

        auto small_bcast = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 3, 3, 3}}}), x);
        auto small_conv = m2.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), small_bcast, w);

        auto h_start = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {1}}}),
            small_conv);
        auto h_center = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {1}}, {"ends", {2}}}),
            small_conv);
        auto h_center_broad = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 6, 3}}}), h_center);
        auto h_end = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {2}}, {"ends", {3}}}),
            small_conv);
        auto h_concat = m2.add_instruction(
            migraphx::make_op("concat", {{"axis", 2}}), h_start, h_center_broad, h_end);

        auto w_start = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {1}}}), h_concat);
        auto w_center = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {1}}, {"ends", {2}}}), h_concat);
        auto w_center_broad = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 8, 6}}}), w_center);
        auto w_end = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {2}}, {"ends", {3}}}), h_concat);
        auto w_concat = m2.add_instruction(
            migraphx::make_op("concat", {{"axis", 3}}), w_start, w_center_broad, w_end);

        m2.add_instruction(pass_op{}, w_concat);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_broadcast_input_padded_no_interior_add)
{
    migraphx::shape xs{migraphx::shape::float_type, {4, 512, 1, 1}};
    migraphx::shape ws{migraphx::shape::float_type, {512, 512, 3, 3}};
    migraphx::shape bs{migraphx::shape::float_type, {512}};

    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", xs);
        auto bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 512, 2, 2}}}), x);
        auto w = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto conv =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), bcast, w);
        auto b  = m1.add_parameter("b", bs);
        auto bb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {4, 512, 2, 2}}}), b);
        auto sum = m1.add_instruction(migraphx::make_op("add"), conv, bb);
        m1.add_instruction(pass_op{}, sum);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_broadcast_input_group)
{
    migraphx::shape xs{migraphx::shape::float_type, {64}};
    migraphx::shape ws{migraphx::shape::float_type, {64, 32, 3, 3}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", xs);
        auto bcast = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 64, 4, 4}}}), x);
        auto w    = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto conv = m1.add_instruction(migraphx::make_op("convolution", {{"group", 2}}), bcast, w);
        m1.add_instruction(pass_op{}, conv);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_log_exp)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 9}};
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s);
        auto exp = m1.add_instruction(migraphx::make_op("exp"), x);
        auto log = m1.add_instruction(migraphx::make_op("log"), exp);
        m1.add_return({log});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        m2.add_return({x});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_log_exp_multi_use)
{
    // Test that log(exp(x)) -> x even when exp is used elsewhere
    // The exp should NOT be eliminated, only the log is bypassed
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 9}};
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s);
        auto exp = m1.add_instruction(migraphx::make_op("exp"), x);
        auto log = m1.add_instruction(migraphx::make_op("log"), exp);
        auto sum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        m1.add_return({log, sum});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", s);
        auto exp = m2.add_instruction(migraphx::make_op("exp"), x);
        // log(exp(x)) simplified to x, but exp remains for reduce_sum
        auto sum = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        m2.add_return({x, sum}); // log replaced with x directly
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_log_div)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 9}};
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", s);
        auto y    = m1.add_parameter("y", s);
        auto expx = m1.add_instruction(migraphx::make_op("exp"), x);
        auto expy = m1.add_instruction(migraphx::make_op("exp"), y);
        auto div  = m1.add_instruction(migraphx::make_op("div"), expx, expy);
        auto log  = m1.add_instruction(migraphx::make_op("log"), div);
        m1.add_return({log});
    }
    // pass will run log(exp(x) / exp(y)) -> log(exp(x)) - log(exp(y)) -> x - y
    run_pass(m1);
    migraphx::module m2;

    {
        auto x   = m2.add_parameter("x", s);
        auto y   = m2.add_parameter("y", s);
        auto sub = m2.add_instruction(migraphx::make_op("sub"), x, y);
        m2.add_return({sub});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_logsoftmax)
{
    // Tests log(exp(x-max) / multibroadcast(reduce_sum(exp(x-max))))
    // becomes (x-max) - multibroadcast(log(reduce_sum(exp(x-max))))
    migraphx::shape s{migraphx::shape::float_type, {2, 3, 1024}};
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", s);
        auto rmax = m1.add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), x);
        auto rmax_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), rmax);
        auto sub  = m1.add_instruction(migraphx::make_op("sub"), x, rmax_bc);
        auto exp  = m1.add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        auto rsum_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), rsum);
        auto div = m1.add_instruction(migraphx::make_op("div"), exp, rsum_bc);
        auto log = m1.add_instruction(migraphx::make_op("log"), div);
        m1.add_return({log});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", s);
        auto rmax = m2.add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), x);
        auto rmax_bc =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), rmax);
        auto sub        = m2.add_instruction(migraphx::make_op("sub"), x, rmax_bc);
        auto exp        = m2.add_instruction(migraphx::make_op("exp"), sub);
        auto rsum       = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        auto log_sum    = m2.add_instruction(migraphx::make_op("log"), rsum);
        auto log_sum_bc = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), log_sum);
        auto result = m2.add_instruction(migraphx::make_op("sub"), sub, log_sum_bc);
        m2.add_return({result});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_log_div_negative)
{
    // Test that log(x/y) is NOT transformed when x and y aren't provably positive
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 9}};
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s);
        auto y   = m1.add_parameter("y", s);
        auto div = m1.add_instruction(migraphx::make_op("div"), x, y);
        auto log = m1.add_instruction(migraphx::make_op("log"), div);
        m1.add_return({log});
    }
    auto m2 = m1; // copy before running pass
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_broadcast_input_batch_size_gt_1)
{
    migraphx::shape xs{migraphx::shape::float_type, {2, 64, 1, 1}};
    migraphx::shape ws{migraphx::shape::float_type, {64, 64, 3, 3}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", xs);
        auto bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 64, 4, 4}}}), x);
        auto w    = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), bcast, w);
        m1.add_instruction(pass_op{}, conv);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", xs);
        auto w   = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto wr  = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3}}}), w);
        auto w2d = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 64}}}), wr);
        auto wt =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), w2d);
        auto x2d = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64}}}), x);
        auto dr  = m2.add_instruction(migraphx::make_op("dot"), x2d, wt);
        auto unsqueezed =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2, 3}}}), dr);
        auto r = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 64, 2, 2}}}), unsqueezed);
        m2.add_instruction(pass_op{}, r);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_broadcast_input_batch_broadcast)
{
    migraphx::shape xs{migraphx::shape::float_type, {64}};
    migraphx::shape ws{migraphx::shape::float_type, {64, 64, 3, 3}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", xs);
        auto bcast = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 64, 4, 4}}}), x);
        auto w    = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), bcast, w);
        m1.add_instruction(pass_op{}, conv);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", xs);
        auto w   = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto wr  = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3}}}), w);
        auto w2d = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {64, 64}}}), wr);
        auto wt =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), w2d);
        auto x2d = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto dr  = m2.add_instruction(migraphx::make_op("dot"), x2d, wt);
        auto dr4 = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2, 3}}}), dr);
        auto r   = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 64, 2, 2}}}), dr4);
        m2.add_instruction(pass_op{}, r);
    }
    EXPECT(m1.sort() == m2.sort());
}

// The input is broadcast across the channels, not the spatial dims
TEST_CASE(conv_broadcast_input_spatial)
{
    migraphx::shape xs{migraphx::shape::float_type, {4, 4}};
    migraphx::shape ws{migraphx::shape::float_type, {8, 16, 1, 1}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", xs);
        auto bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 16, 4, 4}}}), x);
        auto w    = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), bcast, w);
        m1.add_instruction(pass_op{}, conv);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(pow2_to_mul)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 9}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<float> data(s.elements(), 2.0f);
        auto y   = m1.add_literal(migraphx::literal{s, data});
        auto pow = m1.add_instruction(migraphx::make_op("pow"), x, y);
        m1.add_return({pow});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", s);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), x, x);
        m2.add_return({mul});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(pow3)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 9}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<float> data(s.elements(), 3.0f);
        auto y   = m1.add_literal(migraphx::literal{s, data});
        auto pow = m1.add_instruction(migraphx::make_op("pow"), x, y);
        m1.add_return({pow});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// Horizontal fusion of two dot ops sharing the same input via
// simplify_algebra. The two dots are fused into concat + single dot + slices.
// Each new instruction inherits the symbols of the original dots it derives
// from (e.g. the concat and fused dot carry both "gemm1" and "gemm2").
//
//  Before:                          After:
//
//     a     input     b              a       b
//     \   /      \   /                \     /
//     dot {g1}   dot {g2}              concat    {g1, g2}
//       \       /                 input  |
//        \     /                     \   |
//        add {sum}                    dot      {g1, g2}
//                                   /    \
//                         slice{g1, g2}  slice{g1, g2}
//                                  \       /
//                                   add {sum}
//
TEST_CASE(debug_symbols_horiz_fusion_dot)
{
    auto type = migraphx::shape::int32_type;
    auto s    = migraphx::shape{type, {3, 2, 2}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto a     = m1.add_literal(migraphx::generate_literal(s, 0));
        auto b     = m1.add_literal(migraphx::generate_literal(s, 1));
        auto x     = m1.add_instruction(migraphx::make_op("dot"), input, a);
        m1.add_debug_symbols(x, {"gemm1"});
        auto y = m1.add_instruction(migraphx::make_op("dot"), input, b);
        m1.add_debug_symbols(y, {"gemm2"});
        auto max_xy = m1.add_instruction(migraphx::make_op("max"), x, y);
        m1.add_debug_symbols(max_xy, {"max"});
        m1.add_return({max_xy});
    }
    migraphx::run_passes(m1, {migraphx::simplify_algebra{}, migraphx::dead_code_elimination{}});

    migraphx::module m2;
    {
        auto input  = m2.add_parameter("input", s);
        auto a      = m2.add_literal(migraphx::generate_literal(s, 0));
        auto b      = m2.add_literal(migraphx::generate_literal(s, 1));
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), a, b);
        m2.add_debug_symbols(concat, {"gemm1", "gemm2"});
        auto dot = m2.add_instruction(migraphx::make_op("dot"), input, concat);
        m2.add_debug_symbols(dot, {"gemm1", "gemm2"});
        auto x = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {2}}}), dot);
        m2.add_debug_symbols(x, {"gemm1", "gemm2"});
        auto y = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {2}}, {"ends", {4}}}), dot);
        m2.add_debug_symbols(y, {"gemm1", "gemm2"});
        auto max_xy = m2.add_instruction(migraphx::make_op("max"), x, y);
        m2.add_debug_symbols(max_xy, {"max"});
        m2.add_return({max_xy});
    }
    EXPECT(m1.sort() == m2.sort());
}

// Tests symbol propagation through add reassociation in simplify_algebra
// (find_double_add_lit_broadcast). Checks add(add(x,1), add(y,2)) -> (add(add(x,y), add(1,2)).
//
//  Before:                          After:
//
//   x   1    y   2                    1   2       x   y
//    \ /      \ /                      \ /         \ /
//   add1{a1} add2{a2}                 add{a0,a1,a2} add{a0,a1,a2}
//      \     /                              \       /
//      add0{a0}                             add{a0,a1,a2}
//
TEST_CASE(debug_symbols_simplify_add)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m1.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto one  = m1.add_literal(1);
        auto two  = m1.add_literal(2);
        auto sum1 = m1.add_instruction(migraphx::make_op("add"), x, one);
        m1.add_debug_symbols(sum1, {"onnx:add1"});
        auto sum2 = m1.add_instruction(migraphx::make_op("add"), y, two);
        m1.add_debug_symbols(sum2, {"onnx:add2"});
        auto sum3 = m1.add_instruction(migraphx::make_op("add"), sum1, sum2);
        m1.add_debug_symbols(sum3, {"onnx:add0"});
        m1.add_return({sum3});
    }
    migraphx::run_passes(m1, {migraphx::simplify_algebra{}, migraphx::dead_code_elimination{}});

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto y    = m2.add_parameter("y", {migraphx::shape::int32_type, {1}});
        auto one  = m2.add_literal(1);
        auto two  = m2.add_literal(2);
        auto sum1 = m2.add_instruction(migraphx::make_op("add"), one, two);
        m2.add_debug_symbols(sum1, {"onnx:add0", "onnx:add1", "onnx:add2"});
        auto sum2 = m2.add_instruction(migraphx::make_op("add"), x, y);
        m2.add_debug_symbols(sum2, {"onnx:add0", "onnx:add1", "onnx:add2"});
        auto sum3 = m2.add_instruction(migraphx::make_op("add"), sum2, sum1);
        m2.add_debug_symbols(sum3, {"onnx:add0", "onnx:add1", "onnx:add2"});
        m2.add_return({sum3});
    }
    EXPECT(m1.sort() == m2.sort());
}

// Tests the replace_instruction(ins, rep) overload via find_unit_ops which
// simplifies add(relu(x), broadcast(0)) to relu(x).
//
//  Before:                       After:
//
//    x     0                       x
//    |     |                       |
//  relu   bcast                  relu  {add, relu}
//  {relu} (0.0)
//     \   /
//     add  {add}
//
TEST_CASE(debug_symbols_replace_with_insref)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::float_type, {2, 3}});
        auto zero = m1.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
        auto bcast =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3}}}), zero);
        auto relu_x = m1.add_instruction(migraphx::make_op("relu"), x);
        m1.add_debug_symbols(relu_x, {"onnx:relu"});
        auto add_r = m1.add_instruction(migraphx::make_op("add"), relu_x, bcast);
        m1.add_debug_symbols(add_r, {"onnx:add"});
        m1.add_return({add_r});
    }
    migraphx::run_passes(m1, {migraphx::simplify_algebra{}, migraphx::dead_code_elimination{}});

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", {migraphx::shape::float_type, {2, 3}});
        auto relu_x = m2.add_instruction(migraphx::make_op("relu"), x);
        m2.add_debug_symbols(relu_x, {"onnx:add", "onnx:relu"});
        m2.add_return({relu_x});
    }
    EXPECT(m1.sort() == m2.sort());
}

// Tests the distributive law transform in simplify_algebra (find_mul_add):
// mul(add(3, x), 2) -> add(mul(2, x), mul(2, 3)).
//
//  Before:                           After:
//
//    3   x                           2   x        2   3
//     \ /                             \ /          \ /
//    add  {add}                      mul{add,mul}  mul{add,mul}
//     |  2                                 \       /
//     | /                                  add{add,mul}
//    mul  {mul}
//
TEST_CASE(debug_symbols_simplify_mul_add)
{
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto one = m1.add_literal(3);
        auto two = m1.add_literal(2);
        auto sum = m1.add_instruction(migraphx::make_op("add"), one, x);
        m1.add_debug_symbols(sum, {"onnx:add"});
        auto mul = m1.add_instruction(migraphx::make_op("mul"), sum, two);
        m1.add_debug_symbols(mul, {"onnx:mul"});
        m1.add_return({mul});
    }
    migraphx::run_passes(m1, {migraphx::simplify_algebra{}, migraphx::dead_code_elimination{}});

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::int32_type, {1}});
        auto one  = m2.add_literal(3);
        auto two  = m2.add_literal(2);
        auto mul1 = m2.add_instruction(migraphx::make_op("mul"), two, x);
        m2.add_debug_symbols(mul1, {"onnx:add", "onnx:mul"});
        auto mul2 = m2.add_instruction(migraphx::make_op("mul"), two, one);
        m2.add_debug_symbols(mul2, {"onnx:add", "onnx:mul"});
        auto sum = m2.add_instruction(migraphx::make_op("add"), mul1, mul2);
        m2.add_debug_symbols(sum, {"onnx:add", "onnx:mul"});
        m2.add_return({sum});
    }
    EXPECT(m1.sort() == m2.sort());
}

// Tests symbol propagation through find_div_const in simplify_algebra:
// div(x, c) -> mul(x, recip(c)).
//
//  Before:                       After:
//
//   x   c                         c
//    \ /                          |
//   div  {div}                  recip  {div}
//                                x  |
//                                 \ |
//                                 mul  {div}
//
TEST_CASE(debug_symbols_simplify_div_const)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto c =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {2, 3}},
                                             {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}});
        auto div_r = m1.add_instruction(migraphx::make_op("div"), x, c);
        m1.add_debug_symbols(div_r, {"onnx:div"});
        m1.add_return({div_r});
    }
    migraphx::run_passes(m1, {migraphx::simplify_algebra{}, migraphx::dead_code_elimination{}});

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        auto c =
            m2.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {2, 3}},
                                             {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}});
        auto recip = m2.add_instruction(migraphx::make_op("recip"), c);
        m2.add_debug_symbols(recip, {"onnx:div"});
        auto mul_r = m2.add_instruction(migraphx::make_op("mul"), x, recip);
        m2.add_debug_symbols(mul_r, {"onnx:div"});
        m2.add_return({mul_r});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(simplify_concat_same_input)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 1, 4}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, x, x);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        auto bcast =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 4}}}), x);
        m2.add_return({bcast});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_input_negative_axis)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 1, 4}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", -2}}), x, x, x);
        m1.add_return({concat});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_input_multi_use)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 1, 4}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, x, x);
        auto add    = m1.add_instruction(migraphx::make_op("add"), x, x);
        m1.add_return({concat, add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        auto bcast =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 4}}}), x);
        auto add = m2.add_instruction(migraphx::make_op("add"), x, x);
        m2.add_return({bcast, add});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_input_chained_multibroadcast)
{
    auto sx = migraphx::shape{migraphx::shape::float_type, {1, 1, 4}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", sx);
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 1, 4}}}), x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), mb, mb, mb);
        m1.add_return({concat});
    }
    run_pass(m1);

    // find_concat_same_input runs before find_concat_op and short-circuits on
    // the outer concat, so the result is a chained multibroadcast that
    // simplify_reshapes (run elsewhere) is responsible for collapsing.
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", sx);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 1, 4}}}), x);
        auto bcast =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 4}}}), mb);
        m2.add_return({bcast});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_input_axis_not_one)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 4, 4}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, x);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x         = m2.add_parameter("x", s);
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), x);
        auto bcast     = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 4, 4}}}), unsqueeze);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 8, 4}}}), bcast);
        m2.add_return({reshape});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_input_tile_axis_one_not_last)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 3, 5}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, x, x);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x         = m2.add_parameter("x", s);
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), x);
        auto bcast     = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 3, 5}}}), unsqueeze);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 9, 5}}}), bcast);
        m2.add_return({reshape});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_input_tile_axis_zero)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {3, 2}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, x, x);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x         = m2.add_parameter("x", s);
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto bcast     = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {3, 3, 2}}}), unsqueeze);
        auto reshape = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {9, 2}}}), bcast);
        m2.add_return({reshape});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_different_inputs)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 1, 4}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        m2.add_return({concat});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_input_dynamic)
{
    using dd = migraphx::shape::dynamic_dimension;
    migraphx::shape s{migraphx::shape::float_type, {dd{1, 8}, dd{1, 1}, dd{4, 4}}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, x, x);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, x, x);
        m2.add_return({concat});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_broadcast)
{
    migraphx::shape s{migraphx::shape::uint8_type, {1}};
    migraphx::module m1;
    {
        auto a = m1.add_literal(migraphx::literal{s, {8}});
        auto b = m1.add_literal(migraphx::literal{s, {8}});
        auto ab =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 6}}}), a);
        auto bb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 6}}}), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), ab, bb);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a = m2.add_literal(migraphx::literal{s, {8}});
        auto bcast =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 6}}}), a);
        m2.add_return({bcast});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_broadcast_non_scalar)
{
    migraphx::shape s{migraphx::shape::float_type, {3}};
    migraphx::module m1;
    {
        auto a = m1.add_literal(migraphx::literal{s, {1, 2, 3}});
        auto b = m1.add_literal(migraphx::literal{s, {1, 2, 3}});
        auto ab =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 3}}}), a);
        auto bb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 3}}}), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), ab, bb);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a = m2.add_literal(migraphx::literal{s, {1, 2, 3}});
        auto bcast =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 3}}}), a);
        m2.add_return({bcast});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_broadcast_different_values)
{
    migraphx::shape s{migraphx::shape::uint8_type, {1}};
    migraphx::module m1;
    {
        auto a = m1.add_literal(migraphx::literal{s, {8}});
        auto b = m1.add_literal(migraphx::literal{s, {7}});
        auto ab =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 6}}}), a);
        auto bb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 6}}}), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), ab, bb);
        m1.add_return({concat});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_broadcast_nonzero_stride_axis)
{
    migraphx::shape s{migraphx::shape::float_type, {3}};
    migraphx::module m1;
    {
        auto a = m1.add_literal(migraphx::literal{s, {1, 2, 3}});
        auto b = m1.add_literal(migraphx::literal{s, {1, 2, 3}});
        auto ab =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 3}}}), a);
        auto bb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 3}}}), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), ab, bb);
        m1.add_return({concat});
    }
    run_pass(m1);

    // The concat axis is not broadcasted, so find_concat_same_broadcast does
    // not apply; find_concat_op moves the concat before the broadcast instead.
    migraphx::module m2;
    {
        auto a      = m2.add_literal(migraphx::literal{s, {1, 2, 3}});
        auto b      = m2.add_literal(migraphx::literal{s, {1, 2, 3}});
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto bcast =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 6}}}), concat);
        m2.add_return({bcast});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_same_broadcast_nonunit_axis_dim)
{
    migraphx::shape s{migraphx::shape::float_type, {4}};
    migraphx::module m1;
    {
        auto p = m1.add_parameter("p", s);
        auto x = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), p);
        auto xa =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), x);
        auto xb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), xa, xb);
        m1.add_return({concat});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_swapped_halves)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 6}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto hi = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), x);
        auto lo = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), hi, lo);
        m1.add_return({concat});
    }
    run_pass(m1);

    // The unsqueezed slices simplify further into slices of a split reshape
    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", s);
        auto split = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 3}}}), x);
        auto mask  = m2.add_literal(
            migraphx::literal{{migraphx::shape::bool_type, {1, 2, 1}}, {true, false}});
        auto mask_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 3}}}), mask);
        auto hi = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), split);
        auto hi_b =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 3}}}), hi);
        auto lo = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), split);
        auto lo_b =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 3}}}), lo);
        auto w       = m2.add_instruction(migraphx::make_op("where"), mask_b, hi_b, lo_b);
        auto reshape = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 6}}}), w);
        m2.add_return({reshape});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_swapped_halves_multi_axis)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 6}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto hi = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 2}}, {"starts", {0, 3}}, {"ends", {2, 6}}}),
            x);
        auto lo = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 2}}, {"starts", {0, 0}}, {"ends", {2, 3}}}),
            x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), hi, lo);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", s);
        auto hi = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 2}}, {"starts", {0, 3}}, {"ends", {2, 6}}}),
            x);
        auto lo = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 2}}, {"starts", {0, 0}}, {"ends", {2, 3}}}),
            x);
        auto mask = m2.add_literal(
            migraphx::literal{{migraphx::shape::bool_type, {1, 1, 2, 1}}, {true, false}});
        auto mask_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 3}}}), mask);
        auto hi_u = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), hi);
        auto hi_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 3}}}), hi_u);
        auto lo_u = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), lo);
        auto lo_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 3}}}), lo_u);
        auto w       = m2.add_instruction(migraphx::make_op("where"), mask_b, hi_b, lo_b);
        auto reshape = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 6}}}), w);
        m2.add_return({reshape});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_swapped_halves_unequal)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 6}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto hi = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), x);
        auto lo = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), hi, lo);
        m1.add_return({concat});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_swapped_halves_different_inputs)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 6}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto y  = m1.add_parameter("y", s);
        auto hi = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), y);
        auto lo = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), hi, lo);
        m1.add_return({concat});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_swapped_halves_other_axis_differs)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 6}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto hi = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 2}}, {"starts", {0, 3}}, {"ends", {2, 6}}}),
            x);
        auto lo = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 2}}, {"starts", {2, 0}}, {"ends", {4, 3}}}),
            x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), hi, lo);
        m1.add_return({concat});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_unsqueeze)
{
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", {migraphx::shape::float_type, {2, 3}});
        auto b      = m1.add_parameter("b", {migraphx::shape::float_type, {4, 3}});
        auto ua     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), a);
        auto ub     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), ua, ub);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a      = m2.add_parameter("a", {migraphx::shape::float_type, {2, 3}});
        auto b      = m2.add_parameter("b", {migraphx::shape::float_type, {4, 3}});
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto unsq   = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), concat);
        m2.add_return({unsq});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_unsqueeze_multi_axes)
{
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", {migraphx::shape::float_type, {2, 3}});
        auto b      = m1.add_parameter("b", {migraphx::shape::float_type, {2, 5}});
        auto ua     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 2}}}), a);
        auto ub     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 2}}}), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), ua, ub);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a      = m2.add_parameter("a", {migraphx::shape::float_type, {2, 3}});
        auto b      = m2.add_parameter("b", {migraphx::shape::float_type, {2, 5}});
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), a, b);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 2}}}), concat);
        m2.add_return({unsq});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_unsqueeze_same_axis)
{
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", {migraphx::shape::float_type, {2, 3}});
        auto b      = m1.add_parameter("b", {migraphx::shape::float_type, {2, 3}});
        auto ua     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), a);
        auto ub     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), ua, ub);
        m1.add_return({concat});
    }
    auto m2               = m1;
    std::size_t pass_runs = 0;
    m1.repeat_while_changes(2, [&] {
        pass_runs++;
        run_pass(m1);
    });

    EXPECT(pass_runs == 1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_concat_unsqueeze_scalar)
{
    // unsqueeze ignores axes for scalar inputs, so moving the concat below the
    // unsqueeze would insert a real axis and change the result to 2D
    migraphx::module m1;
    {
        migraphx::shape s{migraphx::shape::float_type, {1}, {0}};
        auto a      = m1.add_parameter("a", s);
        auto b      = m1.add_parameter("b", s);
        auto ua     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), a);
        auto ub     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), ua, ub);
        m1.add_return({concat});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

// The branches of an `if` that read the same values. The users in the branches are not users in
// the main module, so nothing in the main module changes.
static migraphx::program
make_if_program(const std::function<migraphx::instruction_ref(
                    migraphx::module&, migraphx::instruction_ref, int)>& branch,
                migraphx::instruction_ref& out)
{
    migraphx::program p;
    auto* mm       = p.get_main_module();
    auto c         = mm->add_parameter("c", migraphx::shape{migraphx::shape::bool_type, {1}});
    auto x         = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {4, 4}});
    out            = mm->add_instruction(migraphx::make_op("add"), x, x);
    auto* then_mod = p.create_module("If_0_if");
    then_mod->add_return({branch(*then_mod, out, 0)});
    auto* else_mod = p.create_module("If_0_else");
    else_mod->add_return({branch(*else_mod, out, 1)});
    auto ret = mm->add_instruction(migraphx::make_op("if"), {c}, {then_mod, else_mod});
    mm->add_return({mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), ret)});
    return p;
}

TEST_CASE(simplify_dot_horiz_users_in_if_branches)
{
    migraphx::instruction_ref out;
    auto p = make_if_program(
        [](migraphx::module& m, migraphx::instruction_ref input, int i) {
            auto w = m.add_literal(migraphx::generate_literal(
                migraphx::shape{migraphx::shape::float_type, {4, 6}}, i));
            return m.add_instruction(migraphx::make_op("dot"), input, w);
        },
        out);
    auto* mm      = p.get_main_module();
    auto expected = *mm;
    run_pass(*mm);
    EXPECT(*mm == expected);
}

TEST_CASE(simplify_split_slices_in_if_branches)
{
    migraphx::instruction_ref out;
    auto p = make_if_program(
        [](migraphx::module& m, migraphx::instruction_ref input, int i) {
            auto sl = m.add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {0}}, {"starts", {2 * i}}, {"ends", {2 * i + 2}}}),
                input);
            return m.add_instruction(migraphx::make_op("relu"), sl);
        },
        out);
    auto* mm      = p.get_main_module();
    auto expected = *mm;
    run_pass(*mm);
    EXPECT(*mm == expected);
}

TEST_CASE(simplify_split_transpose_of_outer_value_in_if_branches)
{
    // Both branches of an if slice x of the main module in two and transpose each part
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto cond   = mm->add_parameter("cond", {migraphx::shape::bool_type, {1}});
    auto x      = mm->add_parameter("x", {migraphx::shape::float_type, {4, 6}});
    auto branch = [&](const std::string& name) {
        auto* sm = p.create_module(name);
        auto s1  = sm->add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), x);
        auto s2 = sm->add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {4}}}), x);
        auto t1 =
            sm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), s1);
        auto t2 =
            sm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), s2);
        sm->add_return({sm->add_instruction(migraphx::make_op("add"), t1, t2)});
        return sm;
    };
    auto* then_mod = branch("then");
    auto* else_mod = branch("else");
    auto r         = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});
    mm->add_return({mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), r)});

    auto main_size = mm->size();
    run_pass(*then_mod);
    EXPECT(mm->size() == main_size);
    EXPECT(then_mod->validate() == then_mod->end());
    EXPECT(mm->validate() == mm->end());
}

// dot(c, concat(y, -reverse(y[1:]))) folds the mirrored half into c
TEST_CASE(simplify_dot_axis_linear_concat_reverse_neg)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 3, 2}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 5}};
    migraphx::module m1;
    {
        auto y   = m1.add_parameter("y", ys);
        auto c   = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto slc = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {3}}}), y);
        auto rev = m1.add_instruction(migraphx::make_op("reverse", {{"axes", {1}}}), slc);
        auto neg = m1.add_instruction(migraphx::make_op("neg"), rev);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), y, neg);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, cat);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y  = m2.add_parameter("y", ys);
        auto c  = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto c0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {3}}}), c);
        auto c1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {3}}, {"ends", {5}}}), c);
        auto neg = m2.add_instruction(migraphx::make_op("neg"), c1);
        auto rev = m2.add_instruction(migraphx::make_op("reverse", {{"axes", {2}}}), neg);
        auto pad =
            m2.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 1, 0, 0, 0}}}), rev);
        auto sum = m2.add_instruction(migraphx::make_op("add"), c0, pad);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), sum, y);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// The contracted axis is tracked through unsqueeze, transpose and reshape,
// which are reapplied to y with the shorter axis
TEST_CASE(simplify_dot_axis_linear_shape_transforms)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 2, 3, 4}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 6}};
    migraphx::module m1;
    {
        auto y   = m1.add_parameter("y", ys);
        auto c   = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto slc = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {1}}, {"ends", {3}}}), y);
        auto rev  = m1.add_instruction(migraphx::make_op("reverse", {{"axes", {3}}}), slc);
        auto cat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), y, rev);
        auto unsq = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), cat);
        auto tr   = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {3, 4, 0, 1, 2}}}), unsq);
        auto rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 6, 6}}}), tr);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, rsp);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y  = m2.add_parameter("y", ys);
        auto c  = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto c0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {4}}}), c);
        auto c1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {4}}, {"ends", {6}}}), c);
        auto rev = m2.add_instruction(migraphx::make_op("reverse", {{"axes", {2}}}), c1);
        auto pad =
            m2.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 1, 0, 0, 1}}}), rev);
        auto sum  = m2.add_instruction(migraphx::make_op("add"), c0, pad);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), y);
        auto tr   = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {3, 4, 0, 1, 2}}}), unsq);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 6}}}), tr);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), sum, rsp);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// The constant on the right folds along its rows instead
TEST_CASE(simplify_dot_axis_linear_const_rhs)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 2, 3}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 5, 2}};
    migraphx::module m1;
    {
        auto y   = m1.add_parameter("y", ys);
        auto c   = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto slc = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {2}}}), y);
        auto rev = m1.add_instruction(migraphx::make_op("reverse", {{"axes", {2}}}), slc);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), y, rev);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), cat, c);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y  = m2.add_parameter("y", ys);
        auto c  = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto c0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), c);
        auto c1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {5}}}), c);
        auto rev = m2.add_instruction(migraphx::make_op("reverse", {{"axes", {1}}}), c1);
        auto pad =
            m2.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 0, 0, 1, 0}}}), rev);
        auto sum = m2.add_instruction(migraphx::make_op("add"), c0, pad);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), y, sum);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A rotation built from two slices becomes two padded slices of c
TEST_CASE(simplify_dot_axis_linear_rotate)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 3, 2}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 3}};
    migraphx::module m1;
    {
        auto y  = m1.add_parameter("y", ys);
        auto c  = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto s0 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), y);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), y);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), s0, s1);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, cat);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y  = m2.add_parameter("y", ys);
        auto c  = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto c0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {1}}}), c);
        auto c1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {1}}, {"ends", {3}}}), c);
        auto p0  = m2.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 2, 0, 0, 0}}}), c0);
        auto p1  = m2.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 0, 0, 0, 1}}}), c1);
        auto sum = m2.add_instruction(migraphx::make_op("add"), p0, p1);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), sum, y);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A slice alone would lengthen the contraction, so it stays
TEST_CASE(simplify_dot_axis_linear_longer_contraction)
{
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {1, 4, 3}});
        auto c =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 2, 2}}, 1));
        auto slc = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {3}}}), y);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, slc);
        m1.add_instruction(pass_op{}, dot);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// Concat inputs that read different tensors are not a recombination of one
TEST_CASE(simplify_dot_axis_linear_different_inputs)
{
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {1, 3, 2}});
        auto z = m1.add_parameter("z", {migraphx::shape::float_type, {1, 2, 2}});
        auto c =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 2, 5}}, 1));
        auto rev = m1.add_instruction(migraphx::make_op("reverse", {{"axes", {1}}}), z);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), y, rev);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, cat);
        m1.add_instruction(pass_op{}, dot);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// A scale on the contracted axis is tracked through the transpose and
// moved onto the constant
TEST_CASE(simplify_dot_axis_linear_mul_through_transpose)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 2, 3}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 3}};
    migraphx::shape ss{migraphx::shape::float_type, {1, 1, 3}};
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", ys);
        auto c = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto s = m1.add_literal(migraphx::generate_literal(ss, 2));
        auto sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", ys.lens()}}), s);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), y, sb);
        auto tr =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), mul);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, tr);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y = m2.add_parameter("y", ys);
        auto c = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto s = m2.add_literal(migraphx::generate_literal(ss, 2));
        auto sb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", ys.lens()}}), s);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), sb);
        auto sq   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 1}}}), slc);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 1}}}), sq);
        auto sk = m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", cs.lens()}}),
                                     unsq);
        auto cm = m2.add_instruction(migraphx::make_op("mul"), c, sk);
        auto tr =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), y);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), cm, tr);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A scale inside the mirrored half folds along with the reverse and neg
TEST_CASE(simplify_dot_axis_linear_scaled_concat)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 3, 2}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 5}};
    migraphx::shape ss{migraphx::shape::float_type, {1, 2, 1}};
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", ys);
        auto c = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto s = m1.add_literal(migraphx::generate_literal(ss, 2));
        auto sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2}}}), s);
        auto slc = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {3}}}), y);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), slc, sb);
        auto rev = m1.add_instruction(migraphx::make_op("reverse", {{"axes", {1}}}), mul);
        auto neg = m1.add_instruction(migraphx::make_op("neg"), rev);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), y, neg);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, cat);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y = m2.add_parameter("y", ys);
        auto c = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto s = m2.add_literal(migraphx::generate_literal(ss, 2));
        auto sb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2}}}), s);
        auto c0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {3}}}), c);
        auto c1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {3}}, {"ends", {5}}}), c);
        auto neg = m2.add_instruction(migraphx::make_op("neg"), c1);
        auto rev = m2.add_instruction(migraphx::make_op("reverse", {{"axes", {2}}}), neg);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {1}}}), sb);
        auto sq   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 2}}}), slc);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 1}}}), sq);
        auto sk = m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2}}}),
                                     unsq);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), rev, sk);
        auto pad =
            m2.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 1, 0, 0, 0}}}), mul);
        auto sum = m2.add_instruction(migraphx::make_op("add"), c0, pad);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), sum, y);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A zero pad on the contracted axis becomes a slice of the constant
TEST_CASE(simplify_dot_axis_linear_pad)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 3, 2}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 5}};
    migraphx::module m1;
    {
        auto y   = m1.add_parameter("y", ys);
        auto c   = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto pad = m1.add_instruction(migraphx::make_op("pad", {{"pads", {0, 1, 0, 0, 1, 0}}}), y);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, pad);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y   = m2.add_parameter("y", ys);
        auto c   = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {1}}, {"ends", {4}}}), c);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), slc, y);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// dot(c, dot(w, y)) folds to dot(dot(c, w), y)
TEST_CASE(simplify_dot_axis_linear_dot_left)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 3, 2}};
    migraphx::shape ws{migraphx::shape::float_type, {1, 4, 3}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 4}};
    migraphx::module m1;
    {
        auto y     = m1.add_parameter("y", ys);
        auto w     = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(cs, 2));
        auto inner = m1.add_instruction(migraphx::make_op("dot"), w, y);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), c, inner);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y   = m2.add_parameter("y", ys);
        auto w   = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto c   = m2.add_literal(migraphx::generate_literal(cs, 2));
        auto cw  = m2.add_instruction(migraphx::make_op("dot"), c, w);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), cw, y);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// dot(dot(y, w), c) folds to dot(y, dot(w, c))
TEST_CASE(simplify_dot_axis_linear_dot_right)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 2, 3}};
    migraphx::shape ws{migraphx::shape::float_type, {1, 3, 4}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 4, 5}};
    migraphx::module m1;
    {
        auto y     = m1.add_parameter("y", ys);
        auto w     = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(cs, 2));
        auto inner = m1.add_instruction(migraphx::make_op("dot"), y, w);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), inner, c);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y   = m2.add_parameter("y", ys);
        auto w   = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto c   = m2.add_literal(migraphx::generate_literal(cs, 2));
        auto wc  = m2.add_instruction(migraphx::make_op("dot"), w, c);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), y, wc);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A transpose between the dots flips which side w acts on, so it is
// transposed into the constant
TEST_CASE(simplify_dot_axis_linear_dot_transposed)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 2, 3}};
    migraphx::shape ws{migraphx::shape::float_type, {1, 3, 4}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 5, 4}};
    migraphx::module m1;
    {
        auto y     = m1.add_parameter("y", ys);
        auto w     = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(cs, 2));
        auto inner = m1.add_instruction(migraphx::make_op("dot"), y, w);
        auto tr =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), inner);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, tr);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y = m2.add_parameter("y", ys);
        auto w = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto c = m2.add_literal(migraphx::generate_literal(cs, 2));
        auto wt =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), w);
        auto cw = m2.add_instruction(migraphx::make_op("dot"), c, wt);
        auto tr =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), y);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), cw, tr);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// An inner dot with a shorter contraction is a bottleneck, so it stays
TEST_CASE(simplify_dot_axis_linear_dot_bottleneck)
{
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {1, 3, 2}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 2, 3}}, 1));
        auto c =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 2, 2}}, 2));
        auto inner = m1.add_instruction(migraphx::make_op("dot"), w, y);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), c, inner);
        m1.add_instruction(pass_op{}, dot);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// A transpose of the batch axes between the dots reorders the matrices of w,
// so its batch axes are transposed the same way
TEST_CASE(simplify_dot_axis_linear_dot_batch_transposed)
{
    migraphx::shape ys{migraphx::shape::float_type, {2, 2, 3, 6}};
    migraphx::shape ws{migraphx::shape::float_type, {2, 2, 4, 3}};
    migraphx::shape cs{migraphx::shape::float_type, {2, 2, 3, 4}};
    migraphx::module m1;
    {
        auto y     = m1.add_parameter("y", ys);
        auto w     = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(cs, 2));
        auto inner = m1.add_instruction(migraphx::make_op("dot"), w, y);
        auto tr    = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 0, 2, 3}}}), inner);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, tr);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y = m2.add_parameter("y", ys);
        auto w = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto c = m2.add_literal(migraphx::generate_literal(cs, 2));
        auto wt =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2, 3}}}), w);
        auto cw = m2.add_instruction(migraphx::make_op("dot"), c, wt);
        auto tr =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2, 3}}}), y);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), cw, tr);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A cyclic transpose differs from its inverse, which fixes the direction the
// batch axes of w move in
TEST_CASE(simplify_dot_axis_linear_dot_batch_cyclic)
{
    migraphx::shape ys{migraphx::shape::float_type, {2, 2, 2, 3, 6}};
    migraphx::shape ws{migraphx::shape::float_type, {2, 2, 2, 4, 3}};
    migraphx::shape cs{migraphx::shape::float_type, {2, 2, 2, 3, 4}};
    migraphx::module m1;
    {
        auto y     = m1.add_parameter("y", ys);
        auto w     = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(cs, 2));
        auto inner = m1.add_instruction(migraphx::make_op("dot"), w, y);
        auto tr    = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 2, 0, 3, 4}}}), inner);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, tr);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y  = m2.add_parameter("y", ys);
        auto w  = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto c  = m2.add_literal(migraphx::generate_literal(cs, 2));
        auto wt = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 2, 0, 3, 4}}}), w);
        auto cw = m2.add_instruction(migraphx::make_op("dot"), c, wt);
        auto tr = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 2, 0, 3, 4}}}), y);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), cw, tr);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// The one batch axis w varies along moves to where the transpose puts it
TEST_CASE(simplify_dot_axis_linear_dot_batch_transposed_broadcast)
{
    migraphx::shape ys{migraphx::shape::float_type, {2, 3, 3, 6}};
    migraphx::shape ws{migraphx::shape::float_type, {2, 1, 4, 3}};
    migraphx::shape cs{migraphx::shape::float_type, {3, 2, 3, 4}};
    migraphx::module m1;
    {
        auto y  = m1.add_parameter("y", ys);
        auto w  = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto c  = m1.add_literal(migraphx::generate_literal(cs, 2));
        auto wb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 4, 3}}}), w);
        auto inner = m1.add_instruction(migraphx::make_op("dot"), wb, y);
        auto tr    = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 0, 2, 3}}}), inner);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, tr);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y  = m2.add_parameter("y", ys);
        auto w  = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto c  = m2.add_literal(migraphx::generate_literal(cs, 2));
        auto wb = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 4, 3}}}), w);
        auto wsl = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), wb);
        auto wr = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 4, 3}}}), wsl);
        auto wm = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {3, 2, 4, 3}}}), wr);
        auto cw = m2.add_instruction(migraphx::make_op("dot"), c, wm);
        auto tr =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2, 3}}}), y);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), cw, tr);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A reshape that merges the batch axes w varies along leaves its matrices
// without a batch axis of the outer dot to follow
TEST_CASE(simplify_dot_axis_linear_dot_batch_merged)
{
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {2, 2, 3, 6}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {2, 2, 4, 3}}, 1));
        auto c =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4, 3, 4}}, 2));
        auto inner = m1.add_instruction(migraphx::make_op("dot"), w, y);
        auto rsp   = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 4, 6}}}), inner);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), c, rsp);
        m1.add_instruction(pass_op{}, dot);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// An unsqueeze between the dots gives the outer constant a higher rank than
// w, which still acts on the rows of it
TEST_CASE(simplify_dot_axis_linear_dot_right_unsqueezed)
{
    migraphx::shape ys{migraphx::shape::float_type, {2, 4, 5}};
    migraphx::shape ws{migraphx::shape::float_type, {2, 5, 7}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 7, 3}};
    migraphx::module m1;
    {
        auto y     = m1.add_parameter("y", ys);
        auto w     = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(cs, 2));
        auto inner = m1.add_instruction(migraphx::make_op("dot"), y, w);
        auto unsq  = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), inner);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), unsq, c);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y    = m2.add_parameter("y", ys);
        auto w    = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto c    = m2.add_literal(migraphx::generate_literal(cs, 2));
        auto wr   = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 5, 7}}}), w);
        auto wc   = m2.add_instruction(migraphx::make_op("dot"), wr, c);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), y);
        auto dot  = m2.add_instruction(migraphx::make_op("dot"), unsq, wc);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A squeeze between the dots gives the outer constant a lower rank than w
TEST_CASE(simplify_dot_axis_linear_dot_right_squeezed)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 2, 4, 5}};
    migraphx::shape ws{migraphx::shape::float_type, {1, 2, 5, 7}};
    migraphx::shape cs{migraphx::shape::float_type, {2, 7, 3}};
    migraphx::module m1;
    {
        auto y     = m1.add_parameter("y", ys);
        auto w     = m1.add_literal(migraphx::generate_literal(ws, 1));
        auto c     = m1.add_literal(migraphx::generate_literal(cs, 2));
        auto inner = m1.add_instruction(migraphx::make_op("dot"), y, w);
        auto sq    = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), inner);
        auto dot   = m1.add_instruction(migraphx::make_op("dot"), sq, c);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y   = m2.add_parameter("y", ys);
        auto w   = m2.add_literal(migraphx::generate_literal(ws, 1));
        auto c   = m2.add_literal(migraphx::generate_literal(cs, 2));
        auto wr  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 5, 7}}}), w);
        auto wc  = m2.add_instruction(migraphx::make_op("dot"), wr, c);
        auto sq  = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), y);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), sq, wc);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// The sum of two chains of y folds as the sum of their mirrors
TEST_CASE(simplify_dot_axis_linear_add_chains)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 3, 2}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 3}};
    migraphx::module m1;
    {
        auto y   = m1.add_parameter("y", ys);
        auto c   = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto rev = m1.add_instruction(migraphx::make_op("reverse", {{"axes", {1}}}), y);
        auto sum = m1.add_instruction(migraphx::make_op("add"), y, rev);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, sum);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y   = m2.add_parameter("y", ys);
        auto c   = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto rev = m2.add_instruction(migraphx::make_op("reverse", {{"axes", {2}}}), c);
        auto sum = m2.add_instruction(migraphx::make_op("add"), c, rev);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), sum, y);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A scale along a batch axis moves onto the same batch axis of the constant
TEST_CASE(simplify_dot_axis_linear_batch_scale)
{
    migraphx::shape ys{migraphx::shape::float_type, {2, 3, 2}};
    migraphx::shape cs{migraphx::shape::float_type, {2, 4, 3}};
    migraphx::shape ss{migraphx::shape::float_type, {2, 1, 1}};
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", ys);
        auto c = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto s = m1.add_literal(migraphx::generate_literal(ss, 2));
        auto sb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", ys.lens()}}), s);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), y, sb);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, mul);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y = m2.add_parameter("y", ys);
        auto c = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto s = m2.add_literal(migraphx::generate_literal(ss, 2));
        auto sb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", ys.lens()}}), s);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 2}}, {"starts", {0, 0}}, {"ends", {1, 1}}}),
            sb);
        auto sq   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1, 2}}}), slc);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1, 2}}}), sq);
        auto sk = m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 3}}}),
                                     unsq);
        auto cm = m2.add_instruction(migraphx::make_op("mul"), c, sk);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), cm, y);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// A transpose inside both branches hoists above the recombination
TEST_CASE(simplify_dot_axis_linear_inner_transpose)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 2, 3}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 5}};
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", ys);
        auto c = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto tr =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), y);
        auto slc = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {3}}}), tr);
        auto rev = m1.add_instruction(migraphx::make_op("reverse", {{"axes", {1}}}), slc);
        auto neg = m1.add_instruction(migraphx::make_op("neg"), rev);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), tr, neg);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, cat);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y  = m2.add_parameter("y", ys);
        auto c  = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto c0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {3}}}), c);
        auto c1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {3}}, {"ends", {5}}}), c);
        auto neg = m2.add_instruction(migraphx::make_op("neg"), c1);
        auto rev = m2.add_instruction(migraphx::make_op("reverse", {{"axes", {2}}}), neg);
        auto pad =
            m2.add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 1, 0, 0, 0}}}), rev);
        auto sum = m2.add_instruction(migraphx::make_op("add"), c0, pad);
        auto tr =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), y);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), sum, tr);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// Branches that reach y through different transforms cannot share one
TEST_CASE(simplify_dot_axis_linear_mismatched_transforms)
{
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {1, 2, 2}});
        auto c =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 2, 4}}, 1));
        auto tr =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), y);
        auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), y, tr);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, cat);
        m1.add_instruction(pass_op{}, dot);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// The subtrahend takes the negated constant
TEST_CASE(simplify_dot_axis_linear_sub)
{
    migraphx::shape ys{migraphx::shape::float_type, {1, 4, 3}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 4}};
    migraphx::module m1;
    {
        auto y   = m1.add_parameter("y", ys);
        auto c   = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto rev = m1.add_instruction(migraphx::make_op("reverse", {{"axes", {1}}}), y);
        auto sub = m1.add_instruction(migraphx::make_op("sub"), y, rev);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, sub);
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y   = m2.add_parameter("y", ys);
        auto c   = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto neg = m2.add_instruction(migraphx::make_op("neg"), c);
        auto rev = m2.add_instruction(migraphx::make_op("reverse", {{"axes", {2}}}), neg);
        auto sum = m2.add_instruction(migraphx::make_op("add"), c, rev);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), sum, y);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// Every stage reads the previous one twice, so there are 2^20 paths from the
// dot to y. Each stage is mirrored once
TEST_CASE(simplify_dot_axis_linear_shared_stages)
{
    const std::size_t stages = 20;
    migraphx::shape ys{migraphx::shape::float_type, {1, 4, 3}};
    migraphx::shape cs{migraphx::shape::float_type, {1, 2, 4}};
    auto add_stages = [&](migraphx::module& m, migraphx::instruction_ref z, std::size_t axis) {
        for(std::size_t i = 0; i < stages; ++i)
        {
            auto rev = m.add_instruction(migraphx::make_op("reverse", {{"axes", {axis}}}), z);
            z        = m.add_instruction(migraphx::make_op("add"), z, rev);
        }
        return z;
    };
    migraphx::module m1;
    {
        auto y   = m1.add_parameter("y", ys);
        auto c   = m1.add_literal(migraphx::generate_literal(cs, 1));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, add_stages(m1, y, 1));
        m1.add_instruction(pass_op{}, dot);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto y   = m2.add_parameter("y", ys);
        auto c   = m2.add_literal(migraphx::generate_literal(cs, 1));
        auto dot = m2.add_instruction(migraphx::make_op("dot"), add_stages(m2, c, 2), y);
        m2.add_instruction(pass_op{}, dot);
    }
    EXPECT(m1 == m2);
}

// The transpose on one branch of every stage gives each path its own layout
// ops, and the branches of a stage disagree on the batch axes, so nothing
// folds. The search still visits each stage once
TEST_CASE(simplify_dot_axis_linear_shared_stages_transposed)
{
    const std::size_t stages = 20;
    migraphx::module m1;
    {
        auto z = m1.add_parameter("y", {migraphx::shape::float_type, {2, 2, 4, 3}});
        auto c = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {2, 2, 2, 4}}, 1));
        for(std::size_t i = 0; i < stages; ++i)
        {
            auto tr = m1.add_instruction(
                migraphx::make_op("transpose", {{"permutation", {1, 0, 2, 3}}}), z);
            z = m1.add_instruction(migraphx::make_op("add"), z, tr);
        }
        auto dot = m1.add_instruction(migraphx::make_op("dot"), c, z);
        m1.add_instruction(pass_op{}, dot);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// Both branches reach y with the same axes, since merged batch axes land on
// none of the dot, but they merge the batches in a different order
TEST_CASE(simplify_dot_axis_linear_shared_different_layouts)
{
    migraphx::module m1;
    {
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {2, 2, 4, 3}});
        auto c =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4, 2, 4}}, 1));
        auto rsp1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 4, 3}}}), y);
        auto tr =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2, 3}}}), y);
        auto rsp2 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 4, 3}}}), tr);
        auto sum  = m1.add_instruction(migraphx::make_op("add"), rsp1, rsp2);
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), c, sum);
        m1.add_instruction(pass_op{}, dot);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
