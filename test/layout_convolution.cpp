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
#include <migraphx/layout_convolution.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/instruction.hpp>
#include <basic_ops.hpp>
#include <migraphx/make_op.hpp>

#include <test.hpp>

static void run_pass(migraphx::module& m, const migraphx::layout_convolution& lc = {})
{
    migraphx::run_passes(m, {lc, migraphx::dead_code_elimination{}});
}

static migraphx::operation layout(std::vector<int64_t> permutation = {0, 1, 2, 3})
{
    return migraphx::make_op("layout", {{"permutation", permutation}});
}

static migraphx::instruction_ref add_layout_nhwc(migraphx::module& m, migraphx::instruction_ref ins)
{
    return m.add_instruction(layout({0, 2, 3, 1}), ins);
}

static migraphx::instruction_ref add_layout_nchw(migraphx::module& m, migraphx::instruction_ref ins)
{
    return m.add_instruction(layout({0, 1, 2, 3}), ins);
}

static migraphx::instruction_ref add_layout_yxck(migraphx::module& m, migraphx::instruction_ref ins)
{
    return m.add_instruction(layout({2, 3, 1, 0}), ins);
}

TEST_CASE(auto_conv_nchw)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        m1.add_return({relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(auto_conv_nhwc)
{
    auto transpose = migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}});
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", {migraphx::shape::float_type, {1, 16, 16, 8}});
        auto xtranspose = m1.add_instruction(transpose, x);
        auto w          = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 3, 3, 8}}));
        auto wtranspose = m1.add_instruction(transpose, w);
        auto conv       = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            xtranspose,
            wtranspose);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x          = m2.add_parameter("x", {migraphx::shape::float_type, {1, 16, 16, 8}});
        auto xtranspose = add_layout_nchw(m2, m2.add_instruction(transpose, x));
        auto w          = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 3, 3, 8}}));
        auto wtranspose = add_layout_nchw(m2, m2.add_instruction(transpose, w));
        auto conv       = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            xtranspose,
            wtranspose);
        auto relu = add_layout_nhwc(m2, m2.add_instruction(migraphx::make_op("relu"), conv));
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(auto_conv_mixed)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {3, 3, 16, 8}}));
        auto wtranspose =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {2, 3, 0, 1}}}), w);
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            wtranspose);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {3, 3, 16, 8}}));
        auto wtranspose =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {2, 3, 0, 1}}}), w);
        auto wlayout = m2.add_instruction(
            migraphx::make_op("layout", {{"permutation", {0, 1, 2, 3}}}), wtranspose);
        auto conv = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            wlayout);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), conv);
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(auto_quant_conv_mixed)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::int8_type, {1, 8, 16, 16}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::int8_type, {3, 3, 16, 8}}));
        auto wtranspose =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {2, 3, 0, 1}}}), w);
        auto conv = m1.add_instruction(
            migraphx::make_op("quant_convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            wtranspose);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::int8_type, {1, 8, 16, 16}});
        auto w =
            m2.add_literal(migraphx::generate_literal({migraphx::shape::int8_type, {3, 3, 16, 8}}));
        auto wtranspose =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {2, 3, 0, 1}}}), w);
        auto wlayout = m2.add_instruction(
            migraphx::make_op("layout", {{"permutation", {0, 1, 2, 3}}}), wtranspose);
        auto conv = m2.add_instruction(
            migraphx::make_op("quant_convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            wlayout);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), conv);
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_relu)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            w);
        m1.add_instruction(migraphx::make_op("relu"), conv);
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}}));
        auto w    = add_layout_nhwc(m2,
                                    m2.add_literal(migraphx::generate_literal(
                                        {migraphx::shape::float_type, {16, 8, 3, 3}})));
        auto conv = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), conv);
        m2.add_instruction(layout(), relu);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_add)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto y    = m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {16}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv->get_shape().lens()}}),
            y);
        m1.add_instruction(migraphx::make_op("add"), conv, b);
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}}));
        auto w    = add_layout_nhwc(m2,
                                    m2.add_literal(migraphx::generate_literal(
                                        {migraphx::shape::float_type, {16, 8, 3, 3}})));
        auto y    = m2.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {16}}));
        auto conv = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv->get_shape().lens()}}),
            y);
        auto add = m2.add_instruction(migraphx::make_op("add"), conv, b);
        m2.add_instruction(layout(), add);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_quant_conv_add)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::int8_type, {1, 8, 16, 16}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::int8_type, {16, 8, 3, 3}}));
        auto y    = m1.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {16}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("quant_convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv->get_shape().lens()}}),
            y);
        m1.add_instruction(migraphx::make_op("add"), conv, b);
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::int8_type, {1, 8, 16, 16}}));
        auto w    = add_layout_nhwc(m2,
                                    m2.add_literal(migraphx::generate_literal(
                                        {migraphx::shape::int8_type, {16, 8, 3, 3}})));
        auto y    = m2.add_literal(migraphx::generate_literal({migraphx::shape::int32_type, {16}}));
        auto conv = m2.add_instruction(
            migraphx::make_op("quant_convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv->get_shape().lens()}}),
            y);
        auto add = m2.add_instruction(migraphx::make_op("add"), conv, b);
        m2.add_instruction(layout(), add);
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_conv)
{
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {1, 2048, 7, 7}});
        auto w1 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {512, 2048, 1, 1}}));
        auto conv1 = m1.add_instruction(migraphx::make_op("convolution"), x, w1);
        auto y1 = m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {512}}));
        auto b1 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv1->get_shape().lens()}}),
            y1);
        auto add1  = m1.add_instruction(migraphx::make_op("add"), conv1, b1);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), add1);
        auto w2    = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {512, 512, 3, 3}}));
        auto conv2 = m1.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), relu1, w2);
        auto y2 = m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {512}}));
        auto b2 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv1->get_shape().lens()}}),
            y2);
        auto add2  = m1.add_instruction(migraphx::make_op("add"), conv2, b2);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), add2);
        m1.add_return({relu2});
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::float_type, {1, 2048, 7, 7}}));
        auto w1    = add_layout_nhwc(m2,
                                     m2.add_literal(migraphx::generate_literal(
                                         {migraphx::shape::float_type, {512, 2048, 1, 1}})));
        auto conv1 = m2.add_instruction(migraphx::make_op("convolution"), x, w1);
        auto y1 = m2.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {512}}));
        auto b1 = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv1->get_shape().lens()}}),
            y1);
        auto add1  = m2.add_instruction(migraphx::make_op("add"), conv1, b1);
        auto relu1 = m2.add_instruction(migraphx::make_op("relu"), add1);
        auto w2    = add_layout_nhwc(m2,
                                     m2.add_literal(migraphx::generate_literal(
                                         {migraphx::shape::float_type, {512, 512, 3, 3}})));
        auto conv2 = m2.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), relu1, w2);
        auto y2 = m2.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {512}}));
        auto b2 = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv1->get_shape().lens()}}),
            y2);
        auto add2        = m2.add_instruction(migraphx::make_op("add"), conv2, b2);
        auto relu2       = m2.add_instruction(migraphx::make_op("relu"), add2);
        auto relu_layout = m2.add_instruction(layout(), relu2);
        m2.add_return({relu_layout});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_concat_conv)
{
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w1 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {15, 8, 3, 3}}));
        auto conv1 = m1.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w1);
        auto c = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 16, 16}}));
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), conv1, c);
        auto w2     = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {4, 16, 3, 3}}));
        auto conv2 = m1.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), concat, w2);
        m1.add_return({conv2});
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}}));
        auto w1    = add_layout_nhwc(m2,
                                     m2.add_literal(migraphx::generate_literal(
                                         {migraphx::shape::float_type, {15, 8, 3, 3}})));
        auto conv1 = m2.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w1);
        auto c = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 16, 16}}));
        // The singleton-channel literal is layout-ambiguous, so the concat
        // output stays channels-last and needs no relayout before conv2.
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), conv1, c);
        auto w2     = add_layout_nhwc(m2,
                                      m2.add_literal(migraphx::generate_literal(
                                          {migraphx::shape::float_type, {4, 16, 3, 3}})));
        auto conv2  = m2.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), concat, w2);
        auto conv2_layout = m2.add_instruction(layout(), conv2);
        m2.add_return({conv2_layout});
    }
    EXPECT(m1.sort() == m2.sort());
}

template <bool Padded, migraphx::shape::type_t Type = migraphx::shape::half_type>
static void nhwc_concat_literal()
{
    using shape = migraphx::shape;
    auto xs     = shape::from_permutation(Type, {1, 8, 16, 16}, {0, 2, 3, 1});
    auto ws     = shape::from_permutation(Type, {4, 12, 3, 3}, {0, 2, 3, 1});
    auto c      = migraphx::generate_literal(shape{Type, {1, 4, 16, 16}});
    auto w      = migraphx::generate_literal(ws);
    auto conv_op =
        migraphx::make_op(Type == shape::int8_type ? "quant_convolution" : "convolution");
    auto op  = migraphx::make_op("concat", {{"axis", 1}});
    auto pad = migraphx::make_op("pad", {{"pads", {0, 0, 1, 1, 0, 0, 1, 1}}});

    migraphx::module m1;
    auto x     = m1.add_parameter("x", xs);
    auto cat   = m1.add_instruction(op, x, m1.add_literal(c));
    auto input = Padded ? m1.add_instruction(pad, cat) : cat;
    m1.add_return({m1.add_instruction(conv_op, input, m1.add_literal(w))});
    run_pass(m1, {.order = migraphx::layout_convolution::channels_auto});

    migraphx::module m2;
    auto y        = m2.add_parameter("x", xs);
    auto expected = m2.add_instruction(op, y, add_layout_nhwc(m2, m2.add_literal(c)));
    if constexpr(Padded)
        expected = m2.add_instruction(pad, expected);
    auto conv = m2.add_instruction(conv_op, expected, m2.add_literal(w));
    m2.add_return({add_layout_nchw(m2, conv)});
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE_REGISTER(nhwc_concat_literal<false>);
TEST_CASE_REGISTER(nhwc_concat_literal<true>);
TEST_CASE_REGISTER(nhwc_concat_literal<true, migraphx::shape::int8_type>);

enum class concat_guard
{
    runtime_input,
    shared_concat,
    shared_literal
};

template <concat_guard Guard>
static void nhwc_concat_keep_layout()
{
    using shape = migraphx::shape;
    auto xs     = shape::from_permutation(shape::half_type, {1, 8, 16, 16}, {0, 2, 3, 1});
    auto ws     = shape::from_permutation(shape::half_type, {4, 12, 3, 3}, {0, 2, 3, 1});
    shape ys{shape::half_type, {1, 4, 16, 16}};
    auto w = migraphx::generate_literal(ws);
    auto c = migraphx::generate_literal(ys);
    migraphx::module m1;
    auto x   = m1.add_parameter("x", xs);
    auto y   = Guard == concat_guard::runtime_input ? m1.add_parameter("y", ys) : m1.add_literal(c);
    auto cat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
    auto conv = m1.add_instruction(migraphx::make_op("convolution"), cat, m1.add_literal(w));
    if constexpr(Guard != concat_guard::runtime_input)
        m1.add_return({conv, Guard == concat_guard::shared_concat ? cat : y});
    else
        m1.add_return({conv});
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    migraphx::module m2;
    auto x2 = m2.add_parameter("x", xs);
    auto y2 = Guard == concat_guard::runtime_input ? m2.add_parameter("y", ys) : m2.add_literal(c);
    auto cat2  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x2, y2);
    auto conv2 = m2.add_instruction(
        migraphx::make_op("convolution"), add_layout_nhwc(m2, cat2), m2.add_literal(w));
    if constexpr(Guard != concat_guard::runtime_input)
        m2.add_return(
            {add_layout_nchw(m2, conv2), Guard == concat_guard::shared_concat ? cat2 : y2});
    else
        m2.add_return({add_layout_nchw(m2, conv2)});
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE_REGISTER(nhwc_concat_keep_layout<concat_guard::runtime_input>);
TEST_CASE_REGISTER(nhwc_concat_keep_layout<concat_guard::shared_concat>);
TEST_CASE_REGISTER(nhwc_concat_keep_layout<concat_guard::shared_literal>);

TEST_CASE(nhwc_concat_keep_fp4_literal)
{
    using shape = migraphx::shape;
    auto xs     = shape::from_permutation(shape::fp4x2_type, {1, 8, 4, 4}, {0, 2, 3, 1});
    auto ws     = shape::from_permutation(shape::fp4x2_type, {4, 12, 3, 3}, {0, 2, 3, 1});
    auto c      = migraphx::generate_literal({shape::fp4x2_type, {1, 4, 4, 4}});
    auto op     = migraphx::make_op("concat", {{"axis", 1}});
    auto conv   = migraphx::make_op("quant_convolution");

    migraphx::module m1;
    auto x   = m1.add_parameter("x", xs);
    auto w   = m1.add_parameter("w", ws);
    auto cat = m1.add_instruction(op, x, m1.add_literal(c));
    m1.add_return({m1.add_instruction(conv, cat, w)});
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    migraphx::module m2;
    auto x2    = m2.add_parameter("x", xs);
    auto w2    = m2.add_parameter("w", ws);
    auto cat2  = m2.add_instruction(op, x2, m2.add_literal(c));
    auto conv2 = m2.add_instruction(conv, add_layout_nhwc(m2, cat2), w2);
    m2.add_return({add_layout_nchw(m2, conv2)});
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_concat_keep_constant_pad)
{
    using shape = migraphx::shape;
    auto x      = migraphx::generate_literal(
        shape::from_permutation(shape::half_type, {1, 8, 4, 4}, {0, 2, 3, 1}));
    auto y    = migraphx::generate_literal({shape::half_type, {1, 4, 4, 4}});
    auto ws   = shape::from_permutation(shape::half_type, {4, 12, 3, 3}, {0, 2, 3, 1});
    auto op   = migraphx::make_op("concat", {{"axis", 1}});
    auto pad  = migraphx::make_op("pad", {{"pads", {0, 0, 1, 1, 0, 0, 1, 1}}});
    auto conv = migraphx::make_op("convolution");

    migraphx::module m1;
    auto w     = m1.add_parameter("w", ws);
    auto cat   = m1.add_instruction(op, m1.add_literal(x), m1.add_literal(y));
    auto input = m1.add_instruction(pad, cat);
    m1.add_return({m1.add_instruction(conv, input, w)});
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    migraphx::module m2;
    auto w2     = m2.add_parameter("w", ws);
    auto cat2   = m2.add_instruction(op, m2.add_literal(x), m2.add_literal(y));
    auto input2 = m2.add_instruction(pad, cat2);
    auto conv2  = m2.add_instruction(conv, add_layout_nhwc(m2, input2), w2);
    m2.add_return({add_layout_nchw(m2, conv2)});
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nchw_conv_output_channels_last_unchanged)
{
    // output_channels_last only applies to channels_last: NCHW graphs are untouched.
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4, 8, 3, 3}}));
        auto conv =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        m1.add_return({conv});
    }
    migraphx::module m2 = m1;
    run_pass(m1,
             {.order                          = migraphx::layout_convolution::channels_first,
              .output_channels_last_threshold = 1});
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_output_channels_last)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 8, 3, 3}}));
        auto conv =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        m1.add_return({conv});
    }
    run_pass(m1,
             {.order                          = migraphx::layout_convolution::channels_last,
              .output_channels_last_threshold = 8});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}}));
        auto w = add_layout_yxck(m2,
                                 m2.add_literal(migraphx::generate_literal(
                                     {migraphx::shape::float_type, {8, 8, 3, 3}})));
        auto conv =
            m2.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        auto conv_layout = m2.add_instruction(layout(), conv);
        m2.add_return({conv_layout});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_output_channels_last_small_k)
{
    // Output channels below the threshold keep kyxc: same result as with the flag off.
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {3, 8, 3, 3}}));
        auto conv =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        m1.add_return({conv});
    }
    migraphx::module m2 = m1;
    run_pass(m1,
             {.order                          = migraphx::layout_convolution::channels_last,
              .output_channels_last_threshold = 8});
    run_pass(m2, {.order = migraphx::layout_convolution::channels_last});
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_output_channels_last_always)
{
    // A threshold of 1 always stores the weights output-channels-last.
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {3, 8, 3, 3}}));
        auto conv =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        m1.add_return({conv});
    }
    run_pass(m1,
             {.order                          = migraphx::layout_convolution::channels_last,
              .output_channels_last_threshold = 1});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}}));
        auto w = add_layout_yxck(m2,
                                 m2.add_literal(migraphx::generate_literal(
                                     {migraphx::shape::float_type, {3, 8, 3, 3}})));
        auto conv =
            m2.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        auto conv_layout = m2.add_instruction(layout(), conv);
        m2.add_return({conv_layout});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_output_channels_last_all_types)
{
    // An empty type list applies output_channels_last to every type.
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::half_type, {1, 8, 16, 16}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::half_type, {8, 8, 3, 3}}));
        auto conv =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        m1.add_return({conv});
    }
    run_pass(m1,
             {.order                          = migraphx::layout_convolution::channels_last,
              .output_channels_last_threshold = 1});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::half_type, {1, 8, 16, 16}}));
        auto w = add_layout_yxck(
            m2,
            m2.add_literal(migraphx::generate_literal({migraphx::shape::half_type, {8, 8, 3, 3}})));
        auto conv =
            m2.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        auto conv_layout = m2.add_instruction(layout(), conv);
        m2.add_return({conv_layout});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_output_channels_last_type_filtered)
{
    // A type not in output_channels_last_types keeps kyxc.
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::half_type, {1, 8, 16, 16}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::half_type, {8, 8, 3, 3}}));
        auto conv =
            m1.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        m1.add_return({conv});
    }
    migraphx::module m2 = m1;
    run_pass(m1,
             {.order                          = migraphx::layout_convolution::channels_last,
              .output_channels_last_threshold = 1,
              .output_channels_last_types     = {migraphx::shape::float_type}});
    run_pass(m2, {.order = migraphx::layout_convolution::channels_last});
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_quant_conv_output_channels_last_unchanged)
{
    // int8 is not in output_channels_last_types, so quant_convolution keeps kyxc.
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::int8_type, {1, 8, 16, 16}});
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::int8_type, {4, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("quant_convolution", {{"padding", {1, 1, 1, 1}}}), x, w);
        m1.add_return({conv});
    }
    migraphx::module m2 = m1;
    run_pass(m1,
             {.order                          = migraphx::layout_convolution::channels_last,
              .output_channels_last_threshold = 1,
              .output_channels_last_types     = {migraphx::shape::float_type}});
    run_pass(m2, {.order = migraphx::layout_convolution::channels_last});
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_conv_reduce)
{
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {1, 2048, 7, 7}});
        auto w1 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {512, 2048, 1, 1}}));
        auto conv1 = m1.add_instruction(migraphx::make_op("convolution"), x, w1);
        auto y1 = m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {512}}));
        auto b1 = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv1->get_shape().lens()}}),
            y1);
        auto add1  = m1.add_instruction(migraphx::make_op("add"), conv1, b1);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), add1);
        auto reduce =
            m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {2, 3}}}), relu1);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {2, 3}}}), reduce);
        m1.add_return({squeeze});
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::float_type, {1, 2048, 7, 7}}));
        auto w1    = add_layout_nhwc(m2,
                                     m2.add_literal(migraphx::generate_literal(
                                         {migraphx::shape::float_type, {512, 2048, 1, 1}})));
        auto conv1 = m2.add_instruction(migraphx::make_op("convolution"), x, w1);
        auto y1 = m2.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {512}}));
        auto b1 = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", conv1->get_shape().lens()}}),
            y1);
        auto add1  = m2.add_instruction(migraphx::make_op("add"), conv1, b1);
        auto relu1 = m2.add_instruction(migraphx::make_op("relu"), add1);
        auto reduce =
            m2.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {2, 3}}}), relu1);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {2, 3}}}), reduce);
        m2.add_return({squeeze});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(nhwc_group_conv)
{
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {64, 96, 80, 80}});
        auto w1 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {64, 96, 1, 1}}));
        auto w2 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {64, 1, 3, 3}}));
        auto conv1 = m1.add_instruction(migraphx::make_op("convolution"), x, w1);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), conv1);
        auto conv2 =
            m1.add_instruction(migraphx::make_op("convolution", {{"group", 64}}), relu1, w2);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), conv2);
        m1.add_return({relu2});
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});

    // The grouped convolution is channels-last like conv1, so only its weights need a layout
    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::float_type, {64, 96, 80, 80}}));
        auto w1    = add_layout_nhwc(m2,
                                     m2.add_literal(migraphx::generate_literal(
                                         {migraphx::shape::float_type, {64, 96, 1, 1}})));
        auto w2    = add_layout_nhwc(m2,
                                     m2.add_literal(migraphx::generate_literal(
                                         {migraphx::shape::float_type, {64, 1, 3, 3}})));
        auto conv1 = m2.add_instruction(migraphx::make_op("convolution"), x, w1);
        auto relu1 = m2.add_instruction(migraphx::make_op("relu"), conv1);
        auto conv2 =
            m2.add_instruction(migraphx::make_op("convolution", {{"group", 64}}), relu1, w2);
        auto relu2 = add_layout_nchw(m2, m2.add_instruction(migraphx::make_op("relu"), conv2));
        m2.add_return({relu2});
    }
    EXPECT(m1.sort() == m2.sort());
}

// A grouped convolution follows the requested order like any other convolution: a
// channels-last input is converted for channels_first and left alone for channels_last.
TEST_CASE(group_conv_follows_order)
{
    auto transpose = migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}});
    auto conv      = migraphx::make_op("convolution", {{"group", 8}, {"padding", {1, 1}}});
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", {migraphx::shape::float_type, {1, 16, 16, 8}});
        auto xtranspose = m1.add_instruction(transpose, x);
        auto w =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 1, 3, 3}}));
        auto c    = m1.add_instruction(conv, xtranspose, w);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), c);
        m1.add_return({relu});
    }
    migraphx::module m3 = m1;
    run_pass(m1, {.order = migraphx::layout_convolution::channels_last});
    // Already channels-last: only the weights get the channels-last layout
    migraphx::module m2;
    {
        auto x          = m2.add_parameter("x", {migraphx::shape::float_type, {1, 16, 16, 8}});
        auto xtranspose = m2.add_instruction(transpose, x);
        auto w          = add_layout_nhwc(m2,
                                          m2.add_literal(migraphx::generate_literal(
                                              {migraphx::shape::float_type, {8, 1, 3, 3}})));
        auto c          = m2.add_instruction(conv, xtranspose, w);
        auto relu       = m2.add_instruction(migraphx::make_op("relu"), c);
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());

    run_pass(m3, {.order = migraphx::layout_convolution::channels_first});
    migraphx::module m4;
    {
        auto x          = m4.add_parameter("x", {migraphx::shape::float_type, {1, 16, 16, 8}});
        auto xtranspose = add_layout_nchw(m4, m4.add_instruction(transpose, x));
        auto w =
            m4.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 1, 3, 3}}));
        auto c    = m4.add_instruction(conv, xtranspose, w);
        auto relu = add_layout_nhwc(m4, m4.add_instruction(migraphx::make_op("relu"), c));
        m4.add_return({relu});
    }
    EXPECT(m3.sort() == m4.sort());
}

// channels_auto runs both layouts and keeps whichever leaves fewer bytes of layout/contiguous
// copies. This graph is already in channels-last form, so channels_last is a no-op while
// channels_first would insert layout ops, so auto must select channels_last.
TEST_CASE(channels_auto_selects_channels_last)
{
    auto transpose = migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}});
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", {migraphx::shape::float_type, {1, 16, 16, 8}});
        auto xtranspose = m1.add_instruction(transpose, x);
        auto w          = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 3, 3, 8}}));
        auto wtranspose = m1.add_instruction(transpose, w);
        auto conv       = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            xtranspose,
            wtranspose);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        m1.add_return({relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1, {.order = migraphx::layout_convolution::channels_auto});
    EXPECT(m1.sort() == m2.sort());
}

// A grouped convolution uses the same layout as the dense ones, so a normal-group-normal
// chain needs only the two layouts at the ends under channels_last (the weight layouts fold
// and are not scored). Both copy a tensor the size of x, within the allowance of two copies
// of each parameter, so auto selects channels_last and the whole chain runs NHWC.
TEST_CASE(channels_auto_group_conv_channels_last)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 8, 8}});
        auto w1 =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 8, 1, 1}}));
        auto w2 =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 1, 3, 3}}));
        auto w3 =
            m1.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 8, 1, 1}}));
        auto conv1 = m1.add_instruction(migraphx::make_op("convolution"), x, w1);
        auto relu1 = m1.add_instruction(migraphx::make_op("relu"), conv1);
        auto conv2 = m1.add_instruction(
            migraphx::make_op("convolution", {{"group", 8}, {"padding", {1, 1}}}), relu1, w2);
        auto relu2 = m1.add_instruction(migraphx::make_op("relu"), conv2);
        auto conv3 = m1.add_instruction(migraphx::make_op("convolution"), relu2, w3);
        auto relu3 = m1.add_instruction(migraphx::make_op("relu"), conv3);
        m1.add_return({relu3});
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_auto});

    migraphx::module m2;
    {
        auto x =
            add_layout_nhwc(m2, m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 8, 8}}));
        auto w1    = add_layout_nhwc(m2,
                                     m2.add_literal(migraphx::generate_literal(
                                         {migraphx::shape::float_type, {8, 8, 1, 1}})));
        auto w2    = add_layout_nhwc(m2,
                                     m2.add_literal(migraphx::generate_literal(
                                         {migraphx::shape::float_type, {8, 1, 3, 3}})));
        auto w3    = add_layout_nhwc(m2,
                                     m2.add_literal(migraphx::generate_literal(
                                         {migraphx::shape::float_type, {8, 8, 1, 1}})));
        auto conv1 = m2.add_instruction(migraphx::make_op("convolution"), x, w1);
        auto relu1 = m2.add_instruction(migraphx::make_op("relu"), conv1);
        auto conv2 = m2.add_instruction(
            migraphx::make_op("convolution", {{"group", 8}, {"padding", {1, 1}}}), relu1, w2);
        auto relu2 = m2.add_instruction(migraphx::make_op("relu"), conv2);
        auto conv3 = m2.add_instruction(migraphx::make_op("convolution"), relu2, w3);
        auto relu3 = add_layout_nchw(m2, m2.add_instruction(migraphx::make_op("relu"), conv3));
        m2.add_return({relu3});
    }
    EXPECT(m1.sort() == m2.sort());
}

// channels_last copies x in and the smaller strided output back out (the weight layouts fold
// and are not scored). Together that is less than two copies of x, so auto selects
// channels_last. The expected module is the non-trivial channels_last result.
TEST_CASE(channels_auto_allows_two_layouts_per_param)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {3, 3, 16, 8}}));
        auto wtranspose =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {2, 3, 0, 1}}}), w);
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            wtranspose);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        m1.add_return({relu});
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_auto});

    migraphx::module m2;
    {
        auto x = add_layout_nhwc(
            m2, m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}}));
        auto w = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {3, 3, 16, 8}}));
        auto wtranspose =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {2, 3, 0, 1}}}), w);
        auto wlayout = add_layout_nhwc(m2, wtranspose);
        auto conv    = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            x,
            wlayout);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), conv);
        auto out  = m2.add_instruction(layout(), relu);
        m2.add_return({out});
    }
    EXPECT(m1.sort() == m2.sort());
}

// Flattening the NHWC conv output copies, because C is not contiguous with H and W.
// That output is twice x; together with the NHWC copy of x it exceeds two copies of x,
// so auto keeps channels_first, where the standard reshape stays lazy.
TEST_CASE(channels_auto_weighs_copies_by_bytes)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4096}}}), relu);
        m1.add_return({reshape});
    }
    migraphx::module m2 = m1;
    run_pass(m1, {.order = migraphx::layout_convolution::channels_auto});
    EXPECT(m1 == m2);
}

// The pass never lays out a rank-1 tensor, but flattening the NHWC output still copies
// all of it. That plus the copy of x exceeds two copies of x, so auto keeps channels_first.
TEST_CASE(channels_auto_weighs_rank1_copies)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4096}}}), relu);
        m1.add_return({reshape});
    }
    migraphx::module m2 = m1;
    run_pass(m1, {.order = migraphx::layout_convolution::channels_auto});
    EXPECT(m1 == m2);
}

// The NHWC copy of a padded x is packed, so the allowance uses the packed size of x rather
// than its strided storage span. With the span, channels_last would win.
TEST_CASE(channels_auto_allowance_ignores_param_padding)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter(
            "x", {migraphx::shape::float_type, {1, 8, 16, 16}, {4096, 512, 32, 1}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4096}}}), relu);
        m1.add_return({reshape});
    }
    migraphx::module m2 = m1;
    run_pass(m1, {.order = migraphx::layout_convolution::channels_auto});
    EXPECT(m1 == m2);
}

// A dynamic reshape has no lens(), so scoring must skip it instead of asking whether it copies.
TEST_CASE(channels_auto_dynamic_reshape)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter(
            "x", {migraphx::shape::float_type, {{1, 4}, {8, 8}, {16, 16}, {16, 16}}});
        auto reshape = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {0, -1}}}), x);
        m1.add_return({reshape});
    }
    migraphx::module m2 = m1;
    run_pass(m1, {.order = migraphx::layout_convolution::channels_auto});
    EXPECT(m1 == m2);
}

// big is 2^62 floats, so its packed size alone overflows std::size_t. The allowance must
// saturate rather than wrap: the graph of channels_auto_weighs_copies_by_bytes then fits
// within it and auto selects channels_last. Wrapping would keep channels_first.
TEST_CASE(channels_auto_allowance_saturates)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        m1.add_parameter(
            "big",
            {migraphx::shape::float_type, {1, std::size_t{1} << 31, std::size_t{1} << 31, 1}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4096}}}), relu);
        m1.add_return({reshape});
    }
    run_pass(m1, {.order = migraphx::layout_convolution::channels_auto});

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        m2.add_parameter(
            "big",
            {migraphx::shape::float_type, {1, std::size_t{1} << 31, std::size_t{1} << 31, 1}});
        auto w = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto xlayout = add_layout_nhwc(m2, x);
        auto wlayout = add_layout_nhwc(m2, w);
        auto conv    = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            xlayout,
            wlayout);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4096}}}), relu);
        m2.add_return({reshape});
    }
    EXPECT(m1 == m2);
}

// Scoring by copy count instead of bytes: the graph of channels_auto_weighs_copies_by_bytes
// has two channels_last copies (x in, the flattening reshape out). Two copies are within the
// allowance of two per parameter, so auto selects channels_last even though the reshape copies
// twice the bytes of x.
TEST_CASE(channels_auto_counts_copies)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4096}}}), relu);
        m1.add_return({reshape});
    }
    run_pass(
        m1, {.order = migraphx::layout_convolution::channels_auto, .weigh_copies_by_bytes = false});

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto xlayout = add_layout_nhwc(m2, x);
        auto wlayout = add_layout_nhwc(m2, w);
        auto conv    = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            xlayout,
            wlayout);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4096}}}), relu);
        m2.add_return({reshape});
    }
    EXPECT(m1 == m2);
}

// Scoring by copy count: also returning the NHWC relu adds a third channels_last copy (its
// layout back to NCHW), which exceeds the allowance of two per parameter, so auto keeps
// channels_first.
TEST_CASE(channels_auto_counts_copies_over_allowance)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4096}}}), relu);
        m1.add_return({reshape, relu});
    }
    migraphx::module m2 = m1;
    run_pass(
        m1, {.order = migraphx::layout_convolution::channels_auto, .weigh_copies_by_bytes = false});
    EXPECT(m1 == m2);
}

// Scoring by copy count: every parameter adds two to the allowance, including a rank-1 one the
// pass never lays out. With the unused bias the allowance is 4, so the three channels_last
// copies of channels_auto_counts_copies_over_allowance now fit and auto selects channels_last.
TEST_CASE(channels_auto_counts_every_parameter)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        m1.add_parameter("bias", {migraphx::shape::float_type, {16}});
        auto w = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto conv = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4096}}}), relu);
        m1.add_return({reshape, relu});
    }
    run_pass(
        m1, {.order = migraphx::layout_convolution::channels_auto, .weigh_copies_by_bytes = false});

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
        m2.add_parameter("bias", {migraphx::shape::float_type, {16}});
        auto w = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
        auto xlayout = add_layout_nhwc(m2, x);
        auto wlayout = add_layout_nhwc(m2, w);
        auto conv    = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            xlayout,
            wlayout);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), conv);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4096}}}), relu);
        auto relu_nchw = add_layout_nchw(m2, relu);
        m2.add_return({reshape, relu_nchw});
    }
    EXPECT(m1 == m2);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
