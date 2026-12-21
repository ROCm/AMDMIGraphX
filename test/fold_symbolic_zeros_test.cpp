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
#include <migraphx/fold_symbolic_zeros.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <migraphx/sym.hpp>
#include <test.hpp>
#include <limits>

static void run_pass(migraphx::module& m)
{
    migraphx::run_passes(m, {migraphx::fold_symbolic_zeros{}, migraphx::dead_code_elimination{}});
}

TEST_CASE(fold_add_of_zero_sum)
{
    // p + broadcast(convert(squeeze(sum(x * 0)))), with the broadcasts the ONNX parser makes
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(1)}}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto p     = m1.add_parameter("p", s);
        auto zero  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = m1.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(s.dyn_dims())}}),
            zero,
            x);
        auto mul     = m1.add_instruction(migraphx::make_op("mul"), x, bzero);
        auto sum     = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 1}}}), mul);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), sum);
        auto convert = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), squeeze);
        auto bconvert = m1.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(s.dyn_dims())}}),
            convert,
            p);
        auto add = m1.add_instruction(migraphx::make_op("add"), p, bconvert);
        m1.add_return({add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        m2.add_parameter("x", s);
        auto p = m2.add_parameter("p", s);
        m2.add_return({p});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(fold_add_of_zero_through_layout_ops)
{
    // The zero passes through unsqueeze, transpose, contiguous, a sum and a squeeze of zero
    // products
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto x         = m1.add_parameter("x", s);
        auto p         = m1.add_parameter("p", s);
        auto zero      = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero     = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, x);
        auto mul       = m1.add_instruction(migraphx::make_op("mul"), bzero, x);
        auto unsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), mul);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), unsqueeze);
        auto contiguous = m1.add_instruction(migraphx::make_op("contiguous"), transpose);
        auto sum =
            m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 2}}}), contiguous);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), sum);
        auto bsum    = m1.add_instruction(migraphx::make_op("multibroadcast"), squeeze, p);
        auto add     = m1.add_instruction(migraphx::make_op("add"), bsum, p);
        m1.add_return({add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        m2.add_parameter("x", s);
        auto p = m2.add_parameter("p", s);
        m2.add_return({p});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(fold_add_of_zero_through_value_ops)
{
    // The zero passes through slice, reshape, flatten, identity and converts to half and back
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::shape ps{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(2)}}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto p     = m1.add_parameter("p", ps);
        auto zero  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, x);
        auto mul   = m1.add_instruction(migraphx::make_op("mul"), x, bzero);
        auto sum   = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), mul);
        auto slice = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), sum);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 2}}}), slice);
        auto flatten  = m1.add_instruction(migraphx::make_op("flatten", {{"axis", 2}}), reshape);
        auto identity = m1.add_instruction(migraphx::make_op("identity"), flatten);
        auto half     = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), identity);
        auto single = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), half);
        auto bsingle = m1.add_instruction(migraphx::make_op("multibroadcast"), single, p);
        auto add     = m1.add_instruction(migraphx::make_op("add"), p, bsingle);
        m1.add_return({add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        m2.add_parameter("x", s);
        auto p = m2.add_parameter("p", ps);
        m2.add_return({p});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(fold_add_of_sum_of_zeros)
{
    // A sum of zero terms is zero
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto p     = m1.add_parameter("p", s);
        auto zero  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, x);
        auto mul1  = m1.add_instruction(migraphx::make_op("mul"), x, bzero);
        auto mul2  = m1.add_instruction(migraphx::make_op("mul"), bzero, p);
        auto terms = m1.add_instruction(migraphx::make_op("sub"), mul1, mul2);
        auto add   = m1.add_instruction(migraphx::make_op("add"), p, terms);
        m1.add_return({add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        m2.add_parameter("x", s);
        auto p = m2.add_parameter("p", s);
        m2.add_return({p});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(fold_sum_with_nonzero_term)
{
    // x * 0 + x is x, but p + x keeps its non-zero term
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto p     = m1.add_parameter("p", s);
        auto zero  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, x);
        auto mul   = m1.add_instruction(migraphx::make_op("mul"), x, bzero);
        auto terms = m1.add_instruction(migraphx::make_op("add"), mul, x);
        auto add   = m1.add_instruction(migraphx::make_op("add"), p, terms);
        m1.add_return({add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", s);
        auto p   = m2.add_parameter("p", s);
        auto add = m2.add_instruction(migraphx::make_op("add"), p, x);
        m2.add_return({add});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(fold_keeps_add_with_nonzero_operand)
{
    // The inner add keeps its broadcast operand x, which has another layout, so the outer add
    // reads a value that is not zero
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto p = m1.add_parameter("p", s);
        auto v = m1.add_parameter(
            "v", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(1)}}});
        auto zero =
            m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {4}}, {0, 0, 0, 0}});
        auto x = m1.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(s.dyn_dims())}}),
            v,
            p);
        auto bzero = m1.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(s.dyn_dims())}}),
            zero,
            p);
        auto terms = m1.add_instruction(migraphx::make_op("add"), x, bzero);
        auto add   = m1.add_instruction(migraphx::make_op("add"), p, terms);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fold_keeps_partly_zero_literal)
{
    // Only some elements of the factor are zero
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto p = m1.add_parameter("p", s);
        auto mask =
            m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {4}}, {0, 1, 0, 0}});
        auto bmask = m1.add_instruction(migraphx::make_op("multibroadcast"), mask, x);
        auto mul   = m1.add_instruction(migraphx::make_op("mul"), x, bmask);
        auto add   = m1.add_instruction(migraphx::make_op("add"), p, mul);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fold_static_add_of_symbolic_zero)
{
    // A gather with a fixed output shape is static, but the zero it reads is computed from a
    // symbolic value, so split_sym_dim would still compute it in a block
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::shape ys{migraphx::shape::float_type, {1, 4}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", ys);
        auto zero   = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto index  = m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto bzero  = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, x);
        auto mul    = m1.add_instruction(migraphx::make_op("mul"), x, bzero);
        auto sum    = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), mul);
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), sum, index);
        auto add    = m1.add_instruction(migraphx::make_op("add"), y, gather);
        m1.add_return({add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        m2.add_parameter("x", s);
        auto y = m2.add_parameter("y", ys);
        m2.add_return({y});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(fold_sub_of_zero)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto p     = m1.add_parameter("p", s);
        auto zero  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, p);
        auto sub   = m1.add_instruction(migraphx::make_op("sub"), p, bzero);
        m1.add_return({sub});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto p = m2.add_parameter("p", s);
        m2.add_return({p});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(fold_keeps_zero_minus_value)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto p     = m1.add_parameter("p", s);
        auto zero  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, p);
        auto sub   = m1.add_instruction(migraphx::make_op("sub"), bzero, p);
        m1.add_return({sub});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fold_keeps_other_strides)
{
    // x is broadcast along the other axis than the zero, so the sum has x's dimensions but not its
    // layout, and x would give its users a broadcast view
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto p = m1.add_parameter("p", s);
        auto v = m1.add_parameter(
            "v", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(1)}}});
        auto zero =
            m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {4}}, {0, 0, 0, 0}});
        auto x = m1.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(s.dyn_dims())}}),
            v,
            p);
        auto bzero = m1.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(s.dyn_dims())}}),
            zero,
            p);
        auto add = m1.add_instruction(migraphx::make_op("add"), x, bzero);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fold_keeps_returned_zero_sum)
{
    // Nothing adds the zero sum, so it is computed as before: no new instruction is made for it
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto zero  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, x);
        auto mul   = m1.add_instruction(migraphx::make_op("mul"), x, bzero);
        auto sum   = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), mul);
        m1.add_return({sum});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fold_keeps_other_shape)
{
    // The sum has the zero's symbol m, so p (symbol n) would change the shape its users see
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    auto m   = migraphx::sym::var("m", {1, 16});
    migraphx::module m1;
    {
        auto p = m1.add_parameter(
            "p", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}});
        auto y = m1.add_parameter(
            "y", migraphx::shape{migraphx::shape::float_type, {dd{m}, dd{migraphx::sym::lit(4)}}});
        auto zero  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, y);
        auto add   = m1.add_instruction(migraphx::make_op("add"), bzero, p);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fold_keeps_nonzero_sum)
{
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", s);
        auto p    = m1.add_parameter("p", s);
        auto one  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {1}});
        auto bone = m1.add_instruction(migraphx::make_op("multibroadcast"), one, x);
        auto mul  = m1.add_instruction(migraphx::make_op("mul"), x, bone);
        auto sum  = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), mul);
        auto bsum = m1.add_instruction(migraphx::make_op("multibroadcast"), sum, p);
        auto add  = m1.add_instruction(migraphx::make_op("add"), p, bsum);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fold_leaves_static_add)
{
    // Static additions are left to simplify_algebra, which runs after simplify_qdq
    migraphx::module m1;
    {
        auto p    = m1.add_parameter("p", {migraphx::shape::float_type, {3, 4}});
        auto zero = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 4}}}), zero);
        auto add = m1.add_instruction(migraphx::make_op("add"), p, bzero);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fold_add_of_static_sum_of_zeros)
{
    // The sum of zero literals is static, so it is left as is and the outer add relies on the sum
    // being zero
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto zero1 = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto zero2 = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto sum   = m1.add_instruction(migraphx::make_op("add"), zero1, zero2);
        auto bsum  = m1.add_instruction(migraphx::make_op("multibroadcast"), sum, x);
        auto add   = m1.add_instruction(migraphx::make_op("add"), x, bsum);
        m1.add_return({add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        m2.add_return({x});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(fold_add_tries_both_operands)
{
    // The broadcast zero has a broadcast layout, so the add is replaced by the other zero term
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    auto make_bzero = [&](migraphx::module& m, auto p) {
        auto zero = m.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        return m.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(s.dyn_dims())}}),
            zero,
            p);
    };
    migraphx::module m1;
    {
        auto p     = m1.add_parameter("p", s);
        auto bzero = make_bzero(m1, p);
        auto mul   = m1.add_instruction(migraphx::make_op("mul"), p, bzero);
        auto add   = m1.add_instruction(migraphx::make_op("add"), bzero, mul);
        m1.add_return({add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto p     = m2.add_parameter("p", s);
        auto bzero = make_bzero(m2, p);
        auto mul   = m2.add_instruction(migraphx::make_op("mul"), p, bzero);
        m2.add_return({mul});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(fold_keeps_subnormal_literal)
{
    // The smallest subnormal is not zero
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto tiny  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}},
                                                      {std::numeric_limits<float>::denorm_min()}});
        auto btiny = m1.add_instruction(migraphx::make_op("multibroadcast"), tiny, x);
        auto add   = m1.add_instruction(migraphx::make_op("add"), x, btiny);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(fold_add_of_parent_zero_literal)
{
    // A submodule adds a zero literal of its parent module
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::program p1;
    auto* sm1 = p1.create_module("sub");
    {
        auto zero = p1.get_main_module()->add_literal(
            migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto x     = sm1->add_parameter("x", s);
        auto bzero = sm1->add_instruction(migraphx::make_op("multibroadcast"), zero, x);
        auto add   = sm1->add_instruction(migraphx::make_op("add"), x, bzero);
        sm1->add_return({add});
    }
    run_pass(*sm1);

    migraphx::program p2;
    auto* sm2 = p2.create_module("sub");
    {
        auto x = sm2->add_parameter("x", s);
        sm2->add_return({x});
    }
    EXPECT(*sm1 == *sm2);
}

TEST_CASE(fold_leaves_static_add_beside_symbolic_add)
{
    // Only the symbolic add folds; the static one is left to simplify_algebra
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 16});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::shape static_s{migraphx::shape::float_type, {3, 4}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto p     = m1.add_parameter("p", static_s);
        auto zero  = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = m1.add_instruction(migraphx::make_op("multibroadcast"), zero, x);
        auto add   = m1.add_instruction(migraphx::make_op("add"), x, bzero);
        auto static_bzero =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 4}}}), zero);
        auto static_add = m1.add_instruction(migraphx::make_op("add"), p, static_bzero);
        m1.add_return({add, static_add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", s);
        auto p    = m2.add_parameter("p", static_s);
        auto zero = m2.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto static_bzero =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 4}}}), zero);
        auto static_add = m2.add_instruction(migraphx::make_op("add"), p, static_bzero);
        m2.add_return({x, static_add});
    }
    EXPECT(m1 == m2);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
