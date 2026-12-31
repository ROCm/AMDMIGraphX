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
#include <migraphx/eliminate_convert.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/instruction.hpp>
#include <basic_ops.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/sym.hpp>

#include <test.hpp>

static void run_pass(migraphx::module& m)
{
    migraphx::run_passes(m, {migraphx::eliminate_convert{}, migraphx::dead_code_elimination{}});
}

TEST_CASE(nop_convert)
{
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
        auto x = m0.add_parameter("x", s);
        auto t = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::float_type)}}),
            x);
        m0.add_return({t});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
        auto x = m1.add_parameter("x", s);
        m1.add_return({x});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nop_convert_dynamic)
{
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::float_type,
                                 std::vector<migraphx::shape::dynamic_dimension>{{1, 4}, {3, 3}}};
        auto x = m0.add_parameter("x", s);
        auto t = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::float_type)}}),
            x);
        m0.add_return({t});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::float_type,
                                 std::vector<migraphx::shape::dynamic_dimension>{{1, 4}, {3, 3}}};
        auto x = m1.add_parameter("x", s);
        m1.add_return({x});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nested_convert0)
{
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
        auto x = m0.add_parameter("x", s);
        auto a = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto b = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::float_type)}}),
            a);
        m0.add_return({b});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
        auto x = m1.add_parameter("x", s);
        m1.add_return({x});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nested_convert_int32_int64_int32_symbolic)
{
    auto n = migraphx::sym::var("n", {0, 100});
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::int32_type,
                                 std::vector<migraphx::shape::dynamic_dimension>{{n}}};
        auto x = m0.add_parameter("x", s);
        auto a = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::int64_type)}}),
            x);
        auto b = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::int32_type)}}),
            a);
        m0.add_return({a, b});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::int32_type,
                                 std::vector<migraphx::shape::dynamic_dimension>{{n}}};
        auto x = m1.add_parameter("x", s);
        auto a = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::int64_type)}}),
            x);
        m1.add_return({a, x});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nested_convert1)
{
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m0.add_parameter("x", s);
        auto a = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto b = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::float_type)}}),
            a);
        m0.add_return({b});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m1.add_parameter("x", s);
        auto a = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::float_type)}}),
            x);
        m1.add_return({a});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nested3_convert0)
{
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m0.add_parameter("x", s);
        auto a = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto b = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::float_type)}}),
            a);
        auto c = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            b);
        m0.add_return({c});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m1.add_parameter("x", s);
        auto a = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        m1.add_return({a});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nested3_convert1)
{
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m0.add_parameter("x", s);
        auto a = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto b = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            a);
        auto c = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::float_type)}}),
            b);
        m0.add_return({c});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m1.add_parameter("x", s);
        auto a = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::float_type)}}),
            x);
        m1.add_return({a});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nested3_convert2)
{
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m0.add_parameter("x", s);
        auto a = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto b = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            a);
        auto c = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::half_type)}}),
            b);
        m0.add_return({c});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m1.add_parameter("x", s);
        m1.add_return({x});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nested3_nop_convert)
{
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m0.add_parameter("x", s);
        auto a = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto b = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            a);
        auto c = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::half_type)}}),
            b);
        m0.add_return({c});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m1.add_parameter("x", s);
        m1.add_return({x});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nested_branch_convert0)
{
    migraphx::module m0;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m0.add_parameter("x", s);
        auto a = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto b = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::half_type)}}),
            a);
        auto c = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            b);
        auto d = m0.add_instruction(migraphx::make_op("add"), a, c);
        m0.add_return({d});
    }
    run_pass(m0);

    // TODO: Less than optimal end result, would need to look horizontally to reduce to a single
    // convert
    migraphx::module m1;
    {
        auto s = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x = m1.add_parameter("x", s);
        auto a = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto b = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto d = m1.add_instruction(migraphx::make_op("add"), a, b);
        m1.add_return({d});
    }
    EXPECT(m0 == m1);
}

TEST_CASE(nested_branch_convert1)
{
    migraphx::module m0;
    {
        auto s            = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x            = m0.add_parameter("x", s);
        auto dbl_convert0 = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto half_convert0 = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::half_type)}}),
            dbl_convert0);
        auto dbl_convert1 = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            half_convert0);
        auto cos_ins      = m0.add_instruction(migraphx::make_op("cos"), half_convert0);
        auto dbl_convert2 = m0.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            cos_ins);
        auto add_ins = m0.add_instruction(migraphx::make_op("add"), dbl_convert2, dbl_convert1);
        m0.add_return({add_ins});
    }
    run_pass(m0);

    migraphx::module m1;
    {
        auto s            = migraphx::shape{migraphx::shape::half_type, {1, 2, 3}};
        auto x            = m1.add_parameter("x", s);
        auto dbl_convert0 = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            x);
        auto cos_ins      = m1.add_instruction(migraphx::make_op("cos"), x);
        auto dbl_convert1 = m1.add_instruction(
            migraphx::make_op("convert",
                              {{"target_type", migraphx::to_value(migraphx::shape::double_type)}}),
            cos_ins);
        auto add_ins = m1.add_instruction(migraphx::make_op("add"), dbl_convert1, dbl_convert0);
        m1.add_return({add_ins});
    }
    EXPECT(m0 == m1);
}

static migraphx::module make_round_trip(migraphx::shape::type_t from, migraphx::shape::type_t mid)
{
    migraphx::module m;
    auto s = migraphx::shape{from, {1, 2, 3}};
    auto x = m.add_parameter("x", s);
    auto a = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::to_value(mid)}}), x);
    auto b = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::to_value(from)}}), a);
    m.add_return({b});
    return m;
}

TEST_CASE(nested_convert_value_changing_kept)
{
    // float -> bool -> float gives 0 or 1, and float -> int32 -> float truncates, so these are not
    // a nop
    for(auto mid : {migraphx::shape::bool_type, migraphx::shape::int32_type})
    {
        auto m0 = make_round_trip(migraphx::shape::float_type, mid);
        auto m1 = m0;
        run_pass(m0);
        EXPECT(m0 == m1);
    }
}

TEST_CASE(nested_convert_precision_removed)
{
    // A round trip through another floating point or a wider integer type is still removed, as
    // the converts inserted around fp8 and half ops rely on
    for(auto [from, mid] :
        {std::make_pair(migraphx::shape::float_type, migraphx::shape::half_type),
         std::make_pair(migraphx::shape::float_type, migraphx::shape::fp8e4m3fnuz_type),
         std::make_pair(migraphx::shape::bool_type, migraphx::shape::float_type),
         std::make_pair(migraphx::shape::uint8_type, migraphx::shape::int16_type)})
    {
        auto m0 = make_round_trip(from, mid);
        run_pass(m0);
        migraphx::module m1;
        {
            auto x = m1.add_parameter("x", migraphx::shape{from, {1, 2, 3}});
            m1.add_return({x});
        }
        EXPECT(m0 == m1);
    }
}

// A round trip through e8m0 rounds to a power of two, so the converts must stay
TEST_CASE(convert_through_e8m0_is_kept)
{
    migraphx::module m0;
    {
        auto x = m0.add_parameter("x", {migraphx::shape::float_type, {2, 3}});
        auto e = m0.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::fp8e8m0fnu_type}}), x);
        auto f = m0.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), e);
        m0.add_return({f});
    }
    migraphx::module m1 = m0;
    run_pass(m0);
    EXPECT(m0 == m1);
}

TEST_CASE(convert_through_e8m0_from_half_is_kept)
{
    migraphx::module m0;
    {
        auto x = m0.add_parameter("x", {migraphx::shape::half_type, {2, 3}});
        auto e = m0.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::fp8e8m0fnu_type}}), x);
        auto f = m0.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), e);
        m0.add_return({f});
    }
    migraphx::module m1 = m0;
    run_pass(m0);
    EXPECT(m0 == m1);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
