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
#include <migraphx/int_like.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/value.hpp>

#include <sstream>
#include <string>
#include <vector>

#include "test.hpp"

using migraphx::int_like;
using migraphx::sym::expr;

static int_like round_trip(const int_like& i)
{
    auto v = migraphx::to_value(i);
    return migraphx::from_value<int_like>(v);
}

static expr n() { return migraphx::sym::var("n", {1, 8}); }

TEST_CASE(construct_default)
{
    int_like i;
    EXPECT(std::holds_alternative<int64_t>(i));
    EXPECT(std::get<int64_t>(i) == 0);
}

TEST_CASE(construct_from_size_t)
{
    std::size_t x = 7;
    int_like i    = x;
    EXPECT(std::holds_alternative<int64_t>(i));
    EXPECT(std::get<int64_t>(i) == 7);
}

TEST_CASE(construct_negative)
{
    int_like i = -3;
    EXPECT(std::get<int64_t>(i) == -3);
    EXPECT(not migraphx::is_symbolic(i));
}

TEST_CASE(construct_from_expr)
{
    int_like i = 10 - n();
    EXPECT(migraphx::is_symbolic(i));
    EXPECT(std::get<expr>(i) == 10 - n());
}

TEST_CASE(equality)
{
    EXPECT(int_like{5} == int_like{5});
    EXPECT(int_like{5} != int_like{4});
    EXPECT(int_like{n()} == int_like{n()});
    // An int and the same value as a literal expression are different alternatives
    EXPECT(int_like{5} != int_like{migraphx::sym::lit(5)});
}

TEST_CASE(stream)
{
    std::ostringstream ss;
    ss << int_like{42};
    EXPECT(ss.str() == "42");
    std::ostringstream se;
    se << int_like{n() + 1};
    std::ostringstream expected;
    expected << (n() + 1);
    EXPECT(se.str() == expected.str());
}

TEST_CASE(serialize_int)
{
    int_like i = -2;
    EXPECT(migraphx::to_value(i).is_int64());
    EXPECT(round_trip(i) == i);
}

TEST_CASE(serialize_expr)
{
    int_like i = 10 - n();
    auto rt    = round_trip(i);
    EXPECT(migraphx::is_symbolic(rt));
    EXPECT(rt == i);
}

TEST_CASE(from_value_string)
{
    auto i = migraphx::from_value<int_like>(migraphx::value(std::string{"n + 1"}));
    EXPECT(migraphx::is_symbolic(i));
    EXPECT(std::get<expr>(i) == migraphx::sym::parse("n + 1"));
}

TEST_CASE(vector_from_value_ints)
{
    // Ops built with make_op pass the attribute as plain integers
    auto xs = migraphx::from_value<std::vector<int_like>>(migraphx::value{0, 1, 2});
    EXPECT(migraphx::all_ints(xs));
    EXPECT(migraphx::to_ints(xs) == std::vector<int64_t>{0, 1, 2});
}

TEST_CASE(all_ints_and_to_ints)
{
    std::vector<int_like> xs = {0, 2, 10 - n()};
    EXPECT(not migraphx::all_ints(xs));
    EXPECT(test::throws([&] { (void)migraphx::to_ints(xs); }));
    xs.back() = 3;
    EXPECT(migraphx::all_ints(xs));
    EXPECT(migraphx::to_ints(xs) == std::vector<int64_t>{0, 2, 3});
}

TEST_CASE(to_expr)
{
    EXPECT(migraphx::to_expr(int_like{4}) == migraphx::sym::lit(4));
    EXPECT(migraphx::to_expr(int_like{10 - n()}) == 10 - n());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
