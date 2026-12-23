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
#include <migraphx/sym.hpp>
#include <migraphx/serialize.hpp>
#include <cmath>
#include <limits>
#include <sstream>
#include <unordered_set>
#include <test.hpp>

using migraphx::sym::abs;
using migraphx::sym::call;
using migraphx::sym::ceil;
using migraphx::sym::cos;
using migraphx::sym::exp;
using migraphx::sym::expr;
using migraphx::sym::floor;
using migraphx::sym::interval;
using migraphx::sym::lit;
using migraphx::sym::log;
using migraphx::sym::max;
using migraphx::sym::min;
using migraphx::sym::parse;
using migraphx::sym::pow;
using migraphx::sym::pvar;
using migraphx::sym::scalar;
using migraphx::sym::scalar_invoke;
using migraphx::sym::scalar_invoke_common;
using migraphx::sym::simplify;
using migraphx::sym::sin;
using migraphx::sym::sqrt;
using migraphx::sym::strict_less;
using migraphx::sym::tan;
using migraphx::sym::to_string;
using migraphx::sym::var;

// ---- scalar implicit conversion tests ----

TEST_CASE(scalar_from_int)
{
    EXPECT(scalar(42) == scalar{int64_t{42}});
    EXPECT(scalar(-7) == scalar{int64_t{-7}});
    EXPECT(scalar(0) == scalar{int64_t{0}});
}

TEST_CASE(scalar_from_int64)
{
    EXPECT(scalar(int64_t{100}) == scalar{int64_t{100}});
    EXPECT(scalar(std::numeric_limits<int64_t>::max()) ==
           scalar{std::numeric_limits<int64_t>::max()});
    EXPECT(scalar(std::numeric_limits<int64_t>::min()) ==
           scalar{std::numeric_limits<int64_t>::min()});
}

TEST_CASE(scalar_from_unsigned)
{
    EXPECT(scalar(0u) == scalar{int64_t{0}});
    EXPECT(scalar(42u) == scalar{int64_t{42}});
}

TEST_CASE(scalar_from_size_t)
{
    EXPECT(scalar(std::size_t{0}) == scalar{int64_t{0}});
    EXPECT(scalar(std::size_t{100}) == scalar{int64_t{100}});
}

TEST_CASE(scalar_from_unsigned_clips_max)
{
    auto max_int64 = std::numeric_limits<int64_t>::max();
    EXPECT(scalar(uint64_t(max_int64)) == scalar{max_int64});
    EXPECT(scalar(std::numeric_limits<uint64_t>::max()) == scalar{max_int64});
    EXPECT(scalar(uint64_t(max_int64) + 1) == scalar{max_int64});
}

TEST_CASE(scalar_from_double)
{
    EXPECT(scalar(3.14) == scalar{3.14});
    EXPECT(scalar(0.0) == scalar{0.0});
    EXPECT(scalar(-2.5) == scalar{-2.5});
}

TEST_CASE(scalar_from_float) { EXPECT(scalar(1.0f) == scalar{double{1.0f}}); }

// ---- scalar_invoke / scalar_invoke_common tests ----

TEST_CASE(scalar_invoke_unary_int)
{
    auto r = scalar_invoke([](auto x) { return x * 2; }, scalar{int64_t{5}});
    EXPECT(r == scalar{int64_t{10}});
}

TEST_CASE(scalar_invoke_unary_double)
{
    auto r = scalar_invoke([](auto x) { return x + 1; }, scalar{2.5});
    EXPECT(r == scalar{3.5});
}

TEST_CASE(scalar_invoke_binary_all_int)
{
    // Both alternatives are int64_t, so integer division applies: 7 / 2 == 3.
    auto r =
        scalar_invoke([](auto a, auto b) { return a / b; }, scalar{int64_t{7}}, scalar{int64_t{2}});
    EXPECT(r == scalar{int64_t{3}});
}

TEST_CASE(scalar_invoke_binary_mixed)
{
    // scalar_invoke passes each alternative as its held type, so int64_t / double
    // yields a double: 7 / 2.0 == 3.5.
    auto r = scalar_invoke([](auto a, auto b) { return a / b; }, scalar{int64_t{7}}, scalar{2.0});
    EXPECT(r == scalar{3.5});
}

TEST_CASE(scalar_invoke_no_promotion)
{
    // The visitor sees the actual held alternatives with no common-type promotion,
    // so a mixed pair is not (double, double).
    auto both_double = [](auto a, auto b) -> int64_t {
        return (std::is_same<decltype(a), double>{} and std::is_same<decltype(b), double>{}) ? 1
                                                                                             : 0;
    };
    EXPECT(scalar_invoke(both_double, scalar{int64_t{1}}, scalar{2.0}) == scalar{int64_t{0}});
    EXPECT(scalar_invoke(both_double, scalar{1.0}, scalar{2.0}) == scalar{int64_t{1}});
}

TEST_CASE(scalar_invoke_common_all_int)
{
    // All-int path keeps integer semantics: 7 / 2 == 3.
    auto r = scalar_invoke_common(
        [](auto a, auto b) { return a / b; }, scalar{int64_t{7}}, scalar{int64_t{2}});
    EXPECT(r == scalar{int64_t{3}});
}

TEST_CASE(scalar_invoke_common_mixed_promotes)
{
    // A non-int operand promotes every argument to double: 7 / 2.0 == 3.5.
    auto r =
        scalar_invoke_common([](auto a, auto b) { return a / b; }, scalar{int64_t{7}}, scalar{2.0});
    EXPECT(r == scalar{3.5});
}

TEST_CASE(scalar_invoke_common_all_double)
{
    auto r = scalar_invoke_common([](auto a, auto b) { return a + b; }, scalar{1.5}, scalar{2.5});
    EXPECT(r == scalar{4.0});
}

TEST_CASE(scalar_invoke_common_promotion)
{
    // Unlike scalar_invoke, a mixed pair is promoted so both args become double.
    auto both_double = [](auto a, auto b) -> int64_t {
        return (std::is_same<decltype(a), double>{} and std::is_same<decltype(b), double>{}) ? 1
                                                                                             : 0;
    };
    EXPECT(scalar_invoke_common(both_double, scalar{int64_t{1}}, scalar{2.0}) ==
           scalar{int64_t{1}});
    EXPECT(scalar_invoke_common(both_double, scalar{int64_t{1}}, scalar{int64_t{2}}) ==
           scalar{int64_t{0}});
}

TEST_CASE(scalar_invoke_common_explicit_bool)
{
    // The explicit-return overload returns R directly (here bool), as used by
    // literal equality.
    auto less = [](auto a, auto b) { return a < b; };
    auto r    = scalar_invoke_common<bool>(less, scalar{int64_t{2}}, scalar{int64_t{5}});
    static_assert(std::is_same<decltype(r), bool>{}, "explicit R overload returns R");
    EXPECT(r);
    EXPECT(not scalar_invoke_common<bool>(less, scalar{int64_t{5}}, scalar{int64_t{2}}));
}

TEST_CASE(scalar_invoke_common_explicit_bool_mixed)
{
    // Mixed args are promoted before the comparison: 2.0 < 1.5 is false.
    auto less = [](auto a, auto b) { return a < b; };
    EXPECT(not scalar_invoke_common<bool>(less, scalar{int64_t{2}}, scalar{1.5}));
}

TEST_CASE(scalar_invoke_common_explicit_double)
{
    // The explicit-return overload forces a double result even for all-int args.
    auto r = scalar_invoke_common<double>(
        [](auto a, auto b) { return a + b; }, scalar{int64_t{3}}, scalar{int64_t{4}});
    static_assert(std::is_same<decltype(r), double>{}, "explicit R overload returns R");
    EXPECT(scalar{r} == scalar{7.0});
}

// ---- Value evaluation tests ----

TEST_CASE(literal_zero) { EXPECT(lit(0) == lit(0.0)); }

TEST_CASE(literal_int_eval)
{
    auto e      = lit(42);
    auto result = e.eval({});
    EXPECT(result == scalar{int64_t{42}});
}

TEST_CASE(literal_double_eval)
{
    auto e      = lit(3.14);
    auto result = e.eval({});
    EXPECT(result == scalar{3.14});
}

TEST_CASE(variable_eval)
{
    auto e      = var("x");
    auto result = e.eval({{var("x"), int64_t{10}}});
    EXPECT(result == scalar{int64_t{10}});
}

TEST_CASE(add_int_eval)
{
    auto e      = lit(3) + lit(4);
    auto result = e.eval({});
    EXPECT(result == scalar{int64_t{7}});
}

TEST_CASE(add_mixed_eval)
{
    auto e      = lit(3) + lit(1.5);
    auto result = e.eval({});
    EXPECT(result == scalar{4.5});
}

TEST_CASE(sub_eval)
{
    auto e      = lit(10) - lit(3);
    auto result = e.eval({});
    EXPECT(result == scalar{int64_t{7}});
}

TEST_CASE(mul_eval)
{
    auto e      = lit(6) * lit(7);
    auto result = e.eval({});
    EXPECT(result == scalar{int64_t{42}});
}

TEST_CASE(div_double_eval)
{
    auto e      = lit(10.0) / lit(4.0);
    auto result = e.eval({});
    EXPECT(result == scalar{2.5});
}

TEST_CASE(mod_int_eval)
{
    auto e      = lit(10) % lit(3);
    auto result = e.eval({});
    EXPECT(result == scalar{int64_t{1}});
}

TEST_CASE(mod_double_eval)
{
    auto e      = lit(10.5) % lit(3.0);
    auto result = e.eval({});
    EXPECT(result == scalar{std::fmod(10.5, 3.0)});
}

TEST_CASE(mod_variable_eval)
{
    auto e      = var("x") % lit(3);
    auto result = e.eval({{var("x"), int64_t{10}}});
    EXPECT(result == scalar{int64_t{1}});
}

TEST_CASE(neg_eval)
{
    auto e      = -lit(5);
    auto result = e.eval({});
    EXPECT(result == scalar{int64_t{-5}});
}

TEST_CASE(compound_expr_eval)
{
    auto x      = var("x");
    auto e      = (x + lit(3)) * lit(2);
    auto result = e.eval({{var("x"), int64_t{5}}});
    EXPECT(result == scalar{int64_t{16}});
}

TEST_CASE(multi_variable_eval)
{
    auto x = var("x");
    auto y = var("y");
    auto e = x * y + lit(1);

    auto result = e.eval({{var("x"), int64_t{3}}, {var("y"), int64_t{4}}});
    EXPECT(result == scalar{int64_t{13}});
}

TEST_CASE(sqrt_eval)
{
    auto e      = sqrt(lit(4.0));
    auto result = e.eval({});
    EXPECT(result == scalar{2.0});
}

TEST_CASE(sqrt_int_eval)
{
    auto e      = sqrt(lit(9));
    auto result = e.eval({});
    EXPECT(result == scalar{3.0});
}

TEST_CASE(nested_sqrt_eval)
{
    auto e      = sqrt(lit(16.0)) + lit(1.0);
    auto result = e.eval({});
    EXPECT(result == scalar{5.0});
}

TEST_CASE(arg_int_literal)
{
    auto x      = var("x");
    auto e      = call("+", [](auto a, auto b) { return a + b; })(x, 3);
    auto result = e.eval({{var("x"), int64_t{5}}});
    EXPECT(result == scalar{int64_t{8}});
}

TEST_CASE(arg_double_literal)
{
    auto x      = var("x");
    auto e      = call("*", [](auto a, auto b) { return a * b; })(x, 2.0);
    auto result = e.eval({{var("x"), 3.0}});
    EXPECT(result == scalar{6.0});
}

TEST_CASE(shared_subexpr)
{
    auto x      = var("x");
    auto sub    = x + lit(1);
    auto e      = sub * sub;
    auto result = e.eval({{var("x"), int64_t{4}}});
    EXPECT(result == scalar{int64_t{25}});
}

// ---- Interval evaluation tests ----

TEST_CASE(literal_interval)
{
    auto e      = lit(5);
    auto result = e.eval_interval({});
    EXPECT(result == interval{int64_t{5}, int64_t{5}});
}

TEST_CASE(literal_double_interval)
{
    auto e      = lit(2.5);
    auto result = e.eval_interval({});
    EXPECT(result == interval{2.5, 2.5});
}

TEST_CASE(variable_interval)
{
    auto x      = var("x");
    auto result = x.eval_interval({{var("x"), interval{int64_t{1}, int64_t{10}}}});
    EXPECT(result == (interval{int64_t{1}, int64_t{10}}));
}

TEST_CASE(add_interval)
{
    auto x = var("x");
    auto y = var("y");
    auto e = x + y;
    // [1,3] + [2,4] = [3,7]
    auto result = e.eval_interval({{var("x"), interval{int64_t{1}, int64_t{3}}},
                                   {var("y"), interval{int64_t{2}, int64_t{4}}}});
    EXPECT(result == (interval{int64_t{3}, int64_t{7}}));
}

TEST_CASE(sub_interval)
{
    auto x = var("x");
    auto y = var("y");
    auto e = x - y;
    // [5,10] - [1,3] = [5-3, 10-1] = [2, 9]
    auto result = e.eval_interval({{var("x"), interval{int64_t{5}, int64_t{10}}},
                                   {var("y"), interval{int64_t{1}, int64_t{3}}}});
    EXPECT(result == (interval{int64_t{2}, int64_t{9}}));
}

TEST_CASE(mul_interval_positive)
{
    auto x = var("x");
    auto y = var("y");
    auto e = x * y;
    // [2,3] * [4,5]: products = {8,10,12,15}, min=8, max=15
    auto result = e.eval_interval({{var("x"), interval{int64_t{2}, int64_t{3}}},
                                   {var("y"), interval{int64_t{4}, int64_t{5}}}});
    EXPECT(result == (interval{int64_t{8}, int64_t{15}}));
}

TEST_CASE(mul_interval_mixed_sign)
{
    auto x = var("x");
    auto y = var("y");
    auto e = x * y;
    // [-2,3] * [1,4]: products = {-2,-8,3,12}, min=-8, max=12
    auto result = e.eval_interval({{var("x"), interval{int64_t{-2}, int64_t{3}}},
                                   {var("y"), interval{int64_t{1}, int64_t{4}}}});
    EXPECT(result == (interval{int64_t{-8}, int64_t{12}}));
}

TEST_CASE(mod_interval)
{
    auto x = var("x");
    auto e = x % lit(3);
    // Loose conservative bound: [7,10] % 3 -> [-3, 3]
    auto result = e.eval_interval({{var("x"), interval{int64_t{7}, int64_t{10}}}});
    EXPECT(result == (interval{int64_t{-3}, int64_t{3}}));
}

TEST_CASE(mod_interval_range)
{
    auto x = var("x");
    auto e = x % lit(5);
    // Loose conservative bound: [3,8] % 5 -> [-5, 5]
    auto result = e.eval_interval({{var("x"), interval{int64_t{3}, int64_t{8}}}});
    EXPECT(result == (interval{int64_t{-5}, int64_t{5}}));
}

TEST_CASE(neg_interval)
{
    auto x = var("x");
    auto e = -x;
    // -[3,7] = [-7,-3]
    auto result = e.eval_interval({{var("x"), interval{int64_t{3}, int64_t{7}}}});
    EXPECT(result == (interval{int64_t{-7}, int64_t{-3}}));
}

TEST_CASE(compound_interval)
{
    auto x = var("x");
    auto e = (x + lit(3)) * lit(2);
    // x in [1,5], x+3 in [4,8], *2 in [8,16]
    auto result = e.eval_interval({{var("x"), interval{int64_t{1}, int64_t{5}}}});
    EXPECT(result == (interval{int64_t{8}, int64_t{16}}));
}

TEST_CASE(sqrt_interval)
{
    auto e      = sqrt(var("x"));
    auto result = e.eval_interval({{var("x"), interval{4.0, 9.0}}});
    EXPECT(result == (interval{2.0, 3.0}));
}

TEST_CASE(sqrt_interval_negative_min_is_nan)
{
    // A negative lower endpoint is out of sqrt's domain -> NaN interval.
    auto result = sqrt(interval{-1.0, 4.0});
    EXPECT(std::isnan(migraphx::sym::to<double>(result.min)));
    EXPECT(std::isnan(migraphx::sym::to<double>(result.max)));
}

TEST_CASE(sqrt_interval_fully_negative_is_nan)
{
    auto result = sqrt(interval{int64_t{-9}, int64_t{-4}});
    EXPECT(std::isnan(migraphx::sym::to<double>(result.min)));
    EXPECT(std::isnan(migraphx::sym::to<double>(result.max)));
}

TEST_CASE(sqrt_interval_zero_min_ok)
{
    // Zero is in domain; result must be a real interval, not NaN.
    auto result = sqrt(interval{0.0, 9.0});
    EXPECT(result == (interval{0.0, 3.0}));
}

TEST_CASE(log_interval_negative_min_is_nan)
{
    auto result = log(interval{-1.0, 4.0});
    EXPECT(std::isnan(migraphx::sym::to<double>(result.min)));
    EXPECT(std::isnan(migraphx::sym::to<double>(result.max)));
}

TEST_CASE(log_interval_zero_min_is_nan)
{
    // log is undefined at 0 (-> -inf), so a zero endpoint is out of domain.
    auto result = log(interval{0.0, 4.0});
    EXPECT(std::isnan(migraphx::sym::to<double>(result.min)));
    EXPECT(std::isnan(migraphx::sym::to<double>(result.max)));
}

TEST_CASE(log_interval_positive_ok)
{
    auto result = log(interval{1.0, 1.0});
    EXPECT(result == (interval{0.0, 0.0}));
}

TEST_CASE(variable_constraint_interval)
{
    auto x      = var("x", interval{int64_t{0}, int64_t{100}});
    auto result = x.eval_interval({});
    EXPECT(result == (interval{int64_t{0}, int64_t{100}}));
}

TEST_CASE(constraint_overridden_by_map)
{
    auto x      = var("x", interval{int64_t{0}, int64_t{100}});
    auto result = x.eval_interval({{x, interval{int64_t{5}, int64_t{10}}}});
    EXPECT(result == (interval{int64_t{5}, int64_t{10}}));
}

// ---- Interval comparison tests ----

TEST_CASE(interval_less_true)
{
    // [1,3] < [5,7] → true (a.max < b.min)
    interval a{int64_t{1}, int64_t{3}};
    interval b{int64_t{5}, int64_t{7}};
    EXPECT(a < b);
}

TEST_CASE(interval_less_false)
{
    // [5,7] < [1,3] → false
    interval a{int64_t{5}, int64_t{7}};
    interval b{int64_t{1}, int64_t{3}};
    EXPECT(not(a < b));
}

TEST_CASE(interval_less_overlapping)
{
    // [1,5] < [3,7] → false (not all values satisfy)
    interval a{int64_t{1}, int64_t{5}};
    interval b{int64_t{3}, int64_t{7}};
    EXPECT(not(a < b));
}

TEST_CASE(interval_less_equal_endpoint)
{
    // [1,5] < [5,10] → false (a.max == b.min, not strictly less)
    interval a{int64_t{1}, int64_t{5}};
    interval b{int64_t{5}, int64_t{10}};
    EXPECT(not(a < b));
}

TEST_CASE(interval_leq_true)
{
    // [1,3] <= [3,5] → true (a.max <= b.min)
    interval a{int64_t{1}, int64_t{3}};
    interval b{int64_t{3}, int64_t{5}};
    EXPECT(a <= b);
}

TEST_CASE(interval_leq_false)
{
    // [5,7] <= [1,3] → false
    interval a{int64_t{5}, int64_t{7}};
    interval b{int64_t{1}, int64_t{3}};
    EXPECT(not(a <= b));
}

TEST_CASE(interval_leq_overlapping)
{
    // [1,5] <= [3,4] → false (not all values satisfy)
    interval a{int64_t{1}, int64_t{5}};
    interval b{int64_t{3}, int64_t{4}};
    EXPECT(not(a <= b));
}

TEST_CASE(interval_greater_true)
{
    // [5,7] > [1,3] → true (a.min > b.max)
    interval a{int64_t{5}, int64_t{7}};
    interval b{int64_t{1}, int64_t{3}};
    EXPECT(a > b);
}

TEST_CASE(interval_greater_false)
{
    // [1,3] > [5,7] → false
    interval a{int64_t{1}, int64_t{3}};
    interval b{int64_t{5}, int64_t{7}};
    EXPECT(not(a > b));
}

TEST_CASE(interval_geq_true)
{
    // [3,5] >= [1,3] → true (a.min >= b.max)
    interval a{int64_t{3}, int64_t{5}};
    interval b{int64_t{1}, int64_t{3}};
    EXPECT(a >= b);
}

TEST_CASE(interval_geq_false)
{
    // [1,3] >= [5,7] → false
    interval a{int64_t{1}, int64_t{3}};
    interval b{int64_t{5}, int64_t{7}};
    EXPECT(not(a >= b));
}

TEST_CASE(interval_geq_overlapping)
{
    // [1,5] >= [3,7] → false (not all values satisfy)
    interval a{int64_t{1}, int64_t{5}};
    interval b{int64_t{3}, int64_t{7}};
    EXPECT(not(a >= b));
}

// ---- Interval compound assignment tests ----

TEST_CASE(interval_plus_assign)
{
    // [1,3] += [2,4] = [3,7]
    interval a{int64_t{1}, int64_t{3}};
    a += interval{int64_t{2}, int64_t{4}};
    EXPECT(a == (interval{int64_t{3}, int64_t{7}}));
}

TEST_CASE(interval_minus_assign)
{
    // [5,10] -= [1,3] = [2,9]
    interval a{int64_t{5}, int64_t{10}};
    a -= interval{int64_t{1}, int64_t{3}};
    EXPECT(a == (interval{int64_t{2}, int64_t{9}}));
}

TEST_CASE(interval_times_assign)
{
    // [2,3] *= [4,5] = [8,15]
    interval a{int64_t{2}, int64_t{3}};
    a *= interval{int64_t{4}, int64_t{5}};
    EXPECT(a == (interval{int64_t{8}, int64_t{15}}));
}

TEST_CASE(interval_div_assign)
{
    // [2.0,10.0] /= [1.0,5.0] = [0.4,10.0]
    interval a{2.0, 10.0};
    a /= interval{1.0, 5.0};
    EXPECT(a == (interval{0.4, 10.0}));
}

TEST_CASE(interval_div_divisor_strictly_crosses_zero)
{
    // [1, 5] / [-2, 4] -> (-inf, +inf)
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto r               = interval{int64_t{1}, int64_t{5}} / interval{int64_t{-2}, int64_t{4}};
    EXPECT(r == (interval{-inf, inf}));
}

TEST_CASE(interval_div_num_crosses_and_divisor_crosses)
{
    // [-5, 5] / [-2, 4] -> (-inf, +inf)
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto r               = interval{int64_t{-5}, int64_t{5}} / interval{int64_t{-2}, int64_t{4}};
    EXPECT(r == (interval{-inf, inf}));
}

TEST_CASE(interval_div_positive_by_nonneg_divisor)
{
    // [2, 10] / [0, 5] -> [2/5, +inf) = [0.4, +inf)
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto r               = interval{int64_t{2}, int64_t{10}} / interval{int64_t{0}, int64_t{5}};
    EXPECT(r == (interval{0.4, inf}));
}

TEST_CASE(interval_div_negative_by_nonneg_divisor)
{
    // [-10, -2] / [0, 5] -> (-inf, -2/5] = (-inf, -0.4]
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto r               = interval{int64_t{-10}, int64_t{-2}} / interval{int64_t{0}, int64_t{5}};
    EXPECT(r == (interval{-inf, -0.4}));
}

TEST_CASE(interval_div_positive_by_nonpos_divisor)
{
    // [2, 10] / [-5, 0] -> (-inf, 2/-5] = (-inf, -0.4]
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto r               = interval{int64_t{2}, int64_t{10}} / interval{int64_t{-5}, int64_t{0}};
    EXPECT(r == (interval{-inf, -0.4}));
}

TEST_CASE(interval_div_negative_by_nonpos_divisor)
{
    // [-10, -2] / [-5, 0] -> [-2/-5, +inf) = [0.4, +inf)
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto r               = interval{int64_t{-10}, int64_t{-2}} / interval{int64_t{-5}, int64_t{0}};
    EXPECT(r == (interval{0.4, inf}));
}

TEST_CASE(interval_div_num_crosses_by_nonneg_divisor)
{
    // [-5, 5] / [0, 5] -> (-inf, +inf) since numerator spans zero too
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto r               = interval{int64_t{-5}, int64_t{5}} / interval{int64_t{0}, int64_t{5}};
    EXPECT(r == (interval{-inf, inf}));
}

TEST_CASE(interval_div_num_crosses_by_nonpos_divisor)
{
    // [-5, 5] / [-5, 0] -> (-inf, +inf)
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto r               = interval{int64_t{-5}, int64_t{5}} / interval{int64_t{-5}, int64_t{0}};
    EXPECT(r == (interval{-inf, inf}));
}

TEST_CASE(interval_div_by_zero_point_throws)
{
    // [1, 5] / [0, 0] -> throw
    test::throws(
        [] { (void)(interval{int64_t{1}, int64_t{5}} / interval{int64_t{0}, int64_t{0}}); });
}

TEST_CASE(interval_div_positive_no_zero_cross)
{
    // Regression: [2, 4] / [1, 2] -> [1, 4] (normal 4-corner path)
    auto r = interval{int64_t{2}, int64_t{4}} / interval{int64_t{1}, int64_t{2}};
    EXPECT(r == (interval{int64_t{1}, int64_t{4}}));
}

TEST_CASE(interval_div_negative_divisor_no_zero_cross)
{
    // [2, 4] / [-2, -1] -> [-4, -1] (normal 4-corner path)
    auto r = interval{int64_t{2}, int64_t{4}} / interval{int64_t{-2}, int64_t{-1}};
    EXPECT(r == (interval{int64_t{-4}, int64_t{-1}}));
}

TEST_CASE(interval_mod_assign)
{
    // Loose conservative bound: |a%b| < max(|b|), so [7,10] % [3,3] -> [-3, 3]
    interval a{int64_t{7}, int64_t{10}};
    a %= interval{int64_t{3}, int64_t{3}};
    EXPECT(a == (interval{int64_t{-3}, int64_t{3}}));
}

TEST_CASE(interval_mod_positive_divisor)
{
    // [5, 100] % [2, 7] -> [-7, 7]
    auto r = interval{int64_t{5}, int64_t{100}} % interval{int64_t{2}, int64_t{7}};
    EXPECT(r == (interval{int64_t{-7}, int64_t{7}}));
}

TEST_CASE(interval_mod_negative_divisor)
{
    // [5, 100] % [-7, -2] -> [-7, 7]
    auto r = interval{int64_t{5}, int64_t{100}} % interval{int64_t{-7}, int64_t{-2}};
    EXPECT(r == (interval{int64_t{-7}, int64_t{7}}));
}

TEST_CASE(interval_mod_divisor_crosses_zero)
{
    // [1, 5] % [-2, 4] -> [-4, 4] (max_abs = 4)
    auto r = interval{int64_t{1}, int64_t{5}} % interval{int64_t{-2}, int64_t{4}};
    EXPECT(r == (interval{int64_t{-4}, int64_t{4}}));
}

TEST_CASE(interval_mod_divisor_zero_at_low)
{
    // [1, 5] % [0, 3] -> [-3, 3]
    auto r = interval{int64_t{1}, int64_t{5}} % interval{int64_t{0}, int64_t{3}};
    EXPECT(r == (interval{int64_t{-3}, int64_t{3}}));
}

TEST_CASE(interval_mod_divisor_zero_at_high)
{
    // [1, 5] % [-3, 0] -> [-3, 3]
    auto r = interval{int64_t{1}, int64_t{5}} % interval{int64_t{-3}, int64_t{0}};
    EXPECT(r == (interval{int64_t{-3}, int64_t{3}}));
}

TEST_CASE(interval_mod_float_divisor)
{
    // [1.0, 5.0] % [2.0, 2.5] -> [-2.5, 2.5]
    auto r = interval{1.0, 5.0} % interval{2.0, 2.5};
    EXPECT(r == (interval{-2.5, 2.5}));
}

TEST_CASE(interval_mod_by_zero_point_throws)
{
    test::throws(
        [] { (void)(interval{int64_t{1}, int64_t{5}} % interval{int64_t{0}, int64_t{0}}); });
}

TEST_CASE(interval_compound_assign_no_alias)
{
    interval a{int64_t{1}, int64_t{3}};
    interval b = a;
    a += interval{int64_t{10}, int64_t{10}};
    // b unchanged
    EXPECT(b == (interval{int64_t{1}, int64_t{3}}));
    EXPECT(a == (interval{int64_t{11}, int64_t{13}}));
}

// ---- Expr structural equality tests ----

TEST_CASE(expr_equal_literals)
{
    EXPECT(lit(42) == lit(42));
    EXPECT(lit(3.14) == lit(3.14));
    EXPECT(lit(1) == lit(1.0));
}

TEST_CASE(expr_different_literals) { EXPECT(lit(1) != lit(2)); }

TEST_CASE(expr_equal_variables) { EXPECT(var("x") == var("x")); }

TEST_CASE(expr_different_variables) { EXPECT(var("x") != var("y")); }

TEST_CASE(expr_variable_constraint_equality)
{
    auto c = interval{int64_t{0}, int64_t{10}};
    EXPECT(var("x", c) == var("x", c));
    // Differing metadata makes them unequal, but they are the same symbol.
    EXPECT(var("x") != var("x", c));
    EXPECT(migraphx::sym::same_symbol(var("x"), var("x", c)));
}

TEST_CASE(find_variables_collects_distinct)
{
    auto x    = var("x");
    auto y    = var("y");
    auto pair = call("find_variables_collects_distinct", [](auto a, auto b) { return a + b; });
    auto vars = migraphx::sym::find_variables(pair(x, pair(y, x)));
    EXPECT(vars == std::unordered_set<expr>{x, y});
}

TEST_CASE(find_variables_constant_is_empty)
{
    EXPECT(migraphx::sym::find_variables(lit(5)).empty());
    EXPECT(migraphx::sym::find_variables(lit(2) + lit(3)).empty());
    EXPECT(migraphx::sym::find_variables(expr{}).empty());
}

TEST_CASE(find_variables_strips_metadata)
{
    auto c    = interval{int64_t{1}, int64_t{16}};
    auto pair = call("find_variables_strips_metadata", [](auto a, auto b) { return a + b; });
    auto vars = migraphx::sym::find_variables(pair(var("x", c), var("x")));
    EXPECT(vars == std::unordered_set<expr>{var("x")});
}

TEST_CASE(find_variables_shared_subexpression)
{
    auto pair = call("find_variables_shared_subexpression", [](auto a, auto b) { return a + b; });
    auto e    = pair(var("x"), lit(1));
    for(int i = 0; i < 20; ++i)
        e = pair(e, e);
    EXPECT(migraphx::sym::find_variables(e) == std::unordered_set<expr>{var("x")});
}

TEST_CASE(expr_equal_compound)
{
    auto x = var("x");
    EXPECT(x + lit(1) == x + lit(1));
    EXPECT(x * lit(2) == x * lit(2));
}

TEST_CASE(expr_different_compound)
{
    auto x = var("x");
    EXPECT(x + lit(1) != x + lit(2));
    EXPECT(x + lit(1) != x * lit(1));
}

TEST_CASE(expr_shared_subexpr_identity)
{
    auto x   = var("x");
    auto sub = x + lit(1);
    EXPECT(sub == sub);
}

TEST_CASE(expr_default_constructed_equal)
{
    expr a;
    expr b;
    EXPECT(a == b);
}

TEST_CASE(expr_default_not_equal_to_lit)
{
    expr a;
    EXPECT(a != lit(0));
}

// ---- empty tests ----

TEST_CASE(empty_default)
{
    expr e;
    EXPECT(e.empty());
}

TEST_CASE(empty_literal)
{
    auto e = lit(42);
    EXPECT(not e.empty());
}

TEST_CASE(empty_variable)
{
    auto e = var("x");
    EXPECT(not e.empty());
}

TEST_CASE(empty_compound)
{
    auto e = var("x") + lit(1);
    EXPECT(not e.empty());
}

// ---- hash tests ----

TEST_CASE(hash_equal_exprs)
{
    auto a = var("x") + lit(1);
    auto b = var("x") + lit(1);
    EXPECT(a.hash() == b.hash());
}

TEST_CASE(hash_different_exprs)
{
    auto a = var("x") + lit(1);
    auto b = var("x") + lit(2);
    EXPECT(a.hash() != b.hash());
}

TEST_CASE(hash_default_expr)
{
    expr e;
    EXPECT(e.hash() == 0);
}

TEST_CASE(hash_literal)
{
    auto a = lit(42);
    auto b = lit(42);
    EXPECT(a.hash() == b.hash());
}

TEST_CASE(hash_literal_same_value)
{
    auto a = lit(42);
    auto b = lit(42.0);
    EXPECT(a == b);
    EXPECT(a.hash() == b.hash());
}

TEST_CASE(hash_different_literals) { EXPECT(lit(1).hash() != lit(2).hash()); }

TEST_CASE(hash_different_variables) { EXPECT(var("x").hash() != var("y").hash()); }

TEST_CASE(hash_unordered_map_key)
{
    std::unordered_map<expr, int> m;
    auto x = var("x");
    auto y = var("y");
    m[x]   = 10;
    m[y]   = 20;
    EXPECT(m.at(x) == 10);
    EXPECT(m.at(y) == 20);
}

// ---- eval_uint tests ----

TEST_CASE(eval_uint_literal)
{
    auto e = lit(42);
    EXPECT(e.eval_uint({}) == 42);
}

TEST_CASE(eval_uint_compound)
{
    auto e = lit(3) + lit(4);
    EXPECT(e.eval_uint({}) == 7);
}

TEST_CASE(eval_uint_symbol_map)
{
    auto x = var("x");
    EXPECT(x.eval_uint({{x, 10}}) == 10);
}

TEST_CASE(eval_uint_symbol_map_compound)
{
    auto x = var("x");
    auto e = x + lit(5);
    EXPECT(e.eval_uint({{e, 42}}) == 42);
}

TEST_CASE(eval_uint_symbol_map_scaled)
{
    auto x = var("x");
    auto e = x * lit(2);
    // Map x to 7, so x*2 = 14
    EXPECT(e.eval_uint({{x, 7}}) == 14);
}

// ---- subs tests ----

TEST_CASE(subs_variable)
{
    auto x = var("x");
    auto e = x.subs({{x, lit(42)}});
    EXPECT(e == lit(42));
}

TEST_CASE(subs_compound)
{
    auto x = var("x");
    auto e = (x + lit(1)).subs({{x, lit(5)}});
    EXPECT(e.eval({}) == scalar{int64_t{6}});
}

TEST_CASE(subs_no_match)
{
    auto x = var("x");
    auto y = var("y");
    auto e = x.subs({{y, lit(5)}});
    EXPECT(e == x);
}

TEST_CASE(subs_nested)
{
    auto x = var("x");
    auto y = var("y");
    auto e = (x + y).subs({{x, lit(3)}, {y, lit(4)}});
    EXPECT(e.eval({}) == scalar{int64_t{7}});
}

TEST_CASE(subs_subexpr)
{
    auto x      = var("x");
    auto sub    = x + lit(1);
    auto e      = sin(sub);
    auto result = e.subs({{sub, lit(0)}});
    // sin(0) = 0.0
    EXPECT(result.eval({}) == scalar{0.0});
}

TEST_CASE(subs_literal_unchanged)
{
    auto e = lit(42).subs({{var("x"), lit(5)}});
    EXPECT(e == lit(42));
}

TEST_CASE(subs_empty_map)
{
    auto x = var("x");
    auto e = x.subs({});
    EXPECT(e == x);
}

TEST_CASE(subs_default_expr)
{
    expr e;
    auto result = e.subs({{var("x"), lit(1)}});
    EXPECT(result.empty());
}

// ---- Compound assignment tests ----

TEST_CASE(plus_assign_eval)
{
    auto e = lit(3);
    e += lit(4);
    EXPECT(e.eval({}) == scalar{int64_t{7}});
}

TEST_CASE(minus_assign_eval)
{
    auto e = lit(10);
    e -= lit(3);
    EXPECT(e.eval({}) == scalar{int64_t{7}});
}

TEST_CASE(times_assign_eval)
{
    auto e = lit(6);
    e *= lit(7);
    EXPECT(e.eval({}) == scalar{int64_t{42}});
}

TEST_CASE(div_assign_eval)
{
    auto e = lit(10.0);
    e /= lit(4.0);
    EXPECT(e.eval({}) == scalar{2.5});
}

TEST_CASE(plus_assign_variable)
{
    auto e = var("x");
    e += lit(5);
    EXPECT(e.eval({{var("x"), int64_t{3}}}) == scalar{int64_t{8}});
}

TEST_CASE(compound_assign_chain)
{
    auto e = var("x");
    e += lit(1);
    e *= lit(2);
    // (x + 1) * 2 with x=4 → 10
    EXPECT(e.eval({{var("x"), int64_t{4}}}) == scalar{int64_t{10}});
}

TEST_CASE(plus_assign_cow)
{
    auto a = lit(3);
    auto b = a;
    EXPECT(a == b);
    b += lit(1);
    // b is now (3 + 1), a is still 3
    EXPECT(a != b);
    EXPECT(a.eval({}) == scalar{int64_t{3}});
    EXPECT(b.eval({}) == scalar{int64_t{4}});
}

TEST_CASE(times_assign_cow)
{
    auto x = var("x");
    auto a = x + lit(1);
    auto b = a;
    EXPECT(a == b);
    b *= lit(2);
    // b is now (x+1)*2, a is still x+1
    EXPECT(a != b);
    EXPECT(a.eval({{var("x"), int64_t{5}}}) == scalar{int64_t{6}});
    EXPECT(b.eval({{var("x"), int64_t{5}}}) == scalar{int64_t{12}});
}

TEST_CASE(compound_assign_cow_shared)
{
    auto x   = var("x");
    auto sub = x + lit(1);
    auto a   = sub;
    auto b   = sub;
    a += lit(10);
    b *= lit(10);
    // a = (x+1)+10, b = (x+1)*10
    EXPECT(a != b);
    EXPECT(a.eval({{var("x"), int64_t{2}}}) == scalar{int64_t{13}});
    EXPECT(b.eval({{var("x"), int64_t{2}}}) == scalar{int64_t{30}});
    // original sub unchanged
    EXPECT(sub.eval({{var("x"), int64_t{2}}}) == scalar{int64_t{3}});
}

// ---- Non-expr operator tests (int64_t / double mixed with expr) ----

TEST_CASE(add_expr_int64)
{
    auto e = var("x") + int64_t{5};
    EXPECT(e.eval({{var("x"), int64_t{3}}}) == scalar{int64_t{8}});
}

TEST_CASE(add_int64_expr)
{
    auto e = int64_t{5} + var("x");
    EXPECT(e.eval({{var("x"), int64_t{3}}}) == scalar{int64_t{8}});
}

TEST_CASE(add_expr_double)
{
    auto e = var("x") + 1.5;
    EXPECT(e.eval({{var("x"), int64_t{2}}}) == scalar{3.5});
}

TEST_CASE(add_double_expr)
{
    auto e = 1.5 + var("x");
    EXPECT(e.eval({{var("x"), int64_t{2}}}) == scalar{3.5});
}

TEST_CASE(sub_expr_int64)
{
    auto e = var("x") - int64_t{3};
    EXPECT(e.eval({{var("x"), int64_t{10}}}) == scalar{int64_t{7}});
}

TEST_CASE(sub_int64_expr)
{
    auto e = int64_t{10} - var("x");
    EXPECT(e.eval({{var("x"), int64_t{3}}}) == scalar{int64_t{7}});
}

TEST_CASE(sub_expr_double)
{
    auto e = var("x") - 0.5;
    EXPECT(e.eval({{var("x"), 2.0}}) == scalar{1.5});
}

TEST_CASE(sub_double_expr)
{
    auto e = 10.0 - var("x");
    EXPECT(e.eval({{var("x"), 3.0}}) == scalar{7.0});
}

TEST_CASE(mul_expr_int64)
{
    auto e = var("x") * int64_t{6};
    EXPECT(e.eval({{var("x"), int64_t{7}}}) == scalar{int64_t{42}});
}

TEST_CASE(mul_int64_expr)
{
    auto e = int64_t{6} * var("x");
    EXPECT(e.eval({{var("x"), int64_t{7}}}) == scalar{int64_t{42}});
}

TEST_CASE(mul_expr_double)
{
    auto e = var("x") * 2.5;
    EXPECT(e.eval({{var("x"), 4.0}}) == scalar{10.0});
}

TEST_CASE(mul_double_expr)
{
    auto e = 2.5 * var("x");
    EXPECT(e.eval({{var("x"), 4.0}}) == scalar{10.0});
}

TEST_CASE(div_expr_int64)
{
    auto e = var("x") / int64_t{2};
    EXPECT(e.eval({{var("x"), 10.0}}) == scalar{5.0});
}

TEST_CASE(div_int64_expr)
{
    auto e = int64_t{10} / var("x");
    EXPECT(e.eval({{var("x"), 2.0}}) == scalar{5.0});
}

TEST_CASE(div_expr_double)
{
    auto e = var("x") / 4.0;
    EXPECT(e.eval({{var("x"), 10.0}}) == scalar{2.5});
}

TEST_CASE(div_double_expr)
{
    auto e = 10.0 / var("x");
    EXPECT(e.eval({{var("x"), 4.0}}) == scalar{2.5});
}

TEST_CASE(plus_assign_int64)
{
    auto e = var("x");
    e += int64_t{5};
    EXPECT(e.eval({{var("x"), int64_t{3}}}) == scalar{int64_t{8}});
}

TEST_CASE(plus_assign_double)
{
    auto e = var("x");
    e += 1.5;
    EXPECT(e.eval({{var("x"), 2.0}}) == scalar{3.5});
}

TEST_CASE(minus_assign_int64)
{
    auto e = var("x");
    e -= int64_t{3};
    EXPECT(e.eval({{var("x"), int64_t{10}}}) == scalar{int64_t{7}});
}

TEST_CASE(minus_assign_double)
{
    auto e = var("x");
    e -= 0.5;
    EXPECT(e.eval({{var("x"), 2.0}}) == scalar{1.5});
}

TEST_CASE(times_assign_int64)
{
    auto e = var("x");
    e *= int64_t{6};
    EXPECT(e.eval({{var("x"), int64_t{7}}}) == scalar{int64_t{42}});
}

TEST_CASE(times_assign_double)
{
    auto e = var("x");
    e *= 2.5;
    EXPECT(e.eval({{var("x"), 4.0}}) == scalar{10.0});
}

TEST_CASE(div_assign_int64)
{
    auto e = var("x");
    e /= int64_t{2};
    EXPECT(e.eval({{var("x"), 10.0}}) == scalar{5.0});
}

TEST_CASE(div_assign_double)
{
    auto e = var("x");
    e /= 4.0;
    EXPECT(e.eval({{var("x"), 10.0}}) == scalar{2.5});
}

TEST_CASE(mod_expr_int64)
{
    auto e = var("x") % int64_t{3};
    EXPECT(e.eval({{var("x"), int64_t{10}}}) == scalar{int64_t{1}});
}

TEST_CASE(mod_int64_expr)
{
    auto e = int64_t{10} % var("x");
    EXPECT(e.eval({{var("x"), int64_t{3}}}) == scalar{int64_t{1}});
}

TEST_CASE(mod_expr_double)
{
    auto e = var("x") % 3.0;
    EXPECT(e.eval({{var("x"), 10.5}}) == scalar{std::fmod(10.5, 3.0)});
}

TEST_CASE(mod_double_expr)
{
    auto e = 10.5 % var("x");
    EXPECT(e.eval({{var("x"), 3.0}}) == scalar{std::fmod(10.5, 3.0)});
}

TEST_CASE(mod_assign_expr)
{
    auto e = var("x");
    e %= lit(3);
    EXPECT(e.eval({{var("x"), int64_t{10}}}) == scalar{int64_t{1}});
}

TEST_CASE(mod_assign_int64)
{
    auto e = var("x");
    e %= int64_t{3};
    EXPECT(e.eval({{var("x"), int64_t{10}}}) == scalar{int64_t{1}});
}

TEST_CASE(mod_assign_double)
{
    auto e = var("x");
    e %= 3.0;
    EXPECT(e.eval({{var("x"), 10.5}}) == scalar{std::fmod(10.5, 3.0)});
}

TEST_CASE(non_expr_compound)
{
    // (x + 3) * 2.0 - 1  with x=4 → (7) * 2.0 - 1 = 13.0
    auto e = (var("x") + int64_t{3}) * 2.0 - int64_t{1};
    EXPECT(e.eval({{var("x"), int64_t{4}}}) == scalar{13.0});
}

TEST_CASE(non_expr_both_sides)
{
    // 2 * x + 1.5  with x=3 → 7.5
    auto e = int64_t{2} * var("x") + 1.5;
    EXPECT(e.eval({{var("x"), int64_t{3}}}) == scalar{7.5});
}

TEST_CASE(non_expr_chain_assign)
{
    auto e = var("x");
    e += int64_t{1};
    e *= 2.0;
    e -= int64_t{1};
    // (x + 1) * 2.0 - 1  with x=4 → 9.0
    EXPECT(e.eval({{var("x"), int64_t{4}}}) == scalar{9.0});
}

TEST_CASE(custom_call_eval)
{
    auto square = call("square", [](auto x) { return x * x; });
    auto x      = var("x");
    auto e      = square(x);
    auto result = e.eval({{var("x"), int64_t{7}}});
    EXPECT(result == scalar{int64_t{49}});
}

TEST_CASE(custom_call_interval)
{
    auto square = call("square", [](auto x) { return x * x; });
    auto x      = var("x");
    auto e      = square(x);
    // [2,3] squared: interval*interval = [2,3]*[2,3], products={4,6,6,9}, min=4, max=9
    auto result = e.eval_interval({{var("x"), interval{int64_t{2}, int64_t{3}}}});
    EXPECT(result == (interval{int64_t{4}, int64_t{9}}));
}

// ---- Math function eval tests ----

TEST_CASE(sin_eval) { EXPECT(sin(lit(0.0)).eval({}) == scalar{0.0}); }

TEST_CASE(cos_eval) { EXPECT(cos(lit(0.0)).eval({}) == scalar{1.0}); }

TEST_CASE(tan_eval) { EXPECT(tan(lit(0.0)).eval({}) == scalar{0.0}); }

TEST_CASE(exp_eval) { EXPECT(exp(lit(0.0)).eval({}) == scalar{1.0}); }

TEST_CASE(exp_eval_one) { EXPECT(exp(lit(1.0)).eval({}) == scalar{std::exp(1.0)}); }

TEST_CASE(log_eval) { EXPECT(log(lit(1.0)).eval({}) == scalar{0.0}); }

TEST_CASE(sqrt_eval_refactored) { EXPECT(sqrt(lit(4.0)).eval({}) == scalar{2.0}); }

TEST_CASE(abs_int_eval)
{
    EXPECT(abs(lit(-5)).eval({}) == scalar{int64_t{5}});
    EXPECT(abs(lit(3)).eval({}) == scalar{int64_t{3}});
}

TEST_CASE(abs_double_eval) { EXPECT(abs(lit(-2.5)).eval({}) == scalar{2.5}); }

TEST_CASE(floor_eval)
{
    EXPECT(floor(lit(2.7)).eval({}) == scalar{2.0});
    EXPECT(floor(lit(-2.3)).eval({}) == scalar{-3.0});
}

TEST_CASE(ceil_eval)
{
    EXPECT(ceil(lit(2.3)).eval({}) == scalar{3.0});
    EXPECT(ceil(lit(-2.7)).eval({}) == scalar{-2.0});
}

TEST_CASE(pow_eval) { EXPECT(pow(lit(2.0), lit(3.0)).eval({}) == scalar{8.0}); }

TEST_CASE(min_eval)
{
    EXPECT(min(lit(3), lit(5)).eval({}) == scalar{int64_t{3}});
    EXPECT(min(lit(7), lit(2)).eval({}) == scalar{int64_t{2}});
}

TEST_CASE(max_eval)
{
    EXPECT(max(lit(3), lit(5)).eval({}) == scalar{int64_t{5}});
    EXPECT(max(lit(7), lit(2)).eval({}) == scalar{int64_t{7}});
}

TEST_CASE(math_with_variable)
{
    auto x = var("x");
    EXPECT(sin(x).eval({{var("x"), 0.0}}) == scalar{0.0});
    EXPECT(abs(x).eval({{var("x"), int64_t{-7}}}) == scalar{int64_t{7}});
}

// ---- Interval math function tests ----

TEST_CASE(sin_interval_contains_max)
{
    // sin over [0, π]: reaches max 1.0 at π/2
    const double pi = std::acos(-1.0);
    auto result     = sin(interval{0.0, pi});
    EXPECT(result == (interval{0.0, 1.0}));
}

TEST_CASE(sin_interval_full_period)
{
    const double pi = std::acos(-1.0);
    auto result     = sin(interval{0.0, 2.0 * pi});
    EXPECT(result == (interval{-1.0, 1.0}));
}

TEST_CASE(cos_interval_contains_min)
{
    // cos over [0, π]: reaches min -1.0 at π
    const double pi = std::acos(-1.0);
    auto result     = cos(interval{0.0, pi});
    EXPECT(result == (interval{-1.0, 1.0}));
}

TEST_CASE(cos_interval_monotone)
{
    // cos over [0, 1]: monotonically decreasing
    auto result = cos(interval{0.0, 1.0});
    EXPECT(result == (interval{std::cos(1.0), 1.0}));
}

TEST_CASE(tan_interval_point)
{
    auto result = tan(interval{0.0, 0.0});
    EXPECT(result == (interval{0.0, 0.0}));
}

TEST_CASE(exp_interval)
{
    auto result = exp(interval{0.0, 1.0});
    EXPECT(result == (interval{1.0, std::exp(1.0)}));
}

TEST_CASE(log_interval)
{
    auto result = log(interval{1.0, std::exp(1.0)});
    EXPECT(result == (interval{0.0, 1.0}));
}

TEST_CASE(sqrt_interval_refactored)
{
    auto result = sqrt(interval{4.0, 9.0});
    EXPECT(result == (interval{2.0, 3.0}));
}

TEST_CASE(abs_interval_positive)
{
    auto result = abs(interval{int64_t{2}, int64_t{5}});
    EXPECT(result == (interval{int64_t{2}, int64_t{5}}));
}

TEST_CASE(abs_interval_negative)
{
    auto result = abs(interval{int64_t{-5}, int64_t{-2}});
    EXPECT(result == (interval{int64_t{2}, int64_t{5}}));
}

TEST_CASE(abs_interval_mixed)
{
    auto result = abs(interval{int64_t{-3}, int64_t{5}});
    EXPECT(result == (interval{int64_t{0}, int64_t{5}}));
}

TEST_CASE(abs_interval_mixed_larger_neg)
{
    auto result = abs(interval{int64_t{-7}, int64_t{2}});
    EXPECT(result == (interval{int64_t{0}, int64_t{7}}));
}

TEST_CASE(floor_interval)
{
    auto result = floor(interval{1.2, 3.8});
    EXPECT(result == (interval{1.0, 3.0}));
}

TEST_CASE(ceil_interval)
{
    auto result = ceil(interval{1.2, 3.8});
    EXPECT(result == (interval{2.0, 4.0}));
}

TEST_CASE(pow_interval)
{
    // [2,3]^[2,2] = [4,9]
    auto result = pow(interval{2.0, 3.0}, interval{2.0, 2.0});
    EXPECT(result == (interval{4.0, 9.0}));
}

TEST_CASE(min_interval)
{
    auto result = min(interval{int64_t{1}, int64_t{5}}, interval{int64_t{3}, int64_t{7}});
    EXPECT(result == (interval{int64_t{1}, int64_t{5}}));
}

TEST_CASE(max_interval)
{
    auto result = max(interval{int64_t{1}, int64_t{5}}, interval{int64_t{3}, int64_t{7}});
    EXPECT(result == (interval{int64_t{3}, int64_t{7}}));
}

// ---- Expr math function interval eval tests ----

TEST_CASE(expr_abs_interval)
{
    auto x      = var("x");
    auto result = abs(x).eval_interval({{var("x"), interval{int64_t{-3}, int64_t{5}}}});
    EXPECT(result == (interval{int64_t{0}, int64_t{5}}));
}

TEST_CASE(expr_min_interval)
{
    auto x      = var("x");
    auto y      = var("y");
    auto result = min(x, y).eval_interval({{var("x"), interval{int64_t{1}, int64_t{5}}},
                                           {var("y"), interval{int64_t{3}, int64_t{7}}}});
    EXPECT(result == (interval{int64_t{1}, int64_t{5}}));
}

TEST_CASE(expr_max_interval)
{
    auto x      = var("x");
    auto y      = var("y");
    auto result = max(x, y).eval_interval({{var("x"), interval{int64_t{1}, int64_t{5}}},
                                           {var("y"), interval{int64_t{3}, int64_t{7}}}});
    EXPECT(result == (interval{int64_t{3}, int64_t{7}}));
}

TEST_CASE(expr_exp_interval)
{
    auto x      = var("x");
    auto result = exp(x).eval_interval({{var("x"), interval{0.0, 1.0}}});
    EXPECT(result == (interval{1.0, std::exp(1.0)}));
}

// ---- to_string tests ----

TEST_CASE(to_string_literal_int)
{
    EXPECT(lit(42).to_string() == "42");
    EXPECT(lit(-7).to_string() == "-7");
}

TEST_CASE(to_string_literal_double)
{
    EXPECT(lit(3.14).to_string() == "3.14");
    EXPECT(lit(0.0).to_string() == "0");
}

TEST_CASE(to_string_variable) { EXPECT(var("x").to_string() == "x"); }

TEST_CASE(to_string_variable_metadata)
{
    auto n = var("n",
                 std::vector<interval>{{int64_t{2}, int64_t{4}}, {int64_t{1}, int64_t{8}}},
                 std::set<scalar>{int64_t{4}, int64_t{2}});
    EXPECT(n.to_string() == "n[1..8][2..4]{2, 4}");
}

TEST_CASE(to_string_variable_optional_metadata)
{
    EXPECT(var("n", interval{int64_t{1}, int64_t{4}}).to_string() == "n[1..4]");
    EXPECT(
        var("n", std::vector<interval>{}, std::set<scalar>{int64_t{2}, int64_t{4}}).to_string() ==
        "n{2, 4}");
}

TEST_CASE(to_string_add)
{
    auto x = var("x");
    // variables sort before literals
    EXPECT((x + lit(3)).to_string() == "x + 3");
}

TEST_CASE(to_string_sub)
{
    auto x = var("x");
    // x - 1 is rewritten as x + (-1), displayed as subtraction
    EXPECT((x - lit(1)).to_string() == "x - 1");
}

TEST_CASE(to_string_mul)
{
    auto x = var("x");
    // literals sort before variables in multiplication
    EXPECT((x * lit(2)).to_string() == "2*x");
}

TEST_CASE(to_string_div)
{
    auto x = var("x");
    EXPECT((x / lit(4)).to_string() == "x/4");
}

TEST_CASE(to_string_mod)
{
    auto x = var("x");
    EXPECT((x % lit(3)).to_string() == "x%3");
}

TEST_CASE(to_string_neg)
{
    auto x = var("x");
    // -x is rewritten as -1 * x, displayed as negation
    EXPECT((-x).to_string() == "-x");
}

TEST_CASE(to_string_nested)
{
    auto x = var("x");
    auto y = var("y");
    auto e = (x + lit(1)) * (y - lit(2));
    // fully expanded: (x+1)*(y-2) = xy - 2x + y - 2
    EXPECT(e.to_string() == "x*y - 2*x + y - 2");
}

TEST_CASE(to_string_function)
{
    auto x = var("x");
    EXPECT(sin(x).to_string() == "sin(x)");
    EXPECT(sqrt(x).to_string() == "sqrt(x)");
    EXPECT(abs(x).to_string() == "abs(x)");
}

TEST_CASE(to_string_function_two_arg)
{
    auto x = var("x");
    auto y = var("y");
    EXPECT(pow(x, y).to_string() == "pow(x, y)");
    EXPECT(min(x, y).to_string() == "min(x, y)");
    EXPECT(max(x, y).to_string() == "max(x, y)");
}

TEST_CASE(to_string_composed)
{
    auto x = var("x");
    auto e = sin(x * lit(2)) + lit(1);
    // lit(1) sorts before sin(...)
    EXPECT(e.to_string() == "sin(2*x) + 1");
}

TEST_CASE(free_to_string)
{
    auto x = var("x");
    EXPECT(to_string(x + lit(1)) == "x + 1");
    EXPECT(to_string(sin(x)) == "sin(x)");
}

// ---- ostream operator<< tests ----

TEST_CASE(ostream_expr)
{
    std::ostringstream ss;
    ss << (var("x") + lit(1));
    EXPECT(ss.str() == "x + 1");
}

TEST_CASE(ostream_expr_function)
{
    std::ostringstream ss;
    ss << sin(var("x"));
    EXPECT(ss.str() == "sin(x)");
}

TEST_CASE(ostream_interval)
{
    std::ostringstream ss;
    ss << interval{int64_t{1}, int64_t{10}};
    EXPECT(ss.str() == "[1, 10]");
}

TEST_CASE(ostream_interval_double)
{
    std::ostringstream ss;
    ss << interval{1.5, 3.5};
    EXPECT(ss.str() == "[1.5, 3.5]");
}

// ---- Associative flattening tests ----

TEST_CASE(flatten_add_right)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // (a + b) + c should flatten to +(a, b, c)
    auto e      = (a + b) + c;
    auto result = e.eval({{var("a"), int64_t{1}}, {var("b"), int64_t{2}}, {var("c"), int64_t{3}}});
    EXPECT(result == scalar{int64_t{6}});
    EXPECT(e.children().size() == 3);
}

TEST_CASE(flatten_add_left)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // a + (b + c) should flatten to +(a, b, c)
    auto e      = a + (b + c);
    auto result = e.eval({{var("a"), int64_t{1}}, {var("b"), int64_t{2}}, {var("c"), int64_t{3}}});
    EXPECT(result == scalar{int64_t{6}});
    EXPECT(e.children().size() == 3);
}

TEST_CASE(flatten_add_both)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    auto d = var("d");
    // (a + b) + (c + d) should flatten to +(a, b, c, d)
    auto e      = (a + b) + (c + d);
    auto result = e.eval({{var("a"), int64_t{1}},
                          {var("b"), int64_t{2}},
                          {var("c"), int64_t{3}},
                          {var("d"), int64_t{4}}});
    EXPECT(result == scalar{int64_t{10}});
    EXPECT(e.children().size() == 4);
}

TEST_CASE(flatten_mul_right)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // (a * b) * c should flatten to *(a, b, c)
    auto e      = (a * b) * c;
    auto result = e.eval({{var("a"), int64_t{2}}, {var("b"), int64_t{3}}, {var("c"), int64_t{4}}});
    EXPECT(result == scalar{int64_t{24}});
    EXPECT(e.children().size() == 3);
}

TEST_CASE(flatten_mul_both)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    auto d = var("d");
    // (a * b) * (c * d) should flatten to *(a, b, c, d)
    auto e      = (a * b) * (c * d);
    auto result = e.eval({{var("a"), int64_t{2}},
                          {var("b"), int64_t{3}},
                          {var("c"), int64_t{4}},
                          {var("d"), int64_t{5}}});
    EXPECT(result == scalar{int64_t{120}});
    EXPECT(e.children().size() == 4);
}

TEST_CASE(flatten_nested_add)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    auto d = var("d");
    // ((a + b) + c) + d should flatten to +(a, b, c, d)
    auto e      = ((a + b) + c) + d;
    auto result = e.eval({{var("a"), int64_t{1}},
                          {var("b"), int64_t{2}},
                          {var("c"), int64_t{3}},
                          {var("d"), int64_t{4}}});
    EXPECT(result == scalar{int64_t{10}});
    EXPECT(e.children().size() == 4);
}

TEST_CASE(sub_flattens_into_add)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // (a - b) - c becomes a + (-b) + (-c), flattened to 3 children
    auto e      = (a - b) - c;
    auto result = e.eval({{var("a"), int64_t{10}}, {var("b"), int64_t{3}}, {var("c"), int64_t{2}}});
    EXPECT(result == scalar{int64_t{5}});
    EXPECT(e.children().size() == 3);
}

TEST_CASE(no_flatten_div)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // (a / b) / c should NOT flatten
    auto e      = (a / b) / c;
    auto result = e.eval({{var("a"), 12.0}, {var("b"), 2.0}, {var("c"), 3.0}});
    EXPECT(result == scalar{2.0});
    EXPECT(e.children().size() == 2);
}

TEST_CASE(no_flatten_mixed_ops)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // (a * b) + c should NOT flatten mul into add
    auto e = (a * b) + c;
    EXPECT(e.children().size() == 2);
    auto result = e.eval({{var("a"), int64_t{3}}, {var("b"), int64_t{4}}, {var("c"), int64_t{5}}});
    EXPECT(result == scalar{int64_t{17}});
}

TEST_CASE(flatten_add_interval)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    auto e = (a + b) + c;
    // [1,2] + [3,4] + [5,6] = [9,12]
    auto result = e.eval_interval({{var("a"), interval{int64_t{1}, int64_t{2}}},
                                   {var("b"), interval{int64_t{3}, int64_t{4}}},
                                   {var("c"), interval{int64_t{5}, int64_t{6}}}});
    EXPECT(result == (interval{int64_t{9}, int64_t{12}}));
}

TEST_CASE(flatten_mul_interval)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    auto e = (a * b) * c;
    // [1,2] * [3,4] * [1,1] = [3,8] * [1,1] = [3,8]
    auto result = e.eval_interval({{var("a"), interval{int64_t{1}, int64_t{2}}},
                                   {var("b"), interval{int64_t{3}, int64_t{4}}},
                                   {var("c"), interval{int64_t{1}, int64_t{1}}}});
    EXPECT(result == (interval{int64_t{3}, int64_t{8}}));
}

TEST_CASE(flatten_to_string_add)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    EXPECT(((a + b) + c).to_string() == "c + b + a");
}

TEST_CASE(flatten_to_string_add_both)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    auto d = var("d");
    EXPECT(((a + b) + (c + d)).to_string() == "d + c + b + a");
}

TEST_CASE(flatten_to_string_mul)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    EXPECT(((a * b) * c).to_string() == "a*b*c");
}

TEST_CASE(flatten_to_string_nested)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    auto d = var("d");
    EXPECT((((a + b) + c) + d).to_string() == "d + c + b + a");
}

TEST_CASE(flatten_to_string_mixed)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // (a * b) + c: mul is a child of add, should not flatten across ops
    // ops sort before variables
    EXPECT(((a * b) + c).to_string() == "a*b + c");
}

// ---- Constant folding tests ----

TEST_CASE(const_fold_add)
{
    auto e = lit(3) + lit(4);
    EXPECT(e.name() == "literal");
    EXPECT(e.eval({}) == scalar{int64_t{7}});
}

TEST_CASE(const_fold_sub)
{
    auto e = lit(10) - lit(3);
    EXPECT(e.name() == "literal");
    EXPECT(e.eval({}) == scalar{int64_t{7}});
}

TEST_CASE(const_fold_mul)
{
    auto e = lit(6) * lit(7);
    EXPECT(e.name() == "literal");
    EXPECT(e.eval({}) == scalar{int64_t{42}});
}

TEST_CASE(const_fold_div)
{
    auto e = lit(10.0) / lit(4.0);
    EXPECT(e.name() == "literal");
    EXPECT(e.eval({}) == scalar{2.5});
}

TEST_CASE(const_fold_neg)
{
    auto e = -lit(5);
    EXPECT(e.name() == "literal");
    EXPECT(e.eval({}) == scalar{int64_t{-5}});
}

TEST_CASE(const_fold_nested)
{
    // (3 + 4) * 2 should fold completely to 14
    auto e = (lit(3) + lit(4)) * lit(2);
    EXPECT(e.name() == "literal");
    EXPECT(e.eval({}) == scalar{int64_t{14}});
}

TEST_CASE(const_fold_math_functions)
{
    EXPECT(sin(lit(0.0)).name() == "literal");
    EXPECT(cos(lit(0.0)).name() == "literal");
    EXPECT(sqrt(lit(4.0)).name() == "literal");
    EXPECT(abs(lit(-5)).name() == "literal");
    EXPECT(floor(lit(2.7)).name() == "literal");
    EXPECT(ceil(lit(2.3)).name() == "literal");
    EXPECT(pow(lit(2.0), lit(3.0)).name() == "literal");
    EXPECT(min(lit(3), lit(5)).name() == "literal");
    EXPECT(max(lit(3), lit(5)).name() == "literal");
}

TEST_CASE(no_const_fold_with_variable)
{
    auto x = var("x");
    auto e = x + lit(3);
    EXPECT(e.name() != "literal");
}

TEST_CASE(const_fold_partial)
{
    auto x = var("x");
    // x + (3 + 4): the (3+4) subexpr folds to 7, but x+7 does not fold
    auto e = x + (lit(3) + lit(4));
    EXPECT(e.name() != "literal");
    auto result = e.eval({{var("x"), int64_t{1}}});
    EXPECT(result == scalar{int64_t{8}});
}

TEST_CASE(const_fold_chain)
{
    // lit(1) + lit(2) + lit(3) should flatten then fold to 6
    auto e = lit(1) + lit(2) + lit(3);
    EXPECT(e.name() == "literal");
    EXPECT(e.eval({}) == scalar{int64_t{6}});
}

TEST_CASE(const_fold_to_string)
{
    auto e = lit(3) + lit(4);
    EXPECT(e.to_string() == "7");
}

// ---- Associative constant folding tests ----

TEST_CASE(assoc_fold_add_trailing_literals)
{
    auto x = var("x");
    // x + 2 + 3: flattened to +(x, 2, 3), adjacent literals 2 and 3 fold to 5
    auto e = x + lit(2) + lit(3);
    EXPECT(e.eval({{var("x"), int64_t{0}}}) == scalar{int64_t{5}});
    EXPECT(e == x + lit(5));
}

TEST_CASE(assoc_fold_mul_trailing_literals)
{
    auto x = var("x");
    // x * 2 * 3: flattened to *(x, 2, 3), adjacent literals 2 and 3 fold to 6
    auto e = x * lit(2) * lit(3);
    EXPECT(e.eval({{var("x"), int64_t{1}}}) == scalar{int64_t{6}});
    EXPECT(e == x * lit(6));
}

TEST_CASE(assoc_fold_add_leading_literals)
{
    auto x = var("x");
    // 2 + 3 + x: literals adjacent at the front fold to 5
    auto e = lit(2) + lit(3) + x;
    EXPECT(e == x + lit(5));
}

TEST_CASE(assoc_fold_mul_leading_literals)
{
    auto x = var("x");
    // 2 * 3 * x: literals adjacent at the front fold to 6
    auto e = lit(2) * lit(3) * x;
    EXPECT(e == lit(6) * x);
}

TEST_CASE(assoc_fold_add_three_literals)
{
    // 1 + 2 + 3: all literals fold completely
    auto e = lit(1) + lit(2) + lit(3);
    EXPECT(e == lit(6));
}

TEST_CASE(assoc_fold_mul_three_literals)
{
    // 2 * 3 * 4: all literals fold completely
    auto e = lit(2) * lit(3) * lit(4);
    EXPECT(e == lit(24));
}

TEST_CASE(assoc_fold_add_mixed_chain)
{
    auto x = var("x");
    auto y = var("y");
    // x + 1 + y + 2: after sorting, literals end up adjacent and fold
    auto e = x + lit(1) + y + lit(2);
    EXPECT(e.eval({{var("x"), int64_t{10}}, {var("y"), int64_t{20}}}) == scalar{int64_t{33}});
}

TEST_CASE(assoc_fold_mul_mixed_chain)
{
    auto x = var("x");
    auto y = var("y");
    // x * 2 * y * 3: after sorting, literals end up adjacent and fold
    auto e = x * lit(2) * y * lit(3);
    EXPECT(e.eval({{var("x"), int64_t{5}}, {var("y"), int64_t{7}}}) == scalar{int64_t{210}});
}

TEST_CASE(assoc_fold_preserves_eval)
{
    auto x = var("x");
    // Folding must not change evaluation results
    auto e1 = x + lit(10) + lit(20) + lit(30);
    auto e2 = x + lit(60);
    EXPECT(e1.eval({{var("x"), int64_t{5}}}) == e2.eval({{var("x"), int64_t{5}}}));
    EXPECT(e1 == e2);
}

TEST_CASE(assoc_fold_double_literals)
{
    auto x = var("x");
    // Folding works with double literals too
    auto e = x + lit(1.5) + lit(2.5);
    EXPECT(e.eval({{var("x"), 0.0}}) == scalar{4.0});
}

TEST_CASE(assoc_fold_no_fold_single_literal)
{
    auto x = var("x");
    // Only one literal, nothing to fold
    auto e = x + lit(5);
    EXPECT(e.eval({{var("x"), int64_t{3}}}) == scalar{int64_t{8}});
}

// ---- Canonicalization tests ----

TEST_CASE(canonical_add_commutative)
{
    auto x = var("x");
    auto y = var("y");
    // x + y and y + x should be the same expression
    EXPECT(x + y == y + x);
}

TEST_CASE(canonical_mul_commutative)
{
    auto x = var("x");
    auto y = var("y");
    // x * y and y * x should be the same expression
    EXPECT(x * y == y * x);
}

TEST_CASE(canonical_add_three_vars)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // all orderings should produce the same expression
    EXPECT((a + b) + c == (c + a) + b);
    EXPECT((a + b) + c == (b + c) + a);
}

TEST_CASE(canonical_mul_three_vars)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    EXPECT((a * b) * c == (c * a) * b);
    EXPECT((a * b) * c == (b * c) * a);
}

TEST_CASE(canonical_add_lit_var_order)
{
    auto x = var("x");
    // lit + var and var + lit should be the same
    EXPECT(lit(5) + x == x + lit(5));
}

TEST_CASE(canonical_mul_lit_var_order)
{
    auto x = var("x");
    EXPECT(lit(3) * x == x * lit(3));
}

TEST_CASE(canonical_div_not_commutative)
{
    auto x = var("x");
    auto y = var("y");
    // division is not commutative, order should be preserved
    EXPECT(x / y != y / x);
}

TEST_CASE(canonical_compound_commutative)
{
    auto x = var("x");
    auto y = var("y");
    // (x+1) * (y+2) and (y+2) * (x+1) should be the same
    EXPECT((x + lit(1)) * (y + lit(2)) == (y + lit(2)) * (x + lit(1)));
}

TEST_CASE(canonical_nested_commutative)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // a + b*c and b*c + a should be the same
    EXPECT(a + b * c == b * c + a);
}

TEST_CASE(canonical_eval_preserved)
{
    auto x = var("x");
    auto y = var("y");
    // canonicalization should not change evaluation results
    auto e1 = x + y;
    auto e2 = y + x;
    EXPECT(e1.eval({{var("x"), int64_t{3}}, {var("y"), int64_t{7}}}) == scalar{int64_t{10}});
    EXPECT(e2.eval({{var("x"), int64_t{3}}, {var("y"), int64_t{7}}}) == scalar{int64_t{10}});

    auto e3 = x * y;
    auto e4 = y * x;
    EXPECT(e3.eval({{var("x"), int64_t{3}}, {var("y"), int64_t{7}}}) == scalar{int64_t{21}});
    EXPECT(e4.eval({{var("x"), int64_t{3}}, {var("y"), int64_t{7}}}) == scalar{int64_t{21}});
}

TEST_CASE(canonical_interval_preserved)
{
    auto x    = var("x");
    auto y    = var("y");
    auto vars = std::unordered_map<expr, interval>{{var("x"), interval{int64_t{1}, int64_t{3}}},
                                                   {var("y"), interval{int64_t{4}, int64_t{6}}}};
    EXPECT((x + y).eval_interval(vars) == (y + x).eval_interval(vars));
    EXPECT((x * y).eval_interval(vars) == (y * x).eval_interval(vars));
}

// ---- Algebraic normalization tests ----

TEST_CASE(norm_x_plus_x)
{
    auto x = var("x");
    EXPECT(x + x == lit(2) * x);
    EXPECT(x + x == x * lit(2));
}

TEST_CASE(norm_x_plus_2x)
{
    auto x = var("x");
    EXPECT(x + lit(2) * x == lit(3) * x);
    EXPECT(x + lit(2) * x == x + x + x);
}

TEST_CASE(norm_3x_minus_x)
{
    auto x = var("x");
    EXPECT(lit(3) * x - x == lit(2) * x);
}

TEST_CASE(norm_x_minus_x)
{
    auto x = var("x");
    EXPECT(x - x == lit(0));
}

TEST_CASE(norm_x_times_0)
{
    auto x = var("x");
    EXPECT(x * lit(0) == lit(0));
    EXPECT(lit(0) * x == lit(0));
}

TEST_CASE(norm_x_times_1)
{
    auto x = var("x");
    EXPECT(x * lit(1) == x);
    EXPECT(lit(1) * x == x);
}

TEST_CASE(norm_x_plus_0)
{
    auto x = var("x");
    EXPECT(x + lit(0) == x);
    EXPECT(lit(0) + x == x);
}

TEST_CASE(norm_distribute_simple)
{
    auto x = var("x");
    auto y = var("y");
    // 2*(x+y) == 2*x + 2*y
    EXPECT(lit(2) * (x + y) == lit(2) * x + lit(2) * y);
}

TEST_CASE(norm_foil)
{
    auto x = var("x");
    auto y = var("y");
    // (x+y)*(x+y) == x*x + 2*x*y + y*y
    EXPECT((x + y) * (x + y) == x * x + lit(2) * x * y + y * y);
}

TEST_CASE(norm_foil_eval)
{
    auto x    = var("x");
    auto y    = var("y");
    auto lhs  = (x + y) * (x + y);
    auto rhs  = x * x + lit(2) * x * y + y * y;
    auto vars = std::unordered_map<expr, scalar>{{var("x"), int64_t{3}}, {var("y"), int64_t{4}}};
    EXPECT(lhs.eval(vars) == scalar{int64_t{49}});
    EXPECT(rhs.eval(vars) == scalar{int64_t{49}});
}

TEST_CASE(norm_difference_of_squares)
{
    auto x = var("x");
    auto y = var("y");
    // (x+y)*(x-y) == x*x - y*y
    EXPECT((x + y) * (x - y) == x * x - y * y);
}

TEST_CASE(norm_difference_of_squares_eval)
{
    auto x    = var("x");
    auto y    = var("y");
    auto lhs  = (x + y) * (x - y);
    auto rhs  = x * x - y * y;
    auto vars = std::unordered_map<expr, scalar>{{var("x"), int64_t{5}}, {var("y"), int64_t{3}}};
    EXPECT(lhs.eval(vars) == scalar{int64_t{16}});
    EXPECT(rhs.eval(vars) == scalar{int64_t{16}});
}

TEST_CASE(norm_triple_product)
{
    auto x = var("x");
    // (x+1)*(x+1)*(x+1) expanded is x^3 + 3x^2 + 3x + 1
    auto cubed    = (x + lit(1)) * (x + lit(1)) * (x + lit(1));
    auto expanded = x * x * x + lit(3) * x * x + lit(3) * x + lit(1);
    EXPECT(cubed == expanded);
}

TEST_CASE(norm_triple_product_eval)
{
    auto x      = var("x");
    auto cubed  = (x + lit(1)) * (x + lit(1)) * (x + lit(1));
    auto result = cubed.eval({{var("x"), int64_t{2}}});
    EXPECT(result == scalar{int64_t{27}});
}

TEST_CASE(norm_collect_multi_var)
{
    auto x = var("x");
    auto y = var("y");
    // 2*x*y + 3*x*y == 5*x*y
    EXPECT(lit(2) * x * y + lit(3) * x * y == lit(5) * x * y);
}

TEST_CASE(norm_collect_mixed)
{
    auto x = var("x");
    auto y = var("y");
    // x + y + 2*x + 3*y == 3*x + 4*y
    EXPECT(x + y + lit(2) * x + lit(3) * y == lit(3) * x + lit(4) * y);
}

TEST_CASE(norm_nested_distribute)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    // a*(b+c) == a*b + a*c
    EXPECT(a * (b + c) == a * b + a * c);
}

TEST_CASE(norm_three_binomial)
{
    auto x = var("x");
    auto y = var("y");
    auto z = var("z");
    // (x+y)*(y+z) == x*y + x*z + y*y + y*z
    EXPECT((x + y) * (y + z) == x * y + x * z + y * y + y * z);
}

TEST_CASE(norm_subtract_expanded)
{
    auto x = var("x");
    auto y = var("y");
    // (x+y)*(x+y) - (x*x + y*y) == 2*x*y
    EXPECT((x + y) * (x + y) - (x * x + y * y) == lit(2) * x * y);
}

TEST_CASE(norm_negate_sum)
{
    auto x = var("x");
    auto y = var("y");
    // -(x + y) == -x + -y == -x - y
    EXPECT(-(x + y) == -x - y);
}

TEST_CASE(norm_double_negate)
{
    auto x = var("x");
    // -(-x) == x
    EXPECT(-(-x) == x); // cppcheck-suppress migraphx-MultipleUnaryOperator
}

TEST_CASE(norm_coefficient_fold)
{
    auto x = var("x");
    // 2 * 3 * x == 6 * x
    EXPECT(lit(2) * lit(3) * x == lit(6) * x);
}

TEST_CASE(norm_constant_add_in_sum)
{
    auto x = var("x");
    // (x + 3) + 5 == x + 8
    EXPECT(x + lit(3) + lit(5) == x + lit(8));
}

TEST_CASE(norm_zero_product_sum)
{
    auto x = var("x");
    auto y = var("y");
    // x*y - x*y == 0
    EXPECT(x * y - x * y == lit(0));
}

// ---- Division normalization tests ----

TEST_CASE(norm_div_identity)
{
    auto x = var("x");
    EXPECT(x / lit(1) == x);
}

TEST_CASE(norm_div_zero_numerator)
{
    auto x = var("x");
    EXPECT(lit(0) / x == lit(0));
    EXPECT(lit(0) / (x + lit(1)) == lit(0));
}

TEST_CASE(norm_div_self)
{
    auto x = var("x");
    EXPECT(x / x == lit(1));
    EXPECT((x + lit(1)) / (x + lit(1)) == lit(1));
}

TEST_CASE(norm_div_cancel_symbolic_factor)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(lit(2) * h / h == lit(2));
    EXPECT(h * w / h == w);
    EXPECT(h * w / w == h);
    EXPECT(lit(3) * h * w / h == lit(3) * w);
    EXPECT(lit(3) * h * w / (h * w) == lit(3));
}

TEST_CASE(norm_div_cancel_coefficient)
{
    auto n = var("n");
    EXPECT((lit(6) * n) / lit(3) == lit(2) * n);
    EXPECT((lit(6) * n) / lit(2) == lit(3) * n);
}

TEST_CASE(norm_div_cancel_mixed)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(h * lit(6) * w / (lit(3) * w) == lit(2) * h);
    EXPECT(h * h * w / (h * w) == h);
}

TEST_CASE(norm_div_cancel_partial)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(lit(5) * h * w / (lit(2) * h) == lit(5) * w / lit(2));
    EXPECT(h * h * w / (lit(2) * h) == h * w / lit(2));
}

TEST_CASE(norm_div_cancel_cross_factor)
{
    auto h = var("h");
    auto w = var("w");
    auto c = var("c");
    EXPECT(h * w / (h * c) == w / c);
    EXPECT(h * w / (h * h) == w / h);
}

TEST_CASE(norm_div_distribute_over_sum)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT((lit(2) * h + lit(4)) / lit(2) == h + lit(2));
    EXPECT((lit(6) * h + lit(3) * w + lit(9)) / lit(3) == lit(2) * h + w + lit(3));
    EXPECT((lit(4) * h + lit(2)) / lit(2) == lit(2) * h + lit(1));
}

TEST_CASE(norm_div_no_distribute_not_all_divisible)
{
    auto h = var("h");
    // (2*h + 3) / 2: 3 is not divisible by 2, so no distribution
    auto r = (lit(2) * h + lit(3)) / lit(2);
    EXPECT(r != h);
}

TEST_CASE(norm_div_constant_folding)
{
    EXPECT(lit(7) / lit(2) == lit(3));
    EXPECT(lit(6) / lit(3) == lit(2));
    EXPECT(lit(0) / lit(5) == lit(0));
}

// ---- Rewrite DSL tests ----

TEST_CASE(dsl_pvar_match)
{
    auto _1 = pvar(1); // NOLINT(readability-identifier-naming)
    auto x  = var("x");
    // sqrt(x) matches sqrt(_1)
    auto result = simplify(sqrt(x), {sqrt(_1) >> _1});
    EXPECT(result == x);
}

TEST_CASE(dsl_consistent_binding)
{
    auto _1 = pvar(1); // NOLINT(readability-identifier-naming)
    auto x  = var("x");
    auto y  = var("y");
    // _1 * _1 matches x*x but not x*y
    auto rule = _1 * _1 >> _1;
    EXPECT(simplify(x * x, {rule}) == x);
    EXPECT(simplify(x * y, {rule}) == x * y);
}

TEST_CASE(dsl_log_exp)
{
    auto _1     = pvar(1); // NOLINT(readability-identifier-naming)
    auto x      = var("x");
    auto result = simplify(log(exp(x)), {log(exp(_1)) >> _1});
    EXPECT(result == x);
}

TEST_CASE(dsl_exp_log)
{
    auto _1     = pvar(1); // NOLINT(readability-identifier-naming)
    auto x      = var("x");
    auto result = simplify(exp(log(x)), {exp(log(_1)) >> _1});
    EXPECT(result == x);
}

TEST_CASE(dsl_sqrt_product)
{
    auto _1     = pvar(1); // NOLINT(readability-identifier-naming)
    auto _2     = pvar(2); // NOLINT(readability-identifier-naming)
    auto a      = var("a");
    auto b      = var("b");
    auto result = simplify(sqrt(a * b), {sqrt(_1 * _2) >> sqrt(_1) * sqrt(_2)});
    EXPECT(result == sqrt(a) * sqrt(b));
}

TEST_CASE(dsl_sqrt_division)
{
    auto _1     = pvar(1); // NOLINT(readability-identifier-naming)
    auto _2     = pvar(2); // NOLINT(readability-identifier-naming)
    auto a      = var("a");
    auto b      = var("b");
    auto result = simplify(sqrt(a / b), {sqrt(_1 / _2) >> sqrt(_1) / sqrt(_2)});
    EXPECT(result == sqrt(a) / sqrt(b));
}

TEST_CASE(dsl_recursive)
{
    auto _1 = pvar(1); // NOLINT(readability-identifier-naming)
    auto x  = var("x");
    auto y  = var("y");
    // Rule applied to subexpressions: log(exp(x)) + log(exp(y))
    auto e      = log(exp(x)) + log(exp(y));
    auto result = simplify(e, {log(exp(_1)) >> _1});
    EXPECT(result == x + y);
}

TEST_CASE(dsl_multiple_rules)
{
    auto _1 = pvar(1); // NOLINT(readability-identifier-naming)
    auto _2 = pvar(2); // NOLINT(readability-identifier-naming)
    auto x  = var("x");
    auto y  = var("y");
    // Chain: pow(x,2) → x*x, then abs(x*x) → x*x (already positive)
    auto result =
        simplify(abs(pow(x, y)), {pow(_1, _2) >> _1 * _2, abs(_1 * _2) >> abs(_1) * abs(_2)});
    EXPECT(result == abs(x) * abs(y));
}

TEST_CASE(dsl_trig_identity)
{
    auto _1 = pvar(1); // NOLINT(readability-identifier-naming)
    auto x  = var("x");
    // sin(x)^2 + cos(x)^2 == 1
    auto e      = sin(x) * sin(x) + cos(x) * cos(x);
    auto result = simplify(e, {(sin(_1) * sin(_1) + cos(_1) * cos(_1)) >> lit(1)});
    EXPECT(result == lit(1));
}

TEST_CASE(dsl_no_match)
{
    auto _1 = pvar(1); // NOLINT(readability-identifier-naming)
    auto x  = var("x");
    // Rule doesn't match, expression unchanged
    auto result = simplify(sin(x), {log(exp(_1)) >> _1});
    EXPECT(result == sin(x));
}

TEST_CASE(dsl_literal_pattern)
{
    auto _1     = pvar(1); // NOLINT(readability-identifier-naming)
    auto x      = var("x");
    auto result = simplify(pow(x, lit(2)), {pow(_1, lit(2)) >> _1 * _1});
    EXPECT(result == x * x);
}

TEST_CASE(dsl_eval_after_simplify)
{
    auto _1     = pvar(1); // NOLINT(readability-identifier-naming)
    auto _2     = pvar(2); // NOLINT(readability-identifier-naming)
    auto x      = var("x");
    auto y      = var("y");
    auto e      = sqrt(x * y);
    auto result = simplify(e, {sqrt(_1 * _2) >> sqrt(_1) * sqrt(_2)});
    // sqrt(4) * sqrt(9) = 2 * 3 = 6
    EXPECT(result.eval({{var("x"), 4.0}, {var("y"), 9.0}}) == scalar{6.0});
}

TEST_CASE(dsl_chained_simplify)
{
    auto _1 = pvar(1); // NOLINT(readability-identifier-naming)
    auto x  = var("x");
    // exp(log(exp(log(x)))) with repeated rule application
    auto e      = exp(log(exp(log(x))));
    auto result = simplify(e, {exp(log(_1)) >> _1, log(exp(_1)) >> _1});
    EXPECT(result == x);
}

TEST_CASE(dsl_nested_subexpr)
{
    auto _1 = pvar(1); // NOLINT(readability-identifier-naming)
    auto _2 = pvar(2); // NOLINT(readability-identifier-naming)
    auto a  = var("a");
    auto b  = var("b");
    auto c  = var("c");
    auto d  = var("d");
    // sqrt(a*b) + sqrt(c*d): rule applied to both subexprs
    auto e      = sqrt(a * b) + sqrt(c * d);
    auto result = simplify(e, {sqrt(_1 * _2) >> sqrt(_1) * sqrt(_2)});
    EXPECT(result == sqrt(a) * sqrt(b) + sqrt(c) * sqrt(d));
}

// ---- Built-in rewrite rule tests ----

TEST_CASE(builtin_sqrt_product)
{
    auto a = var("a");
    auto b = var("b");
    // sqrt(a*b) automatically rewrites to sqrt(a)*sqrt(b)
    EXPECT(sqrt(a * b) == sqrt(a) * sqrt(b));
}

TEST_CASE(builtin_sqrt_division)
{
    auto a = var("a");
    auto b = var("b");
    // sqrt(a/b) automatically rewrites to sqrt(a)/sqrt(b)
    EXPECT(sqrt(a / b) == sqrt(a) / sqrt(b));
}

TEST_CASE(builtin_log_exp)
{
    auto x = var("x");
    // log(exp(x)) automatically simplifies to x
    EXPECT(log(exp(x)) == x);
}

TEST_CASE(builtin_exp_log)
{
    auto x = var("x");
    // exp(log(x)) automatically simplifies to x
    EXPECT(exp(log(x)) == x);
}

TEST_CASE(builtin_sqrt_product_eval)
{
    auto a = var("a");
    auto b = var("b");
    // sqrt(a*b) == sqrt(a)*sqrt(b), verify eval
    auto e = sqrt(a * b);
    EXPECT(e.eval({{var("a"), 4.0}, {var("b"), 9.0}}) == scalar{6.0});
}

TEST_CASE(builtin_log_exp_nested)
{
    auto x = var("x");
    auto y = var("y");
    // log(exp(x)) + log(exp(y)) automatically simplifies to x + y
    EXPECT(log(exp(x)) + log(exp(y)) == x + y);
}

TEST_CASE(builtin_min_max_same_operand)
{
    auto x = var("x");
    auto y = var("y");
    // min/max of an operand with itself collapses to that operand, for both leaf and
    // compound operands.
    EXPECT(min(x, x) == x);
    EXPECT(max(x, x) == x);
    EXPECT(min(x + y, x + y) == x + y);
    EXPECT(max(x + y, x + y) == x + y);
    EXPECT(min(min(x, y), min(x, y)) == min(x, y));
    EXPECT(max(max(x, y), max(x, y)) == max(x, y));
}

TEST_CASE(builtin_min_max_same_symbol_combines_metadata)
{
    auto c1       = interval{int64_t{1}, int64_t{20}};
    auto c2       = interval{int64_t{2}, int64_t{10}};
    auto x1       = var("x", c1);
    auto x2       = var("x", c2);
    auto expected = var("x", std::vector<interval>{c1, c2});
    EXPECT(min(x1, x2) == expected);
    EXPECT(min(x2, x1) == expected);
    EXPECT(max(x1, x2) == expected);
    EXPECT(max(x2, x1) == expected);
}

TEST_CASE(builtin_min_max_distinct_operands_not_folded)
{
    auto x = var("x");
    auto y = var("y");
    EXPECT(min(x, y) != x);
    EXPECT(min(x, y).children().size() == 2);
    EXPECT(max(x, y) != x);
    EXPECT(max(x, y).children().size() == 2);
}

TEST_CASE(builtin_min_proven_order)
{
    auto x             = var("x", {2, 4});
    auto upper         = var("upper", {4, 4});
    auto dynamic_upper = var("dynamic_upper", {4, 8});
    auto overlap       = var("overlap", {3, 5});
    EXPECT(min(x, lit(4)) == x);
    EXPECT(min(lit(4), x) == x);
    EXPECT(min(x, upper) == x);
    EXPECT(min(upper, x) == x);
    EXPECT(min(x, dynamic_upper) == x);
    EXPECT(min(dynamic_upper, x) == x);
    EXPECT(min(x, lit(1)) == lit(1));
    // still min b/c not provably less than or equal
    EXPECT(min(x, lit(3)).name() == "min");
    EXPECT(min(x, overlap).name() == "min");
}

TEST_CASE(builtin_max_proven_order)
{
    auto x             = var("x", {2, 4});
    auto lower         = var("lower", {2, 2});
    auto dynamic_lower = var("dynamic_lower", {0, 2});
    auto overlap       = var("overlap", {1, 3});
    EXPECT(max(x, lit(2)) == x);
    EXPECT(max(lit(2), x) == x);
    EXPECT(max(x, lower) == x);
    EXPECT(max(lower, x) == x);
    EXPECT(max(x, dynamic_lower) == x);
    EXPECT(max(dynamic_lower, x) == x);
    EXPECT(max(x, lit(5)) == lit(5));
    // still max b/c not provably less than or equal
    EXPECT(max(x, lit(3)).name() == "max");
    EXPECT(max(x, overlap).name() == "max");
}

TEST_CASE(builtin_min_max_same_operand_eval)
{
    auto x = var("x");
    auto y = var("y");
    auto e = min(x + y, x + y);
    EXPECT(e.eval({{var("x"), int64_t{3}}, {var("y"), int64_t{4}}}) == scalar{int64_t{7}});
    auto f = max(x + y, x + y);
    EXPECT(f.eval({{var("x"), int64_t{3}}, {var("y"), int64_t{4}}}) == scalar{int64_t{7}});
}

TEST_CASE(builtin_min_max_already_clamped)
{
    auto x = var("x");
    auto y = var("y");
    // Clamping against a bound that is already applied folds away, with the bound in either
    // operand of the inner node.
    EXPECT(min(min(x, y), y) == min(x, y));
    EXPECT(max(max(x, y), y) == max(x, y));
    EXPECT(min(min(y, x), y) == min(y, x));
    EXPECT(max(max(y, x), y) == max(y, x));
}

TEST_CASE(builtin_min_max_already_clamped_literal_bound)
{
    auto x = var("x");
    EXPECT(min(min(x, lit(5)), lit(5)) == min(x, lit(5)));
    EXPECT(max(max(x, lit(0)), lit(0)) == max(x, lit(0)));
    EXPECT(min(min(lit(5), x), lit(5)) == min(lit(5), x));
    EXPECT(max(max(lit(0), x), lit(0)) == max(lit(0), x));
}

TEST_CASE(builtin_min_max_clamp_repeated)
{
    // Clamping a clamped expression any number of times keeps a single min/max node, as
    // repeated attribute normalization does.
    auto n    = var("n", interval{int64_t{1}, int64_t{8}});
    auto once = min(n, lit(5));
    EXPECT(min(once, lit(5)) == once);
    EXPECT(min(min(once, lit(5)), lit(5)) == once);
    auto once_from = max(n, lit(0));
    EXPECT(max(once_from, lit(0)) == once_from);
    EXPECT(max(max(once_from, lit(0)), lit(0)) == once_from);
}

TEST_CASE(builtin_min_max_different_bound_not_folded)
{
    auto x = var("x");
    auto y = var("y");
    auto z = var("z");
    // The inner bound is not the outer bound, so the nesting is meaningful and kept
    EXPECT(min(min(x, y), z) != min(x, y));
    EXPECT(min(min(x, y), z).children().front() == min(x, y));
    EXPECT(max(max(x, y), z) != max(x, y));
    EXPECT(max(max(x, y), z).children().front() == max(x, y));
}

TEST_CASE(builtin_min_max_already_clamped_eval)
{
    auto x = var("x");
    auto y = var("y");
    auto e = min(min(x, y), y);
    EXPECT(e.eval({{var("x"), int64_t{7}}, {var("y"), int64_t{5}}}) == scalar{int64_t{5}});
    EXPECT(e.eval({{var("x"), int64_t{3}}, {var("y"), int64_t{5}}}) == scalar{int64_t{3}});
    auto f = max(max(x, y), y);
    EXPECT(f.eval({{var("x"), int64_t{7}}, {var("y"), int64_t{5}}}) == scalar{int64_t{7}});
    EXPECT(f.eval({{var("x"), int64_t{3}}, {var("y"), int64_t{5}}}) == scalar{int64_t{5}});
}

TEST_CASE(builtin_raw_no_leak)
{
    auto x = var("x");
    // Ensure raw flag doesn't leak into normal expressions
    EXPECT(not x.is_raw());
    EXPECT(not(x + lit(1)).is_raw());
    EXPECT(not sqrt(x).is_raw());
}

TEST_CASE(builtin_pvar_is_raw)
{
    auto _1 = pvar(1); // NOLINT(readability-identifier-naming)
    EXPECT(_1.is_raw());
    // Expressions built from pvars are raw
    EXPECT((_1 * pvar(2)).is_raw());
    EXPECT(sqrt(_1).is_raw());
}

// ---- Parse tests ----

TEST_CASE(parse_integer)
{
    auto e = parse("42");
    EXPECT(e == lit(42));
}

TEST_CASE(parse_double)
{
    auto e = parse("3.14");
    EXPECT(e == lit(3.14));
}

TEST_CASE(parse_variable)
{
    auto e = parse("x");
    EXPECT(e == var("x"));
}

TEST_CASE(parse_variable_metadata)
{
    auto expected = var("n",
                        std::vector<interval>{{int64_t{1}, int64_t{8}}, {int64_t{2}, int64_t{4}}},
                        std::set<scalar>{int64_t{2}, int64_t{4}});
    EXPECT(parse("n[1..8][2..4]{2, 4}") == expected);
}

TEST_CASE(parse_variable_metadata_optional)
{
    EXPECT(parse("n[1..4]") == var("n", interval{int64_t{1}, int64_t{4}}));
    EXPECT(parse("n{2, 4}") ==
           var("n", std::vector<interval>{}, std::set<scalar>{int64_t{2}, int64_t{4}}));
    EXPECT(parse("n[1..4][2..6]{2, 4}") ==
           var("n",
               std::vector<interval>{{int64_t{1}, int64_t{4}}, {int64_t{2}, int64_t{6}}},
               std::set<scalar>{int64_t{2}, int64_t{4}}));
}

TEST_CASE(parse_variable_metadata_scalars)
{
    EXPECT(parse("n[-4..1][2e0..6.0]{-2, 1.5}") ==
           var("n",
               std::vector<interval>{{int64_t{-4}, int64_t{1}}, {2.0, 6.0}},
               std::set<scalar>{int64_t{-2}, 1.5}));
}

TEST_CASE(parse_variable_metadata_in_expression)
{
    auto n = var("n",
                 std::vector<interval>{{int64_t{1}, int64_t{4}}, {int64_t{2}, int64_t{6}}},
                 std::set<scalar>{int64_t{2}, int64_t{4}});
    auto e = sin(n * 3) + 1;
    EXPECT(parse(to_string(e)) == e);
}

TEST_CASE(parse_variable_metadata_disambiguates_function_name)
{
    auto sin_variable = var("sin", interval{int64_t{1}, int64_t{4}});
    EXPECT(to_string(sin_variable) == "sin[1..4]");
    EXPECT(parse("sin[1..4]") == sin_variable);
    EXPECT(parse("sin(x)") == sin(var("x")));
}

TEST_CASE(parse_variable_metadata_errors)
{
    EXPECT(test::throws([] { parse("n(constraints={[1..4]})"); }));
    EXPECT(test::throws([] { parse("n(optimals={2, 4})"); }));
    EXPECT(test::throws([] { parse("n({[1..4]}, {2, 4})"); }));
    EXPECT(test::throws([] { parse("n[1..4]{2}{4}"); }));
    EXPECT(test::throws([] { parse("n{2, 4}[1..4]"); }));
    EXPECT(test::throws([] { parse("n[1..4](x)"); }));
    EXPECT(test::throws([] { parse("n[4..1]"); }));
    EXPECT(test::throws([] { parse("n[1, 4]"); }));
}

TEST_CASE(parse_add)
{
    auto e = parse("x + y");
    EXPECT(e == var("x") + var("y"));
}

TEST_CASE(parse_sub)
{
    auto e = parse("x - y");
    EXPECT(e == var("x") - var("y"));
}

TEST_CASE(parse_mul)
{
    auto e = parse("x * y");
    EXPECT(e == var("x") * var("y"));
}

TEST_CASE(parse_div)
{
    auto e = parse("x / y");
    EXPECT(e == var("x") / var("y"));
}

TEST_CASE(parse_mod)
{
    auto e = parse("x % y");
    EXPECT(e == var("x") % var("y"));
}

TEST_CASE(parse_precedence)
{
    auto e = parse("x + y * z");
    EXPECT(e == var("x") + var("y") * var("z"));
}

TEST_CASE(parse_precedence_left)
{
    auto e = parse("x * y + z");
    EXPECT(e == var("x") * var("y") + var("z"));
}

TEST_CASE(parse_parens)
{
    auto e = parse("(x + y) * z");
    EXPECT(e == (var("x") + var("y")) * var("z"));
}

TEST_CASE(parse_nested_parens)
{
    auto e = parse("((x))");
    EXPECT(e == var("x"));
}

TEST_CASE(parse_unary_neg)
{
    auto e = parse("-x");
    EXPECT(e == -var("x"));
}

TEST_CASE(parse_neg_in_expr)
{
    auto e = parse("x + -y");
    EXPECT(e == var("x") + (-var("y")));
}

TEST_CASE(parse_function_sin)
{
    auto e = parse("sin(x)");
    EXPECT(e == sin(var("x")));
}

TEST_CASE(parse_function_cos)
{
    auto e = parse("cos(x)");
    EXPECT(e == cos(var("x")));
}

TEST_CASE(parse_function_sqrt)
{
    auto e = parse("sqrt(x)");
    EXPECT(e == sqrt(var("x")));
}

TEST_CASE(parse_function_exp)
{
    auto e = parse("exp(x)");
    EXPECT(e == exp(var("x")));
}

TEST_CASE(parse_function_log)
{
    auto e = parse("log(x)");
    EXPECT(e == log(var("x")));
}

TEST_CASE(parse_function_abs)
{
    auto e = parse("abs(x)");
    EXPECT(e == abs(var("x")));
}

TEST_CASE(parse_function_floor)
{
    auto e = parse("floor(x)");
    EXPECT(e == floor(var("x")));
}

TEST_CASE(parse_function_ceil)
{
    auto e = parse("ceil(x)");
    EXPECT(e == ceil(var("x")));
}

TEST_CASE(parse_function_tan)
{
    auto e = parse("tan(x)");
    EXPECT(e == tan(var("x")));
}

TEST_CASE(parse_function_pow)
{
    auto e = parse("pow(x, y)");
    EXPECT(e == pow(var("x"), var("y")));
}

TEST_CASE(parse_function_min)
{
    auto e = parse("min(x, y)");
    EXPECT(e == min(var("x"), var("y")));
}

TEST_CASE(parse_function_max)
{
    auto e = parse("max(x, y)");
    EXPECT(e == max(var("x"), var("y")));
}

TEST_CASE(parse_nested_functions)
{
    auto e = parse("sqrt(x * x + y * y)");
    EXPECT(e == sqrt(var("x") * var("x") + var("y") * var("y")));
}

TEST_CASE(parse_complex_expr)
{
    auto e = parse("sin(x) * cos(y) + 1");
    EXPECT(e == sin(var("x")) * cos(var("y")) + lit(1));
}

TEST_CASE(parse_whitespace_handling)
{
    auto e = parse("  x  +  y  ");
    EXPECT(e == var("x") + var("y"));
}

TEST_CASE(parse_no_whitespace)
{
    auto e = parse("x+y*z");
    EXPECT(e == var("x") + var("y") * var("z"));
}

TEST_CASE(parse_literal_arithmetic)
{
    auto e = parse("2 + 3");
    EXPECT(e == lit(5));
}

TEST_CASE(parse_roundtrip)
{
    auto x        = var("x");
    auto y        = var("y");
    auto original = sin(x) + cos(y) * lit(2);
    auto str      = to_string(original);
    auto parsed   = parse(str);
    EXPECT(parsed == original);
}

// ---- Serialization tests (to_value / from_value) ----

TEST_CASE(serialize_interval_int)
{
    interval i{int64_t{3}, int64_t{10}};
    auto v  = migraphx::to_value(i);
    auto i2 = migraphx::from_value<interval>(v);
    EXPECT(i == i2);
}

TEST_CASE(serialize_interval_double)
{
    interval i{1.5, 3.5};
    auto v  = migraphx::to_value(i);
    auto i2 = migraphx::from_value<interval>(v);
    EXPECT(i == i2);
}

TEST_CASE(serialize_interval_mixed)
{
    interval i{int64_t{0}, 5.5};
    auto v  = migraphx::to_value(i);
    auto i2 = migraphx::from_value<interval>(v);
    EXPECT(i == i2);
}

TEST_CASE(serialize_expr_literal_int)
{
    auto e  = lit(42);
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

TEST_CASE(serialize_expr_literal_double)
{
    auto e  = lit(3.14);
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

TEST_CASE(serialize_expr_variable)
{
    auto e  = var("x");
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

TEST_CASE(serialize_expr_add)
{
    auto e  = var("x") + lit(1);
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

TEST_CASE(serialize_expr_compound)
{
    auto e  = (var("x") + lit(1)) * var("y");
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

TEST_CASE(serialize_expr_function)
{
    auto e  = sin(var("x"));
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

TEST_CASE(serialize_expr_nested_function)
{
    auto e  = sqrt(var("x") + lit(1));
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

TEST_CASE(serialize_expr_empty)
{
    expr e;
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e2.empty());
}

TEST_CASE(serialize_expr_eval_preserved)
{
    auto e  = var("x") * lit(2) + lit(3);
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e2.eval({{var("x"), int64_t{5}}}) == scalar{int64_t{13}});
}

TEST_CASE(serialize_expr_mod)
{
    auto e  = var("x") % lit(3);
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

TEST_CASE(serialize_expr_variable_constraint)
{
    auto e  = var("x", interval{int64_t{0}, int64_t{10}});
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

TEST_CASE(serialize_expr_variable_multiple_constraints)
{
    auto c1 = interval{int64_t{0}, int64_t{10}};
    auto c2 = interval{int64_t{20}, int64_t{30}};
    // Build expression with two constraints via serialization round-trip
    auto e1 = var("x", c1);
    auto v1 = migraphx::to_value(e1);
    // Manually add a second constraint to the serialized form
    auto constraints = migraphx::from_value<std::vector<interval>>(v1.at("constraints"));
    constraints.push_back(c2);
    v1.at("constraints") = migraphx::to_value(constraints);
    auto e2              = migraphx::from_value<expr>(v1);
    // The deserialized expr should have both constraints, not just the last one
    auto v2                 = migraphx::to_value(e2);
    auto result_constraints = migraphx::from_value<std::vector<interval>>(v2.at("constraints"));
    EXPECT(result_constraints.size() == 2);
    EXPECT(result_constraints[0] == c1);
    EXPECT(result_constraints[1] == c2);
}

TEST_CASE(serialize_expr_variable_optimals)
{
    auto e  = var("x", interval{int64_t{0}, int64_t{10}}, std::set<scalar>{int64_t{1}, int64_t{5}});
    auto v  = migraphx::to_value(e);
    auto e2 = migraphx::from_value<expr>(v);
    EXPECT(e == e2);
}

// ---- eval_optimals tests ----

TEST_CASE(var_with_optimals)
{
    auto x = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}, int64_t{3}});
    EXPECT(x.name() == "variable");
    EXPECT(x.eval({{x, int64_t{5}}}) == scalar{int64_t{5}});
}

TEST_CASE(var_with_constraint_and_optimals)
{
    auto x = var("x", interval{int64_t{0}, int64_t{10}}, std::set<scalar>{int64_t{1}, int64_t{5}});
    EXPECT(x.name() == "variable");
    EXPECT(x.eval({{x, int64_t{3}}}) == scalar{int64_t{3}});
}

// A name has to round trip through parse, since that is how a symbolic shape is spelled in
// generated code.
TEST_CASE(var_name_must_be_an_identifier)
{
    EXPECT(test::throws([] { return var("input.1_d0"); }));
    EXPECT(test::throws([] { return var("0_d0"); }));
    EXPECT(test::throws([] { return var("has space"); }));
    // The check applies to every overload, not just the bare one.
    EXPECT(test::throws([] { return var("input.1", interval{int64_t{1}, int64_t{8}}); }));
    EXPECT(test::throws(
        [] { return var("input.1", std::vector<interval>{interval{int64_t{1}, int64_t{8}}}); }));
    EXPECT(parse(to_string(var("_n0"))) == var("_n0"));
}

TEST_CASE(symbol_name_registry_sanitizes_external_names)
{
    migraphx::sym::symbol_name_registry names;
    EXPECT(names.resolve("input.1") == "input_1");
    EXPECT(names.resolve("2d") == "s2d");
    EXPECT(names.resolve("_n") == "s_n");
    EXPECT(names.resolve("") == "s");

    migraphx::sym::symbol_name_registry canonical_names;
    EXPECT(canonical_names.resolve("batch_size") == "batch_size");
}

TEST_CASE(symbol_name_registry_resolves_collisions_stably)
{
    migraphx::sym::symbol_name_registry names;
    EXPECT(names.resolve("batch.size") == "batch_size");
    EXPECT(names.resolve("batch.size") == "batch_size");
    EXPECT(names.resolve("batch_size") == "batch_size_2");
    EXPECT(names.resolve("batch-size") == "batch_size_3");
}

TEST_CASE(symbol_name_registry_allocates_unique_names)
{
    migraphx::sym::symbol_name_registry names;
    EXPECT(names.resolve("main_NonMaxSuppression_5") == "main_NonMaxSuppression_5");
    EXPECT(names.allocate("main_NonMaxSuppression_5") == "main_NonMaxSuppression_5_2");
    EXPECT(names.allocate("main.NonMaxSuppression.5") == "main_NonMaxSuppression_5_3");
    EXPECT(names.resolve("main.NonMaxSuppression.5") == "main_NonMaxSuppression_5_4");
    EXPECT(names.resolve("main.NonMaxSuppression.5") == "main_NonMaxSuppression_5_4");
}

// A double has to read back as the same value, which the six significant digits a stream
// defaults to cannot promise.
TEST_CASE(scalar_to_string_round_trips)
{
    EXPECT(to_string(lit(int64_t{42})) == "42");
    EXPECT(to_string(lit(3.14)) == "3.14");
    for(double d : {3.14, 0.1, 1.0 / 3.0, 1e-9, 1.7976931348623157})
    {
        auto e = lit(d);
        EXPECT(parse(to_string(e)) == e);
    }
}

// Adding two same-named variables merges their metadata by unioning the constraint sets, so this
// is the only spelling for the result.
TEST_CASE(var_with_multiple_constraints_matches_merge)
{
    auto c1 = interval{int64_t{1}, int64_t{20}};
    auto c2 = interval{int64_t{2}, int64_t{10}};
    // x{1,20} + x{2,10} folds to 2*x, where x asserts both intervals.
    auto merged = var("x", c1) + var("x", c2);
    EXPECT(merged == lit(2) * var("x", std::vector<interval>{c1, c2}));
}

// The constraint set is canonicalized, so the order it is given in does not change the variable.
TEST_CASE(var_with_multiple_constraints_normalized)
{
    auto c1 = interval{int64_t{1}, int64_t{20}};
    auto c2 = interval{int64_t{2}, int64_t{10}};
    EXPECT(var("x", std::vector<interval>{c2, c1}) == var("x", std::vector<interval>{c1, c2}));
    // A repeated assertion is the same as stating it once.
    EXPECT(var("x", std::vector<interval>{c1, c1}) == var("x", c1));
}

TEST_CASE(var_with_multiple_constraints_serializes)
{
    auto x = var(
        "x",
        std::vector<interval>{interval{int64_t{1}, int64_t{20}}, interval{int64_t{2}, int64_t{10}}},
        std::set<scalar>{int64_t{4}});
    EXPECT(migraphx::from_value<expr>(migraphx::to_value(x)) == x);
}

TEST_CASE(var_with_invalid_constraint_throws)
{
    EXPECT(test::throws(
        [] { return var("x", std::vector<interval>{interval{int64_t{10}, int64_t{1}}}); }));
}

TEST_CASE(eval_optimals_literal)
{
    auto e      = lit(42);
    auto result = e.eval_optimals();
    EXPECT(result == std::set<scalar>{int64_t{42}});
}

TEST_CASE(eval_optimals_single_var)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}, int64_t{3}});
    auto result = x.eval_optimals();
    EXPECT(result == std::set<scalar>{int64_t{1}, int64_t{2}, int64_t{3}});
}

TEST_CASE(eval_optimals_var_plus_lit)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}});
    auto e      = x + lit(10);
    auto result = e.eval_optimals();
    EXPECT(result == std::set<scalar>{int64_t{11}, int64_t{12}});
}

TEST_CASE(eval_optimals_var_times_lit)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}, int64_t{5}});
    auto e      = x * lit(2);
    auto result = e.eval_optimals();
    EXPECT(result == std::set<scalar>{int64_t{4}, int64_t{6}, int64_t{10}});
}

TEST_CASE(eval_optimals_two_vars)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}});
    auto y      = var("y", interval{}, std::set<scalar>{int64_t{10}, int64_t{20}});
    auto e      = x + y;
    auto result = e.eval_optimals();
    // Cartesian product: (1,10), (1,20), (2,10), (2,20) -> 11, 21, 12, 22
    EXPECT(result == std::set<scalar>{int64_t{11}, int64_t{12}, int64_t{21}, int64_t{22}});
}

TEST_CASE(eval_optimals_two_vars_multiply)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}});
    auto y      = var("y", interval{}, std::set<scalar>{int64_t{5}, int64_t{7}});
    auto e      = x * y;
    auto result = e.eval_optimals();
    // 2*5=10, 2*7=14, 3*5=15, 3*7=21
    EXPECT(result == std::set<scalar>{int64_t{10}, int64_t{14}, int64_t{15}, int64_t{21}});
}

TEST_CASE(eval_optimals_compound)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}});
    auto e      = x * x + lit(1);
    auto result = e.eval_optimals();
    // x=1: 1*1+1=2, x=2: 2*2+1=5
    EXPECT(result == std::set<scalar>{int64_t{2}, int64_t{5}});
}

TEST_CASE(eval_optimals_duplicate_results)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{-1}});
    auto e      = x * x;
    auto result = e.eval_optimals();
    // Both 1*1 and (-1)*(-1) = 1, so result should have single element
    EXPECT(result == std::set<scalar>{int64_t{1}});
}

TEST_CASE(eval_optimals_double_values)
{
    auto x      = var("x", interval{}, std::set<scalar>{1.0, 2.0, 3.0});
    auto e      = x * lit(0.5);
    auto result = e.eval_optimals();
    EXPECT(result == std::set<scalar>{0.5, 1.0, 1.5});
}

TEST_CASE(eval_optimals_three_vars)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}});
    auto y      = var("y", interval{}, std::set<scalar>{int64_t{10}});
    auto z      = var("z", interval{}, std::set<scalar>{int64_t{100}, int64_t{200}});
    auto e      = x + y + z;
    auto result = e.eval_optimals();
    // x=1,y=10,z=100: 111, x=1,y=10,z=200: 211, x=2,y=10,z=100: 112, x=2,y=10,z=200: 212
    EXPECT(result == std::set<scalar>{int64_t{111}, int64_t{112}, int64_t{211}, int64_t{212}});
}

TEST_CASE(eval_optimals_h_squared)
{
    auto h      = var("h", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}});
    auto e      = h * h;
    auto result = e.eval_optimals();
    // Same variable: paired, not cross-producted: 2*2=4, 3*3=9
    EXPECT(result == std::set<scalar>{int64_t{4}, int64_t{9}});
}

TEST_CASE(eval_optimals_h_cubed)
{
    auto h      = var("h", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}});
    auto e      = h * h * h;
    auto result = e.eval_optimals();
    // Same variable: 2^3=8, 3^3=27
    EXPECT(result == std::set<scalar>{int64_t{8}, int64_t{27}});
}

TEST_CASE(eval_optimals_h_plus_one_times_h)
{
    auto h      = var("h", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}});
    auto e      = (h + lit(1)) * h;
    auto result = e.eval_optimals();
    // Same variable across subtrees: h=2: (2+1)*2=6, h=3: (3+1)*3=12
    EXPECT(result == std::set<scalar>{int64_t{6}, int64_t{12}});
}

TEST_CASE(eval_optimals_h_squared_plus_w)
{
    auto h      = var("h", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}});
    auto w      = var("w", interval{}, std::set<scalar>{int64_t{5}, int64_t{7}});
    auto e      = h * h + w;
    auto result = e.eval_optimals();
    // h*h paired: {4, 9}; cross with w: 4+5=9, 4+7=11, 9+5=14, 9+7=16
    EXPECT(result == std::set<scalar>{int64_t{9}, int64_t{11}, int64_t{14}, int64_t{16}});
}

TEST_CASE(eval_optimals_h_times_w_with_lit)
{
    auto h      = var("h", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}});
    auto w      = var("w", interval{}, std::set<scalar>{int64_t{5}, int64_t{7}});
    auto e      = h * w * lit(10);
    auto result = e.eval_optimals();
    // Different vars cross-product, then *10: (2*5, 2*7, 3*5, 3*7)*10 = (100,140,150,210)
    EXPECT(result == std::set<scalar>{int64_t{100}, int64_t{140}, int64_t{150}, int64_t{210}});
}

TEST_CASE(eval_optimals_independent_subtrees)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}});
    auto y      = var("y", interval{}, std::set<scalar>{int64_t{4}, int64_t{5}});
    auto e      = (x + lit(1)) * (y + lit(1));
    auto result = e.eval_optimals();
    // (x+1) ranges over {3,4}, (y+1) ranges over {5,6}; cartesian product: 15,18,20,24
    EXPECT(result == std::set<scalar>{int64_t{15}, int64_t{18}, int64_t{20}, int64_t{24}});
}

TEST_CASE(eval_optimals_shared_subexpr)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}});
    auto sub    = x + lit(1);
    auto e      = sub * sub;
    auto result = e.eval_optimals();
    // Shared subexpression with same x: x=2: 3*3=9, x=3: 4*4=16
    EXPECT(result == std::set<scalar>{int64_t{9}, int64_t{16}});
}

TEST_CASE(eval_optimals_x_plus_x_times_x)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}, int64_t{3}});
    auto e      = (x + x) * x;
    auto result = e.eval_optimals();
    // Same variable everywhere: x=1: 2*1=2, x=2: 4*2=8, x=3: 6*3=18
    EXPECT(result == std::set<scalar>{int64_t{2}, int64_t{8}, int64_t{18}});
}

TEST_CASE(eval_optimals_two_squares_summed)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}});
    auto y      = var("y", interval{}, std::set<scalar>{int64_t{5}, int64_t{7}});
    auto e      = x * x + y * y;
    auto result = e.eval_optimals();
    // x*x in {4,9} crossed with y*y in {25,49}: 29, 53, 34, 58
    EXPECT(result == std::set<scalar>{int64_t{29}, int64_t{34}, int64_t{53}, int64_t{58}});
}

TEST_CASE(eval_optimals_lit_times_var)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{2}, int64_t{3}, int64_t{5}});
    auto e      = lit(3) * x;
    auto result = e.eval_optimals();
    // Single variable scaled by literal: 6, 9, 15
    EXPECT(result == std::set<scalar>{int64_t{6}, int64_t{9}, int64_t{15}});
}

TEST_CASE(eval_optimals_three_vars_disjoint)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}});
    auto y      = var("y", interval{}, std::set<scalar>{int64_t{3}, int64_t{4}});
    auto z      = var("z", interval{}, std::set<scalar>{int64_t{10}, int64_t{20}});
    auto e      = x * y + z;
    auto result = e.eval_optimals();
    // Disjoint vars -> full cartesian: x*y in {3,4,6,8} crossed with z in {10,20}
    EXPECT(result == std::set<scalar>{int64_t{13},
                                      int64_t{14},
                                      int64_t{16},
                                      int64_t{18},
                                      int64_t{23},
                                      int64_t{24},
                                      int64_t{26},
                                      int64_t{28}});
}

TEST_CASE(eval_optimals_three_vars_x_shared)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}});
    auto y      = var("y", interval{}, std::set<scalar>{int64_t{3}, int64_t{4}});
    auto z      = var("z", interval{}, std::set<scalar>{int64_t{5}, int64_t{6}});
    auto e      = x * y + x * z;
    auto result = e.eval_optimals();
    // x is shared between the two terms, so y and z range independently per x.
    // x=1: (1*y)+(1*z) for y in {3,4}, z in {5,6} -> {3+5, 3+6, 4+5, 4+6} = {8, 9, 9, 10}
    // x=2: (2*y)+(2*z) for y in {3,4}, z in {5,6} -> {6+10, 6+12, 8+10, 8+12} = {16,18,18,20}
    EXPECT(result ==
           std::set<scalar>{
               int64_t{8}, int64_t{9}, int64_t{10}, int64_t{16}, int64_t{18}, int64_t{20}});
}

TEST_CASE(eval_optimals_four_vars_disjoint)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}});
    auto y      = var("y", interval{}, std::set<scalar>{int64_t{3}});
    auto z      = var("z", interval{}, std::set<scalar>{int64_t{5}});
    auto w      = var("w", interval{}, std::set<scalar>{int64_t{7}, int64_t{8}});
    auto e      = x * y + z * w;
    auto result = e.eval_optimals();
    // x*y in {3, 6} crossed with z*w in {35, 40}: 38, 43, 41, 46
    EXPECT(result == std::set<scalar>{int64_t{38}, int64_t{41}, int64_t{43}, int64_t{46}});
}

TEST_CASE(eval_optimals_four_vars_x_shared_three_ways)
{
    auto x      = var("x", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}});
    auto y      = var("y", interval{}, std::set<scalar>{int64_t{3}});
    auto z      = var("z", interval{}, std::set<scalar>{int64_t{5}});
    auto w      = var("w", interval{}, std::set<scalar>{int64_t{7}});
    auto e      = x * y + x * z + x * w;
    auto result = e.eval_optimals();
    // x appears in every term, so all terms must agree: x*(3+5+7) = x*15 -> {15, 30}
    EXPECT(result == std::set<scalar>{int64_t{15}, int64_t{30}});
}

TEST_CASE(eval_optimals_four_vars_two_pairs_shared)
{
    auto a      = var("a", interval{}, std::set<scalar>{int64_t{1}, int64_t{2}});
    auto b      = var("b", interval{}, std::set<scalar>{int64_t{3}, int64_t{4}});
    auto c      = var("c", interval{}, std::set<scalar>{int64_t{10}, int64_t{20}});
    auto d      = var("d", interval{}, std::set<scalar>{int64_t{100}});
    auto e      = a * b + a * c + b * d;
    auto result = e.eval_optimals();
    // a is shared in first two terms; b is shared with the third; c and d are independent.
    // Effective: a*(b+c) + b*d, with a in {1,2}, b in {3,4}, c in {10,20}, d=100.
    // a=1,b=3,c=10: 1*(3+10) + 3*100 = 13 + 300 = 313
    // a=1,b=3,c=20: 1*(3+20) + 3*100 = 23 + 300 = 323
    // a=1,b=4,c=10: 1*(4+10) + 4*100 = 14 + 400 = 414
    // a=1,b=4,c=20: 1*(4+20) + 4*100 = 24 + 400 = 424
    // a=2,b=3,c=10: 2*(3+10) + 3*100 = 26 + 300 = 326
    // a=2,b=3,c=20: 2*(3+20) + 3*100 = 46 + 300 = 346
    // a=2,b=4,c=10: 2*(4+10) + 4*100 = 28 + 400 = 428
    // a=2,b=4,c=20: 2*(4+20) + 4*100 = 48 + 400 = 448
    EXPECT(result == std::set<scalar>{int64_t{313},
                                      int64_t{323},
                                      int64_t{326},
                                      int64_t{346},
                                      int64_t{414},
                                      int64_t{424},
                                      int64_t{428},
                                      int64_t{448}});
}

// ---- division by zero tests ----

TEST_CASE(div_by_zero_int_throws)
{
    test::throws([&] { var("x") / 0; });
}

TEST_CASE(div_by_zero_double_throws)
{
    test::throws([&] { var("x") / 0.0; });
}

TEST_CASE(div_by_zero_lit_throws)
{
    test::throws([&] { lit(5) / lit(0); });
}

// ---- ceiling division tests ----

TEST_CASE(ceildiv_eval)
{
    auto x = var("x");
    auto y = var("y");
    auto e = (x + y - 1) / y;
    // ceil(7/3) = 3: (7+3-1)/3 = 9/3 = 3
    EXPECT(e.eval({{x, int64_t{7}}, {y, int64_t{3}}}) == scalar{int64_t{3}});
    // ceil(8/4) = 2: (8+4-1)/4 = 11/4 = 2
    EXPECT(e.eval({{x, int64_t{8}}, {y, int64_t{4}}}) == scalar{int64_t{2}});
    // ceil(9/4) = 3: (9+4-1)/4 = 12/4 = 3
    EXPECT(e.eval({{x, int64_t{9}}, {y, int64_t{4}}}) == scalar{int64_t{3}});
    // ceil(1/1) = 1: (1+1-1)/1 = 1
    EXPECT(e.eval({{x, int64_t{1}}, {y, int64_t{1}}}) == scalar{int64_t{1}});
    // ceil(10/5) = 2: (10+5-1)/5 = 14/5 = 2
    EXPECT(e.eval({{x, int64_t{10}}, {y, int64_t{5}}}) == scalar{int64_t{2}});
    // ceil(11/5) = 3: (11+5-1)/5 = 15/5 = 3
    EXPECT(e.eval({{x, int64_t{11}}, {y, int64_t{5}}}) == scalar{int64_t{3}});
}

TEST_CASE(ceildiv_to_string)
{
    auto x = var("x");
    auto y = var("y");
    auto e = (x + y - 1) / y;
    auto s = e.to_string();
    // Just verify it produces something reasonable and roundtrips eval
    EXPECT(not s.empty());
}

TEST_CASE(interval_contains)
{
    interval bounds{int64_t{1}, int64_t{5}};
    EXPECT(bounds.contains(int64_t{1}));
    EXPECT(bounds.contains(int64_t{3}));
    EXPECT(bounds.contains(int64_t{5}));
    EXPECT(not bounds.contains(int64_t{0}));
    EXPECT(not bounds.contains(int64_t{6}));
}

TEST_CASE(fixed_value_literal)
{
    auto result = fixed_value(lit(5));
    EXPECT(result.has_value());
    EXPECT(*result == scalar{int64_t{5}});
}

TEST_CASE(fixed_value_singleton_expression)
{
    auto result = fixed_value(var("x", interval{int64_t{5}, int64_t{5}}));
    EXPECT(result.has_value());
    EXPECT(*result == scalar{int64_t{5}});
}

TEST_CASE(fixed_value_compound_singleton_expression)
{
    auto x      = var("x", interval{int64_t{5}, int64_t{5}});
    auto result = fixed_value((x * 2) + 1);
    EXPECT(result.has_value());
    EXPECT(*result == scalar{int64_t{11}});
}

TEST_CASE(fixed_value_rejects_collapsed_compound_interval)
{
    auto x         = var("x", interval{int64_t{0}, int64_t{10}});
    auto remainder = x - ((x / 2) * 2);
    EXPECT(not fixed_value(remainder).has_value());
}

TEST_CASE(fixed_value_indeterminate)
{
    EXPECT(not fixed_value(var("x", interval{int64_t{1}, int64_t{5}})).has_value());
    EXPECT(not fixed_value(var("x")).has_value());
    EXPECT(not fixed_value(expr{}).has_value());
}

TEST_CASE(provable_equal_same_symbol)
{
    auto x      = var("x");
    auto result = provable_equal(x + 1, x + 1);
    EXPECT(result.has_value() and *result);
}

TEST_CASE(provable_equal_disjoint_ranges)
{
    auto x      = var("x", interval{int64_t{1}, int64_t{5}});
    auto y      = var("y", interval{int64_t{10}, int64_t{20}});
    auto result = provable_equal(x, y);
    EXPECT(result.has_value() and not *result);
}

TEST_CASE(provable_equal_disjoint_compound_range)
{
    auto x      = var("x", interval{int64_t{1}, int64_t{64}});
    auto result = provable_equal(x + lit(16), lit(-1));
    EXPECT(result.has_value() and not *result);
}

TEST_CASE(provable_equal_fixed_expressions)
{
    auto x = var("x", interval{int64_t{5}, int64_t{5}});
    EXPECT(provable_equal(x + 1, lit(6)).value_or(false));
    EXPECT(not provable_equal(x + 1, lit(7)).value_or(true));
}

TEST_CASE(provable_equal_rejects_collapsed_compound_interval)
{
    auto x         = var("x", interval{int64_t{0}, int64_t{10}});
    auto remainder = x - ((x / 2) * 2);
    EXPECT(not provable_equal(remainder, lit(1)).has_value());
}

TEST_CASE(provable_equal_indeterminate)
{
    auto x = var("x", interval{int64_t{1}, int64_t{10}});
    auto y = var("y", interval{int64_t{5}, int64_t{15}});
    EXPECT(not provable_equal(x, y).has_value());
    EXPECT(not provable_equal(expr{}, expr{}).has_value());
}

TEST_CASE(provable_less_equal_results)
{
    EXPECT(provable_less_equal(lit(2), lit(5)).value_or(false));
    EXPECT(provable_less_equal(lit(5), lit(5)).value_or(false));
    EXPECT(not provable_less_equal(lit(7), lit(5)).value_or(true));

    auto x = var("x", interval{int64_t{1}, int64_t{10}});
    auto y = var("y", interval{int64_t{5}, int64_t{15}});
    EXPECT(not provable_less_equal(x, y).has_value());
    EXPECT(not provable_less_equal(expr{}, expr{}).has_value());
    EXPECT(provable_less_equal(var("unbounded"), lit(20), interval{int64_t{1}, int64_t{10}})
               .value_or(false));
}

TEST_CASE(provable_less_equal_nested_min)
{
    auto x      = var("x");
    auto y      = var("y");
    auto z      = var("z");
    auto result = provable_less_equal(min(y, min(z, x)), x);
    EXPECT(result.has_value() and *result);
}

// ---- strict_less tests ----

TEST_CASE(strict_less_literals_true)
{
    auto r = strict_less(lit(2), lit(5));
    EXPECT(r.has_value() and *r);
}

TEST_CASE(strict_less_literals_false_equal)
{
    auto r = strict_less(lit(5), lit(5));
    EXPECT(r.has_value() and not *r);
}

TEST_CASE(strict_less_literals_false_greater)
{
    auto r = strict_less(lit(7), lit(2));
    EXPECT(r.has_value() and not *r);
}

TEST_CASE(strict_less_literals_double)
{
    auto r = strict_less(lit(1.5), lit(2.5));
    EXPECT(r.has_value() and *r);
}

TEST_CASE(strict_less_self)
{
    auto x = var("x");
    auto r = strict_less(x, x);
    EXPECT(r.has_value() and not *r);
}

TEST_CASE(strict_less_nested_min_max)
{
    auto x = var("x");
    auto y = var("y");
    auto z = var("z");

    auto x_less_nested_min = strict_less(x, min(y, min(z, x)));
    EXPECT(x_less_nested_min.has_value() and not *x_less_nested_min);

    auto nested_max_less_x = strict_less(max(y, max(z, x)), x);
    EXPECT(nested_max_less_x.has_value() and not *nested_max_less_x);

    auto low0 = var("low0", {1, 2});
    auto low1 = var("low1", {1, 2});

    auto min_less_three = strict_less(min(x, low0), lit(3));
    EXPECT(min_less_three.has_value() and *min_less_three);
    auto min_less_zero = strict_less(min(low0, low1), lit(0));
    EXPECT(min_less_zero.has_value() and not *min_less_zero);

    auto max_less_three = strict_less(max(low0, low1), lit(3));
    EXPECT(max_less_three.has_value() and *max_less_three);
    auto three_less_max = strict_less(lit(3), max(low0, low1));
    EXPECT(three_less_max.has_value() and not *three_less_max);

    auto zero_less_min = strict_less(lit(0), min(low0, low1));
    EXPECT(zero_less_min.has_value() and *zero_less_min);
    auto zero_less_max = strict_less(lit(0), max(x, low0));
    EXPECT(zero_less_max.has_value() and *zero_less_max);
}

TEST_CASE(strict_less_var_plus_one)
{
    // x < x + 1 is always true via algebraic simplification, no constraint needed
    auto x = var("x");
    auto r = strict_less(x, x + 1);
    EXPECT(r.has_value() and *r);
}

TEST_CASE(strict_less_var_minus_one)
{
    // x + 1 < x is always false via algebraic simplification, no constraint needed
    auto x = var("x");
    auto r = strict_less(x + 1, x);
    EXPECT(r.has_value() and not *r);
}

TEST_CASE(strict_less_var_equal_expr)
{
    // x + 1 < 1 + x : (1+x) - (x+1) = 0, so a >= b always => false
    auto x = var("x");
    auto r = strict_less(x + 1, 1 + x);
    EXPECT(r.has_value() and not *r);
}

TEST_CASE(strict_less_disjoint_ranges_true)
{
    auto x = var("x", interval{int64_t{1}, int64_t{5}});
    auto y = var("y", interval{int64_t{10}, int64_t{20}});
    auto r = strict_less(x, y);
    EXPECT(r.has_value() and *r);
}

TEST_CASE(strict_less_disjoint_ranges_false)
{
    auto x = var("x", interval{int64_t{10}, int64_t{20}});
    auto y = var("y", interval{int64_t{1}, int64_t{5}});
    auto r = strict_less(x, y);
    EXPECT(r.has_value() and not *r);
}

TEST_CASE(strict_less_overlapping_ranges_indeterminate)
{
    auto x = var("x", interval{int64_t{1}, int64_t{10}});
    auto y = var("y", interval{int64_t{5}, int64_t{15}});
    auto r = strict_less(x, y);
    EXPECT(not r.has_value());
}

TEST_CASE(strict_less_truncated_ratio_indeterminate)
{
    auto x = var("x", interval{int64_t{2}, int64_t{4}});
    EXPECT(not strict_less(lit(3), x).has_value());
    EXPECT(not strict_less(x, lit(3)).has_value());
}

TEST_CASE(strict_less_touching_ranges_indeterminate)
{
    // x in [1,5], y in [5,10]: at x=5,y=5 they're equal, so x<y not guaranteed
    auto x = var("x", interval{int64_t{1}, int64_t{5}});
    auto y = var("y", interval{int64_t{5}, int64_t{10}});
    auto r = strict_less(x, y);
    EXPECT(not r.has_value());
}

TEST_CASE(strict_less_var_lit_in_range)
{
    auto x = var("x", interval{int64_t{1}, int64_t{10}});
    auto r = strict_less(x, lit(20));
    EXPECT(r.has_value() and *r);
}

TEST_CASE(strict_less_var_lit_below_range)
{
    auto x = var("x", interval{int64_t{5}, int64_t{10}});
    auto r = strict_less(x, lit(3));
    EXPECT(r.has_value() and not *r);
}

TEST_CASE(strict_less_unconstrained_var_indeterminate)
{
    auto x = var("x");
    auto y = var("y");
    // both fall back to the same default range, so the order is not determinable
    auto r = strict_less(x, y, interval{int64_t{0}, int64_t{100}});
    EXPECT(not r.has_value());
}

TEST_CASE(strict_less_with_var_constraints)
{
    auto x = var("x", {int64_t{1}, int64_t{5}});
    auto y = var("y", {int64_t{10}, int64_t{20}});
    auto r = strict_less(x, y);
    EXPECT(r.has_value() and *r);
}

TEST_CASE(strict_less_empty_indeterminate)
{
    expr e;
    auto r = strict_less(e, lit(1));
    EXPECT(not r.has_value());
}

TEST_CASE(strict_less_default_bounds_true)
{
    auto x = var("x");
    // unbound x falls back to default [10, 20], so 5 < x always
    auto r = strict_less(lit(5), x, interval{int64_t{10}, int64_t{20}});
    EXPECT(r.has_value() and *r);
}

TEST_CASE(strict_less_default_bounds_indeterminate)
{
    auto x = var("x");
    auto y = var("y");
    // both unbound vars share the same default [1, 10]; x < y not guaranteed
    auto r = strict_less(x, y, interval{int64_t{1}, int64_t{10}});
    EXPECT(not r.has_value());
}

TEST_CASE(strict_less_constraint_overrides_default)
{
    auto x = var("x", {int64_t{1}, int64_t{5}});
    auto y = var("y"); // unbound -> default [10, 20]
    // x uses its own [1,5], y falls back to [10,20], so x < y always
    auto r = strict_less(x, y, interval{int64_t{10}, int64_t{20}});
    EXPECT(r.has_value() and *r);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
