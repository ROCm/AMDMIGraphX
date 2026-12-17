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
#include <cstdint>
#include <limits>
#include <sstream>
#include <utility>
#include "test.hpp"

using se       = migraphx::sym::expr;
using interval = migraphx::sym::interval;
using migraphx::sym::lit;
using migraphx::sym::parse;
using migraphx::sym::strict_less;
using migraphx::sym::var;

// ===================================================================
// Tier 1: Expression construction and canonicalization
// ===================================================================

TEST_CASE(construct_integer)
{
    EXPECT(lit(0).to_string() == "0");
    EXPECT(lit(1).to_string() == "1");
    EXPECT(lit(42).to_string() == "42");
}

TEST_CASE(construct_symbol)
{
    EXPECT(var("h").to_string() == "h");
    EXPECT(var("batch_size").to_string() == "batch_size");
}

TEST_CASE(construct_empty)
{
    se e;
    EXPECT(e.empty());
    EXPECT(e.to_string().empty());
}

TEST_CASE(construct_empty_var_name_throws)
{
    EXPECT(test::throws([&] { var(""); }));
}

TEST_CASE(add_identity)
{
    auto h = var("h");
    EXPECT(h + 0 == h);
    EXPECT(0 + h == h);
}

TEST_CASE(add_commutativity)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(h + w == w + h);
}

TEST_CASE(add_like_term_folding)
{
    auto h = var("h");
    auto r = h + h;
    EXPECT(r == 2 * h);
}

TEST_CASE(add_fold_same_name_different_metadata)
{
    // x{2,10} + x folds to 2*x despite the metadata mismatch.
    auto x1 = var("x", {2, 10});
    auto x2 = var("x");
    EXPECT(x1 + x2 == 2 * x1);
    // Order-independent: x + x{2,10} folds the same way.
    EXPECT(x2 + x1 == x1 + x2);
}

TEST_CASE(add_fold_intersects_constraints)
{
    // Merged constraint is the intersection of the two: [2,10] n [5,20] = [5,10].
    auto a = var("x", {2, 10});
    auto b = var("x", {5, 20});
    auto r = a + b; // 2*x with x constrained to [5,10]
    EXPECT(r.eval_interval_default() == interval{10, 20});
}

TEST_CASE(add_fold_disjoint_constraints_take_hull)
{
    // Disjoint constraints fall back to the convex hull: [2,4] U [8,10] -> [2,10].
    auto a = var("x", {2, 4});
    auto b = var("x", {8, 10});
    auto r = a + b; // 2*x with x in the hull [2,10]
    EXPECT(r.eval_interval_default() == interval{4, 20});
}

TEST_CASE(add_fold_unions_optimals)
{
    // Optimals are unioned across the merged occurrences.
    auto a = var("x", interval{1, 10}, std::set<migraphx::sym::scalar>{int64_t{2}, int64_t{4}});
    auto b = var("x", interval{1, 10}, std::set<migraphx::sym::scalar>{int64_t{4}, int64_t{8}});
    auto r = a + b; // 2*x, optimals {2,4,8} -> doubled {4,8,16}
    EXPECT(r.eval_optimals_uint() == std::set<std::size_t>{4, 8, 16});
}

TEST_CASE(add_fold_three_way_order_independent)
{
    // Three occurrences, one disjoint pair ([1,3] vs [5,7]): folding must be
    // order-independent. Intersect-all is empty, so the result is the hull of
    // all three: [1,7]. Both orders must agree.
    auto a  = var("x", {1, 3});
    auto b  = var("x", {5, 7});
    auto c  = var("x", {2, 6});
    auto e1 = a + b + c;
    auto e2 = c + b + a;
    EXPECT(e1 == e2);
    EXPECT(e1.eval_interval_default() == interval{3, 21}); // 3 * hull[1,7]
}

TEST_CASE(add_fold_three_way_overlapping_intersects)
{
    // All pairwise overlapping -> intersection is non-empty ([2,3]); the result
    // is order-independent and equals the intersection, not a hull.
    auto a  = var("x", {1, 3});
    auto b  = var("x", {2, 5});
    auto c  = var("x", {2, 8});
    auto e1 = a + b + c;
    auto e2 = c + a + b;
    EXPECT(e1 == e2);
    EXPECT(e1.eval_interval_default() == interval{6, 9}); // 3 * [2,3]
}

TEST_CASE(add_fold_merged_constraints_round_trip)
{
    // A node carrying a merged (multi-interval) constraint set survives
    // serialization: the canonical sorted form compares equal after a round trip.
    auto e = var("x", {1, 3}) + var("x", {5, 7});
    auto v = migraphx::to_value(e);
    auto r = migraphx::from_value<se>(v);
    EXPECT(r == e);
}

TEST_CASE(add_constant_folding)
{
    EXPECT(lit(3) + lit(5) == lit(8));
    EXPECT(lit(0) + lit(0) == lit(0));
}

TEST_CASE(add_flattening)
{
    auto h = var("h");
    auto w = var("w");
    auto c = var("c");
    auto r = (h + w) + c;
    auto s = h + (w + c);
    auto t = (c + h) + w;
    EXPECT(r == s);
    EXPECT(s == t);
}

TEST_CASE(add_mixed)
{
    auto h = var("h");
    auto r = h + 3 + h + 2;
    EXPECT(r == 2 * h + 5);
    auto r2 = h + h;
    EXPECT(r2 + 5 == 2 * h + 5);
}

TEST_CASE(add_cancellation)
{
    auto h = var("h");
    EXPECT(h + (-1 * h) == lit(0));
}

TEST_CASE(sub_identity)
{
    auto h = var("h");
    EXPECT(h - 0 == h);
}

TEST_CASE(sub_self)
{
    auto h = var("h");
    EXPECT(h - h == lit(0));
}

TEST_CASE(sub_constant_folding) { EXPECT(lit(10) - lit(3) == lit(7)); }

TEST_CASE(sub_produces_negation)
{
    auto h = var("h");
    EXPECT(-1 * h == lit(0) - h);
    EXPECT(3 - h == lit(0) - h + 3);
}

TEST_CASE(neg_integer)
{
    auto r = lit(0) - 5;
    EXPECT(r == lit(-5));
}

TEST_CASE(neg_double_negation)
{
    auto h = var("h");
    auto r = 0 - (-1 * h);
    EXPECT(r == h);
}

TEST_CASE(mul_identity)
{
    auto h = var("h");
    EXPECT(h * 1 == h);
    EXPECT(1 * h == h);
}

TEST_CASE(mul_zero)
{
    auto h = var("h");
    EXPECT(h * 0 == lit(0));
    EXPECT(0 * h == lit(0));
}

TEST_CASE(mul_constant_folding) { EXPECT(lit(3) * lit(7) == lit(21)); }

TEST_CASE(mul_commutativity)
{
    auto a = var("a");
    auto b = var("b");
    EXPECT(b * a == a * b);
}

TEST_CASE(mul_coefficient_accumulation)
{
    auto h = var("h");
    auto r = 2 * h * 3;
    EXPECT(r == 6 * h);
}

TEST_CASE(mul_flattening)
{
    auto h = var("h");
    auto w = var("w");
    auto c = var("c");
    auto r = (h * w) * c;
    auto s = h * (w * c);
    auto t = (c * h) * w;
    EXPECT(r == s);
    EXPECT(s == t);
}

TEST_CASE(mul_distributive)
{
    auto h = var("h");
    auto r = 2 * (h + 1);
    EXPECT(r == 2 * h + 2);
}

TEST_CASE(tdiv_identity)
{
    auto h = var("h");
    EXPECT(h / 1 == h);
}

TEST_CASE(tdiv_constant_folding)
{
    EXPECT(lit(7) / lit(2) == lit(3));
    EXPECT(lit(6) / lit(3) == lit(2));
    EXPECT(lit(0) / lit(5) == lit(0));
}

TEST_CASE(tdiv_exact_coefficient_cancel)
{
    auto n = var("n");
    auto r = (6 * n) / 3;
    EXPECT(r == 2 * n);
}

TEST_CASE(tdiv_non_simplifiable)
{
    auto h = var("h");
    auto r = (h - 1) / 2;
    EXPECT(r == (h - 1) / 2);
}

TEST_CASE(tdiv_division_by_zero)
{
    EXPECT(test::throws([&] { var("h") / 0; }));
}

TEST_CASE(add_scaled_subtraction)
{
    auto h = var("h");
    EXPECT(2 * h - h == h);
    EXPECT(3 * h - 2 * h == h);
    EXPECT(h + h + h == 3 * h);
}

TEST_CASE(add_of_two_adds)
{
    auto h = var("h");
    auto r = (h + 1) + (h + 2);
    EXPECT(r == 2 * h + 3);
}

TEST_CASE(sub_strip_constant)
{
    auto h = var("h");
    EXPECT((h + 1) - h == lit(1));
}

TEST_CASE(sub_of_two_adds)
{
    auto h = var("h");
    auto r = (h + 1) - (h + 2);
    EXPECT(r == lit(-1));
}

TEST_CASE(mul_zero_propagation)
{
    auto h = var("h");
    EXPECT(50 * (h - h) == lit(0));
}

TEST_CASE(add_chain_constant_cancel)
{
    auto h = var("h");
    auto r = lit(2) - h - lit(2);
    EXPECT(r == -1 * h);
}

TEST_CASE(neg_of_sum_distributes)
{
    auto h = var("h");
    auto r = lit(-1) * (h + 1);
    EXPECT(r == -1 * h - 1);
}

TEST_CASE(neg_of_product_double)
{
    auto hw  = var("h") * var("w");
    auto neg = 0 - hw;
    EXPECT(neg == lit(0) - hw);
    auto dbl = 0 - neg;
    EXPECT(dbl == hw);
}

TEST_CASE(neg_of_neg_mul_canonicalizes)
{
    auto h   = var("h");
    auto neg = 0 - h;
    EXPECT(neg == lit(-1) * h);
    auto pos = 0 - neg;
    EXPECT(pos == h);
}

TEST_CASE(add_compound_product_like_terms)
{
    auto h  = var("h");
    auto w  = var("w");
    auto hw = h * w;
    auto wh = w * h;
    EXPECT(hw + hw == 2 * hw);
    EXPECT(hw + wh == 2 * hw);
    EXPECT(hw + 2 * hw == 3 * hw);
}

TEST_CASE(add_compound_product_cancellation)
{
    auto hw = var("h") * var("w");
    EXPECT(hw - hw == lit(0));
}

// X*Y and X cancel pairwise: (X*Y - X) - (X*Y - X) == 0
TEST_CASE(sub_compound_product_mixed)
{
    auto x  = var("x");
    auto y  = var("y");
    auto xy = x * y;
    auto r  = xy - x - xy + x;
    EXPECT(r == lit(0));
}

// Duplicate A*B terms fold even when separated by another term
TEST_CASE(add_multi_term_accumulation)
{
    auto a        = var("a");
    auto b        = var("b");
    auto c        = var("c");
    auto r        = a * b + c + a * b;
    auto expected = 2 * (a * b) + c;
    EXPECT(r == expected);
}

TEST_CASE(tdiv_negative_constant_folding)
{
    EXPECT(lit(-7) / lit(2) == lit(-7 / 2));
    EXPECT(lit(-6) / lit(3) == lit(-2));
    EXPECT(lit(7) / lit(-2) == lit(7 / -2));
}

TEST_CASE(tdiv_large_constants)
{
    EXPECT(lit(1000000) / lit(1000) == lit(1000));
    EXPECT(lit(999999) / lit(1000) == lit(999));
}

TEST_CASE(tdiv_zero_numerator)
{
    auto h = var("h");
    EXPECT(lit(0) / h == lit(0));
    EXPECT(lit(0) / (h + 1) == lit(0));
}

TEST_CASE(tdiv_self)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(h / h == lit(1));
    EXPECT((h + 1) / (h + 1) == lit(1));
    EXPECT((h * w) / (h * w) == lit(1));
}

TEST_CASE(tdiv_self_ignores_constraints)
{
    // x / x == 1 even when the two occurrences carry different metadata.
    auto x1 = var("x", {1, 128});
    auto x2 = var("x");
    EXPECT(x1 / x2 == lit(1));
    EXPECT(x2 / x1 == lit(1));
    EXPECT((x1 + 1) / (x2 + 1) == lit(1));
}

TEST_CASE(tdiv_cancel_symbolic_factor)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(2 * h / h == lit(2));
    EXPECT(h * w / h == w);
    EXPECT(h * w / w == h);
    EXPECT(3 * h * w / h == 3 * w);
    EXPECT(3 * h * w / (h * w) == lit(3));
    EXPECT(h * 6 * w / (3 * w) == 2 * h);
    EXPECT(h * h * w / (h * w) == h);
}

TEST_CASE(tdiv_cancel_partial)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(5 * h * w / (2 * h) == 5 * w / lit(2));
    EXPECT(h * h * w / (2 * h) == h * w / lit(2));
}

TEST_CASE(tdiv_cancel_cross_factor)
{
    auto h = var("h");
    auto w = var("w");
    auto c = var("c");
    EXPECT(h * w / (h * c) == w / c);
    EXPECT(h * w / (h * h) == w / h);
}

TEST_CASE(tdiv_distribute_over_sum)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT((2 * h + 4) / 2 == h + 2);
    EXPECT((6 * h + 3 * w + 9) / 3 == 2 * h + w + 3);
    EXPECT((4 * h + 2) / 2 == 2 * h + 1);
    EXPECT((2 * h + 3) / 2 != h);
}

// ===================================================================
// Tier 2: Equality and hashing
// ===================================================================

TEST_CASE(eq_different_values)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(h + 1 != h + 2);
    EXPECT(h != w);
    EXPECT(lit(3) != lit(4));
}

TEST_CASE(eq_empty)
{
    EXPECT(se{} == se{});
    EXPECT(se{} != lit(0));
    EXPECT(lit(0) != se{});
}

TEST_CASE(hash_consistency)
{
    auto h = var("h");
    auto w = var("w");
    auto n = var("n");

    auto check = [](const se& a, const se& b) {
        EXPECT(a == b);
        EXPECT(a.hash() == b.hash());
    };

    check(h + w, w + h);
    check(h * w, w * h);
    check(2 * h + 3, 3 + 2 * h);
    check(h * w * n, n * h * w);
    check((h + 1) * 3, 3 * (h + 1));
    check((h - 1) / 2, (h - 1) / 2);
    check(h + 0, h);
    check(h * 1, h);
    check(lit(5), lit(5));
}

TEST_CASE(hash_literal_outside_int64)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT(lit(inf).hash() == lit(inf).hash());
    EXPECT(lit(-inf).hash() == lit(-inf).hash());
    EXPECT(lit(1e30).hash() == lit(1e30).hash());
    EXPECT(lit(nan).hash() == lit(nan).hash());
    EXPECT(lit(5.0).hash() == lit(5).hash());
    const int64_t lowest = std::numeric_limits<int64_t>::min();
    EXPECT(lit(static_cast<double>(lowest)).hash() == lit(lowest).hash());
}

// ===================================================================
// Tier 3: Evaluation and substitution
// ===================================================================

TEST_CASE(eval_simple)
{
    auto h = var("h");
    EXPECT(h.eval_uint({{h, 26}}) == 26);
    EXPECT(lit(42).eval_uint({}) == 42);
}

TEST_CASE(eval_arithmetic)
{
    auto h = var("h");
    EXPECT((h - 3).eval_uint({{h, 26}}) == 23);
    EXPECT((h + 5).eval_uint({{h, 10}}) == 15);
    EXPECT((2 * h).eval_uint({{h, 13}}) == 26);
}

TEST_CASE(eval_bound_remainder)
{
    auto n = var("n");
    EXPECT((n % 4).eval_uint({{n, 3}}) == 3);
}

TEST_CASE(eval_compound)
{
    auto h = var("h");
    auto e = (h - 3) / 2 + 1;
    EXPECT(e.eval_uint({{h, 26}}) == 12);
    EXPECT(e.eval_uint({{h, 27}}) == 13);
}

TEST_CASE(eval_multiple_symbols)
{
    auto n = var("n");
    auto h = var("h");
    auto e = n * h;
    EXPECT(e.eval_uint({{n, 4}, {h, 26}}) == 104);
}

TEST_CASE(eval_trunc_division)
{
    auto h = var("h");
    auto e = (h - 1) / 2;
    EXPECT(e.eval_uint({{h, 7}}) == 3);
    EXPECT(e.eval_uint({{h, 8}}) == 3);
    EXPECT(e.eval_uint({{h, 9}}) == 4);
}

TEST_CASE(eval_unbound_throws)
{
    auto h = var("h", {1, 8});
    auto w = var("w", {1, 8});
    EXPECT(test::throws([&] { h.eval_uint({}); }));
    EXPECT(test::throws([&] { (h + w).eval_uint({{h, 1}}); }));
}

TEST_CASE(eval_uint_error_identifies_expression)
{
    auto expression = lit(-1);
    EXPECT(test::throws<migraphx::exception>([&] { expression.eval_uint({}); },
                                             expression.to_string()));
}

TEST_CASE(eval_uint_falls_back_to_fixed_bounds)
{
    // Fixed-bound vars (min == max) are resolved from their own bounds.
    auto n = var("n", {4, 4});
    EXPECT(n.eval_uint({}) == 4);
    EXPECT((n * 8).eval_uint({}) == 32);
    auto h = var("h", {1, 8});
    EXPECT((h + n).eval_uint({{h, 2}}) == 6);
}

TEST_CASE(eval_uint_fixed_expression)
{
    auto n = var("n", {3, 4});
    EXPECT(((n - 1) / 2 + 1).eval_uint({}) == 2);
}

TEST_CASE(eval_interval_diff_same_symbol_cancels)
{
    // x - x is 0 even when the two occurrences carry different metadata. The
    // monotone tightener differentiates w.r.t. each occurrence; recognizing
    // both as the same symbol makes the derivative 0, so the corner evaluation
    // collapses to [0, 0]. With a metadata-sensitive comparison the two x's
    // would move independently and yield [-8, 8].
    auto x1 = var("x", {2, 10});
    auto x2 = var("x");
    auto e  = x1 - x2;
    EXPECT(e.eval_interval_default({2, 10}) == interval{0, 0});
}

TEST_CASE(eval_compound_key_ignores_constraints)
{
    // A compound map key resolves regardless of the variable metadata carried
    // by the expression being evaluated: key (x+y) matches a query x+y whose
    // x, y are constrained.
    auto x  = var("x", {1, 100});
    auto y  = var("y", {1, 100});
    auto e  = x + y;
    auto kx = var("x");
    auto ky = var("y");
    EXPECT(e.eval_uint({{kx + ky, 42}}) == 42);
}

TEST_CASE(eval_division_by_zero_throws)
{
    auto h = var("h");
    auto d = var("d");
    EXPECT(test::throws([&] { (h / d).eval_uint({{h, 10}, {d, 0}}); }));
}

TEST_CASE(eval_integer_expr)
{
    EXPECT(lit(0).eval_uint({}) == 0);
    EXPECT(lit(100).eval_uint({}) == 100);
}

TEST_CASE(eval_non_symbol_key_throws)
{
    auto h = var("h");
    EXPECT(test::throws([&] { h.eval_uint({{lit(5), 10}}); }));
    EXPECT(test::throws([&] { h.eval_uint({{h + 1, 10}}); }));
}

TEST_CASE(subs_non_symbol_key_unchanged)
{
    auto h = var("h");
    // Non-matching keys leave the expression unchanged
    EXPECT(h.subs({{h + 1, lit(5)}}) == h);
    EXPECT(h.subs({{lit(3), lit(5)}}) == h);
}

TEST_CASE(subs_partial)
{
    auto n = var("n");
    auto h = var("h");
    auto e = n * h + 1;
    auto r = e.subs({{n, lit(4)}});
    EXPECT(r == 4 * h + 1);
    EXPECT(r.eval_uint({{h, 10}}) == 41);
}

TEST_CASE(subs_full)
{
    auto h = var("h");
    auto e = h + 1;
    auto r = e.subs({{h, lit(5)}});
    EXPECT(r == lit(6));
}

TEST_CASE(subs_none)
{
    auto h = var("h");
    EXPECT(h.subs({}) == h);
}

TEST_CASE(subs_trunc_div)
{
    auto h = var("h");
    auto e = (h - 1) / 2;
    auto r = e.subs({{h, lit(7)}});
    EXPECT(r == lit(3));
}

TEST_CASE(subs_division_by_zero)
{
    auto h = var("h");
    auto d = var("d");
    auto e = h / d;
    EXPECT(test::throws([&] { e.subs({{d, lit(0)}}); }));
}

// eval() and subs()+eval() must agree on a compound expression
TEST_CASE(subs_eval_cross_validation)
{
    auto n                                       = var("n");
    auto h                                       = var("h");
    auto e                                       = (n * h - 3) / 2 + 1;
    std::unordered_map<se, std::size_t> eval_map = {{n, 4}, {h, 26}};
    std::unordered_map<se, se> subs_map          = {{n, lit(4)}, {h, lit(26)}};
    auto via_eval                                = e.eval_uint(eval_map);
    auto via_subs                                = e.subs(subs_map).eval_uint({});
    EXPECT(via_eval == via_subs);
}

TEST_CASE(subs_empty)
{
    se e;
    auto r = e.subs({{var("h"), lit(5)}});
    EXPECT(r.empty());
}

TEST_CASE(subs_creates_like_terms)
{
    auto h = var("h");
    auto w = var("w");
    auto e = h + w;
    auto r = e.subs({{w, lit(0)}});
    EXPECT(r == h);
}

TEST_CASE(subs_with_expression)
{
    auto h = var("h");
    auto w = var("w");
    auto e = 2 * h + 1;
    auto r = e.subs({{h, w + 3}});
    EXPECT(r == 2 * w + 7);
}

TEST_CASE(subs_symbol_for_symbol)
{
    auto h = var("h");
    auto w = var("w");
    auto e = h * h + 1;
    auto r = e.subs({{h, w}});
    EXPECT(r == w * w + 1);
}

TEST_CASE(subs_compound_expression)
{
    auto n = var("n");
    auto h = var("h");
    auto w = var("w");
    auto e = (n * h + w - 3) / 2;
    auto r = e.subs({{h, 2 * w + 1}, {n, w - 1}});
    // N*H => (W-1)*(2*W+1) = 2*W^2 - W - 1
    // N*H + W - 3 => 2*W^2 - 2*W - 4 + W = 2*W^2 - 2
    // Verify by evaluating with W=5: (W-1)*(2*W+1) + W - 3 = 4*11 + 5 - 3 = 46, 46/2 = 23
    EXPECT(r.eval_uint({{w, 5}}) == 23);
    // Also verify the original expression with direct values agrees
    EXPECT(e.eval_uint({{n, 4}, {h, 11}, {w, 5}}) == 23);
}

TEST_CASE(eval_compound_product)
{
    auto h = var("h");
    auto w = var("w");
    auto e = h * w + 1;
    EXPECT(e.eval_uint({{h, 3}, {w, 4}}) == 13);
}

TEST_CASE(eval_negative_intermediate)
{
    auto h = var("h");
    auto e = (h - 10) * 2 + 20;
    EXPECT(e.eval_uint({{h, 3}}) == 6);
}

// ===================================================================
// Tier 4: Printing and parsing
// ===================================================================

TEST_CASE(print_atoms)
{
    EXPECT(lit(42).to_string() == "42");
    EXPECT(var("h").to_string() == "h");
    EXPECT(lit(0).to_string() == "0");
    EXPECT(lit(-3).to_string() == "-3");
}

TEST_CASE(print_add)
{
    auto h = var("h");
    EXPECT((h + 1).to_string() == "h + 1");
    EXPECT((h - 3).to_string() == "h - 3");
}

TEST_CASE(print_mul)
{
    EXPECT((2 * var("h")).to_string() == "2*h");
    auto r = var("a") * var("b");
    EXPECT(r.to_string() == "a*b");
}

TEST_CASE(print_tdiv_parens)
{
    auto r = (var("h") - 1) / 2;
    EXPECT(r.to_string() == "(h - 1)/2");
}

TEST_CASE(print_compound)
{
    auto r = (var("h") - 3) / 2 + 1;
    EXPECT(r.to_string() == "(h - 3)/2 + 1");
}

TEST_CASE(parse_atoms)
{
    EXPECT(parse("42") == lit(42));
    EXPECT(parse("h") == var("h"));
}

TEST_CASE(parse_arithmetic)
{
    auto h = var("h");
    auto r = parse("h + 1");
    EXPECT(r == h + 1);

    auto r2 = parse("h - 3");
    EXPECT(r2 == h - 3);

    auto r3 = parse("2*h");
    EXPECT(r3 == 2 * h);
}

TEST_CASE(parse_precedence)
{
    auto r = parse("h + 1 * 2");
    EXPECT(r == var("h") + 2);
}

TEST_CASE(parse_parentheses)
{
    auto r = parse("(h + 1) * 2");
    EXPECT(r == 2 * (var("h") + 1));
}

TEST_CASE(parse_division)
{
    auto r = parse("(h - 1)/2");
    EXPECT(r == (var("h") - 1) / 2);
}

TEST_CASE(parse_unary_minus)
{
    auto h = var("h");
    EXPECT(parse("-h") == -1 * h);
    EXPECT(parse("-h").to_string() == "-h");
    EXPECT(parse("-(h + 1)") == -1 * h - 1);
}

TEST_CASE(parse_whitespace_tolerance)
{
    EXPECT(parse("  h  +  1  ") == parse("h + 1"));
    EXPECT(parse("h+1") == parse("h + 1"));
}

TEST_CASE(parse_empty_string)
{
    EXPECT(parse("").empty());
    EXPECT(parse("  ").empty());
    EXPECT(parse("\t\n").empty());
}

TEST_CASE(parse_error_unexpected_char)
{
    EXPECT(test::throws([&] { parse(")"); }));
    EXPECT(test::throws([&] { parse("@"); }));
}

TEST_CASE(parse_error_trailing_chars)
{
    EXPECT(test::throws([&] { parse("1 2"); }));
    EXPECT(test::throws([&] { parse("h w"); }));
}

TEST_CASE(parse_error_unexpected_end)
{
    EXPECT(test::throws([&] { parse("h +"); }));
    EXPECT(test::throws([&] { parse("h *"); }));
    EXPECT(test::throws([&] { parse("-"); }));
}

TEST_CASE(parse_double_unary_minus)
{
    auto h = var("h");
    EXPECT(parse("--h") == h);
    EXPECT(parse("--5") == lit(5));
}

TEST_CASE(print_negative_mul_coefficient)
{
    auto r = 0 - 3 * var("h");
    EXPECT(r.to_string() == "-3*h");
}

TEST_CASE(print_multi_symbol_product)
{
    auto r = var("h") * var("w");
    auto s = r.to_string();
    EXPECT(s == "h*w" or s == "w*h");
    EXPECT(parse("h*w") == parse("w*h"));
}

TEST_CASE(print_compound_expression)
{
    auto r = 2 * (var("h") * var("w")) + var("c") - 1;
    auto s = r.to_string();
    EXPECT(parse(s) == r);
}

TEST_CASE(parse_compound_mul)
{
    auto r = parse("2*h*w");
    EXPECT(r == 2 * var("h") * var("w"));
}

TEST_CASE(print_parse_round_trip)
{
    auto h                = var("h");
    auto n                = var("n");
    auto c                = var("c");
    auto w                = var("w");
    std::vector<se> exprs = {
        h,
        h + 1,
        2 * h - 3,
        (h - 3) / 2 + 1,
        n * c * h * w,
        (h - 1) / 2,
        h * h,
        h * h * h,
    };
    for(const auto& e : exprs)
    {
        auto s        = e.to_string();
        auto reparsed = parse(s);
        EXPECT(reparsed == e);
    }
}

// ===================================================================
// Tier 6: Edge cases and robustness
// ===================================================================

// 5 levels of (e-1)/2: simulates repeated pooling/conv stride reduction
TEST_CASE(edge_deeply_nested)
{
    auto h = var("h");
    se e   = h;
    for(int i = 0; i < 5; ++i)
        e = (e - 1) / 2;
    EXPECT(e.eval_uint({{h, 255}}) == 7);
}

TEST_CASE(edge_many_symbols)
{
    auto a = var("a");
    auto b = var("b");
    auto c = var("c");
    auto d = var("d");
    auto e = var("e");
    auto r = a + b + c + d + e;
    EXPECT(r.eval_uint({{a, 1}, {b, 2}, {c, 3}, {d, 4}, {e, 5}}) == 15);
}

TEST_CASE(edge_neg_one_coefficient)
{
    auto h = var("h");
    EXPECT(-1 * h == lit(0) - h);
    EXPECT(-1 * h + h == lit(0));
}

TEST_CASE(edge_empty_operations)
{
    se empty;
    EXPECT((empty + empty).empty());
    EXPECT((empty - empty).empty());
    EXPECT((empty * empty).empty());
    EXPECT((empty / empty).empty());
}

TEST_CASE(edge_empty_with_nonempty)
{
    se empty;
    auto h = var("h");
    EXPECT((h + empty).empty());
    EXPECT((empty + h).empty());
    EXPECT((h - empty).empty());
    EXPECT((empty * h).empty());
    EXPECT((h / empty).empty());
}

TEST_CASE(edge_large_coefficients)
{
    auto h = var("h");
    auto r = 1000000 * h;
    EXPECT(r.eval_uint({{h, 1000000}}) == 1000000000000ULL);
}

// Incrementally adding H ten times must fold to 11*H
TEST_CASE(edge_chained_operations)
{
    auto h = var("h");
    auto e = h;
    for(int i = 0; i < 10; ++i)
        e = e + h;
    EXPECT(e == 11 * h);
}

TEST_CASE(edge_repeated_parse)
{
    auto h = var("h");
    for(int i = 0; i < 10; ++i)
    {
        auto r = parse("(h - 3)/2 + 1");
        EXPECT(r == (h - 3) / 2 + 1);
    }
}

// ===================================================================
// Serialization round-trip
// ===================================================================

static se round_trip(const se& e)
{
    auto v = migraphx::to_value(e);
    return migraphx::from_value<se>(v);
}

TEST_CASE(sym_trunc)
{
    using migraphx::sym::scalar;
    using migraphx::sym::trunc;
    const auto n = var("n", {-7, 7});
    const auto e = trunc(n / 2.0);
    EXPECT(e.eval({{n, -7}}) == scalar{-3});
    EXPECT(e.eval({{n, 7}}) == scalar{3});
    EXPECT(e.eval_interval_default() == interval{-3, 3});
    EXPECT((e / 2).eval({{n, 7}}) == scalar{1});
    EXPECT(round_trip(e) == e);
    EXPECT(parse("trunc(n / 2.5)") == trunc(var("n") / 2.5));
    EXPECT(trunc(e) == e);
    EXPECT((trunc(lit(3.0)) / 2).eval({}) == scalar{1});
}

TEST_CASE(sym_trunc_integral)
{
    using migraphx::sym::trunc;
    const auto n = var("n", {1, 16});
    const auto x = n / 2.0;
    const auto c = less_than(lit(1.0), x);
    EXPECT(trunc(c) == c);
    EXPECT(trunc(equal_to(x, lit(2.0))) == equal_to(x, lit(2.0)));
    EXPECT(trunc(floor(x)) == floor(x));
    EXPECT(trunc(ceil(x)) == ceil(x));
    const auto e = max(abs(n - 2), min(n / 2 + n % 3, 2 * n));
    EXPECT(trunc(e) == e);
    EXPECT(not is_integral(x));
    EXPECT(not is_integral(n % 2.5));
    EXPECT(not is_integral(floor(x) / 2));
    EXPECT(not is_integral(sqrt(n)));
}

TEST_CASE(serialize_empty)
{
    se e;
    EXPECT(round_trip(e).empty());
}

TEST_CASE(serialize_integer)
{
    EXPECT(round_trip(lit(0)) == lit(0));
    EXPECT(round_trip(lit(42)) == lit(42));
}

TEST_CASE(from_value_bare_number_is_literal)
{
    // A plain number deserializes as a literal so an attribute of expressions can be written
    // with integers instead of spelling out the literal object.
    EXPECT(migraphx::from_value<se>(migraphx::value(0)) == lit(0));
    EXPECT(migraphx::from_value<se>(migraphx::value(42)) == lit(42));
    EXPECT(migraphx::from_value<se>(migraphx::value(-5)) == lit(-5));
    EXPECT(migraphx::from_value<se>(migraphx::value(1.5)) == lit(1.5));
}

TEST_CASE(from_value_bare_number_array)
{
    auto v = migraphx::value::array{1, 2, 3};
    auto r = migraphx::from_value<std::vector<se>>(v);
    const std::vector<se> expected{lit(1), lit(2), lit(3)};
    EXPECT(r == expected);
}

TEST_CASE(from_value_bare_number_keeps_precision)
{
    // Numbers are read directly instead of through the expression parser, so a double keeps
    // full precision and is not limited by decimal formatting.
    EXPECT(migraphx::from_value<se>(migraphx::value(0.123456789)) == lit(0.123456789));
    // A msgpack round trip can re-tag a non-negative integer as uint64.
    EXPECT(migraphx::from_value<se>(migraphx::value(std::uint64_t{42})) == lit(42));
}

TEST_CASE(from_value_bare_string_is_parsed)
{
    // A plain string is parsed, so an attribute of expressions can be written as
    // make_op("dyn_slice", {{"ends", {"n + 1"}}}) instead of building the nodes by hand.
    auto h = var("h");
    EXPECT(migraphx::from_value<se>(migraphx::value("h")) == h);
    EXPECT(migraphx::from_value<se>(migraphx::value("5")) == lit(5));
    EXPECT(migraphx::from_value<se>(migraphx::value("h + 1")) == h + 1);
    EXPECT(migraphx::from_value<se>(migraphx::value("2*h")) == 2 * h);
    EXPECT(migraphx::from_value<se>(migraphx::value("(h - 1)/2")) == (h - 1) / 2);
    EXPECT(migraphx::from_value<se>(migraphx::value("-h")) == -1 * h);
    EXPECT(migraphx::from_value<se>(migraphx::value("min(h, 4)")) == migraphx::sym::min(h, lit(4)));
}

TEST_CASE(from_value_bare_string_multi_symbol)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(migraphx::from_value<se>(migraphx::value("h*w + 2")) == h * w + 2);
}

TEST_CASE(from_value_bare_string_array)
{
    // Strings and numbers can be mixed within one attribute.
    auto h = var("h");
    auto v = migraphx::value::array{"h", "h + 1", 2};
    auto r = migraphx::from_value<std::vector<se>>(v);
    EXPECT(r == std::vector<se>{h, h + 1, lit(2)});
}

TEST_CASE(from_value_bare_string_variable_is_unconstrained)
{
    // A parsed name carries no constraints, so a constrained variable still needs the node form.
    auto e = migraphx::from_value<se>(migraphx::value("n"));
    EXPECT(e == var("n"));
    EXPECT(e != var("n", {1, 8}));
}

TEST_CASE(from_value_bare_empty_string_is_empty)
{
    EXPECT(migraphx::from_value<se>(migraphx::value("")).empty());
}

TEST_CASE(from_value_bare_string_invalid_throws)
{
    EXPECT(test::throws([&] { migraphx::from_value<se>(migraphx::value("h +")); }));
    EXPECT(test::throws([&] { migraphx::from_value<se>(migraphx::value("h w")); }));
    EXPECT(test::throws([&] { migraphx::from_value<se>(migraphx::value("@")); }));
}

TEST_CASE(from_value_bare_string_round_trip)
{
    // The string form is input only: to_value writes the node object form, which reads back to
    // the same expression.
    auto e = migraphx::from_value<se>(migraphx::value("2*h + 3"));
    EXPECT(e == 2 * var("h") + 3);
    EXPECT(migraphx::to_value(e).is_object());
    EXPECT(round_trip(e) == e);
}

TEST_CASE(serialize_symbol)
{
    auto h = var("h");
    EXPECT(round_trip(h) == h);
}

TEST_CASE(serialize_add)
{
    auto h = var("h");
    auto e = 2 * h + 3;
    EXPECT(round_trip(e) == e);
}

TEST_CASE(serialize_mul)
{
    auto h = var("h");
    auto w = var("w");
    auto e = h * w;
    EXPECT(round_trip(e) == e);
}

TEST_CASE(serialize_tdiv)
{
    auto h = var("h");
    auto e = (h - 1) / 2;
    EXPECT(round_trip(e) == e);
}

TEST_CASE(serialize_negative_integer)
{
    EXPECT(round_trip(lit(-5)) == lit(-5));
    EXPECT(round_trip(lit(-1)) == lit(-1));
}

TEST_CASE(serialize_power)
{
    auto h = var("h");
    EXPECT(round_trip(h * h) == h * h);
    EXPECT(round_trip(h * h * h) == h * h * h);
}

TEST_CASE(serialize_negative_coefficient)
{
    auto h = var("h");
    EXPECT(round_trip(0 - 3 * h) == 0 - 3 * h);
    EXPECT(round_trip(0 - h) == 0 - h);
}

TEST_CASE(serialize_tdiv_symbolic_denominator)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(round_trip(h / w) == h / w);
    EXPECT(round_trip((h + 1) / w) == (h + 1) / w);
}

TEST_CASE(serialize_compound)
{
    auto n = var("n");
    auto h = var("h");
    auto w = var("w");
    auto e = (n * h * w + 3) / 2 - 1;
    EXPECT(round_trip(e) == e);
}

// -------------------------------------------------------------------
// Bounded vars: constructor / eq / hash
// -------------------------------------------------------------------

TEST_CASE(construct_var_min_greater_than_max_throws)
{
    EXPECT(test::throws([&] { var("n", {10, 5}); }));
}

TEST_CASE(eq_same_name_different_intervals)
{
    auto h1 = var("h", {1, 128});
    auto h2 = var("h", {1, 256});
    auto h3 = var("h", {2, 128});
    auto h4 = var("h", {1, 128});
    EXPECT(h1 != h2);
    EXPECT(h1 != h3);
    EXPECT(h1 == h4);
}

TEST_CASE(hash_same_name_different_intervals)
{
    auto h1 = var("h", {1, 128});
    auto h2 = var("h", {1, 256});
    auto h3 = var("h", {1, 128});
    EXPECT(h1.hash() != h2.hash());
    EXPECT(h1.hash() == h3.hash());
}

// -------------------------------------------------------------------
// Bounds: eval_interval()
// -------------------------------------------------------------------

TEST_CASE(eval_interval_single_var)
{
    auto n = var("n", {2, 16});
    EXPECT(n.eval_interval() == interval{2, 16});
}

TEST_CASE(eval_interval_literal) { EXPECT(lit(42).eval_interval() == interval{42, 42}); }

TEST_CASE(eval_interval_compound)
{
    auto n = var("n", {1, 8});
    auto c = var("c", {1, 16});
    auto e = n * c * 4;
    EXPECT(e.eval_interval() == interval{4, 512});
}

TEST_CASE(eval_interval_stride_diff)
{
    auto n    = var("n", {1, 8});
    auto c    = var("c", {1, 16});
    auto diff = n * c - n;
    EXPECT(diff.eval_interval() == interval{0, 120});
}

TEST_CASE(eval_interval_division)
{
    auto n = var("n", {2, 10});
    auto d = var("d", {1, 5});
    auto e = n / d;
    EXPECT(e.eval_interval() == interval{0, 10});
}

TEST_CASE(eval_interval_div_literal_denom)
{
    auto n = var("n", {4, 16});
    auto e = n / lit(4);
    EXPECT(e.eval_interval() == interval{1, 4});
}

TEST_CASE(eval_interval_subtraction_independent)
{
    auto a = var("a", {1, 10});
    auto b = var("b", {1, 5});
    auto e = a - b;
    EXPECT(e.eval_interval() == interval{-4, 9});
}

TEST_CASE(eval_interval_empty_no_throws)
{
    se empty;
    EXPECT(empty.eval_interval() == interval{});
}

TEST_CASE(eval_interval_default_unbound)
{
    auto n = var("n");
    EXPECT(n.eval_interval_default({0, 100}) == interval{0, 100});
}

TEST_CASE(eval_interval_default_uses_constraint)
{
    auto n = var("n", {2, 16});
    EXPECT(n.eval_interval_default({0, 100}) == interval{2, 16});
}

TEST_CASE(eval_interval_default_mixed)
{
    auto n = var("n", {1, 4});
    auto m = var("m"); // unbound -> default
    auto e = n + m;
    // n in [1,4], m defaults to [0,10] -> [1,14]
    EXPECT(e.eval_interval_default({0, 10}) == interval{1, 14});
}

TEST_CASE(eval_interval_default_no_arg_is_full_range)
{
    auto n = var("n");
    EXPECT(n.eval_interval_default() == interval{});
}

TEST_CASE(eval_interval_uint)
{
    auto n = var("n", {2, 16});
    auto e = 3 * n + 1;
    EXPECT(e.eval_interval() == interval{7, 49});
}

// -------------------------------------------------------------------
// Comparison operators
// -------------------------------------------------------------------

TEST_CASE(cmp_lit_constants)
{
    EXPECT(strict_less(lit(1), lit(2)) == std::optional<bool>{true});
    EXPECT(strict_less(lit(2), lit(1)) == std::optional<bool>{false});
    EXPECT(strict_less(lit(3), lit(3)) == std::optional<bool>{false});
}

TEST_CASE(cmp_equal_expr_not_less)
{
    auto n = var("n");
    EXPECT(strict_less(n, n) == std::optional<bool>{false});
}

TEST_CASE(cmp_empty_not_less)
{
    se a;
    se b;
    EXPECT(strict_less(a, b) == std::nullopt);
}

TEST_CASE(cmp_empty_with_nonempty_throws)
{
    EXPECT(strict_less(se{}, var("n")) == std::nullopt);
    EXPECT(strict_less(var("n"), se{}) == std::nullopt);
}

TEST_CASE(cmp_stride_ordering_4d)
{
    auto c         = var("c", {1, 512});
    auto h         = var("h", {1, 256});
    auto w         = var("w", {1, 256});
    auto s0        = c * h * w;
    auto s1        = h * w;
    const auto& s2 = w;
    auto s3        = lit(1);
    EXPECT(strict_less(s0, s1) == std::optional<bool>{false});
    EXPECT(strict_less(s1, s2) == std::optional<bool>{false});
    EXPECT(strict_less(s2, s3) == std::optional<bool>{false});
    EXPECT(strict_less(s0, s3) == std::optional<bool>{false});
}

TEST_CASE(cmp_scaled_symbol)
{
    auto n = var("n");
    EXPECT(strict_less(n, 2 * n, {.min = 1}) == std::optional<bool>{true});
    EXPECT(strict_less(n, 3 * n, {.min = 1}) == std::optional<bool>{true});
    EXPECT(strict_less(2 * n, n, {.min = 1}) == std::optional<bool>{false});
}

TEST_CASE(cmp_product_explicit_bounds)
{
    auto k = var("k", {1, 8});
    auto m = var("m", {2, 4});
    EXPECT(strict_less(k, m * k) == std::optional<bool>{true});
}

TEST_CASE(cmp_conv_output_smaller_than_input)
{
    auto h   = var("h", {3, 256});
    auto out = (h - 3) / 2 + 1;
    EXPECT(strict_less(out, h) == std::optional<bool>{true});
    EXPECT(strict_less(h, out) == std::optional<bool>{false});
}

TEST_CASE(cmp_repeated_pooling)
{
    auto h    = var("h", {7, 256});
    auto out1 = (h - 3) / 2 + 1;
    auto out2 = (out1 - 3) / 2 + 1;
    EXPECT(strict_less(out1, h) == std::optional<bool>{true});
    EXPECT(strict_less(out2, out1) == std::optional<bool>{true});
    EXPECT(strict_less(out2, h) == std::optional<bool>{true});
}

TEST_CASE(cmp_strides_after_conv)
{
    auto h         = var("h", {7, 128});
    auto w         = var("w", {2, 128});
    auto new_h     = (h - 3) / 2 + 1;
    auto s0        = new_h * w;
    const auto& s1 = w;
    auto s2        = lit(1);
    EXPECT(strict_less(s1, s0) == std::optional<bool>{true});
    EXPECT(strict_less(s2, s1) == std::optional<bool>{true});
}

TEST_CASE(cmp_broadcast_stride_zero)
{
    auto w = var("w");
    EXPECT(strict_less(lit(0), w, {.min = 1}) == std::optional<bool>{true});
    EXPECT(strict_less(w, lit(0), {.min = 1}) == std::optional<bool>{false});
}

TEST_CASE(cmp_offset_expressions)
{
    auto h = var("h", {2, 256});
    EXPECT(strict_less(h - 1, h) == std::optional<bool>{true});
    EXPECT(strict_less(h, h + 1) == std::optional<bool>{true});
    EXPECT(strict_less(h + 1, h) == std::optional<bool>{false});
}

TEST_CASE(cmp_undetermined_throws)
{
    auto n = var("n", {2, 10});
    EXPECT(strict_less(n, lit(5)) == std::nullopt);
}

TEST_CASE(cmp_element_count_slice)
{
    auto n = var("n", {1, 32});
    auto c = var("c", {1, 512});
    auto h = var("h", {1, 256});
    auto w = var("w", {2, 256});
    EXPECT(strict_less(n * c * h, n * c * h * w) == std::optional<bool>{true});
}

TEST_CASE(cmp_deep_pooling_chain)
{
    auto h   = var("h", {31, 512});
    se stage = h;
    se prev;
    for(int i = 0; i < 5; ++i)
    {
        prev  = stage;
        stage = (stage - 1) / 2;
    }
    EXPECT(strict_less(stage, prev) == std::optional<bool>{true});
    EXPECT(strict_less(stage, h) == std::optional<bool>{true});
}

TEST_CASE(cmp_commuted_product)
{
    auto a = var("a");
    auto b = var("b");
    EXPECT(strict_less(a * b, b * a) == std::optional<bool>{false});
    EXPECT(strict_less(b * a, a * b) == std::optional<bool>{false});
}

TEST_CASE(cmp_negative_literals)
{
    EXPECT(strict_less(lit(-5), lit(-1)) == std::optional<bool>{true});
    EXPECT(strict_less(lit(-1), lit(0)) == std::optional<bool>{true});
    EXPECT(strict_less(lit(-10), lit(10)) == std::optional<bool>{true});
    EXPECT(strict_less(lit(0), lit(-1)) == std::optional<bool>{false});
}

TEST_CASE(cmp_symmetry_lt_gt)
{
    auto h   = var("h", {3, 256});
    auto out = (h - 3) / 2 + 1;
    EXPECT(strict_less(out, h) == std::optional<bool>{true});
    EXPECT(strict_less(h, out) == std::optional<bool>{false});
}

TEST_CASE(cmp_transitivity_strides)
{
    auto c         = var("c", {2, 512});
    auto h         = var("h", {2, 256});
    auto w         = var("w", {2, 256});
    auto s0        = c * h * w;
    auto s1        = h * w;
    const auto& s2 = w;
    auto s3        = lit(1);
    EXPECT(strict_less(s1, s0) == std::optional<bool>{true});
    EXPECT(strict_less(s2, s1) == std::optional<bool>{true});
    EXPECT(strict_less(s3, s2) == std::optional<bool>{true});
    EXPECT(strict_less(s3, s0) == std::optional<bool>{true});
    EXPECT(strict_less(s2, s0) == std::optional<bool>{true});
    EXPECT(strict_less(s3, s1) == std::optional<bool>{true});
}

TEST_CASE(cmp_division_ordering)
{
    auto h     = var("h", {5, 256});
    auto pool2 = (h - 1) / 2;
    auto pool4 = (h - 1) / 4;
    EXPECT(strict_less(pool4, pool2) == std::optional<bool>{true});
    EXPECT(strict_less(pool2, h) == std::optional<bool>{true});
    EXPECT(strict_less(pool4, h) == std::optional<bool>{true});
}

TEST_CASE(cmp_sum_less_than_product)
{
    auto n = var("n", {2, 32});
    auto c = var("c", {3, 512});
    EXPECT(strict_less(n + c, n * c) == std::optional<bool>{true});
}

TEST_CASE(cmp_algebraically_equal_expressions)
{
    auto h = var("h");
    auto a = h + h;
    auto b = 2 * h;
    EXPECT(a == b);
    EXPECT(strict_less(a, b) == std::optional<bool>{false});
    EXPECT(strict_less(b, a) == std::optional<bool>{false});
}

TEST_CASE(cmp_zero_stride_less_than_symbolic_stride)
{
    auto h = var("h");
    auto w = var("w");
    EXPECT(strict_less(lit(0), h, {.min = 1}) == std::optional<bool>{true});
    EXPECT(strict_less(lit(0), h * w, {.min = 1}) == std::optional<bool>{true});
    EXPECT(strict_less(lit(0), h + w, {.min = 1}) == std::optional<bool>{true});
}

// -------------------------------------------------------------------
// Optimals: eval_optimals()
// -------------------------------------------------------------------

TEST_CASE(eval_optimals_single_var)
{
    auto n = var("n", {1, 8}, {2, 4});
    EXPECT(n.eval_optimals_uint() == std::set<std::size_t>{2, 4});
}

TEST_CASE(eval_optimals_compound_expr)
{
    auto n = var("n", {1, 8}, {2, 4});
    auto e = 2 * n + 1;
    EXPECT(e.eval_optimals_uint() == std::set<std::size_t>{5, 9});
}

TEST_CASE(eval_optimals_multi_var)
{
    auto n = var("n", {1, 8}, {2, 4});
    auto m = var("m", {1, 8}, {3, 6});
    auto e = n + m;
    EXPECT(e.eval_optimals_uint() == std::set<std::size_t>{5, 7, 8, 10});
}

TEST_CASE(eval_optimals_negative_throws)
{
    auto n = var("n", {1, 4}, {2});
    auto m = var("m", {1, 8}, {5});
    auto e = n - m;
    EXPECT(test::throws([&] { (void)e.eval_optimals_uint(); }));
}

TEST_CASE(eval_optimals_no_optimals)
{
    auto n = var("n", {1, 8});
    EXPECT(n.eval_optimals().empty());
}

TEST_CASE(eval_optimals_empty_expr)
{
    se e;
    EXPECT(e.eval_optimals().empty());
}

// -------------------------------------------------------------------
// Serialization: bounded vars
// -------------------------------------------------------------------

TEST_CASE(serialize_bounded_var)
{
    auto h = var("h", {1, 128});
    auto r = round_trip(h);
    EXPECT(r == h);
    EXPECT(r != var("h", {1, 256}));
    EXPECT(r != var("h"));
}

TEST_CASE(serialize_bounded_var_in_expr)
{
    auto h = var("h", {1, 128});
    auto w = var("w", {1, 256});
    auto e = 2 * h + w - 3;
    auto r = round_trip(e);
    EXPECT(r == e);
    EXPECT(r.eval_uint({{h, 64}, {w, 32}}) == 157);
}

TEST_CASE(serialize_conv_output_with_bounds)
{
    auto h   = var("h", {3, 256});
    auto out = (h - 3) / 2 + 1;
    auto r   = round_trip(out);
    EXPECT(r == out);
    EXPECT(r.eval_uint({{h, 255}}) == 127);
}

TEST_CASE(serialize_comparison_survives_round_trip)
{
    auto h    = var("h", {3, 256});
    auto out  = (h - 3) / 2 + 1;
    auto h2   = round_trip(h);
    auto out2 = round_trip(out);
    EXPECT(strict_less(out2, h2) == std::optional<bool>{true});
}

TEST_CASE(compare_known_order)
{
    auto n = var("n", {1, 16});
    EXPECT(migraphx::sym::less_than(n, lit(20)) == lit(1));
    EXPECT(migraphx::sym::less_than(lit(20), n) == lit(0));
    EXPECT(migraphx::sym::less_than(n, n) == lit(0));
    EXPECT(migraphx::sym::equal_to(n, n) == lit(1));
    EXPECT(migraphx::sym::equal_to(n, lit(20)) == lit(0));
}

TEST_CASE(compare_symbols)
{
    auto n    = var("n", {1, 16});
    auto less = migraphx::sym::less_than(n, lit(8));
    auto eq   = migraphx::sym::equal_to(n, lit(8));
    auto at   = [&](const se& e, int64_t v) {
        return migraphx::sym::to<int64_t>(e.eval({{n, migraphx::sym::scalar{v}}}));
    };
    EXPECT(at(less, 7) == 1);
    EXPECT(at(less, 8) == 0);
    EXPECT(at(eq, 8) == 1);
    EXPECT(at(eq, 9) == 0);
    for(const auto& e : {less, eq})
    {
        auto bounds = e.eval_interval();
        EXPECT(migraphx::sym::to<int64_t>(bounds.min) == 0);
        EXPECT(migraphx::sym::to<int64_t>(bounds.max) == 1);
    }
    // A known operand folds the comparison
    EXPECT(less.subs({{n, lit(3)}}) == lit(1));
    EXPECT(eq.subs({{n, lit(3)}}) == lit(0));
}

TEST_CASE(serialize_compare)
{
    auto n = var("n");
    auto e = migraphx::sym::less_than(n, lit(4)) + migraphx::sym::equal_to(n, lit(2));
    EXPECT(round_trip(e) == e);
    EXPECT(parse(e.to_string()) == e);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
