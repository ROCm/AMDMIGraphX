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
#ifndef MIGRAPHX_GUARD_SYM_HPP
#define MIGRAPHX_GUARD_SYM_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>
#include <migraphx/config.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/functional.hpp>
#include <migraphx/picked_variant.hpp>
#include <migraphx/requires.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct value;

namespace sym {
class MIGRAPHX_EXPORT expr;
} // namespace sym

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

namespace std {
template <>
struct hash<migraphx::sym::expr>
{
    MIGRAPHX_EXPORT std::size_t operator()(const migraphx::sym::expr& e) const;
};
} // namespace std

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace sym {

struct pick_scalar
{
    template <class T, MIGRAPHX_REQUIRES(std::is_arithmetic<T>{})>
    static auto apply(T v)
    {
        if constexpr(std::is_unsigned<T>{} and sizeof(T) >= sizeof(int64_t))
            return int64_t(std::min<T>(v, std::numeric_limits<int64_t>::max()));
        else if constexpr(std::is_integral<T>{})
            return int64_t(v);
        else
            return double(v);
    }
};

using scalar = picked_variant<pick_scalar, int64_t, double>;

template <class To>
To to(const scalar& v)
{
    return visit([](auto x) -> To { return x; }, v);
}

template <class F, class... Ts>
scalar scalar_invoke(F f, const Ts&... vs)
{
    return visit([&](auto... xs) -> scalar { return f(xs...); }, vs...);
}

template <class F, class... Ts>
scalar scalar_invoke_common(F f, const Ts&... xs)
{
    if((std::holds_alternative<int64_t>(xs) and ...))
        return f(std::get<int64_t>(xs)...);
    return f(to<double>(xs)...);
}

template <class R, class F, class... Ts>
R scalar_invoke_common(F f, const Ts&... xs)
{
    if((std::holds_alternative<int64_t>(xs) and ...))
        return f(std::get<int64_t>(xs)...);
    return f(to<double>(xs)...);
}

MIGRAPHX_EXPORT scalar scalar_min(const scalar& a, const scalar& b);
MIGRAPHX_EXPORT scalar scalar_max(const scalar& a, const scalar& b);

template <std::size_t N, class F>
auto unpack_container(F f)
{
    return [=](auto&& c) {
        if(c.size() != N)
            MIGRAPHX_THROW("Mismatch number of inputs");
        return sequence_c<N>([&](auto... is) { return f(c[is]...); });
    };
}

struct MIGRAPHX_EXPORT interval
{
    scalar min = std::numeric_limits<std::int64_t>::min();
    scalar max = std::numeric_limits<int64_t>::max();

    bool valid() const;
    bool contains(const scalar& value) const;

    interval& operator+=(interval b) { return *this = *this + b; }
    interval& operator-=(interval b) { return *this = *this - b; }
    interval& operator*=(interval b) { return *this = *this * b; }
    interval& operator/=(interval b) { return *this = *this / b; }
    interval& operator%=(interval b) { return *this = *this % b; }

    MIGRAPHX_EXPORT friend interval operator+(interval a, interval b);
    MIGRAPHX_EXPORT friend interval operator-(interval a, interval b);
    MIGRAPHX_EXPORT friend interval operator*(interval a, interval b);
    MIGRAPHX_EXPORT friend interval operator/(interval a, interval b);
    MIGRAPHX_EXPORT friend interval operator%(interval a, interval b);
    MIGRAPHX_EXPORT friend interval operator-(interval a);
    MIGRAPHX_EXPORT friend bool operator<(interval a, interval b);
    MIGRAPHX_EXPORT friend bool operator<=(interval a, interval b);
    MIGRAPHX_EXPORT friend bool operator>(interval a, interval b);
    MIGRAPHX_EXPORT friend bool operator>=(interval a, interval b);
    MIGRAPHX_EXPORT friend bool operator==(const interval& a, const interval& b);
    MIGRAPHX_EXPORT friend bool operator!=(const interval& a, const interval& b);
    MIGRAPHX_EXPORT friend interval sin(interval x);
    MIGRAPHX_EXPORT friend interval cos(interval x);
    MIGRAPHX_EXPORT friend interval tan(interval x);
    MIGRAPHX_EXPORT friend interval exp(interval x);
    MIGRAPHX_EXPORT friend interval log(interval x);
    MIGRAPHX_EXPORT friend interval sqrt(interval x);
    MIGRAPHX_EXPORT friend interval abs(interval x);
    MIGRAPHX_EXPORT friend interval floor(interval x);
    MIGRAPHX_EXPORT friend interval ceil(interval x);
    MIGRAPHX_EXPORT friend interval trunc(interval x);
    MIGRAPHX_EXPORT friend interval pow(interval x, interval y);
    MIGRAPHX_EXPORT friend interval min(interval x, interval y);
    MIGRAPHX_EXPORT friend interval max(interval x, interval y);
    MIGRAPHX_EXPORT friend std::ostream& operator<<(std::ostream& os, const interval& i);
};

enum class integral_rule
{
    never,
    always,
    propagate,
    integer_args,
    rounded
};

struct op_def
{
    std::string name;
    std::function<scalar(const std::vector<scalar>&)> eval;
    std::function<interval(const std::vector<interval>&)> eval_interval;
    bool associative = false;
    integral_rule integral = integral_rule::never;
};

MIGRAPHX_EXPORT expr lit(scalar v);

class MIGRAPHX_EXPORT expr
{
    struct impl;
    std::shared_ptr<const impl> pimpl;

    template <class Node>
    static std::shared_ptr<const impl> make_impl(Node node, std::vector<expr> children);

    public:
    expr() = default;

    template <class Node>
    explicit expr(Node node, std::vector<expr> children = {})
        : pimpl(make_impl(std::move(node), std::move(children)))
    {
    }

    std::string_view name() const;
    bool is_raw() const;
    const impl* get_pimpl() const;
    const std::vector<expr>& children() const;
    scalar eval(const std::unordered_map<expr, scalar>& vars) const;
    interval eval_interval(const std::unordered_map<expr, interval>& vars = {}) const;
    interval eval_interval_default(interval default_bounds = {}) const;
    std::string to_string() const;
    bool empty() const;
    std::size_t hash() const;
    std::size_t eval_uint(const std::unordered_map<expr, std::size_t>& symbol_map) const;
    expr subs(const std::unordered_map<expr, expr>& symbol_map) const;
    std::set<scalar> eval_optimals() const;
    std::set<std::size_t> eval_optimals_uint() const;

    MIGRAPHX_EXPORT friend expr operator+(expr ex, expr ey);
    MIGRAPHX_EXPORT friend expr operator-(expr ex, expr ey);
    MIGRAPHX_EXPORT friend expr operator*(expr ex, expr ey);
    MIGRAPHX_EXPORT friend expr operator/(expr ex, expr ey);
    MIGRAPHX_EXPORT friend expr operator%(expr ex, expr ey);
    MIGRAPHX_EXPORT friend expr operator-(expr e);
    MIGRAPHX_EXPORT friend bool operator==(const expr& a, const expr& b);
    MIGRAPHX_EXPORT friend bool operator!=(const expr& a, const expr& b);
    MIGRAPHX_EXPORT friend std::ostream& operator<<(std::ostream& os, const expr& e);

#define MIGRAPHX_SYM_DEFINE_OP(binary, assign)                                    \
    expr& operator assign(expr ey) { return *this = *this binary std::move(ey); } \
    template <class T, MIGRAPHX_REQUIRES(std::is_arithmetic<T>{})>                \
    expr& operator assign(T x)                                                    \
    {                                                                             \
        return *this = *this binary lit(x);                                       \
    }                                                                             \
    template <class T, MIGRAPHX_REQUIRES(std::is_arithmetic<T>{})>                \
    friend expr operator binary(expr ex, T y)                                     \
    {                                                                             \
        return std::move(ex) binary lit(y);                                       \
    }                                                                             \
    template <class T, MIGRAPHX_REQUIRES(std::is_arithmetic<T>{})>                \
    friend expr operator binary(T x, expr ey)                                     \
    {                                                                             \
        return lit(x) binary std::move(ey);                                       \
    }

    MIGRAPHX_SYM_DEFINE_OP(+, +=)
    MIGRAPHX_SYM_DEFINE_OP(-, -=)
    MIGRAPHX_SYM_DEFINE_OP(*, *=)
    MIGRAPHX_SYM_DEFINE_OP(/, /=)
    MIGRAPHX_SYM_DEFINE_OP(%, %=)
};

MIGRAPHX_EXPORT expr var(std::string name);
MIGRAPHX_EXPORT expr var(std::string name, interval constraint, std::set<scalar> optimals = {});
// Merging same-named variables can produce multiple asserted intervals; this overload preserves
// the complete constraint set so the merged variable can be reconstructed.
MIGRAPHX_EXPORT expr var(std::string name,
                         std::vector<interval> constraints,
                         std::set<scalar> optimals = {});

// Map names to unique identifiers accepted by var() and parse(). resolve() keeps repeated external
// names stable, while allocate() reserves a new name for an internal symbol.
class MIGRAPHX_EXPORT symbol_name_registry
{
    public:
    std::string resolve(std::string_view external_name);
    std::string allocate(std::string_view preferred_name);

    private:
    std::unordered_map<std::string, std::string> resolved_names;
    std::unordered_set<std::string> used_names;
};

// Project an expr onto its structural symbol form, stripping all variable
// metadata (constraints, optimals). `same_symbol(a, b)` is true when a and b
// are equal ignoring that metadata. max_depth limits the strip to the top
// max_depth levels (root is level 1); a negative value, the default, is
// unlimited.
MIGRAPHX_EXPORT expr as_symbol(const expr& e, int max_depth = -1);
MIGRAPHX_EXPORT bool same_symbol(const expr& a, const expr& b);

// Find distinct variables as metadata-free symbols.
MIGRAPHX_EXPORT std::unordered_set<expr> find_variables(const expr& e);

// Whether dividend is evenly divisible by divisor (integral operands only).
MIGRAPHX_EXPORT bool is_divisible(const expr& dividend, const expr& divisor);

MIGRAPHX_EXPORT bool is_integral(const expr& e);

MIGRAPHX_EXPORT expr arg(expr x);

template <class T, MIGRAPHX_REQUIRES(std::is_arithmetic<T>{})>
expr arg(T x)
{
    if constexpr(std::is_integral<T>{})
        return lit(static_cast<int64_t>(x));
    else
        return lit(static_cast<double>(x));
}

MIGRAPHX_EXPORT expr call_op(const op_def* op, std::vector<expr> args);

template <class Eval, class EvalInterval>
expr call_op(std::string name,
             Eval eval,
             EvalInterval eval_interval,
             std::vector<expr> args,
             bool is_associative    = false,
             integral_rule integral = integral_rule::never)
{
    static const op_def op{
        std::move(name), std::move(eval), std::move(eval_interval), is_associative, integral};
    return call_op(&op, std::move(args));
}

template <class Eval, class EvalInterval>
auto call(std::string name,
          Eval eval,
          EvalInterval eval_interval,
          integral_rule integral = integral_rule::never)
{
    return [=](auto... es) {
        auto eval1 = unpack_container<sizeof...(es)>(
            [=](auto... xs) { return scalar_invoke_common(eval, xs...); });
        auto eval_interval1 =
            unpack_container<sizeof...(es)>([=](auto... xs) { return eval_interval(xs...); });
        return call_op(name, eval1, eval_interval1, {arg(std::move(es))...}, false, integral);
    };
}

template <class Eval>
auto call(std::string name, Eval eval)
{
    return call(std::move(name), eval, eval);
}

MIGRAPHX_EXPORT std::string to_string(const expr& e);

MIGRAPHX_EXPORT expr parse(const std::string& str);

MIGRAPHX_EXPORT expr sin(expr e);
MIGRAPHX_EXPORT expr cos(expr e);
MIGRAPHX_EXPORT expr tan(expr e);
MIGRAPHX_EXPORT expr exp(expr e);
MIGRAPHX_EXPORT expr log(expr e);
MIGRAPHX_EXPORT expr sqrt(expr e);
MIGRAPHX_EXPORT expr abs(expr e);
MIGRAPHX_EXPORT expr floor(expr e);
MIGRAPHX_EXPORT expr ceil(expr e);
MIGRAPHX_EXPORT expr trunc(expr e);
MIGRAPHX_EXPORT expr pow(expr x, expr y);
MIGRAPHX_EXPORT expr min(expr x, expr y);
MIGRAPHX_EXPORT expr max(expr x, expr y);

MIGRAPHX_EXPORT std::optional<bool>
strict_less(const expr& a, const expr& b, interval default_bounds = {});
MIGRAPHX_EXPORT std::optional<bool>
provable_less_equal(const expr& a, const expr& b, interval default_bounds = {});
MIGRAPHX_EXPORT std::optional<bool>
provable_equal(const expr& a, const expr& b, interval default_bounds = {});
MIGRAPHX_EXPORT std::optional<scalar> fixed_value(const expr& expression);

template <class T, class Range>
std::optional<std::vector<T>> fixed_values(const Range& expressions)
{
    std::vector<T> result;
    result.reserve(expressions.size());
    for(const auto& expression : expressions)
    {
        const auto value = fixed_value(expression);
        if(not value.has_value())
            return std::nullopt;
        result.push_back(to<T>(*value));
    }
    return result;
}

// `min`/`max` that collapse to one operand when `strict_less` proves the ordering.
MIGRAPHX_EXPORT expr resolve_min(const expr& a, const expr& b);
MIGRAPHX_EXPORT expr resolve_max(const expr& a, const expr& b);
// 1 when a < b (or a == b) and 0 otherwise. The result is a literal when `strict_less` (or
// `provable_equal`) decides it, so an expression remains only for a comparison of symbols whose
// outcome depends on their values.
MIGRAPHX_EXPORT expr less_than(expr a, expr b);
MIGRAPHX_EXPORT expr equal_to(expr a, expr b);
// Pattern matching rewrite DSL
MIGRAPHX_EXPORT expr pvar(int id);

struct rewrite_rule
{
    expr pattern;
    expr replacement;
};

inline rewrite_rule operator>>(expr pattern, expr replacement)
{
    return {std::move(pattern), std::move(replacement)};
}

template <class T, MIGRAPHX_REQUIRES(std::is_arithmetic<T>{})>
rewrite_rule operator>>(expr pattern, T replacement)
{
    return {std::move(pattern), lit(replacement)};
}

MIGRAPHX_EXPORT expr simplify(const expr& e, const std::vector<rewrite_rule>& rules);

MIGRAPHX_EXPORT void migraphx_to_value(value& v, const sym::interval& i);
MIGRAPHX_EXPORT void migraphx_from_value(const value& v, sym::interval& i);
MIGRAPHX_EXPORT void migraphx_to_value(value& v, const sym::expr& e);
MIGRAPHX_EXPORT void migraphx_from_value(const value& v, sym::expr& e);

} // namespace sym
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
