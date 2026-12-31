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
#ifndef MIGRAPHX_GUARD_MIGRAPHLIB_INT_LIKE_HPP
#define MIGRAPHX_GUARD_MIGRAPHLIB_INT_LIKE_HPP

#include <algorithm>
#include <cstdint>
#include <ostream>
#include <type_traits>
#include <vector>

#include <migraphx/config.hpp>
#include <migraphx/picked_variant.hpp>
#include <migraphx/requires.hpp>
#include <migraphx/sym.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct value;

// Routes any integral type through int64_t so call sites don't need casts.
struct int_like_picker
{
    template <class T, MIGRAPHX_REQUIRES(std::is_integral<T>{})>
    static int64_t apply(T v)
    {
        return static_cast<int64_t>(v);
    }

    static sym::expr apply(sym::expr e) { return e; }
};

// An integer attribute entry that may be either a plain int64_t or a symbolic expression.
using int_like = picked_variant<int_like_picker, int64_t, sym::expr>;

// Named apart from is_symbolic(const dim_like&) so either can still be passed as a function.
inline bool is_expr(const int_like& i) { return std::holds_alternative<sym::expr>(i); }

inline std::ostream& operator<<(std::ostream& os, const int_like& i)
{
    visit([&](const auto& x) { os << x; }, i);
    return os;
}

inline bool all_ints(const std::vector<int_like>& xs)
{
    return std::none_of(xs.begin(), xs.end(), [](const int_like& x) { return is_expr(x); });
}

/// Extracts the concrete int64_t from each entry; throws (via std::get) if any entry holds a
/// symbolic expression.
inline std::vector<int64_t> to_ints(const std::vector<int_like>& xs)
{
    std::vector<int64_t> result(xs.size());
    std::transform(xs.begin(), xs.end(), result.begin(), [](const int_like& x) {
        return std::get<int64_t>(x);
    });
    return result;
}

/// The entry as an expression; an int64_t becomes a literal.
inline sym::expr to_expr(const int_like& i)
{
    return visit([](const auto& x) { return sym::arg(x); }, i);
}

MIGRAPHX_EXPORT void migraphx_to_value(value& v, const int_like& i);
MIGRAPHX_EXPORT void migraphx_from_value(const value& v, int_like& i);

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
