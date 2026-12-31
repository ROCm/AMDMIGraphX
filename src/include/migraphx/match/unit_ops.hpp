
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
#ifndef MIGRAPHX_GUARD_MATCH_UNIT_OPS_HPP
#define MIGRAPHX_GUARD_MATCH_UNIT_OPS_HPP

#include <migraphx/config.hpp>
#include <migraphx/matcher.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace match {

/// Matches an op that returns x unchanged: mul or div by 1, add or sub of 0
template <class M>
auto unit_op(M x)
{
    auto mul_1 = name("mul")(either_arg(0, 1)(has_value(1.0f, {.atol = 0, .rtol = 0}), x));
    auto div_1 = name("div")(args(x, has_value(1.0f, {.atol = 0, .rtol = 0})));
    auto add_0 = name("add")(either_arg(0, 1)(has_value(0.0f, {.atol = 0, .rtol = 0}), x));
    auto sub_0 = name("sub")(args(x, has_value(0.0f, {.atol = 0, .rtol = 0})));
    return any_of(mul_1, div_1, add_0, sub_0);
}

} // namespace match
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
