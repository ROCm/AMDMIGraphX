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
 *
 */
#ifndef MIGRAPHX_GUARD_KERNELS_FLOAT8_E8M0_HPP
#define MIGRAPHX_GUARD_KERNELS_FLOAT8_E8M0_HPP

#include <migraphx/kernels/generic_float.hpp>

namespace migraphx {
namespace fp8 {

template <typename T>
class numeric_limits;

// OCP MX block scale: the byte b is 2^(b - 127), and 255 is NaN. It has no sign and no zero.
using fp8e8m0fnu =
    migraphx::generic_float<0,
                            8,
                            generic_float_flags::finite | generic_float_flags::no_sign |
                                generic_float_flags::no_zero>;

template <>
class numeric_limits<fp8e8m0fnu>
{
    public:
    static constexpr bool has_infinity = false;
    static constexpr fp8e8m0fnu epsilon() { return fp8e8m0fnu::epsilon(); }
    // NOLINTNEXTLINE
    static constexpr fp8e8m0fnu quiet_NaN() { return fp8e8m0fnu::qnan(); }
    static constexpr fp8e8m0fnu max() { return fp8e8m0fnu::max(); }
    static constexpr fp8e8m0fnu min() { return fp8e8m0fnu::min(); }
    static constexpr fp8e8m0fnu lowest() { return fp8e8m0fnu::lowest(); }
};

} // namespace fp8

// The unused parameter keeps these overloads apart from the ones in type_traits.hpp and float8.hpp
template <class T, MIGRAPHX_REQUIRES(is_same<T, fp8::fp8e8m0fnu>{})>
constexpr T numeric_max(fp8::fp8e8m0fnu* unused = nullptr)
{
    (void)(unused);
    return fp8::numeric_limits<T>::max();
}

template <class T, MIGRAPHX_REQUIRES(is_same<T, fp8::fp8e8m0fnu>{})>
constexpr T numeric_lowest(fp8::fp8e8m0fnu* unused = nullptr)
{
    (void)(unused);
    return fp8::numeric_limits<T>::lowest();
}

} // namespace migraphx

#endif // MIGRAPHX_GUARD_KERNELS_FLOAT8_E8M0_HPP
