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
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfloat-equal"
#endif // __clang__

#include <migraphx/kernels/bit_cast.hpp>
#include <migraphx/kernels/types.hpp>
#include <migraphx/kernels/type_traits.hpp>

namespace migraphx {
namespace fp8 {

template <typename T>
class numeric_limits;

// OCP MX block scale: the byte b is 2^(b - 127), and 255 is NaN. It has no sign and no zero.
// The conversions match migraphx::fp8::fp8e8m0fnu on the host.
struct fp8e8m0fnu
{
    uint8_t data = 0;

    __device__ constexpr fp8e8m0fnu()                    = default;
    __device__ constexpr fp8e8m0fnu(const fp8e8m0fnu& y) = default;

    struct from_bits_t
    {
    };
    static constexpr __device__ from_bits_t from_bits() { return {}; }

    __device__ explicit constexpr fp8e8m0fnu(uint8_t bits, from_bits_t) : data(bits) {}

    // Rounds half up on the mantissa. Like convert, which clamps to the lowest and max of a type,
    // values from 2^-127 down, including zero and negatives, become 2^-127, and values past 2^127
    // become 2^127. Only Inf and NaN become NaN.
    static constexpr __device__ uint8_t from_float(float v)
    {
        const auto bits     = migraphx::bit_cast<uint32_t>(v);
        const auto exponent = (bits >> 23u) & 0xFFu;
        const auto mantissa = bits & 0x7FFFFFu;
        if(exponent == 0xFF)
            return 0xFF;
        if((bits >> 31u) != 0)
            return 0;
        // A float denormal is below 2^-126, so it becomes 2^-127 or, from 1.5 * 2^-127, 2^-126
        if(exponent == 0)
            return mantissa >= 0x600000u ? 1 : 0;
        const auto result = exponent + (mantissa >= 0x400000u ? 1 : 0);
        return result > 0xFE ? 0xFE : static_cast<uint8_t>(result);
    }

    explicit constexpr __device__ fp8e8m0fnu(const float v) : data(from_float(v)) {}

    explicit constexpr __device__ fp8e8m0fnu(const _Float16 v) : fp8e8m0fnu(static_cast<float>(v))
    {
    }

    explicit constexpr __device__ fp8e8m0fnu(const int v) : fp8e8m0fnu(static_cast<float>(v)) {}

    explicit constexpr __device__ fp8e8m0fnu(const uint32_t v) : fp8e8m0fnu(static_cast<float>(v))
    {
    }

    explicit constexpr __device__ fp8e8m0fnu(const double v) : fp8e8m0fnu(static_cast<float>(v)) {}

    explicit constexpr __device__ fp8e8m0fnu(const bool v) : fp8e8m0fnu(static_cast<float>(v)) {}

    constexpr __device__ operator float() const
    {
        if(is_nan())
            return migraphx::bit_cast<float>(uint32_t{0x7FC00000});
        // 2^-127 is a float denormal
        if(data == 0)
            return migraphx::bit_cast<float>(uint32_t{0x00400000});
        return migraphx::bit_cast<float>(uint32_t{data} << 23u);
    }

    constexpr explicit __device__ operator bool() const { return true; }

    __device__ constexpr bool is_zero() const { return false; }

    __device__ constexpr bool is_nan() const { return data == 0xFF; }

    __device__ constexpr bool is_inf() const { return false; }

// NOLINTNEXTLINE
#define MIGRAPHX_FP8E8M0_SHORT_UNARY_OP(unary_op, binary_op)                          \
    constexpr fp8e8m0fnu& __device__ operator unary_op(const fp8e8m0fnu& rhs)         \
    {                                                                                 \
        const auto tmp = static_cast<float>(*this) binary_op static_cast<float>(rhs); \
        *this          = static_cast<fp8e8m0fnu>(tmp);                                \
        return *this;                                                                 \
    }                                                                                 \
    constexpr fp8e8m0fnu& __device__ operator unary_op(const float& rhs)              \
    {                                                                                 \
        const auto tmp = static_cast<float>(*this) binary_op static_cast<float>(rhs); \
        *this          = static_cast<fp8e8m0fnu>(tmp);                                \
        return *this;                                                                 \
    }

    MIGRAPHX_FP8E8M0_SHORT_UNARY_OP(*=, *)
    MIGRAPHX_FP8E8M0_SHORT_UNARY_OP(-=, -)
    MIGRAPHX_FP8E8M0_SHORT_UNARY_OP(+=, +)
    MIGRAPHX_FP8E8M0_SHORT_UNARY_OP(/=, /)
#undef MIGRAPHX_FP8E8M0_SHORT_UNARY_OP

    __device__ constexpr fp8e8m0fnu& operator=(const fp8e8m0fnu& rhs)     = default;
    __device__ constexpr fp8e8m0fnu& operator=(fp8e8m0fnu&& rhs) noexcept = default;

    __device__ constexpr bool operator<(const fp8e8m0fnu& rhs) const
    {
        return static_cast<float>(*this) < static_cast<float>(rhs);
    }

    __device__ constexpr bool operator>(const fp8e8m0fnu& rhs) const
    {
        return static_cast<float>(*this) > static_cast<float>(rhs);
    }
};

// NOLINTNEXTLINE
#define MIGRAPHX_FP8E8M0_BINARY_OP(binary_op, U)                                            \
    constexpr U __device__ operator binary_op(const fp8e8m0fnu& lhs, const fp8e8m0fnu& rhs) \
    {                                                                                       \
        return U(static_cast<float>(lhs) binary_op static_cast<float>(rhs));                \
    }

MIGRAPHX_FP8E8M0_BINARY_OP(*, fp8e8m0fnu)
MIGRAPHX_FP8E8M0_BINARY_OP(-, fp8e8m0fnu)
MIGRAPHX_FP8E8M0_BINARY_OP(/, fp8e8m0fnu)
MIGRAPHX_FP8E8M0_BINARY_OP(+, fp8e8m0fnu)
MIGRAPHX_FP8E8M0_BINARY_OP(>=, bool)
MIGRAPHX_FP8E8M0_BINARY_OP(<=, bool)
MIGRAPHX_FP8E8M0_BINARY_OP(!=, bool)
#undef MIGRAPHX_FP8E8M0_BINARY_OP

// Every E8M0 value is positive
constexpr __device__ fp8e8m0fnu fabs(fp8e8m0fnu v) { return v; }

__device__ constexpr bool operator==(const fp8e8m0fnu& lhs, const fp8e8m0fnu& rhs)
{
    return not lhs.is_nan() and not rhs.is_nan() and lhs.data == rhs.data;
}

template <>
class numeric_limits<fp8e8m0fnu>
{
    public:
    static constexpr bool has_infinity = false;
    // The next value after 1 is 2
    static constexpr __device__ fp8e8m0fnu epsilon()
    {
        return fp8e8m0fnu(0x7F, fp8e8m0fnu::from_bits());
    }
    // NOLINTNEXTLINE
    static constexpr __device__ fp8e8m0fnu quiet_NaN()
    {
        return fp8e8m0fnu(0xFF, fp8e8m0fnu::from_bits());
    }

    static constexpr __device__ fp8e8m0fnu max()
    {
        return fp8e8m0fnu(0xFE, fp8e8m0fnu::from_bits());
    }
    static constexpr __device__ fp8e8m0fnu min()
    {
        return fp8e8m0fnu(0x00, fp8e8m0fnu::from_bits());
    }
    // There are no negative values
    static constexpr __device__ fp8e8m0fnu lowest()
    {
        return fp8e8m0fnu(0x00, fp8e8m0fnu::from_bits());
    }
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
#if defined(__clang__)
#pragma clang diagnostic pop
#endif // __clang__

#endif // MIGRAPHX_GUARD_KERNELS_FLOAT8_E8M0_HPP
