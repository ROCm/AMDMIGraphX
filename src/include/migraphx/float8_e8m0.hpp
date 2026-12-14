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
#ifndef MIGRAPHX_GUARD_MIGRAPHX_FLOAT8_E8M0_HPP
#define MIGRAPHX_GUARD_MIGRAPHX_FLOAT8_E8M0_HPP

#include <cstdint>
#include <limits>
#include <ostream>
#include <type_traits>
#include <migraphx/bit_cast.hpp>
#include <migraphx/config.hpp>
#include <migraphx/float8.hpp>
#include <migraphx/generic_float.hpp>
#include <migraphx/requires.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace fp8 {

// OCP MX block scale: the byte b is 2^(b - 127), and 255 is NaN. It has no sign and no zero.
struct fp8e8m0fnu
{
    uint8_t data = 0x00;

    constexpr fp8e8m0fnu()                        = default;
    constexpr fp8e8m0fnu(const fp8e8m0fnu& y)     = default;
    constexpr fp8e8m0fnu(fp8e8m0fnu&& y) noexcept = default;
    ~fp8e8m0fnu()                                 = default;

    struct from_bits_t
    {
    };
    static constexpr from_bits_t from_bits() { return {}; }

    explicit constexpr fp8e8m0fnu(uint8_t bits, from_bits_t) : data(bits) {}

    explicit constexpr fp8e8m0fnu(float v) : data(from_float(v)) {}

    // Rounds half up on the mantissa, so 1.4 becomes 1 and 1.5 becomes 2, as ml_dtypes does. Like
    // convert, which clamps to the lowest and max of a type, values from 2^-127 down, including
    // zero and negatives, become 2^-127, and values past 2^127 become 2^127. Only Inf and NaN
    // become NaN.
    static constexpr uint8_t from_float(float v)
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

    constexpr operator float() const
    {
        if(is_nan())
            return std::numeric_limits<float>::quiet_NaN();
        // 2^-127 is a float denormal
        if(data == 0)
            return migraphx::bit_cast<float>(uint32_t{0x00400000});
        return migraphx::bit_cast<float>(uint32_t{data} << 23u);
    }

    explicit constexpr operator bool() const { return true; }

    constexpr bool is_zero() const { return false; }

    constexpr bool is_nan() const { return data == 0xFF; }

    constexpr bool is_inf() const { return false; }

// NOLINTNEXTLINE
#define MIGRAPHX_FP8E8M0_UNARY_OP(unary_op, binary_op)                                \
    constexpr fp8e8m0fnu& operator unary_op(const fp8e8m0fnu& rhs)                    \
    {                                                                                 \
        const auto tmp = static_cast<float>(*this) binary_op static_cast<float>(rhs); \
        *this          = static_cast<fp8e8m0fnu>(tmp);                                \
        return *this;                                                                 \
    }                                                                                 \
    constexpr fp8e8m0fnu& operator unary_op(const float& rhs)                         \
    {                                                                                 \
        const auto tmp = static_cast<float>(*this) binary_op static_cast<float>(rhs); \
        *this          = static_cast<fp8e8m0fnu>(tmp);                                \
        return *this;                                                                 \
    }

    MIGRAPHX_FP8E8M0_UNARY_OP(*=, *)
    MIGRAPHX_FP8E8M0_UNARY_OP(-=, -)
    MIGRAPHX_FP8E8M0_UNARY_OP(+=, +)
    MIGRAPHX_FP8E8M0_UNARY_OP(/=, /)
#undef MIGRAPHX_FP8E8M0_UNARY_OP

    constexpr fp8e8m0fnu& operator=(const fp8e8m0fnu& rhs)     = default;
    constexpr fp8e8m0fnu& operator=(fp8e8m0fnu&& rhs) noexcept = default;

    template <class U, MIGRAPHX_REQUIRES(std::is_convertible<U, float>{})>
    constexpr fp8e8m0fnu& operator=(U rhs)
    {
        *this = fp8e8m0fnu(static_cast<float>(rhs));
        return *this;
    }

    constexpr bool operator==(const fp8e8m0fnu& rhs) const
    {
        return not is_nan() and not rhs.is_nan() and data == rhs.data;
    }

    constexpr bool operator<(const fp8e8m0fnu& rhs) const
    {
        return static_cast<float>(*this) < static_cast<float>(rhs);
    }

    constexpr bool operator>(const fp8e8m0fnu& rhs) const
    {
        return static_cast<float>(*this) > static_cast<float>(rhs);
    }
};

inline std::ostream& operator<<(std::ostream& os, const fp8e8m0fnu& rhs)
{
    return os << static_cast<float>(rhs);
}

// Every E8M0 value is positive
inline fp8e8m0fnu fabs(fp8e8m0fnu v) { return v; }

template <>
class numeric_limits<fp8e8m0fnu>
{
    public:
    static constexpr bool has_infinity = false;
    // The next value after 1 is 2
    static constexpr fp8e8m0fnu epsilon() { return fp8e8m0fnu(0x7F, fp8e8m0fnu::from_bits()); }
    // NOLINTNEXTLINE
    static constexpr fp8e8m0fnu quiet_NaN() { return fp8e8m0fnu(0xFF, fp8e8m0fnu::from_bits()); }

    static constexpr fp8e8m0fnu max() { return fp8e8m0fnu(0xFE, fp8e8m0fnu::from_bits()); }
    static constexpr fp8e8m0fnu min() { return fp8e8m0fnu(0x00, fp8e8m0fnu::from_bits()); }
    // There are no negative values
    static constexpr fp8e8m0fnu lowest() { return fp8e8m0fnu(0x00, fp8e8m0fnu::from_bits()); }
};

} // namespace fp8
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

// NOLINTBEGIN(cert-dcl58-cpp)
namespace std {

inline bool isfinite(migraphx::fp8::fp8e8m0fnu x) { return not x.is_nan(); }

inline bool isnan(migraphx::fp8::fp8e8m0fnu x) { return x.is_nan(); }

template <>
class numeric_limits<migraphx::fp8::fp8e8m0fnu>
    : public migraphx::fp8::numeric_limits<migraphx::fp8::fp8e8m0fnu>
{
};

template <class U>
struct common_type<migraphx::fp8::fp8e8m0fnu, U> : std::common_type<float, U>
{
};

template <class U>
struct common_type<U, migraphx::fp8::fp8e8m0fnu> : std::common_type<U, float>
{
};

template <>
struct common_type<migraphx::fp8::fp8e8m0fnu, migraphx::fp8::fp8e8m0fnu>
{
    using type = migraphx::fp8::fp8e8m0fnu;
};

// The other 8-bit and 16-bit float classes also specialize common_type for any second type
template <migraphx::fp8::f8_type T, bool FNUZ>
struct common_type<migraphx::fp8::float8<T, FNUZ>, migraphx::fp8::fp8e8m0fnu>
{
    using type = float;
};

template <migraphx::fp8::f8_type T, bool FNUZ>
struct common_type<migraphx::fp8::fp8e8m0fnu, migraphx::fp8::float8<T, FNUZ>>
{
    using type = float;
};

template <unsigned int M, unsigned int E, unsigned int F>
struct common_type<migraphx::generic_float<M, E, F>, migraphx::fp8::fp8e8m0fnu>
{
    using type = float;
};

template <unsigned int M, unsigned int E, unsigned int F>
struct common_type<migraphx::fp8::fp8e8m0fnu, migraphx::generic_float<M, E, F>>
{
    using type = float;
};

} // namespace std
// NOLINTEND(cert-dcl58-cpp)

#endif // MIGRAPHX_GUARD_MIGRAPHX_FLOAT8_E8M0_HPP
