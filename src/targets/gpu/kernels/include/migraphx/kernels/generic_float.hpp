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
#ifndef MIGRAPHX_GUARD_KERNELS_GENERIC_FLOAT_HPP
#define MIGRAPHX_GUARD_KERNELS_GENERIC_FLOAT_HPP

#include <migraphx/kernels/bit.hpp>
#include <migraphx/kernels/bit_cast.hpp>
#include <migraphx/kernels/types.hpp>
#include <migraphx/kernels/type_traits.hpp>

namespace migraphx {

// The device version of migraphx::generic_float. The behavior must match the host one.
struct generic_float_flags
{
    static constexpr unsigned int none = 0u;
    // No infinity, and the only nan is the one with every exponent and mantissa bit set. Values
    // past the largest finite one saturate when converted from float.
    static constexpr unsigned int finite = 1u;
    // No sign bit
    static constexpr unsigned int no_sign = 2u;
    // The smallest exponent is an ordinary one, so there is no zero or subnormal value
    static constexpr unsigned int no_zero = 4u;
};

template <unsigned int Bytes>
struct generic_float_storage;

template <>
struct generic_float_storage<1>
{
    using type = uint8_t;
};

template <>
struct generic_float_storage<2>
{
    using type = uint16_t;
};

template <>
struct generic_float_storage<4>
{
    using type = uint32_t;
};

struct float32_parts
{
    uint32_t mantissa;
    uint32_t exponent;
    uint32_t sign;

    static constexpr unsigned int exponent_width() { return 8; }

    static constexpr unsigned int mantissa_width() { return 23; }

    static constexpr unsigned int max_exponent() { return all_ones<8>(); }

    static constexpr int exponent_bias() { return all_ones<7>(); }

    constexpr float to_float() const noexcept
    {
        return migraphx::bit_cast<float>((sign << 31u) | (exponent << 23u) | mantissa);
    }
};

constexpr float32_parts get_parts(float f)
{
    const auto bits = migraphx::bit_cast<uint32_t>(f);
    return {bits & all_ones<23>(), (bits >> 23u) & all_ones<8>(), bits >> 31u};
}

template <unsigned int MantissaSize, unsigned int ExponentSize, unsigned int Flags = 0>
struct generic_float
{
    static constexpr bool finite_only = (Flags & generic_float_flags::finite) != 0;
    static constexpr bool has_sign    = (Flags & generic_float_flags::no_sign) == 0;
    static constexpr bool has_zero    = (Flags & generic_float_flags::no_zero) == 0;

    static_assert(MantissaSize > 0 or finite_only,
                  "Without a mantissa the all ones exponent is nan");
    static_assert(has_zero or (MantissaSize == 0 and not has_sign),
                  "no_zero needs an unsigned format without a mantissa");

    using type = typename generic_float_storage<bit_ceil(
        (MantissaSize + ExponentSize + (has_sign ? 1 : 0) + 7) / 8)>::type;

    type data = 0;

    struct from_bits_t
    {
    };
    static constexpr from_bits_t from_bits() { return {}; }

    constexpr generic_float() = default;

    explicit constexpr generic_float(type bits, from_bits_t) noexcept : data(bits) {}

    static constexpr int exponent_bias() { return all_ones<ExponentSize - 1>(); }

    constexpr unsigned int mantissa() const noexcept { return data & all_ones<MantissaSize>(); }

    constexpr unsigned int exponent() const noexcept
    {
        return (data >> MantissaSize) & all_ones<ExponentSize>();
    }

    constexpr unsigned int sign() const noexcept
    {
        return has_sign ? (data >> (MantissaSize + ExponentSize)) & 1u : 0u;
    }

    // The magnitude bits of the nan, or of infinity when there is no nan with a payload
    static constexpr unsigned int top_bits()
    {
        return (all_ones<ExponentSize>() << MantissaSize) |
               (finite_only ? all_ones<MantissaSize>() : 0u);
    }

    static constexpr type pack(unsigned int sign_bit, unsigned int magnitude)
    {
        if constexpr(has_sign)
            return static_cast<type>(magnitude | sign_bit << (MantissaSize + ExponentSize));
        else
            return static_cast<type>(magnitude);
    }

    explicit constexpr generic_float(float f) noexcept { from_float(get_parts(f)); }

    // A double past the float range would narrow to infinity, which is not the nearest value of a
    // type that has none. A type that has one keeps that result.
    explicit constexpr generic_float(double d) noexcept
    {
        constexpr double float_max = 3.4028234663852886e+38;
        constexpr double inf       = __builtin_inf();
        if(finite_only and d > float_max and d < inf)
            from_float(get_parts(static_cast<float>(float_max)));
        else if(finite_only and d < -float_max and d > -inf)
            from_float(get_parts(static_cast<float>(-float_max)));
        else
            from_float(get_parts(static_cast<float>(d)));
    }

    // Every other arithmetic type, including the 64 bit integers, converts through float
    template <class U,
              MIGRAPHX_REQUIRES(is_convertible<U, float>{} and not is_same<U, float>{} and
                                not is_same<U, double>{} and not is_same<U, generic_float>{})>
    explicit constexpr generic_float(U f) noexcept : generic_float(static_cast<float>(f))
    {
    }

    // Only for built-in types, so that a type that converts to everything is not taken for a float
    template <class U, MIGRAPHX_REQUIRES(is_integral<U>{} or is_floating_point<U>{})>
    constexpr generic_float& operator=(U f) noexcept
    {
        *this = generic_float(f);
        return *this;
    }

    template <bool B = has_sign, MIGRAPHX_REQUIRES(B)>
    constexpr generic_float operator-() const noexcept
    {
        generic_float result = *this;
        result.data          = pack(not sign(), data & all_ones<MantissaSize + ExponentSize>());
        return result;
    }

    constexpr generic_float operator+() const noexcept { return *this; }

    constexpr float to_float() const noexcept
    {
        float32_parts f{0, 0, sign()};

        if(finite_only and is_nan())
        {
            f.exponent = float32_parts::max_exponent();
            f.mantissa = 1u << (float32_parts::mantissa_width() - 1u);
            return f.to_float();
        }

        if(not has_zero)
        {
            // The exponent field is the whole value, and it can be below the smallest float32
            // normal, in which case the float32 is subnormal
            const int fe = int(exponent()) + float32_parts::exponent_bias() - exponent_bias();
            if(fe >= 1)
            {
                f.exponent = fe;
            }
            else if(fe >= 1 - int(float32_parts::mantissa_width()))
            {
                f.mantissa = 1u << (float32_parts::mantissa_width() - 1u + fe);
            }
            return f.to_float();
        }

        if(exponent() == 0 and ExponentSize != float32_parts::exponent_width()) // subnormal fps
        {
            if(mantissa() != 0)
            {
                uint32_t shift = 0;
                f.mantissa     = mantissa();

                if(MantissaSize < float32_parts::mantissa_width())
                {
                    shift = MantissaSize - (32 - countl_zero(mantissa()));
                    f.mantissa <<= (shift + 1u);
                }

                f.exponent = float32_parts::exponent_bias() - exponent_bias() - shift;
                f.mantissa = (f.mantissa << (float32_parts::mantissa_width() - MantissaSize)) &
                             all_ones<23>();
            }
        }
        else if(not finite_only and exponent() == all_ones<ExponentSize>())
        {
            f.mantissa = mantissa() << (float32_parts::mantissa_width() - MantissaSize);
            f.exponent = float32_parts::max_exponent();
        }
        else
        {
            f.mantissa = mantissa() << (float32_parts::mantissa_width() - MantissaSize);
            constexpr const int diff = float32_parts::exponent_bias() - exponent_bias();
            f.exponent               = int(exponent()) + diff;
        }

        return f.to_float();
    }

    // Shift `significand` right by `drop` bits, rounding to nearest with ties to even.
    // This is the rounding the hardware conversions use.
    static constexpr uint32_t rne_shift(uint32_t significand, int drop) noexcept
    {
        if(drop <= 0)
            return significand;
        if(drop >= 32)
            return 0;
        const auto udrop = uint32_t(drop);
        const auto lsb   = (significand >> udrop) & 1u;
        return (significand + (1u << (udrop - 1u)) - 1u + lsb) >> udrop;
    }

    // The exponent field of the nearest power of two, which is the whole value. It rounds half up
    // and clamps to the finite range.
    static constexpr unsigned int round_exponent_field(float32_parts f) noexcept
    {
        constexpr const int diff = float32_parts::exponent_bias() - exponent_bias();
        int field                = 0;
        if(f.exponent == 0)
        {
            // A float32 subnormal is mantissa * 2^-149 and has no implicit leading one
            if(f.mantissa == 0)
                return 0;
            const int msb      = 31 - countl_zero(f.mantissa);
            const int half_bit = msb >= 1 ? int((f.mantissa >> uint32_t(msb - 1)) & 1u) : 0;
            field              = msb - 149 + exponent_bias() + half_bit;
        }
        else
        {
            field = int(f.exponent) - diff +
                    int((f.mantissa >> (float32_parts::mantissa_width() - 1u)) & 1u);
        }
        const int top = int(top_bits()) - 1;
        return unsigned(field < 0 ? 0 : (field > top ? top : field));
    }

    constexpr void from_float(float32_parts f) noexcept
    {
        constexpr const int diff = float32_parts::exponent_bias() - exponent_bias();
        constexpr const int drop = int(float32_parts::mantissa_width() - MantissaSize);

        const unsigned int s = f.sign;

        if(f.exponent == float32_parts::max_exponent())
        {
            if constexpr(finite_only)
            {
                data = pack(s, top_bits());
            }
            else
            {
                // Narrowing the payload must not turn a nan into an infinity.
                uint32_t payload = f.mantissa >> uint32_t(drop);
                if(f.mantissa != 0 and payload == 0)
                    payload = 1u << (MantissaSize - 1);
                data = pack(s, top_bits() | payload);
            }
            return;
        }

        // Without a sign every negative value, and -0, clamps to the smallest value, which is
        // all zero bits
        if(not has_sign and s != 0)
        {
            data = 0;
            return;
        }

        if(not has_zero)
        {
            data = pack(0, round_exponent_field(f));
            return;
        }

        // A float32 subnormal has no implicit leading one, but it shares the exponent of the
        // smallest float32 normal.
        const bool subnormal = f.exponent == 0;
        const int e          = int(subnormal ? 1u : f.exponent) - diff;
        const uint32_t significand =
            f.mantissa | (subnormal ? 0u : 1u << float32_parts::mantissa_width());

        // Every exponent step below the target's minimum drops one more significand bit.
        const auto m = rne_shift(significand, drop + (1 - e > 0 ? 1 - e : 0));
        // The significand's leading one lands in the exponent field, so a rounding carry out of
        // the significand bumps the exponent for free, and a result that is subnormal in the
        // target just leaves the exponent field at zero.
        const uint32_t bits = (uint32_t((e > 1 ? e : 1) - 1) << MantissaSize) + m;

        // Past the largest finite value, round to infinity, or saturate when there is none
        data = pack(s, bits >= top_bits() ? top_bits() - (finite_only ? 1u : 0u) : bits);
    }

    constexpr bool is_normal() const noexcept
    {
        return is_finite() and (exponent() != 0 or not has_zero);
    }

    constexpr bool is_inf() const noexcept
    {
        return not finite_only and exponent() == all_ones<ExponentSize>() and mantissa() == 0;
    }

    constexpr bool is_nan() const noexcept
    {
        if(finite_only)
            return exponent() == all_ones<ExponentSize>() and
                   mantissa() == all_ones<MantissaSize>();
        return exponent() == all_ones<ExponentSize>() and mantissa() != 0;
    }

    constexpr bool is_finite() const noexcept
    {
        return finite_only ? not is_nan() : exponent() != all_ones<ExponentSize>();
    }

    constexpr operator float() const noexcept { return this->to_float(); }

    static constexpr generic_float infinity()
    {
        static_assert(not finite_only, "This type has no infinity");
        return generic_float{pack(0, top_bits()), from_bits()};
    }

    static constexpr generic_float snan()
    {
        if constexpr(finite_only)
            return qnan();
        else
            return generic_float{pack(0, top_bits() | (1u << (MantissaSize - 2u))), from_bits()};
    }

    static constexpr generic_float qnan()
    {
        if constexpr(finite_only)
            return generic_float{pack(0, top_bits()), from_bits()};
        else
            return generic_float{pack(0, top_bits() | (1u << (MantissaSize - 1u))), from_bits()};
    }

    static constexpr generic_float min()
    {
        return generic_float{pack(0, has_zero ? 1u << MantissaSize : 0u), from_bits()};
    }

    // Without subnormals the smallest value is the smallest normal
    static constexpr generic_float denorm_min()
    {
        return generic_float{pack(0, has_zero ? 1u : 0u), from_bits()};
    }

    // Without a sign the lowest value is the smallest one, all zero bits
    static constexpr generic_float lowest()
    {
        return generic_float{pack(1, has_sign ? top_bits() - 1u : 0u), from_bits()};
    }

    static constexpr generic_float max()
    {
        return generic_float{pack(0, top_bits() - 1u), from_bits()};
    }

    static constexpr generic_float epsilon()
    {
        generic_float x{1.0f};
        x.data++;
        return generic_float{x.to_float() - 1.0f};
    }
// NOLINTNEXTLINE
#define MIGRAPHX_GENERIC_FLOAT_ASSIGN_OP(op)                       \
    constexpr generic_float& operator op(const generic_float& rhs) \
    {                                                              \
        float self = *this;                                        \
        float frhs = rhs;                                          \
        self op frhs;                                              \
        *this = generic_float(self);                               \
        return *this;                                              \
    }
    MIGRAPHX_GENERIC_FLOAT_ASSIGN_OP(*=)
    MIGRAPHX_GENERIC_FLOAT_ASSIGN_OP(-=)
    MIGRAPHX_GENERIC_FLOAT_ASSIGN_OP(+=)
    MIGRAPHX_GENERIC_FLOAT_ASSIGN_OP(/=)
#undef MIGRAPHX_GENERIC_FLOAT_ASSIGN_OP
    // A type with no zero is not closed under arithmetic, so the result stays float
    using arithmetic_type = conditional_t<has_zero, generic_float, float>;
// NOLINTNEXTLINE
#define MIGRAPHX_GENERIC_FLOAT_BINARY_OP(op)                                                     \
    friend constexpr arithmetic_type operator op(const generic_float& x, const generic_float& y) \
    {                                                                                            \
        return arithmetic_type(float(x) op float(y));                                            \
    }
    MIGRAPHX_GENERIC_FLOAT_BINARY_OP(*)
    MIGRAPHX_GENERIC_FLOAT_BINARY_OP(-)
    MIGRAPHX_GENERIC_FLOAT_BINARY_OP(+)
    MIGRAPHX_GENERIC_FLOAT_BINARY_OP(/)
#undef MIGRAPHX_GENERIC_FLOAT_BINARY_OP
// NOLINTNEXTLINE
#define MIGRAPHX_GENERIC_FLOAT_COMPARE_OP(op)                                         \
    friend constexpr bool operator op(const generic_float& x, const generic_float& y) \
    {                                                                                 \
        return float(x) op float(y);                                                  \
    }
    MIGRAPHX_GENERIC_FLOAT_COMPARE_OP(<)
    MIGRAPHX_GENERIC_FLOAT_COMPARE_OP(<=)
    MIGRAPHX_GENERIC_FLOAT_COMPARE_OP(>)
    MIGRAPHX_GENERIC_FLOAT_COMPARE_OP(>=)
#undef MIGRAPHX_GENERIC_FLOAT_COMPARE_OP

    friend constexpr bool operator==(const generic_float& x, const generic_float& y)
    {
        if(not x.is_finite() or not y.is_finite())
            return false;

        // +0 and -0 are equal
        constexpr unsigned int magnitude = all_ones<MantissaSize + ExponentSize>();
        if(has_zero and (x.data & magnitude) == 0 and (y.data & magnitude) == 0)
            return true;

        return x.data == y.data;
    }

    friend constexpr bool operator!=(const generic_float& x, const generic_float& y)
    {
        return not(x == y);
    }
};

} // namespace migraphx
#endif // MIGRAPHX_GUARD_KERNELS_GENERIC_FLOAT_HPP
