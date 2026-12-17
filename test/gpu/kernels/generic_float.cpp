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
#include <migraphx/kernels/generic_float.hpp>
#include <migraphx/kernels/float8_e8m0.hpp>
#include <migraphx/kernels/bit_cast.hpp>
#include <migraphx/kernels/float_equal.hpp>
#include <migraphx/kernels/test.hpp>

using e8m0            = migraphx::fp8::fp8e8m0fnu;
using fp16            = migraphx::generic_float<10, 5>;
using bfloat          = migraphx::generic_float<7, 8>;
using generic_float32 = migraphx::generic_float<23, 8>;

constexpr float pow2(int k)
{
    return migraphx::bit_cast<float>(migraphx::uint32_t(k + 127) << 23u);
}

TEST_CASE(e8m0_is_one_byte) { EXPECT(sizeof(e8m0) == 1); }

TEST_CASE(e8m0_to_float)
{
    // 2^-127 is a float32 subnormal
    EXPECT(migraphx::bit_cast<migraphx::uint32_t>(
               float(e8m0(migraphx::uint8_t{0}, e8m0::from_bits()))) == 0x00400000u);
    for(int b = 1; b < 255; b++)
    {
        EXPECT(migraphx::float_equal(float(e8m0(migraphx::uint8_t(b), e8m0::from_bits())),
                                     pow2(b - 127)));
    }
    EXPECT(e8m0(migraphx::uint8_t{255}, e8m0::from_bits()).is_nan());
}

TEST_CASE(e8m0_round_trip)
{
    for(int b = 0; b < 255; b++)
    {
        EXPECT(e8m0(float(e8m0(migraphx::uint8_t(b), e8m0::from_bits()))).data == b);
    }
}

TEST_CASE(e8m0_rounds_half_up)
{
    EXPECT(e8m0(1.0f).data == 127);
    EXPECT(e8m0(1.4f).data == 127);
    EXPECT(e8m0(1.5f).data == 128);
    EXPECT(e8m0(3.0f).data == 129);
    EXPECT(e8m0(0.7f).data == 126);
    EXPECT(e8m0(0.75f).data == 127);
}

TEST_CASE(e8m0_subnormal_floats)
{
    EXPECT(e8m0(migraphx::bit_cast<float>(migraphx::uint32_t{0x00400000})).data == 0);
    EXPECT(e8m0(migraphx::bit_cast<float>(migraphx::uint32_t{0x00000001})).data == 0);
    EXPECT(e8m0(migraphx::bit_cast<float>(migraphx::uint32_t{0x00600000})).data == 1);
    EXPECT(e8m0(migraphx::bit_cast<float>(migraphx::uint32_t{0x00800000})).data == 1);
}

TEST_CASE(e8m0_saturates)
{
    EXPECT(e8m0(0.0f).data == 0);
    EXPECT(e8m0(-0.0f).data == 0);
    EXPECT(e8m0(-2.0f).data == 0);
    EXPECT(e8m0(-3.0e38f).data == 0);
    EXPECT(e8m0(3.0e38f).data == 254);
}

TEST_CASE(e8m0_nan)
{
    EXPECT(e8m0(migraphx::bit_cast<float>(migraphx::uint32_t{0x7F800000})).is_nan());
    EXPECT(e8m0(migraphx::bit_cast<float>(migraphx::uint32_t{0xFF800000})).is_nan());
    EXPECT(e8m0(migraphx::bit_cast<float>(migraphx::uint32_t{0x7FC00000})).is_nan());
    EXPECT(not(e8m0::qnan() == e8m0::qnan()));
}

TEST_CASE(e8m0_from_double_and_integers)
{
    EXPECT(e8m0(1.0e300).data == 254);
    EXPECT(e8m0(-1.0e300).data == 0);
    EXPECT(e8m0(4.0).data == 129);
    EXPECT(e8m0(migraphx::int64_t{4}).data == 129);
    EXPECT(e8m0(migraphx::uint64_t{1} << 40u).data == 167);
    EXPECT(e8m0(migraphx::int64_t{-4}).data == 0);
    EXPECT(e8m0(migraphx::bit_cast<double>(migraphx::uint64_t{0x7FF0000000000000})).is_nan());
}

TEST_CASE(double_past_float_range)
{
    // A type with an infinity keeps the usual result, one without saturates
    EXPECT(generic_float32(1.0e300).is_inf());
    EXPECT(generic_float32(-1.0e300).is_inf());
    EXPECT(e8m0(1.0e300).data == 254);
}

TEST_CASE(e8m0_assignment_from_float)
{
    e8m0 a;
    a = e8m0(2.0f) * e8m0(4.0f);
    EXPECT(a.data == 130);
    a = 0.5f;
    EXPECT(a.data == 126);
}

TEST_CASE(e8m0_limits)
{
    EXPECT(e8m0::max().data == 254);
    EXPECT(e8m0::min().data == 0);
    EXPECT(e8m0::lowest().data == 0);
    EXPECT(e8m0::denorm_min().data == 0);
    EXPECT(e8m0::epsilon().data == 127);
    EXPECT(e8m0::qnan().data == 255);
    EXPECT(e8m0::snan().data == 255);
    EXPECT(not migraphx::fp8::numeric_limits<e8m0>::has_infinity);
    EXPECT(migraphx::fp8::numeric_limits<e8m0>::max().data == 254);
}

TEST_CASE(half_values)
{
    EXPECT(fp16(1.0f).data == 0x3C00);
    EXPECT(fp16(-2.0f).data == 0xC000);
    EXPECT(fp16(65504.0f).data == 0x7BFF);
    EXPECT(fp16(65520.0f).data == 0x7C00);
    EXPECT(fp16(5.9604645e-08f).data == 0x0001);
    EXPECT(migraphx::float_equal(float(fp16(0.333251953125f)), 0.333251953125f));
    EXPECT(fp16::max().data == 0x7BFF);
    EXPECT(fp16::lowest().data == 0xFBFF);
    EXPECT(fp16::min().data == 0x0400);
    EXPECT(fp16::denorm_min().data == 0x0001);
    EXPECT(fp16::infinity().data == 0x7C00);
    EXPECT(fp16::epsilon().data == 0x1400);
    EXPECT(fp16::infinity().is_inf());
    EXPECT(fp16::qnan().is_nan());
    EXPECT((-fp16(1.0f)).data == 0xBC00);
}

TEST_CASE(bf16_values)
{
    EXPECT(bfloat(1.0f).data == 0x3F80);
    EXPECT(bfloat(-1.0f).data == 0xBF80);
    EXPECT(bfloat(1.0078125f).data == 0x3F81);
    // Ties go to even
    EXPECT(bfloat(1.00390625f).data == 0x3F80);
    EXPECT(bfloat(1.01171875f).data == 0x3F82);
    EXPECT(bfloat::max().data == 0x7F7F);
    EXPECT(bfloat::infinity().data == 0x7F80);
}

TEST_CASE(compare_and_arithmetic)
{
    EXPECT(fp16(1.0f) == fp16(1.0f));
    EXPECT(fp16(0.0f) == -fp16(0.0f));
    EXPECT(fp16(1.0f) < fp16(2.0f));
    EXPECT((fp16(1.5f) + fp16(1.0f)).data == fp16(2.5f).data);
    EXPECT(e8m0(2.0f) == e8m0(2.0f));
    EXPECT(e8m0(0.5f) < e8m0(4.0f));
    auto a = e8m0(2.0f);
    a *= e8m0(4.0f);
    EXPECT(a.data == 130);
    // E8M0 is not closed under arithmetic, so the result is a float
    EXPECT(migraphx::is_same<decltype(e8m0(2.0f) * e8m0(4.0f)), float>{});
    EXPECT(migraphx::is_same<decltype(fp16(2.0f) * fp16(4.0f)), fp16>{});
}
