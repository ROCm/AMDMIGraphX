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
#include <cmath>
#include <migraphx/float_equal.hpp>
#include <migraphx/float8_e8m0.hpp>
#include <migraphx/type_traits.hpp>
#include "test.hpp"

#include <limits>
#include <numeric>
#include <sstream>
#include <type_traits>
#include <vector>

using e8m0 = migraphx::fp8::fp8e8m0fnu;

TEST_CASE(test_cast_to_float)
{
    std::vector<uint8_t> bit_vals(256);
    std::iota(bit_vals.begin(), bit_vals.end(), 0);
    EXPECT(std::all_of(bit_vals.begin(), bit_vals.end(), [](uint8_t bit_val) {
        float x = e8m0(bit_val, e8m0::from_bits());
        if(bit_val == 255)
            return std::isnan(x);
        return migraphx::float_equal(x, std::ldexp(1.0f, bit_val - 127));
    }));
}

TEST_CASE(test_round_trip)
{
    std::vector<uint8_t> bit_vals(255);
    std::iota(bit_vals.begin(), bit_vals.end(), 0);
    EXPECT(std::all_of(bit_vals.begin(), bit_vals.end(), [](uint8_t bit_val) {
        return e8m0(float(e8m0(bit_val, e8m0::from_bits()))).data == bit_val;
    }));
}

TEST_CASE(test_cast_from_float_rounds_half_up)
{
    EXPECT(e8m0(1.0f).data == 127);
    EXPECT(e8m0(1.4f).data == 127);
    EXPECT(e8m0(1.5f).data == 128);
    EXPECT(e8m0(3.0f).data == 129);
    EXPECT(e8m0(0.7f).data == 126);
    EXPECT(e8m0(0.75f).data == 127);
    EXPECT(e8m0(std::ldexp(1.4f, 127)).data == 254);
}

TEST_CASE(test_cast_from_float_denormal)
{
    EXPECT(e8m0(std::ldexp(1.0f, -127)).data == 0);
    EXPECT(e8m0(std::numeric_limits<float>::denorm_min()).data == 0);
    EXPECT(e8m0(std::ldexp(1.5f, -127)).data == 1);
    EXPECT(e8m0(std::ldexp(1.0f, -126)).data == 1);
}

TEST_CASE(test_cast_from_float_nan)
{
    for(float x : {std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity(),
                   std::numeric_limits<float>::quiet_NaN()})
    {
        EXPECT(e8m0(x).is_nan());
    }
}

// Like convert, values clamp to [2^-127, 2^127]
TEST_CASE(test_cast_from_float_saturates)
{
    for(float x : {0.0f, -0.0f, -2.0f, -std::numeric_limits<float>::max()})
    {
        EXPECT(e8m0(x).data == 0);
    }
    EXPECT(e8m0(std::ldexp(1.5f, 127)).data == 254);
    EXPECT(e8m0(std::numeric_limits<float>::max()).data == 254);
}

TEST_CASE(test_numeric_limits)
{
    EXPECT(migraphx::float_equal(float(std::numeric_limits<e8m0>::max()), std::ldexp(1.0f, 127)));
    EXPECT(
        migraphx::float_equal(float(std::numeric_limits<e8m0>::lowest()), std::ldexp(1.0f, -127)));
    EXPECT(migraphx::float_equal(float(std::numeric_limits<e8m0>::min()), std::ldexp(1.0f, -127)));
    EXPECT(migraphx::float_equal(float(std::numeric_limits<e8m0>::epsilon()), 1.0f));
    EXPECT(std::numeric_limits<e8m0>::quiet_NaN().is_nan());
    EXPECT(not std::numeric_limits<e8m0>::has_infinity);
}

TEST_CASE(test_nan_is_not_equal)
{
    auto nan = std::numeric_limits<e8m0>::quiet_NaN();
    EXPECT(not(nan == nan));
    EXPECT(std::isnan(nan));
    EXPECT(not std::isfinite(nan));
    EXPECT(std::isfinite(e8m0(2.0f)));
}

TEST_CASE(test_compare)
{
    auto a = e8m0(0.5f);
    auto b = e8m0(4.0f);
    EXPECT(a == e8m0(0.5f));
    EXPECT(a < b);
    EXPECT(b > a);
    EXPECT(not(a == b));
}

TEST_CASE(test_arithmetic)
{
    auto a = e8m0(2.0f);
    a *= e8m0(4.0f);
    EXPECT(a.data == 130);
    a /= 2.0f;
    EXPECT(a.data == 129);
    EXPECT(migraphx::float_equal(e8m0(2.0f) * e8m0(0.25f), 0.5f));
    EXPECT(migraphx::float_equal(migraphx::fp8::fabs(e8m0(8.0f)), 8.0f));
}

TEST_CASE(test_traits)
{
    EXPECT(migraphx::is_floating_point<e8m0>{});
    EXPECT(not migraphx::is_signed<e8m0>{});
    EXPECT(std::is_same<std::common_type_t<e8m0, float>, float>{});
    EXPECT(std::is_same<std::common_type_t<e8m0, e8m0>, e8m0>{});
    EXPECT(std::is_same<std::common_type_t<e8m0, migraphx::fp8::fp8e4m3fn>, float>{});
    EXPECT(std::is_same<std::common_type_t<migraphx::bf16, e8m0>, float>{});
    EXPECT(sizeof(e8m0) == 1);
}

TEST_CASE(test_stream_op)
{
    std::stringstream ss;
    ss << e8m0(0.5f);
    EXPECT(std::string("0.5") == ss.str());
    ss = std::stringstream();
    ss << std::numeric_limits<e8m0>::quiet_NaN();
    EXPECT(std::string("nan") == ss.str());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
