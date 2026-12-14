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
#include <migraphx/float_equal.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/verify.hpp>
#include <onnx_test.hpp>
#include <cmath>
#include <limits>

// Runs a Cast to FLOAT8E8M0 model on ref and returns the e8m0 bytes
static std::vector<uint8_t> run_cast_e8m0(const std::string& file)
{
    migraphx::program p = read_onnx(file);
    p.compile(migraphx::make_target("ref"));
    // 1.6 * 2^127 rounds past 2^127, the largest e8m0 value
    std::vector<float> x = {1.0f,
                            1.4f,
                            1.5f,
                            3.0f,
                            0.0f,
                            -2.0f,
                            std::ldexp(1.6f, 127),
                            std::numeric_limits<float>::quiet_NaN()};
    migraphx::parameter_map pm;
    pm["x"]     = migraphx::argument{migraphx::shape{migraphx::shape::float_type, {8}}, x.data()};
    auto result = p.eval(pm).back();
    EXPECT(result.get_shape().type() == migraphx::shape::fp8e8m0fnu_type);
    auto output = result.get<migraphx::fp8::fp8e8m0fnu>();
    std::vector<uint8_t> bits;
    std::transform(output.begin(),
                   output.end(),
                   std::back_inserter(bits),
                   [](migraphx::fp8::fp8e8m0fnu x) { return x.data; });
    return bits;
}

// The gold values match onnx.numpy_helper.to_float8e8m0
TEST_CASE(cast_e8m0_test)
{
    std::vector<uint8_t> gold = {127, 128, 128, 129, 0, 128, 254, 255};
    EXPECT(run_cast_e8m0("cast_e8m0_test.onnx") == gold);
}

TEST_CASE(cast_e8m0_down_test)
{
    std::vector<uint8_t> gold = {127, 127, 127, 128, 0, 128, 254, 255};
    EXPECT(run_cast_e8m0("cast_e8m0_down_test.onnx") == gold);
}

TEST_CASE(cast_e8m0_nearest_test)
{
    std::vector<uint8_t> gold = {127, 127, 128, 129, 0, 128, 254, 255};
    EXPECT(run_cast_e8m0("cast_e8m0_nearest_test.onnx") == gold);
}

TEST_CASE(cast_e8m0_no_saturate_test)
{
    std::vector<uint8_t> gold = {127, 128, 128, 129, 0, 128, 255, 255};
    EXPECT(run_cast_e8m0("cast_e8m0_no_saturate_test.onnx") == gold);
}

TEST_CASE(cast_e8m0_nearest_no_saturate_test)
{
    std::vector<uint8_t> gold = {127, 127, 128, 129, 0, 128, 255, 255};
    EXPECT(run_cast_e8m0("cast_e8m0_nearest_no_saturate_test.onnx") == gold);
}

TEST_CASE(cast_from_e8m0_test)
{
    migraphx::program p = read_onnx("cast_from_e8m0_test.onnx");
    p.compile(migraphx::make_target("ref"));
    std::vector<uint8_t> x = {127, 126, 128, 129, 0, 254, 130, 255};
    migraphx::parameter_map pm;
    pm["x"] = migraphx::argument{migraphx::shape{migraphx::shape::fp8e8m0fnu_type, {8}}, x.data()};
    auto result = p.eval(pm).back();
    std::vector<float> result_vector;
    result.visit([&](auto output) { result_vector.assign(output.begin(), output.end()); });
    std::vector<float> gold = {
        1.0f, 0.5f, 2.0f, 4.0f, std::ldexp(1.0f, -127), std::ldexp(1.0f, 127), 8.0f};
    EXPECT(std::equal(gold.begin(), gold.end(), result_vector.begin(), [](float a, float b) {
        return migraphx::float_equal(a, b);
    }));
    EXPECT(std::isnan(result_vector.back()));
}
