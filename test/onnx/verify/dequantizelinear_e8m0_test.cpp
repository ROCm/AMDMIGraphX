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

#include <migraphx/register_target.hpp>
#include <migraphx/verify.hpp>
#include <onnx_test.hpp>

TEST_CASE(dequantizelinear_e8m0_test)
{
    migraphx::program p = read_onnx("dequantizelinear_e8m0_test.onnx");
    p.compile(migraphx::make_target("ref"));

    migraphx::shape x_shape{migraphx::shape::int8_type, {2, 8}};
    std::vector<int8_t> x = {1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, -5, -6, -7, -8};
    // E8M0 bytes: 0.5, 1, 2, 4, each shared by 4 values along axis 1
    migraphx::shape scale_shape{migraphx::shape::fp8e8m0fnu_type, {2, 2}};
    std::vector<uint8_t> scale = {126, 127, 128, 129};

    migraphx::parameter_map pm;
    pm["x"]     = migraphx::argument{x_shape, x.data()};
    pm["scale"] = migraphx::argument{scale_shape, scale.data()};
    auto result = p.eval(pm).back();
    EXPECT(result.get_shape() == migraphx::shape{migraphx::shape::float_type, {2, 8}});

    std::vector<float> result_vector;
    result.visit([&](auto output) { result_vector.assign(output.begin(), output.end()); });
    std::vector<float> gold = {0.5, 1, 1.5, 2, 5, 6, 7, 8, -2, -4, -6, -8, -20, -24, -28, -32};
    EXPECT(result_vector == gold);
}

TEST_CASE(dequantizelinear_e8m0_raw_test)
{
    migraphx::program p = read_onnx("dequantizelinear_e8m0_raw_test.onnx");
    p.compile(migraphx::make_target("ref"));

    migraphx::shape x_shape{migraphx::shape::int8_type, {2, 8}};
    std::vector<int8_t> x = {1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, 1, 2, 3, 4};

    migraphx::parameter_map pm;
    pm["x"]     = migraphx::argument{x_shape, x.data()};
    auto result = p.eval(pm).back();

    std::vector<float> result_vector;
    result.visit([&](auto output) { result_vector.assign(output.begin(), output.end()); });
    // Scales 0.5, 1, 2 and 2^-127, the smallest E8M0 value (a float denormal)
    const float tiny        = std::ldexp(1.0f, -127);
    std::vector<float> gold = {
        0.5, 1, 1.5, 2, 5, 6, 7, 8, -2, -4, -6, -8, tiny, 2 * tiny, 3 * tiny, 4 * tiny};
    EXPECT(result_vector == gold);
}
