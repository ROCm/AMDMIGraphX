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
#include <migraphx/half.hpp>
#include <migraphx/register_target.hpp>
#include <onnx_test.hpp>

// From opset 23 x and y_scale can have different types. Every x is an fp4 value times its block's
// scale, so quantizing to fp4 and dequantizing gives x back exactly.
static std::vector<float> mixed_types_input()
{
    std::vector<float> fp4_values = {0.5, 1, 1.5, 2, 3, 4, 6, -1};
    std::vector<float> scales     = {0.5, 1, 2, 4};
    std::vector<float> x(16);
    for(std::size_t i = 0; i < x.size(); ++i)
        x[i] = fp4_values[i % 8] * scales[i / 4];
    return x;
}

static std::vector<float> run_mixed_types(const std::string& file, const migraphx::argument& scale)
{
    migraphx::program p = read_onnx(file);
    p.compile(migraphx::make_target("ref"));
    auto x_float = mixed_types_input();
    std::vector<migraphx::half> x(x_float.begin(), x_float.end());
    migraphx::parameter_map pm;
    pm["x"]     = migraphx::argument{{migraphx::shape::half_type, {2, 8}}, x.data()};
    pm["scale"] = scale;
    auto result = p.eval(pm).back();
    std::vector<float> result_vector;
    result.visit([&](auto output) { result_vector.assign(output.begin(), output.end()); });
    return result_vector;
}

// fp16 x with float scales
TEST_CASE(quantizelinear_mixed_types_fp4_test)
{
    std::vector<float> scale = {0.5, 1, 2, 4};
    auto result = run_mixed_types("quantizelinear_mixed_types_fp4_test.onnx",
                                  {{migraphx::shape::float_type, {2, 2}}, scale.data()});
    auto gold   = mixed_types_input();
    EXPECT(std::equal(gold.begin(), gold.end(), result.begin(), result.end(), [](float a, float b) {
        return migraphx::float_equal(a, b);
    }));
}

// fp16 x with E8M0 scales (bytes 126 to 129 are 0.5, 1, 2 and 4)
TEST_CASE(quantizelinear_mixed_types_e8m0_fp4_test)
{
    std::vector<uint8_t> scale = {126, 127, 128, 129};
    auto result = run_mixed_types("quantizelinear_mixed_types_e8m0_fp4_test.onnx",
                                  {{migraphx::shape::fp8e8m0fnu_type, {2, 2}}, scale.data()});
    auto gold   = mixed_types_input();
    EXPECT(std::equal(gold.begin(), gold.end(), result.begin(), result.end(), [](float a, float b) {
        return migraphx::float_equal(a, b);
    }));
}
