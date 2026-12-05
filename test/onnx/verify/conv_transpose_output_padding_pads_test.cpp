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

TEST_CASE(conv_transpose_output_padding_pads_test)
{
    auto p = read_onnx("conv_transpose_output_padding_pads_test.onnx");
    p.compile(migraphx::make_target("ref"));
    std::vector<float> x_data(9);
    std::iota(x_data.begin(), x_data.end(), 0);
    std::vector<float> w_data(18);
    std::iota(w_data.begin(), w_data.end(), 0);
    std::vector<float> b_data = {0.5, -1};
    migraphx::parameter_map pp;
    pp["x"]     = migraphx::argument({migraphx::shape::float_type, {1, 1, 3, 3}}, x_data.data());
    pp["w"]     = migraphx::argument({migraphx::shape::float_type, {1, 2, 3, 3}}, w_data.data());
    pp["b"]     = migraphx::argument({migraphx::shape::float_type, {2}}, b_data.data());
    auto result = p.eval(pp).back();
    std::vector<float> result_vector;
    result.visit([&](auto output) { result_vector.assign(output.begin(), output.end()); });
    // the last row and column come from the computed result, not zero padding
    std::vector<float> gold = {
        0.5,  3.5,  4.5,  11.5,  8.5,  10.5, 3.5,  12.5, 11.5, 28.5, 19.5, 26.5, 12.5, 27.5, 16.5,
        35.5, 20.5, 25.5, 27.5,  60.5, 35.5, 76.5, 43.5, 56.5, 24.5, 51.5, 28.5, 59.5, 32.5, 40.5,
        42.5, 90.5, 49.5, 104.5, 56.5, 64.5, -1,   11,   12,   37,   25,   27,   29,   83,   55,
        135,  81,   88,   38,    89,   51,   115,  64,   69,   107,  239,  133,  291,  159,  172,
        77,   167,  90,   193,   103,  111,  95,   206,  111,  238,  127,  135};
    EXPECT(migraphx::verify::verify_rms_range(result_vector, gold));
}
