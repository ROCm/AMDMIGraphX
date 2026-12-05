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

TEST_CASE(conv_transpose_output_padding_large_pads_test)
{
    auto p = read_onnx("conv_transpose_output_padding_large_pads_test.onnx");
    p.compile(migraphx::make_target("ref"));
    std::vector<float> x_data = {3};
    std::vector<float> w_data = {2};
    std::vector<float> b_data = {0.5};
    migraphx::parameter_map pp;
    pp["x"]     = migraphx::argument({migraphx::shape::float_type, {1, 1, 1}}, x_data.data());
    pp["w"]     = migraphx::argument({migraphx::shape::float_type, {1, 1, 1}}, w_data.data());
    pp["b"]     = migraphx::argument({migraphx::shape::float_type, {1}}, b_data.data());
    auto result = p.eval(pp).back();
    // the begin pad is larger than the uncropped result, so the output has only zeros and the bias
    EXPECT(result.get_shape().lens() == std::vector<std::size_t>{1, 1, 2});
    std::vector<float> result_vector;
    result.visit([&](auto output) { result_vector.assign(output.begin(), output.end()); });
    std::vector<float> gold = {0.5, 0.5};
    EXPECT(migraphx::verify::verify_rms_range(result_vector, gold));
}
