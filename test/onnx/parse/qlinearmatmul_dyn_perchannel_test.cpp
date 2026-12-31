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

#include <onnx_test.hpp>

TEST_CASE(qlinearmatmul_dyn_perchannel_test)
{
    migraphx::onnx_options options;
    options.default_dyn_dim_value = {1, 4};
    auto prog                     = read_onnx("qlinearmatmul_dyn_perchannel_test.onnx", options);

    auto out = prog.get_output_shapes().front();
    EXPECT(out.dynamic());
    EXPECT(out.type() == migraphx::shape::uint8_type);
    EXPECT(out.dyn_dims() ==
           std::vector<migraphx::shape::dynamic_dimension>{{1, 4}, {2, 2}, {4, 4}});

    const auto* mm = prog.get_main_module();
    EXPECT(std::count_if(mm->begin(), mm->end(), [](const auto& ins) {
               return ins.name() == "unsqueeze" and
                      ins.get_operator().to_value()["axes"].template to_vector<int64_t>() ==
                          std::vector<int64_t>{0, 1};
           }) == 2);
}
