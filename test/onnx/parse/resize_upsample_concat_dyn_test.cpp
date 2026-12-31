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

TEST_CASE(resize_upsample_concat_dyn_test)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    std::vector<float> ds = {1.0f, 1.0f, 2.0f, 2.0f};
    mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {4}}, ds});
    auto x = mm->add_parameter(
        "X", migraphx::shape{migraphx::shape::float_type, {{1, 4}, {4, 4}, {8, 8}, {8, 8}}});
    auto y = mm->add_parameter(
        "Y", migraphx::shape{migraphx::shape::float_type, {{1, 4}, {4, 4}, {16, 16}, {16, 16}}});
    mm->add_instruction(migraphx::make_op("undefined"));

    auto r =
        mm->add_instruction(migraphx::make_op("resize",
                                              {{"scales", ds},
                                               {"nearest_mode", "floor"},
                                               {"coordinate_transformation_mode", "asymmetric"}}),
                            x);
    auto c = mm->add_instruction(migraphx::make_op("concat", {{"axis", 1}}), r, y);
    mm->add_return({c});

    migraphx::onnx_options options;
    options.map_dyn_input_dims["X"] = {{1, 4}, {4, 4}, {8, 8}, {8, 8}};
    options.map_dyn_input_dims["Y"] = {{1, 4}, {4, 4}, {16, 16}, {16, 16}};
    auto prog                       = read_onnx("resize_upsample_concat_dyn_test.onnx", options);

    EXPECT(p == prog);
}
