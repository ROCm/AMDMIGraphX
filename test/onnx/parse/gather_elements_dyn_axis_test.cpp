/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2015-2024 Advanced Micro Devices, Inc. All rights reserved.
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

TEST_CASE(gather_elements_dyn_axis_test)
{
    // indices {2, k} only vary along the axis, so the index into the flattened data is the
    // offset of each row, {0, 5}, plus the index times the axis stride, 1
    migraphx::program p;
    auto* mm     = p.get_main_module();
    auto data    = mm->add_parameter("data", migraphx::shape{migraphx::shape::float_type, {2, 5}});
    auto indices = mm->add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {{2, 2}, {1, 4}}});
    indices     = mm->add_instruction(migraphx::make_op("contiguous"), indices);
    data        = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {10}}}), data);
    auto base   = mm->add_literal(migraphx::literal{{migraphx::shape::int64_type, {2, 1}}, {0, 5}});
    auto stride = mm->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {1}});
    auto delta  = add_common_op(*mm, migraphx::make_op("mul"), {indices, stride});
    auto index  = add_common_op(*mm, migraphx::make_op("add"), {base, delta});
    auto ret    = mm->add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, index);
    mm->add_return({ret});

    migraphx::onnx_options options;
    options.default_dyn_dim_value = {1, 4};
    EXPECT(p == read_onnx("gather_elements_dyn_axis_test.onnx", options));
}
