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

TEST_CASE(slice_gather_end_loop_test)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto max_iter =
        mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {2}});
    auto cond =
        mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::bool_type}, {1}});
    auto counts = mm->add_literal(migraphx::literal{{migraphx::shape::int64_type, {2}}, {5, 5}});
    auto starts = mm->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    mm->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    auto data = mm->add_parameter("data", {migraphx::shape::float_type, {8, 4}});

    auto* body = p.create_module("main_Loop_6_loop");
    auto iter  = body->add_parameter("iteration_num", migraphx::shape{migraphx::shape::int64_type});
    auto keep_going_inp =
        body->add_parameter("keep_going_inp", migraphx::shape{migraphx::shape::bool_type});
    auto keep_going = body->add_instruction(migraphx::make_op("identity"), keep_going_inp);
    // counts is in the main module and the index is the iteration number
    auto count = body->add_instruction(migraphx::make_op("gather", {{"axis", 0}}), counts, iter);
    auto ends  = body->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), count);
    // Every count is 5, so the end is known and the scan output is static
    auto rows = body->add_instruction(
        migraphx::make_op("dyn_slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {5}}}),
        data,
        starts,
        ends);
    body->add_return({keep_going, rows});

    auto lp = mm->add_instruction(
        migraphx::make_op("loop", {{"max_iterations", 2}}), {max_iter, cond}, {body});
    auto ret = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), lp);
    mm->add_return({ret});

    EXPECT(p == read_onnx("slice_gather_end_loop_test.onnx"));
}
