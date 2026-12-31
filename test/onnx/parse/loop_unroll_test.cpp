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
#include <algorithm>

// The loops of these models only end on their condition, so their trip count is the largest
// int64. The body adds the iteration number and one to the carried value and scans out its double.

TEST_CASE(loop_unroll_test)
{
    auto prog      = read_onnx("loop_unroll_test.onnx");
    const auto* mm = prog.get_main_module();

    EXPECT(std::count_if(
               mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "loop"; }) == 0);
    // The body is copied for every iteration: a cast and the conversion of the condition
    EXPECT(std::count_if(mm->begin(), mm->end(), [](const auto& ins) {
               return ins.name() == "convert";
           }) == 6);
    EXPECT(std::count_if(
               mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "mul"; }) == 3);
    // The scan output stacks the 3 iterations
    EXPECT(std::count_if(mm->begin(), mm->end(), [](const auto& ins) {
               return ins.name() == "unsqueeze";
           }) == 3);
    EXPECT(std::count_if(mm->begin(), mm->end(), [](const auto& ins) {
               return ins.name() == "concat";
           }) == 1);
    EXPECT(prog.get_output_shapes() ==
           std::vector<migraphx::shape>{migraphx::shape{migraphx::shape::float_type, {1}},
                                        migraphx::shape{migraphx::shape::float_type, {3, 1}}});
}

TEST_CASE(loop_unroll_single_iteration_test)
{
    auto prog      = read_onnx("loop_unroll_single_iteration_test.onnx");
    const auto* mm = prog.get_main_module();

    EXPECT(std::count_if(
               mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "loop"; }) == 0);
    EXPECT(std::count_if(mm->begin(), mm->end(), [](const auto& ins) {
               return ins.name() == "convert";
           }) == 2);
    // One iteration needs no concat
    EXPECT(std::count_if(mm->begin(), mm->end(), [](const auto& ins) {
               return ins.name() == "unsqueeze";
           }) == 1);
    EXPECT(std::count_if(mm->begin(), mm->end(), [](const auto& ins) {
               return ins.name() == "concat";
           }) == 0);
    EXPECT(prog.get_output_shapes() ==
           std::vector<migraphx::shape>{migraphx::shape{migraphx::shape::float_type, {1}},
                                        migraphx::shape{migraphx::shape::float_type, {1, 1}}});
}

// A loop that is not unrolled keeps the loop operator with its trip count capped, and leaves
// nothing of the failed attempt in the module: 5 or 6 initializers, the input, the loop with its 2
// outputs and the return.
TEST_CASE(loop_unroll_dynamic_cond_test)
{
    // The condition depends on the input, so the number of iterations is not known
    auto prog      = read_onnx("loop_unroll_dynamic_cond_test.onnx");
    const auto* mm = prog.get_main_module();

    auto loop =
        std::find_if(mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "loop"; });
    EXPECT(loop != mm->end());
    EXPECT(loop->get_operator().to_value().at("max_iterations").to<int64_t>() == 65535);
    EXPECT(mm->size() == 11);
}

TEST_CASE(loop_unroll_over_limit_test)
{
    // The loop runs 101 times, more than is unrolled
    auto prog      = read_onnx("loop_unroll_over_limit_test.onnx");
    const auto* mm = prog.get_main_module();

    auto loop =
        std::find_if(mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "loop"; });
    EXPECT(loop != mm->end());
    EXPECT(loop->get_operator().to_value().at("max_iterations").to<int64_t>() == 65535);
    EXPECT(mm->size() == 10);
}

TEST_CASE(loop_unroll_no_iteration_test)
{
    // The condition is false at the start, so there is nothing to stack in the scan output
    auto prog      = read_onnx("loop_unroll_no_iteration_test.onnx");
    const auto* mm = prog.get_main_module();

    auto loop =
        std::find_if(mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "loop"; });
    EXPECT(loop != mm->end());
    EXPECT(loop->get_operator().to_value().at("max_iterations").to<int64_t>() == 65535);
    EXPECT(mm->size() == 10);
}

TEST_CASE(loop_unroll_limit_max_iterations_test)
{
    // The loop runs 3 times and the limit allows 2, so the limit cuts it short as in a loop
    migraphx::onnx_options options;
    options.limit_max_iterations = 2;
    auto prog                    = read_onnx("loop_unroll_test.onnx", options);
    const auto* mm               = prog.get_main_module();

    auto loop =
        std::find_if(mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "loop"; });
    EXPECT(loop != mm->end());
    EXPECT(loop->get_operator().to_value().at("max_iterations").to<int64_t>() == 2);
    EXPECT(mm->size() == 10);

    // A limit that allows the 3 iterations unrolls
    options.limit_max_iterations = 3;
    auto unrolled                = read_onnx("loop_unroll_test.onnx", options);
    const auto* um               = unrolled.get_main_module();
    EXPECT(
        std::none_of(um->begin(), um->end(), [](const auto& ins) { return ins.name() == "loop"; }));
}

TEST_CASE(loop_trip_count_is_not_unrolled_test)
{
    // A loop with a trip count that is within the limit is not touched
    auto prog      = read_onnx("loop_unroll_trip_count_test.onnx");
    const auto* mm = prog.get_main_module();

    auto loop =
        std::find_if(mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "loop"; });
    EXPECT(loop != mm->end());
    EXPECT(loop->get_operator().to_value().at("max_iterations").to<int64_t>() == 3);
}
