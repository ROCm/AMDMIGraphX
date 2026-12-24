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
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/fuse_reduce.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/split_reduce.hpp>
#include <migraphx/verify.hpp>
#include <test.hpp>
#include <algorithm>
#include <vector>

TEST_CASE(split_reduce_transposed)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 256, 128, 3}};
    auto x = mm->add_parameter("x", s);
    auto xt =
        mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), x);
    auto sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3}}}), xt);
    mm->add_return({sum});
    auto ref = p;

    // Fix the batch threshold independently of device size and check that
    // the four groups really split height, not the last logical axis.
    migraphx::run_passes(p,
                         {migraphx::fuse_reduce{},
                          migraphx::split_reduce{.lower_max_batch = 8},
                          migraphx::dead_code_elimination{}});
    migraphx::shape partial{migraphx::shape::float_type, {2, 3, 4, 1, 1}};
    EXPECT(std::any_of(mm->begin(), mm->end(), [&](const auto& i) {
        return i.name() == "fused_reduce" and i.get_shape().lens() == partial.lens();
    }));

    std::vector<float> data(s.elements());
    std::generate(
        data.begin(), data.end(), [n = 0]() mutable { return static_cast<float>(n++ % 13); });
    migraphx::parameter_map args{{"x", migraphx::argument{s, data.data()}}};
    ref.compile(migraphx::make_target("ref"));
    p.compile(migraphx::make_target("gpu"), {.offload_copy = true});
    auto expected = ref.eval(args).front().to_vector<float>();
    auto result   = p.eval(args).front().to_vector<float>();
    EXPECT(migraphx::verify::verify_rms_range(result, expected));
}

TEST_CASE(split_reduce_half_cancellation)
{
    // Grouping each row separately would store +/-81920 in FP16 before
    // the two rows can cancel. Each width group must contain both signs.
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::half_type, {32, 2, 8192}};
    auto x   = mm->add_parameter("x", s);
    auto sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1, 2}}}), x);
    mm->add_return({sum});
    migraphx::run_passes(p,
                         {migraphx::fuse_reduce{},
                          migraphx::split_reduce{.lower_max_batch = 64},
                          migraphx::dead_code_elimination{}});
    EXPECT(std::count_if(mm->begin(), mm->end(), [](const auto& i) {
               return i.name() == "fused_reduce";
           }) == 2);

    std::vector<migraphx::half> data(s.elements());
    std::generate(data.begin(), data.end(), [n = 0]() mutable {
        return (n++ / 8192) % 2 == 0 ? 10.0f : -10.0f;
    });
    p.compile(migraphx::make_target("gpu"), {.offload_copy = true});
    auto result = p.eval({{"x", migraphx::argument{s, data.data()}}}).front().to_vector<float>();
    EXPECT(result == std::vector<float>(32, 0));
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
