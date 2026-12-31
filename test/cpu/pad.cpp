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
#include <migraphx/cpu/target.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/op/pad.hpp>
#include <migraphx/program.hpp>
#include <test.hpp>

TEST_CASE(cpu_pad_asymmetric)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {3}};
    auto x = mm->add_parameter("x", s);
    auto constant =
        mm->add_instruction(migraphx::make_op("pad", {{"pads", {1, 2}}, {"value", -1.0f}}), x);
    auto reflected = mm->add_instruction(
        migraphx::make_op("pad", {{"pads", {1, 2}}, {"mode", migraphx::op::pad::reflect_pad}}), x);
    mm->add_return({constant, reflected});

    p.compile(migraphx::cpu::target{});
    std::vector<float> data{1, 2, 3};
    auto outputs = p.eval({{"x", migraphx::argument{s, data.data()}}});
    EXPECT(outputs.at(0).to_vector<float>() == std::vector<float>{-1, 1, 2, 3, -1, -1});
    EXPECT(outputs.at(1).to_vector<float>() == std::vector<float>{2, 1, 2, 3, 2, 1});
}

TEST_CASE(cpu_pad_runtime_pads)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {3}};
    migraphx::shape ps{migraphx::shape::int64_type, {2}};
    auto x      = mm->add_parameter("x", s);
    auto pads   = mm->add_parameter("pads", ps);
    auto n      = migraphx::sym::var("n", {1, 2});
    auto output = mm->add_instruction(
        migraphx::make_op("pad", {{"pads", migraphx::value::array{0, migraphx::to_value(n)}}}),
        x,
        pads);
    mm->add_return({output});

    p.compile(migraphx::cpu::target{});
    std::vector<float> data{1, 2, 3};
    std::vector<int64_t> widths{0, 2};
    auto result = p.eval({{"x", migraphx::argument{s, data.data()}},
                          {"pads", migraphx::argument{ps, widths.data()}}})
                      .back();
    EXPECT(result.to_vector<float>() == std::vector<float>{1, 2, 3, 0, 0});
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
