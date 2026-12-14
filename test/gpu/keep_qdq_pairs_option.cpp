/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include <migraphx/compile_options.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/shape.hpp>
#include <test.hpp>
#include <cstdint>
#include <vector>

// x -> quantizelinear(int8, scale 1) -> dequantizelinear -> add(y), compiled on the GPU with the
// keep_qdq_pairs backend option set as given, and run on x.
static std::vector<float> run_qdq(const std::vector<float>& x, bool keep)
{
    migraphx::shape s{migraphx::shape::float_type, {x.size()}};
    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto xp    = mm->add_parameter("x", s);
    auto yp    = mm->add_parameter("y", s);
    auto scale = mm->add_literal(migraphx::literal{s, std::vector<float>(x.size(), 1.0f)});
    migraphx::shape zs{migraphx::shape::int8_type, {x.size()}};
    auto zero = mm->add_literal(migraphx::literal{zs, std::vector<std::int8_t>(x.size(), 0)});
    auto q    = mm->add_instruction(migraphx::make_op("quantizelinear"), xp, scale, zero);
    auto dq   = mm->add_instruction(migraphx::make_op("dequantizelinear"), q, scale, zero);
    mm->add_return({mm->add_instruction(migraphx::make_op("add"), dq, yp)});

    migraphx::compile_options options;
    options.offload_copy                      = true;
    options.backend_options["keep_qdq_pairs"] = keep;
    p.compile(migraphx::make_target("gpu"), options);

    std::vector<float> xv = x;
    std::vector<float> yv(x.size(), 0.0f);
    migraphx::parameter_map pm;
    pm["x"] = migraphx::argument(s, xv.data());
    pm["y"] = migraphx::argument(s, yv.data());
    std::vector<float> result;
    p.eval(pm).back().visit([&](auto out) { result.assign(out.begin(), out.end()); });
    return result;
}

static const std::vector<float>& input()
{
    static const std::vector<float> x = {200.0f, 0.3f, -1.6f, -300.0f, 2.5f};
    return x;
}

// With the option the pair stays: values saturate to [-128, 127] and round to the int8 grid
// (round half to even).
TEST_CASE(keep_qdq_pairs_on)
{
    std::vector<float> gold = {127.0f, 0.0f, -2.0f, -128.0f, 2.0f};
    EXPECT(run_qdq(input(), true) == gold);
}

// Without it (default) simplify_qdq removes the pair and x passes through unchanged.
TEST_CASE(keep_qdq_pairs_off) { EXPECT(run_qdq(input(), false) == input()); }

int main(int argc, const char* argv[]) { test::run(argc, argv); }
