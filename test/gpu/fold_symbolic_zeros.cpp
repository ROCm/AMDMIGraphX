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
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/sym.hpp>
#include <test.hpp>
#include <algorithm>
#include <string>

TEST_CASE(gpu_pipeline_folds_symbolic_zero_sum)
{
    // The GPU pipeline removes p + broadcast(sum(x * 0)) before split_sym_dim, so no sum is
    // computed at run time.
    using dd = migraphx::shape::dynamic_dimension;
    auto n   = migraphx::sym::var("n", {1, 4}, {2});
    migraphx::shape s{migraphx::shape::float_type, {dd{n}, dd{migraphx::sym::lit(4)}}};
    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto x     = mm->add_parameter("x", s);
    auto y     = mm->add_parameter("y", s);
    auto zero  = mm->add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
    auto bzero = mm->add_instruction(migraphx::make_op("multibroadcast"), zero, x);
    auto mul   = mm->add_instruction(migraphx::make_op("mul"), x, bzero);
    auto sum   = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), mul);
    auto relu  = mm->add_instruction(migraphx::make_op("relu"), y);
    auto bsum  = mm->add_instruction(migraphx::make_op("multibroadcast"), sum, relu);
    auto add   = mm->add_instruction(migraphx::make_op("add"), relu, bsum);
    mm->add_return({add});
    p.compile(migraphx::make_target("gpu"));

    auto modules = p.get_modules();
    EXPECT(std::none_of(modules.begin(), modules.end(), [](const auto* m) {
        return std::any_of(m->begin(), m->end(), [](const auto& ins) {
            if(ins.name() != "gpu::code_object")
                return false;
            auto symbol = ins.get_operator().to_value()["symbol_name"].template to<std::string>();
            return symbol.find("reduce") != std::string::npos;
        });
    }));
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
