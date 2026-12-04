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

#include "verify_program.hpp"
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/sym.hpp>

// A branch of an if adds x {1, n} and y {1, m} of the main module, so n == m in the branch only,
// and returns the length of y
struct test_if_branch_reads_parent_symbols : verify_program<test_if_branch_reads_parent_symbols>
{
    migraphx::program create_program() const
    {
        using dd = migraphx::shape::dynamic_dimension;
        using migraphx::sym::lit;
        using migraphx::sym::var;
        const auto n = var("n", {1, 8});
        const auto m = var("m", {1, 8});
        migraphx::program p;
        auto* mm  = p.get_main_module();
        auto cond = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type, {1}});
        auto x    = mm->add_parameter(
            "x", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}}});
        auto y = mm->add_parameter(
            "y", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{m}}});
        auto* then_mod = p.create_module("then");
        auto sum       = then_mod->add_instruction(migraphx::make_op("add"), x, y);
        then_mod->add_return({sum});
        auto* else_mod = p.create_module("else");
        else_mod->add_return({else_mod->add_instruction(migraphx::make_op("sub"), x, y)});
        auto result = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});
        mm->add_return(
            {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), result)});
        return p;
    }

    std::unordered_map<std::string, migraphx::shape> get_test_dims() const
    {
        migraphx::shape s{migraphx::shape::float_type, {1, 3}};
        return {{"x", s}, {"y", s}};
    }
};
