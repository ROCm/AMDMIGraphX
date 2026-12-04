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

// The branches of an if read x of the main module, whose length is symbolic
struct test_split_sym_dim_if_branches : verify_program<test_split_sym_dim_if_branches>
{
    migraphx::program create_program() const
    {
        using dd = migraphx::shape::dynamic_dimension;
        migraphx::program p;
        auto* mm  = p.get_main_module();
        auto cond = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type, {1}});
        auto x    = mm->add_parameter(
            "x",
            migraphx::shape{migraphx::shape::float_type, {dd{migraphx::sym::var("n", {1, 8})}}});
        auto* then_mod = p.create_module("then");
        then_mod->add_return({then_mod->add_instruction(migraphx::make_op("relu"), x)});
        auto* else_mod = p.create_module("else");
        else_mod->add_return({else_mod->add_instruction(migraphx::make_op("neg"), x)});
        auto result = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});
        mm->add_return(
            {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), result)});
        return p;
    }

    std::unordered_map<std::string, migraphx::shape> get_test_dims() const
    {
        return {{"x", migraphx::shape{migraphx::shape::float_type, {3}}}};
    }
};
