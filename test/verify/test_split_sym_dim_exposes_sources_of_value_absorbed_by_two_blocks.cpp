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

struct test_split_sym_dim_exposes_sources_of_value_absorbed_by_two_blocks
    : verify_program<test_split_sym_dim_exposes_sources_of_value_absorbed_by_two_blocks>
{
    migraphx::program create_program() const
    {
        using migraphx::sym::lit;
        using migraphx::sym::var;
        using dd = migraphx::shape::dynamic_dimension;
        auto n   = var("n", {1, 4}, {2});
        auto k   = var("k", {1, 4}, {2});

        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter(
            "x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
        auto y = mm->add_parameter(
            "y", migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}});
        auto index =
            mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {0}});
        auto producer = mm->add_instruction(migraphx::make_op("relu"), y);
        auto row = mm->add_instruction(migraphx::make_op("gather", {{"axis", 0}}), producer, index);
        auto row2d = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), row);
        auto local = mm->add_instruction(
            migraphx::make_op(
                "multibroadcast",
                {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{k}, dd{lit(4)}})}}),
            std::vector<migraphx::instruction_ref>{row2d, producer});
        auto same     = mm->add_instruction(migraphx::make_op("add"), producer, local);
        auto consumer = mm->add_instruction(
            migraphx::make_op(
                "multibroadcast",
                {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}, dd{lit(4)}})}}),
            std::vector<migraphx::instruction_ref>{row2d, x});
        auto shifted = mm->add_instruction(migraphx::make_op("add"), x, consumer);
        mm->add_return({same, shifted});
        return p;
    }

    std::unordered_map<std::string, migraphx::shape> get_test_dims() const
    {
        return {{"x", migraphx::shape{migraphx::shape::float_type, {3, 4}}},
                {"y", migraphx::shape{migraphx::shape::float_type, {3, 4}}}};
    }
};
