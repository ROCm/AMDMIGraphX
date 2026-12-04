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

// A loop body splits on a nonzero count and gathers from a transposed view of the main module
struct test_split_sym_dim_loop_outer_view : verify_program<test_split_sym_dim_loop_outer_view>
{
    migraphx::program create_program() const
    {
        migraphx::shape si{migraphx::shape::int64_type, {1}};
        migraphx::shape sc{migraphx::shape::bool_type, {1}};
        migraphx::program p;
        auto* mm  = p.get_main_module();
        auto data = mm->add_parameter("data", migraphx::shape{migraphx::shape::bool_type, {4}});
        auto x    = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {4, 2}});
        auto source =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
        auto in_iter = mm->add_literal(migraphx::literal(si, {1}));
        auto in_cond = mm->add_literal(migraphx::literal(sc, {true}));

        auto* body = p.create_module("loop_body");
        body->add_parameter("iter_num", si);
        auto cond    = body->add_parameter("cond", sc);
        auto nonzero = body->add_instruction(migraphx::make_op("nonzero"), data);
        auto indices =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
        auto count =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
        auto starts = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto selected = body->add_instruction(
            migraphx::make_op("dyn_slice",
                              {{"axes", {1}},
                               {"starts", {0}},
                               {"ends",
                                migraphx::value::array{migraphx::to_value(
                                    migraphx::sym::var("nonzero_count", {0, 4}))}}}),
            indices,
            starts,
            count);
        auto idx = body->add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), selected);
        auto gathered =
            body->add_instruction(migraphx::make_op("gather", {{"axis", 1}}), source, idx);
        auto padded =
            body->add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), gathered);
        // A return of the fixed_pad itself needs #5538 on the GPU
        body->add_return({cond, body->add_instruction(migraphx::make_op("neg"), padded)});

        auto loop = mm->add_instruction(
            migraphx::make_op("loop", {{"max_iterations", 1}}), {in_iter, in_cond}, {body});
        mm->add_return(
            {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), loop)});
        return p;
    }
};
