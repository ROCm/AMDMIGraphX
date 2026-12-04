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

TEST_CASE(loop_fixed_symbolic_scan_test)
{
    using migraphx::sym::lit;
    using migraphx::sym::var;
    // The body pads the NonZero result to 8: a symbolic shape whose dim is the literal 8, so the
    // scan output is static
    const auto count = var("main_Loop_3_loop_NonZero_6", {0, 8});
    const auto eight = var("main_Loop_3_loop_Concat_15", {8, 8});
    const auto pad   = lit(8) - count;

    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto trip  = mm->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {1}});
    auto cond  = mm->add_literal(migraphx::literal{{migraphx::shape::bool_type, {1}}, {1}});
    auto m     = mm->add_parameter("m", {migraphx::shape::bool_type, {8}});
    auto* body = p.create_module("main_Loop_3_loop");
    {
        auto axes  = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto limit = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {8}});
        auto zero =
            body->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {0}});
        auto iter    = body->add_parameter("iter", {migraphx::shape::int64_type, {1}});
        auto cond_in = body->add_parameter("cond_in", {migraphx::shape::bool_type, {1}});
        (void)axes;
        (void)iter;
        auto cond_out = body->add_instruction(migraphx::make_op("identity"), cond_in);
        auto nonzero  = body->add_instruction(migraphx::make_op("nonzero"), m);
        auto indices =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
        auto found =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
        auto start0 = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto kept   = body->add_instruction(
            migraphx::make_op(
                "dyn_slice",
                {{"axes", {1}},
                 {"starts", migraphx::to_value(std::vector<migraphx::sym::expr>{lit(0)})},
                 {"ends", migraphx::to_value(std::vector<migraphx::sym::expr>{count})}}),
            indices,
            start0,
            found);
        auto nz = body->add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), kept);
        auto n  = body->add_instruction(
            migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 1}}), nz);
        auto missing = body->add_instruction(migraphx::make_op("sub"), limit, n);
        auto zeros   = body->add_instruction(
            migraphx::make_op(
                "broadcast_with_dims",
                {{"out_dyn_dims",
                  migraphx::to_value(std::vector<migraphx::shape::dynamic_dimension>{{pad}})}}),
            zero,
            missing);
        auto lens = body->add_instruction(
            migraphx::make_op("eval_expr_from_shape",
                              {{"expressions",
                                migraphx::to_value(std::vector<migraphx::sym::expr>{count, pad})}}),
            nz,
            zeros);
        auto concat =
            body->add_instruction(migraphx::make_op("dyn_concat", {{"axis", 0}}), lens, nz, zeros);
        auto padded =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), concat);
        auto total =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), concat);
        auto start1 = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto result = body->add_instruction(
            migraphx::make_op(
                "dyn_slice",
                {{"axes", {0}},
                 {"starts", migraphx::to_value(std::vector<migraphx::sym::expr>{lit(0)})},
                 {"ends", migraphx::to_value(std::vector<migraphx::sym::expr>{eight})}}),
            padded,
            start1,
            total);
        body->add_return({cond_out, result});
    }
    auto loop = mm->add_instruction(
        migraphx::make_op("loop", {{"max_iterations", 1}}), {trip, cond}, {body});
    auto scan = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), loop);
    mm->add_return({scan});

    EXPECT(p == read_onnx("loop_fixed_symbolic_scan_test.onnx"));
}
