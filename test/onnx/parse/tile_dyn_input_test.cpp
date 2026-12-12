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

TEST_CASE(tile_dyn_input_test)
{
    using migraphx::sym::lit;
    using migraphx::sym::var;

    // The first dim of x is a symbol, so each axis is tiled with lens computed at runtime
    auto n = var("x_d0", {1, 4});
    const migraphx::shape bcast0{migraphx::shape::float_type,
                                 sym_dims({lit(2), n, lit(1), lit(2)})};
    const migraphx::shape tile0{migraphx::shape::float_type, sym_dims({n * 2, lit(1), lit(2)})};
    const migraphx::shape bcast1{migraphx::shape::float_type,
                                 sym_dims({n * 2, lit(3), lit(1), lit(2)})};
    const migraphx::shape tile1{migraphx::shape::float_type, sym_dims({n * 2, lit(3), lit(2)})};
    const migraphx::shape bcast2{migraphx::shape::float_type,
                                 sym_dims({n * 2, lit(3), lit(2), lit(2)})};
    const migraphx::shape tile2{migraphx::shape::float_type, sym_dims({n * 2, lit(3), lit(4)})};

    migraphx::program p;
    auto* mm = p.get_main_module();
    mm->add_literal(migraphx::literal{{migraphx::shape::int64_type, {3}}, {2, 3, 2}});
    auto x = mm->add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, sym_dims({n, lit(1), lit(2)})});

    auto unsq0       = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
    auto bcast0_lens = mm->add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(bcast0.sym_dims())}}),
        x);
    auto bcast0_alloc = mm->add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(bcast0)}}), bcast0_lens);
    auto mbcast0 = mm->add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(bcast0.dyn_dims())}}),
        unsq0,
        bcast0_alloc);
    auto tile0_lens = mm->add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(tile0.sym_dims())}}),
        x);
    auto tile0_alloc = mm->add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(tile0)}}), tile0_lens);
    auto reshape0 = mm->add_instruction(migraphx::make_op("reshape"), mbcast0, tile0_alloc);

    auto unsq1 = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), reshape0);
    auto bcast1_lens = mm->add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(bcast1.sym_dims())}}),
        x);
    auto bcast1_alloc = mm->add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(bcast1)}}), bcast1_lens);
    auto mbcast1 = mm->add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(bcast1.dyn_dims())}}),
        unsq1,
        bcast1_alloc);
    auto tile1_lens = mm->add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(tile1.sym_dims())}}),
        x);
    auto tile1_alloc = mm->add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(tile1)}}), tile1_lens);
    auto reshape1 = mm->add_instruction(migraphx::make_op("reshape"), mbcast1, tile1_alloc);

    auto unsq2 = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), reshape1);
    auto bcast2_lens = mm->add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(bcast2.sym_dims())}}),
        x);
    auto bcast2_alloc = mm->add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(bcast2)}}), bcast2_lens);
    auto mbcast2 = mm->add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(bcast2.dyn_dims())}}),
        unsq2,
        bcast2_alloc);
    auto tile2_lens = mm->add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(tile2.sym_dims())}}),
        x);
    auto tile2_alloc = mm->add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(tile2)}}), tile2_lens);
    auto reshape2 = mm->add_instruction(migraphx::make_op("reshape"), mbcast2, tile2_alloc);
    mm->add_return({reshape2});

    migraphx::onnx_options options;
    options.use_symbolic_shapes   = true;
    options.default_dyn_dim_value = {1, 4};
    EXPECT(p == read_onnx("tile_dyn_input_test.onnx", options));
}
