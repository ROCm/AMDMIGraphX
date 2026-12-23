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

TEST_CASE(if_symbolic_branch_shapes_parse_test)
{
    // The branches return the transpose of x {N, 4} or of y {M, 4}, and its shape: the length
    // that differs gets a new symbol
    using migraphx::sym::lit;
    using migraphx::sym::var;
    const auto n = var("N", {1, 8});
    const auto m = var("M", {1, 8});
    const auto k = var("main_If_3", {1, 8});
    migraphx::program p;
    auto* mm  = p.get_main_module();
    auto cond = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type, {1}});
    auto x =
        mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, sym_dims({n, lit(4)})});
    auto y =
        mm->add_parameter("y", migraphx::shape{migraphx::shape::float_type, sym_dims({m, lit(4)})});
    auto branch = [&](const std::string& name, migraphx::instruction_ref input) {
        auto* sm = p.create_module(name);
        auto t =
            sm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), input);
        auto dims = sm->add_instruction(migraphx::make_op("dimensions_of", {{"end", 2}}), t);
        sm->add_return({sm->add_instruction(migraphx::make_op("contiguous"), t), dims});
        return sm;
    };
    auto* then_mod = branch("main_If_3_if", x);
    auto* else_mod = branch("main_If_3_else", y);
    migraphx::shape outputs{std::vector<migraphx::shape>{
        migraphx::shape{migraphx::shape::float_type, sym_dims({lit(4), k})},
        migraphx::shape{migraphx::shape::int64_type, {2}}}};
    auto ret = mm->add_instruction(
        migraphx::make_op("if", {{"output_dyn_shapes", migraphx::to_value(outputs)}}),
        {cond},
        {then_mod, else_mod});
    mm->add_return({mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), ret),
                    mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), ret)});

    migraphx::onnx_options options;
    options.use_symbolic_shapes = true;
    options.dim_params          = {{"N", migraphx::shape::dynamic_dimension{1, 8}},
                                   {"M", migraphx::shape::dynamic_dimension{1, 8}}};
    auto prog                   = read_onnx("if_symbolic_branch_shapes_test.onnx", options);
    EXPECT(p.sort() == prog.sort());
}
