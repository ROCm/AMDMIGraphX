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

// LayerNormalization over the last axis of a dynamic x {1, [1..4], 2} with a 1-D scale and bias:
// the common ops broadcast them instead of a broadcast to the lens of x
static migraphx::program make_layer_norm_dyn(const migraphx::shape& x_shape)
{
    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto x     = mm->add_parameter("x", x_shape);
    auto scale = mm->add_parameter("scale", {migraphx::shape::float_type, {2}});
    auto bias  = mm->add_parameter("bias", {migraphx::shape::float_type, {2}});
    auto eps =
        mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type}, {1e-5f}});
    auto mean   = mm->add_instruction(migraphx::make_op("reduce_mean", {{"axes", {2}}}), x);
    auto diff   = add_common_op(*mm, migraphx::make_op("sub"), {x, mean});
    auto sqd    = add_common_op(*mm, migraphx::make_op("sqdiff"), {x, mean});
    auto var    = mm->add_instruction(migraphx::make_op("reduce_mean", {{"axes", {2}}}), sqd);
    auto shift  = add_common_op(*mm, migraphx::make_op("add"), {var, eps});
    auto rs     = mm->add_instruction(migraphx::make_op("rsqrt"), shift);
    auto norm   = add_common_op(*mm, migraphx::make_op("mul"), {diff, rs});
    auto scaled = add_common_op(*mm, migraphx::make_op("mul"), {norm, scale});
    mm->add_return({add_common_op(*mm, migraphx::make_op("add"), {scaled, bias})});
    return p;
}

TEST_CASE(layer_norm_dyn_test)
{
    migraphx::onnx_options options;
    options.map_dyn_input_dims["x"] = {{1, 1}, {1, 4}, {2, 2}};
    EXPECT(make_layer_norm_dyn({migraphx::shape::float_type, {{1, 1}, {1, 4}, {2, 2}}}) ==
           read_onnx("layer_norm_3d_test.onnx", options));
}

TEST_CASE(layer_norm_symbolic_test)
{
    using migraphx::sym::lit;
    using migraphx::sym::var;
    migraphx::onnx_options options;
    options.use_symbolic_shapes     = true;
    options.map_dyn_input_dims["x"] = {{1, 1}, {1, 4}, {2, 2}};
    EXPECT(make_layer_norm_dyn(
               {migraphx::shape::float_type, sym_dims({lit(1), var("x_d1", {1, 4}), lit(2)})}) ==
           read_onnx("layer_norm_3d_test.onnx", options));
}
