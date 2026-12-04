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
#include <numeric>

TEST_CASE(slice_static_symbolic_bounds_test)
{
    using migraphx::sym::lit;
    using migraphx::sym::var;
    // The end is the length N of x, so the slice of the constant keeps N as its length
    const auto n = var("N", {1, 8});
    migraphx::program p;
    auto* mm = p.get_main_module();
    std::vector<float> values(64);
    std::iota(values.begin(), values.end(), 0);
    auto data = mm->add_literal(migraphx::literal{{migraphx::shape::float_type, {8, 8}}, values});
    auto zero = mm->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    mm->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    auto x = mm->add_parameter("x", {migraphx::shape::float_type, sym_dims({n, lit(4)})});
    auto dims =
        mm->add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 2}}), x);
    auto length = mm->add_instruction(migraphx::make_op("gather", {{"axis", 0}}), dims, zero);
    auto out    = mm->add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {0}},
                           {"starts", migraphx::to_value(std::vector<migraphx::sym::expr>{lit(0)})},
                           {"ends", migraphx::to_value(std::vector<migraphx::sym::expr>{n})}}),
        data,
        zero,
        length);
    mm->add_return({out});

    migraphx::onnx_options options;
    options.map_dyn_input_dims["x"] = x->get_shape().dyn_dims();
    options.use_symbolic_shapes     = true;
    EXPECT(p == read_onnx("slice_static_symbolic_bounds_test.onnx", options));
}
