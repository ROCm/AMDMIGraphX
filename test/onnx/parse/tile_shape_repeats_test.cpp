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

#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <onnx_test.hpp>

TEST_CASE(tile_shape_repeats_test)
{
    // The repeats {Shape(y)[0], 3, 2} are {1, 3, 2} for any length of the dynamic axis of y, so x
    // is tiled as for constant repeats
    migraphx::onnx_options options;
    options.use_symbolic_shapes   = true;
    options.default_dyn_dim_value = {1, 4};
    auto parsed                   = read_onnx("tile_shape_repeats_test.onnx", options);
    migraphx::run_passes(*parsed.get_main_module(), {migraphx::dead_code_elimination{}});

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {2, 1, 2}});
    mm->add_parameter("y", parsed.get_parameter_shape("y"));
    auto unsq   = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 2, 4}}}), x);
    auto mbcast = mm->add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 1, 2, 2}}}), unsq);
    auto ret = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 3, 4}}}), mbcast);
    mm->add_return({ret});

    EXPECT(p == parsed);
}
