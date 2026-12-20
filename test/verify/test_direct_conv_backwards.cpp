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
#include <migraphx/program.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/make_op.hpp>

// A backward convolution of stride 2 with constant weights, followed by a bias and relu. The
// GPU target writes it as a convolution over (H, 2, W, 2), which the direct kernel takes on
// gfx12.
template <migraphx::shape::type_t DType>
struct test_direct_conv_backwards : verify_program<test_direct_conv_backwards<DType>>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter("x", migraphx::shape{DType, {1, 16, 256, 256}});
        auto w =
            mm->add_literal(migraphx::generate_literal(migraphx::shape{DType, {16, 3, 4, 4}}, 1));
        auto b    = mm->add_literal(migraphx::generate_literal(migraphx::shape{DType, {3}}, 2));
        auto conv = mm->add_instruction(
            migraphx::make_op("convolution_backwards", {{"padding", {1, 1}}, {"stride", {2, 2}}}),
            x,
            w);
        auto bias = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 3, 512, 512}}}), b);
        auto add = mm->add_instruction(migraphx::make_op("add"), conv, bias);
        mm->add_instruction(migraphx::make_op("relu"), add);
        return p;
    }
    std::string section() const { return "conv"; }
};
template struct test_direct_conv_backwards<migraphx::shape::float_type>;
template struct test_direct_conv_backwards<migraphx::shape::half_type>;
