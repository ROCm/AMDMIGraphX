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
#include <migraphx/instruction.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/make_op.hpp>

// Odd spatial dimensions exercise boundary tiles and both output counts
// exercise partial stores in the fp32 F(2,3) kernel.
template <std::size_t K>
struct test_conv_3x3_winograd_fp32 : verify_program<test_conv_3x3_winograd_fp32<K>>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {1, 20, 15, 15}});
        // Winograd matcher requires can_eval() on weights -> add as a literal.
        auto w = mm->add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {K, 20, 3, 3}}, 1));
        auto y = mm->add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {1, 1}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w);
        mm->add_return({y});
        return p;
    }
    std::string section() const { return "conv"; }
};

// The gfx12 heuristic selects this convolution; gfx1151 uses the default lowering.
template struct test_conv_3x3_winograd_fp32<36>;
// gfx1151 retains Winograd for convolutions with three output channels.
template struct test_conv_3x3_winograd_fp32<3>;
