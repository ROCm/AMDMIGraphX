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
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>

// conv -> clip -> reshape -> clip -> reshape: in the default mode simplify_reshapes removes the
// reshapes and simplify_algebra merges the clips; in eager mode they first become adjacent inside
// the fused module and prepare_mlir merges them (the _eager case aborts the rocMLIR compile
// without it).
struct test_conv_clip_reshape_clip : verify_program<test_conv_clip_reshape_clip>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        migraphx::shape s{migraphx::shape::float_type, {1, 8, 8, 8}};
        auto input =
            mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {1, 8, 8, 8}});
        auto weights =
            mm->add_parameter("w", migraphx::shape{migraphx::shape::float_type, {8, 8, 3, 3}});
        auto conv = mm->add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, weights);
        auto lo1 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), mm->add_literal(-2.0f));
        auto hi1 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), mm->add_literal(4.0f));
        auto c1 = mm->add_instruction(migraphx::make_op("clip"), conv, lo1, hi1);
        auto r1 = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 8, 64}}}), c1);
        auto lo2 =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 8, 64}}}),
                                mm->add_literal(-1.0f));
        auto hi2 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 8, 64}}}), mm->add_literal(6.0f));
        auto c2 = mm->add_instruction(migraphx::make_op("clip"), r1, lo2, hi2);
        mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 8, 8, 8}}}), c2);
        return p;
    }
    std::string section() const { return "conv"; }
};
