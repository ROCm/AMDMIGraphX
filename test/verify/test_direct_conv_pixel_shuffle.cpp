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

// A 5x5 convolution with a bias followed by a pixel shuffle. With constant weights it becomes
// a convolution over (H, 2, W, 2) that writes the shuffled output, which the direct kernel
// takes on gfx12 with the add and relu fused. ChannelsFirst splits the output channels as
// (3, 2, 2), like a pixel shuffle; otherwise as (2, 2, 3), like the default depth to space.
template <migraphx::shape::type_t DType, bool ChannelsFirst>
struct test_direct_conv_pixel_shuffle
    : verify_program<test_direct_conv_pixel_shuffle<DType, ChannelsFirst>>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter("x", migraphx::shape{DType, {1, 8, 256, 256}});
        auto y   = mm->add_parameter("y", migraphx::shape{DType, {1, 3, 512, 512}});
        auto w =
            mm->add_literal(migraphx::generate_literal(migraphx::shape{DType, {12, 8, 5, 5}}, 1));
        auto b = mm->add_literal(migraphx::generate_literal(migraphx::shape{DType, {12}}, 2));
        auto conv =
            mm->add_instruction(migraphx::make_op("convolution", {{"padding", {2, 2}}}), x, w);
        auto bias = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {1, 12, 256, 256}}}), b);
        auto add                  = mm->add_instruction(migraphx::make_op("add"), conv, bias);
        std::vector<int64_t> dims = {1, 3, 2, 2, 256, 256};
        std::vector<int64_t> perm = {0, 1, 4, 2, 5, 3};
        if(not ChannelsFirst)
        {
            dims = {1, 2, 2, 3, 256, 256};
            perm = {0, 3, 4, 1, 5, 2};
        }
        auto split = mm->add_instruction(migraphx::make_op("reshape", {{"dims", dims}}), add);
        auto shuffle =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", perm}}), split);
        auto image = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 512, 512}}}),
                                         shuffle);
        auto sum   = mm->add_instruction(migraphx::make_op("add"), image, y);
        mm->add_instruction(migraphx::make_op("relu"), sum);
        return p;
    }
    std::string section() const { return "conv"; }
};
template struct test_direct_conv_pixel_shuffle<migraphx::shape::float_type, true>;
template struct test_direct_conv_pixel_shuffle<migraphx::shape::half_type, true>;
template struct test_direct_conv_pixel_shuffle<migraphx::shape::float_type, false>;
