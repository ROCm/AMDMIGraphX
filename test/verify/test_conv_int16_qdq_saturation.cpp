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

// An int16 quantizelinear/dequantizelinear pair after a convolution, with a scale small enough
// that the convolution output exceeds the int16 range: the pair must saturate the values (as the
// A16W8 models from AMD Quark rely on), not pass them through.
struct test_conv_int16_qdq_saturation : verify_program<test_conv_int16_qdq_saturation>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();

        migraphx::shape sx{migraphx::shape::float_type, {1, 8, 6, 6}};
        migraphx::shape sw{migraphx::shape::float_type, {4, 8, 3, 3}};
        auto x     = mm->add_parameter("x", sx);
        auto w     = mm->add_literal(migraphx::generate_literal(sw, 7));
        auto conv0 = mm->add_instruction(migraphx::make_op("convolution"), x, w);
        // Scale the convolution output up so that many values fall outside the int16 range.
        auto lens = conv0->get_shape().lens();
        auto gain = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}),
                                        mm->add_literal(100.0f));
        auto conv = mm->add_instruction(migraphx::make_op("mul"), conv0, gain);

        // int16 with scale 1e-4 saturates to [-3.2768, 3.2767].
        auto scale = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}),
                                         mm->add_literal(1e-4f));
        auto zero  = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}),
                                        mm->add_literal(std::int16_t{0}));
        auto q     = mm->add_instruction(migraphx::make_op("quantizelinear"), conv, scale, zero);
        auto dq    = mm->add_instruction(migraphx::make_op("dequantizelinear"), q, scale, zero);
        auto r     = mm->add_instruction(migraphx::make_op("relu"), dq);
        mm->add_return({r});
        return p;
    };

    // The fix drops the rounding to the quantization grid (at most scale / 2), not the
    // saturation; losing the saturation gives errors of the order of the output values.
    std::size_t get_tolerance() const { return 10000; }
};
