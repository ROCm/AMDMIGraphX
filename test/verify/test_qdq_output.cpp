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
#include <quantize_helpers.hpp>

// A quantize/dequantize pair on a model output defines the returned values, so the GPU must
// round and saturate them as the reference does
struct test_qdq_output : verify_program<test_qdq_output>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();

        migraphx::shape s{migraphx::shape::float_type, {1, 8, 4, 4}};
        auto x     = mm->add_parameter("x", s);
        auto scale = mm->add_literal(0.125f);
        auto zero  = mm->add_literal(std::int8_t{0});
        auto big   = mm->add_literal(40.0f);
        auto big_b =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), big);
        // Scale the input past the int8 range so saturation is exercised
        auto y  = mm->add_instruction(migraphx::make_op("mul"), x, big_b);
        auto q  = add_quantize_op(*mm, "quantizelinear", y, scale, zero);
        auto dq = add_quantize_op(*mm, "dequantizelinear", q, scale, zero);
        auto t =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), dq);
        mm->add_return({t});
        return p;
    }
};
