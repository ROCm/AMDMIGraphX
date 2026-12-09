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

// Residual add whose skip branch is multiplied by one, as exported in YOLOv3: the rounding and
// saturation of both quantized inputs must survive simplify_qdq
struct test_qdq_add_unit_mul : verify_program<test_qdq_add_unit_mul>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();

        migraphx::shape s{migraphx::shape::float_type, {2, 8, 4, 4}};
        auto x      = mm->add_parameter("x", s);
        auto r      = mm->add_parameter("r", s);
        auto scale1 = mm->add_literal(0.125f);
        auto zp1    = mm->add_literal(std::int8_t{0});
        auto scale2 = mm->add_literal(0.0625f);
        auto zp2    = mm->add_literal(std::int8_t{0});
        auto unit   = mm->add_literal(1.0f);

        auto q1     = add_quantize_op(*mm, "quantizelinear", x, scale1, zp1);
        auto d1     = add_quantize_op(*mm, "dequantizelinear", q1, scale1, zp1);
        auto q2     = add_quantize_op(*mm, "quantizelinear", r, scale2, zp2);
        auto d2     = add_quantize_op(*mm, "dequantizelinear", q2, scale2, zp2);
        auto unit_b = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), unit);
        auto mul = mm->add_instruction(migraphx::make_op("mul"), d2, unit_b);
        auto add = mm->add_instruction(migraphx::make_op("add"), d1, mul);
        auto q3  = add_quantize_op(*mm, "quantizelinear", add, scale1, zp1);
        mm->add_return({q3});
        return p;
    }
};
