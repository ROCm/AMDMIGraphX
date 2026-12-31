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
#include <numeric>

// yolov3 residual add with a multiply by 1; x1 exceeds its int8 range [-0.2, 4.9]
struct test_qdq_add_unit_ops : verify_program<test_qdq_add_unit_ops>
{
    migraphx::parameter_map get_inputs() const
    {
        migraphx::shape s{migraphx::shape::float_type, {2, 4, 4}};
        std::vector<float> v1(s.elements());
        std::iota(v1.begin(), v1.end(), 0);
        std::vector<float> v2 = v1;
        std::transform(v1.begin(), v1.end(), v1.begin(), [](float x) { return 0.3f * x - 1.003f; });
        std::transform(v2.begin(), v2.end(), v2.begin(), [](float x) { return 0.1f * x - 0.19f; });
        return {{"x1", migraphx::literal{s, v1}.get_argument()},
                {"x2", migraphx::literal{s, v2}.get_argument()}};
    }

    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();

        migraphx::shape s{migraphx::shape::float_type, {2, 4, 4}};
        auto x1     = mm->add_parameter("x1", s);
        auto x2     = mm->add_parameter("x2", s);
        auto scale1 = mm->add_literal(0.02f);
        auto zp1    = mm->add_literal(std::uint8_t{10});
        auto scale2 = mm->add_literal(0.05f);
        auto zp2    = mm->add_literal(std::uint8_t{5});
        auto scale3 = mm->add_literal(0.03f);
        auto zp3    = mm->add_literal(std::uint8_t{20});
        auto one    = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), mm->add_literal(1.0f));

        auto q1  = add_quantize_op(*mm, "quantizelinear", x1, scale1, zp1);
        auto d1  = add_quantize_op(*mm, "dequantizelinear", q1, scale1, zp1);
        auto q2  = add_quantize_op(*mm, "quantizelinear", x2, scale2, zp2);
        auto d2  = add_quantize_op(*mm, "dequantizelinear", q2, scale2, zp2);
        auto mul = mm->add_instruction(migraphx::make_op("mul"), d2, one);
        auto add = mm->add_instruction(migraphx::make_op("add"), d1, mul);
        auto q3  = add_quantize_op(*mm, "quantizelinear", add, scale3, zp3);
        mm->add_return({q3});
        return p;
    }
};
