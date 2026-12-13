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

// yolov3 output: the returned q/dq pair must clip x to [-64.5, 63]
struct test_qdq_output_saturation : verify_program<test_qdq_output_saturation>
{
    migraphx::parameter_map get_inputs() const
    {
        migraphx::shape s{migraphx::shape::float_type, {2, 8}};
        std::vector<float> v(s.elements());
        std::iota(v.begin(), v.end(), 0);
        std::transform(v.begin(), v.end(), v.begin(), [](float x) { return 13.3f * x - 100.1f; });
        return {{"x", migraphx::literal{s, v}.get_argument()}};
    }

    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();

        auto x     = mm->add_parameter("x", {migraphx::shape::float_type, {2, 8}});
        auto scale = mm->add_literal(0.5f);
        auto zp    = mm->add_literal(std::int8_t{1});
        auto q     = add_quantize_op(*mm, "quantizelinear", x, scale, zp);
        auto dq    = add_quantize_op(*mm, "dequantizelinear", q, scale, zp);
        auto t = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), dq);
        mm->add_return({t});
        return p;
    }
};
