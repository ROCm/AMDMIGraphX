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
#include <migraphx/make_op.hpp>
#include <quantize_helpers.hpp>

// Preserves original fp16 dequantize rounding on cancelling branches when rescaling in float:
// (64 - 0) * 1 + half((0 - 63) * 1.015625) == 64 + (-64) == 0 -> uint8 20 (not 28).
struct test_qdq_add_fp16_overflow_rounding : verify_program<test_qdq_add_fp16_overflow_rounding>
{
    std::size_t get_tolerance() const { return 0; }

    migraphx::parameter_map get_inputs() const
    {
        migraphx::shape s{migraphx::shape::uint8_type, {1, 4}};
        std::vector<std::uint8_t> v1 = {64, 0, 64, 65};
        std::vector<std::uint8_t> v2 = {0, 63, 1, 63};
        return {{"x1", migraphx::literal{s, v1}.get_argument()},
                {"x2", migraphx::literal{s, v2}.get_argument()}};
    }

    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();

        migraphx::shape s{migraphx::shape::uint8_type, {1, 4}};
        auto x1  = mm->add_parameter("x1", s);
        auto x2  = mm->add_parameter("x2", s);
        auto s1  = mm->add_literal(migraphx::half{1});
        auto s2  = mm->add_literal(migraphx::half{1.015625f});
        auto s3  = mm->add_literal(migraphx::half{1.0f / 512});
        auto z1  = mm->add_literal(std::uint8_t{0});
        auto z2  = mm->add_literal(std::uint8_t{63});
        auto z3  = mm->add_literal(std::uint8_t{20});
        auto d1  = add_quantize_op(*mm, "dequantizelinear", x1, s1, z1);
        auto d2  = add_quantize_op(*mm, "dequantizelinear", x2, s2, z2);
        auto add = mm->add_instruction(migraphx::make_op("add"), d1, d2);
        mm->add_return({add_quantize_op(*mm, "quantizelinear", add, s3, z3)});
        return p;
    }
};
