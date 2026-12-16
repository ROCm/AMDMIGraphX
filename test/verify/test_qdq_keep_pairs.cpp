/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include <migraphx/literal.hpp>
#include <migraphx/make_op.hpp>

// int8/int16-quantized dot followed by a standalone quantizelinear -> dequantizelinear pair,
// compiled with the keep_qdq_pairs backend option. The scale is small enough that the generated
// inputs saturate the quantized range, so the GPU result only matches the reference (which
// computes the pair exactly) if the pair is kept and lowered correctly.
template <migraphx::shape::type_t QType>
struct test_qdq_keep_pairs : verify_program<test_qdq_keep_pairs<QType>>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        migraphx::shape sa{migraphx::shape::float_type, {4, 16}};
        migraphx::shape sb{migraphx::shape::float_type, {16, 8}};
        auto a = mm->add_parameter("a", sa);
        auto b = mm->add_parameter("b", sb);

        auto qdq = [&](migraphx::instruction_ref x, float scale_value) {
            auto lens     = x->get_shape().lens();
            auto scale    = mm->add_literal(migraphx::literal{scale_value});
            auto zero     = mm->add_literal(migraphx::literal{migraphx::shape{QType}, {0}});
            auto scale_mb = mm->add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", lens}}), scale);
            auto zero_mb = mm->add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", lens}}), zero);
            auto q = mm->add_instruction(migraphx::make_op("quantizelinear"), x, scale_mb, zero_mb);
            return mm->add_instruction(migraphx::make_op("dequantizelinear"), q, scale_mb, zero_mb);
        };

        auto dot = mm->add_instruction(migraphx::make_op("dot"), qdq(a, 0.01f), qdq(b, 0.01f));
        // The dot is an exact multiple of 1e-4 (0.01 * 0.01). For int16 an output step of 1e-3
        // makes some outputs exact rounding ties (odd multiples of 5e-4), and targets that sum
        // in a different order round them differently. A step of 3e-5 puts every multiple of
        // 1e-4 at least 1/6 of a step away from a tie, and int16 still saturates near +-0.98.
        auto out_scale = QType == migraphx::shape::int16_type ? 3e-5f : 0.001f;
        auto out       = qdq(dot, out_scale);
        mm->add_return({mm->add_instruction(migraphx::make_op("relu"), out)});
        return p;
    }

    std::string section() const { return "gemm"; }

    migraphx::compile_options get_compile_options() const
    {
        migraphx::compile_options options;
        options.backend_options["keep_qdq_pairs"] = true;
        return options;
    }
};

template struct test_qdq_keep_pairs<migraphx::shape::int8_type>;
template struct test_qdq_keep_pairs<migraphx::shape::int16_type>;
