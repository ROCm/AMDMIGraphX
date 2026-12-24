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
 *
 */

#include "verify_program.hpp"
#include <migraphx/program.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/make_op.hpp>

// The conversion feeds both the reduction and its trailing pointwise. Each
// sum exceeds the FP16 range and is not exactly representable in BF16.
template <migraphx::shape::type_t Type>
struct test_split_reduce_widen : verify_program<test_split_reduce_widen<Type>>
{
    migraphx::shape s{Type, {8, 262656}};

    migraphx::parameter_map get_inputs() const { return {{"x", migraphx::fill_argument(s, 1)}}; }

    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto xf  = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), x);
        auto sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), xf);
        auto b =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), sum);
        mm->add_return({mm->add_instruction(migraphx::make_op("add"), xf, b)});
        return p;
    }

    std::string section() const { return "reduce"; }
};

template struct test_split_reduce_widen<migraphx::shape::half_type>;
template struct test_split_reduce_widen<migraphx::shape::bf16_type>;
