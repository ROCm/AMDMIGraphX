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
#include <migraphx/ranges.hpp>
#include <algorithm>
#include <string>

// A fused_concat whose post op converts float to a smaller type. The block_tile algorithm stages
// the input ops' results (float) in LDS and applies the post op on the way out, so the tile must
// be typed and sized as the staged float values, not as the converted output. (A plain concat
// does not hit this: the conversion is pushed into its inputs, or is not fused into the concat.)
template <migraphx::shape::type_t DType, std::size_t N, std::size_t Rows, std::size_t Width>
struct test_fused_concat_post_convert
    : verify_program<test_fused_concat_post_convert<DType, N, Rows, Width>>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        migraphx::shape s{migraphx::shape::float_type, {Rows, Width}};
        std::vector<migraphx::instruction_ref> args;
        auto r = migraphx::range(N);
        // Each concat input is a pointwise op of two parameters
        std::transform(r.begin(), r.end(), std::back_inserter(args), [&](auto i) {
            auto x = mm->add_parameter("x" + std::to_string(i), s);
            auto y = mm->add_parameter("y" + std::to_string(i), s);
            return mm->add_instruction(migraphx::make_op(i % 2 == 0 ? "add" : "mul"), x, y);
        });
        auto c = mm->add_instruction(migraphx::make_op("concat", {{"axis", -1}}), args);
        // The kernel's output is the converted type itself, which is what makes the staged type
        // differ from the output type
        mm->add_instruction(migraphx::make_op("convert", {{"target_type", DType}}), c);
        return p;
    }
};

template struct test_fused_concat_post_convert<migraphx::shape::fp8e4m3fn_type, 4, 16, 32>;
template struct test_fused_concat_post_convert<migraphx::shape::fp8e4m3fnuz_type, 4, 16, 32>;
// 16 groups * 30 inputs * 60 elements = 28800 bytes as fp8 but 115200 as the float values that
// are actually staged, which exceeds the 64KB workgroup LDS limit
template struct test_fused_concat_post_convert<migraphx::shape::fp8e4m3fn_type, 30, 16, 60>;

// An fp8 value inside the fused modules, with float inputs and output: the pointwise inputs
// quantize to fp8 and the post op converts the concatenated fp8 values back to float. The fp8
// class cannot form a vector, so the kernel must not be vectorized, although its inputs and output
// are float and the concat axis is not the fast axis.
template <migraphx::shape::type_t DType, std::size_t N, std::size_t Width>
struct test_fused_concat_fp8_intermediate
    : verify_program<test_fused_concat_fp8_intermediate<DType, N, Width>>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        migraphx::shape s{migraphx::shape::float_type, {1, Width}};
        std::vector<migraphx::instruction_ref> args;
        auto r = migraphx::range(N);
        std::transform(r.begin(), r.end(), std::back_inserter(args), [&](auto i) {
            auto x = mm->add_parameter("x" + std::to_string(i), s);
            auto y = mm->add_parameter("y" + std::to_string(i), s);
            auto a = mm->add_instruction(migraphx::make_op("add"), x, y);
            return mm->add_instruction(migraphx::make_op("convert", {{"target_type", DType}}), a);
        });
        auto c = mm->add_instruction(migraphx::make_op("concat", {{"axis", 0}}), args);
        // The neg of the fp8 values keeps the rounding from being folded away on the reference
        auto n = mm->add_instruction(migraphx::make_op("neg"), c);
        mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), n);
        return p;
    }
};

template struct test_fused_concat_fp8_intermediate<migraphx::shape::fp8e4m3fn_type, 3, 100>;
template struct test_fused_concat_fp8_intermediate<migraphx::shape::fp8e4m3fnuz_type, 3, 100>;
