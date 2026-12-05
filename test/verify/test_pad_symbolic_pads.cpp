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
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/sym.hpp>

// Pads the n rows of x to 10 with symbolic pads, as a Pad whose pads are computed from the shape
// of x is parsed. n is at most 8, so this is not a pad to the bound of n.
struct test_pad_symbolic_pads : verify_program<test_pad_symbolic_pads>
{
    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto s =
            migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..8]{8}", "4"});
        auto x = mm->add_parameter("x", s);
        auto n = s.dyn_dims().front().sym_expr;

        auto int64 = [&](const std::vector<int64_t>& v) {
            return mm->add_literal(
                migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {v.size()}}, v});
        };
        auto dims = mm->add_instruction(migraphx::make_op("dimensions_of", {{"end", 2}}), x);
        auto rows = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), dims);
        auto row_pad = mm->add_instruction(migraphx::make_op("sub"), int64({10}), rows);
        auto pads    = mm->add_instruction(
            migraphx::make_op("concat", {{"axis", 0}}), int64({0, 0}), row_pad, int64({0}));
        auto output = mm->add_instruction(
            migraphx::make_op(
                "pad",
                {{"pads", migraphx::value::array{0, 0, migraphx::to_value(10 - n), 0}},
                 {"value", 0.0f}}),
            x,
            pads);
        mm->add_return({output});
        return p;
    }

    std::unordered_map<std::string, migraphx::shape> get_test_dims() const
    {
        return {{"x", migraphx::shape{migraphx::shape::float_type, {3, 4}}}};
    }
};
