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
#include <migraphx/literal.hpp>
#include <migraphx/make_op.hpp>

// The indices are a transposed view, as in the nonzero -> transpose -> gathernd export of x[mask]
struct test_gathernd_transposed_indices : verify_program<test_gathernd_transposed_indices>
{
    migraphx::parameter_map get_inputs() const
    {
        migraphx::shape is{migraphx::shape::int64_type, {2, 5}};
        return {{"indices", migraphx::literal{is, {0, 0, 1, 1, 2, 0, 2, 0, 3, 1}}.get_argument()}};
    }

    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm     = p.get_main_module();
        auto data    = mm->add_parameter("data", {migraphx::shape::float_type, {3, 4}});
        auto indices = mm->add_parameter("indices", {migraphx::shape::int64_type, {2, 5}});
        auto tr =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), indices);
        mm->add_instruction(migraphx::make_op("gathernd"), data, tr);
        return p;
    }
};
