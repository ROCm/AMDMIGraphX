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
#include <migraphx/sym.hpp>

// x * 0 summed over the batch is a zero of a fixed shape. It is folded before split_sym_dim, so
// no block computes it and passes it to the next.
struct test_split_sym_dim_folds_zero_chain : verify_program<test_split_sym_dim_folds_zero_chain>
{
    migraphx::program create_program() const
    {
        using migraphx::sym::lit;
        using migraphx::sym::var;
        using dd = migraphx::shape::dynamic_dimension;
        auto n   = var("n", {1, 4}, {2});

        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter(
            "x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
        auto zero  = mm->add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0}});
        auto bzero = mm->add_instruction(migraphx::make_op("multibroadcast"), zero, x);
        auto mul   = mm->add_instruction(migraphx::make_op("mul"), x, bzero);
        auto sum   = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), mul);
        auto bsum  = mm->add_instruction(migraphx::make_op("multibroadcast"), sum, x);
        auto relu  = mm->add_instruction(migraphx::make_op("relu"), x);
        auto add   = mm->add_instruction(migraphx::make_op("add"), relu, bsum);
        mm->add_return({add});
        return p;
    }

    std::unordered_map<std::string, migraphx::shape> get_test_dims() const
    {
        return {{"x", migraphx::shape{migraphx::shape::float_type, {3, 4}}}};
    }
};
