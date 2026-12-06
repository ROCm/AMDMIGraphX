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
#include <migraphx/generate.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/sym.hpp>

// Two attention layers over a key/value cache of length n, as in a decoder: the new key and
// value are appended with dyn_concat, and dyn_slice keeps the n + 1 valid rows. After the layers,
// a projection adds a parameter of fixed symbolic shape and the output of the first layer, which
// also feeds the second layer.
struct test_split_sym_dim_cached_attention : verify_program<test_split_sym_dim_cached_attention>
{
    using dd = migraphx::shape::dynamic_dimension;

    static migraphx::instruction_ref weight(migraphx::module& m, std::size_t seed)
    {
        return m.add_literal(migraphx::generate_literal(
            migraphx::shape{migraphx::shape::float_type, {1, 4, 4}}, seed));
    }

    static migraphx::instruction_ref append(migraphx::module& m,
                                            migraphx::instruction_ref past,
                                            migraphx::instruction_ref next,
                                            const migraphx::sym::expr& n)
    {
        auto counts = m.add_instruction(
            migraphx::make_op(
                "eval_expr_from_shape",
                {{"expressions",
                  migraphx::to_value(std::vector<migraphx::sym::expr>{n, migraphx::sym::lit(1)})}}),
            past);
        auto concat =
            m.add_instruction(migraphx::make_op("dyn_concat", {{"axis", 1}}), counts, past, next);
        auto buffer =
            m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), concat);
        auto total = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), concat);
        auto zero  = m.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        return m.add_instruction(
            migraphx::make_op(
                "dyn_slice",
                {{"axes", {1}},
                 {"starts", {0}},
                 {"ends", migraphx::value::array{migraphx::to_value(n + migraphx::sym::lit(1))}}}),
            buffer,
            zero,
            total);
    }

    static migraphx::instruction_ref layer(migraphx::module& m,
                                           migraphx::instruction_ref h,
                                           const migraphx::shape& past_shape,
                                           const migraphx::sym::expr& n,
                                           std::size_t i)
    {
        auto past_k = m.add_parameter("past_k" + std::to_string(i), past_shape);
        auto past_v = m.add_parameter("past_v" + std::to_string(i), past_shape);
        auto q      = m.add_instruction(migraphx::make_op("dot"), h, weight(m, 3 * i));
        auto k      = append(
            m, past_k, m.add_instruction(migraphx::make_op("dot"), h, weight(m, 3 * i + 1)), n);
        auto v = append(
            m, past_v, m.add_instruction(migraphx::make_op("dot"), h, weight(m, 3 * i + 2)), n);
        auto kt =
            m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), k);
        auto scores = m.add_instruction(migraphx::make_op("dot"), q, kt);
        auto probs  = m.add_instruction(migraphx::make_op("softmax", {{"axis", 2}}), scores);
        auto attn   = m.add_instruction(migraphx::make_op("dot"), probs, v);
        return m.add_instruction(migraphx::make_op("add"), attn, h);
    }

    migraphx::program create_program() const
    {
        using migraphx::sym::lit;
        auto n = migraphx::sym::var("n", {1, 8}, {2});
        migraphx::shape fixed_shape{migraphx::shape::float_type,
                                    {dd{lit(1)}, dd{lit(1)}, dd{lit(4)}}};
        migraphx::shape past_shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(4)}}};
        migraphx::program p;
        auto* mm   = p.get_main_module();
        auto h     = mm->add_parameter("h", fixed_shape);
        auto first = layer(*mm, h, past_shape, n, 0);
        auto out   = layer(*mm, first, past_shape, n, 1);
        auto w     = mm->add_literal(
            migraphx::generate_literal(migraphx::shape{migraphx::shape::float_type, {4, 4}}, 9));
        auto wb =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 4}}}), w);
        auto wt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), wb);
        auto proj = mm->add_instruction(migraphx::make_op("dot"), out, wt);
        auto b    = mm->add_parameter("b", fixed_shape);
        auto sum  = mm->add_instruction(migraphx::make_op("add"), proj, b);
        mm->add_return({mm->add_instruction(migraphx::make_op("add"), sum, first)});
        return p;
    }

    std::unordered_map<std::string, migraphx::shape> get_test_dims() const
    {
        migraphx::shape fixed{migraphx::shape::float_type, {1, 1, 4}};
        migraphx::shape past{migraphx::shape::float_type, {1, 3, 4}};
        return {{"h", fixed},
                {"b", fixed},
                {"past_k0", past},
                {"past_v0", past},
                {"past_k1", past},
                {"past_v1", past}};
    }
};
