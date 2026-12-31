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
#include <migraphx/literal.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/shape_for_each.hpp>
#include <cmath>

// fp16 attention shaped like the dolly-v2-7b export: a 3-D q.k^T gemm unsqueezed to 4-D,
// scaled by 1/sqrt(d), causal where, softmax, then the second gemm. The block is too small
// for fuse_attention to fuse it, so q.k^T runs as its own gemm. With q = k = 24 every
// unscaled score is 24 * 24 * 128 = 73728, past the fp16 max of 65504, while the scaled
// score (6517) fits. The ref target runs the same fp16 gemm, so it is computed in double.
struct test_unfused_attention_fp16_scores : verify_program<test_unfused_attention_fp16_scores>
{
    migraphx::parameter_map get_inputs() const
    {
        migraphx::shape qk_s{migraphx::shape::half_type, {32, 8, 128}};
        return {{"q", migraphx::fill_argument(qk_s, 24)}, {"k", migraphx::fill_argument(qk_s, 24)}};
    }

    migraphx::program create_program() const
    {
        const std::size_t heads = 32;
        const std::size_t seq   = 8;
        const std::size_t dim   = 128;
        migraphx::shape qk_s{migraphx::shape::half_type, {heads, seq, dim}};
        migraphx::shape v_s{migraphx::shape::half_type, {1, heads, seq, dim}};
        std::vector<std::size_t> scores_lens = {1, heads, seq, seq};

        migraphx::program p;
        auto* mm = p.get_main_module();
        auto q   = mm->add_parameter("q", qk_s);
        auto k   = mm->add_parameter("k", qk_s);
        auto v   = mm->add_parameter("v", v_s);
        auto kt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), k);
        auto qk     = mm->add_instruction(migraphx::make_op("dot"), q, kt);
        auto scores = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), qk);
        auto scale  = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::half_type}, {1.0 / std::sqrt(dim)}});
        scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_lens}}), scale);
        scores = mm->add_instruction(migraphx::make_op("mul"), scores, scale);
        migraphx::shape mask_s{migraphx::shape::bool_type, {1, 1, seq, seq}};
        std::vector<char> causal(mask_s.elements());
        migraphx::shape_for_each(
            mask_s, [&](const auto& idx) { causal[mask_s.index(idx)] = idx[3] <= idx[2]; });
        auto mask = mm->add_literal(migraphx::literal{mask_s, causal});
        mask = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", scores_lens}}),
                                   mask);
        auto lowest = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::half_type}, {-65504.0}});
        lowest = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_lens}}), lowest);
        scores     = mm->add_instruction(migraphx::make_op("where"), mask, scores, lowest);
        auto probs = mm->add_instruction(migraphx::make_op("softmax", {{"axis", 3}}), scores);
        mm->add_instruction(migraphx::make_op("dot"), probs, v);
        return p;
    }

    bool ref_with_double() const { return true; }
    std::string section() const { return "gemm"; }
};

// The same for a decode step: the new key and value appended to the cache with a concat and one
// q row per head, which is also too small to fuse
struct test_unfused_decode_attention_fp16_scores
    : verify_program<test_unfused_decode_attention_fp16_scores>
{
    migraphx::parameter_map get_inputs() const
    {
        migraphx::shape q_s{migraphx::shape::half_type, {32, 1, 128}};
        migraphx::shape new_s{migraphx::shape::half_type, {1, 32, 1, 128}};
        migraphx::shape past_s{migraphx::shape::half_type, {1, 32, 24, 128}};
        return {{"q", migraphx::fill_argument(q_s, 24)},
                {"past_k", migraphx::fill_argument(past_s, 24)},
                {"k", migraphx::fill_argument(new_s, 24)}};
    }

    migraphx::program create_program() const
    {
        const std::size_t heads = 32;
        const std::size_t past  = 24;
        const std::size_t dim   = 128;
        migraphx::shape q_s{migraphx::shape::half_type, {heads, 1, dim}};
        migraphx::shape new_s{migraphx::shape::half_type, {1, heads, 1, dim}};
        migraphx::shape past_s{migraphx::shape::half_type, {1, heads, past, dim}};
        std::vector<std::size_t> scores_lens = {1, heads, 1, past + 1};

        migraphx::program p;
        auto* mm    = p.get_main_module();
        auto q      = mm->add_parameter("q", q_s);
        auto past_k = mm->add_parameter("past_k", past_s);
        auto k      = mm->add_parameter("k", new_s);
        auto past_v = mm->add_parameter("past_v", past_s);
        auto v      = mm->add_parameter("v", new_s);
        auto kc     = mm->add_instruction(migraphx::make_op("concat", {{"axis", 2}}), past_k, k);
        auto vc     = mm->add_instruction(migraphx::make_op("concat", {{"axis", 2}}), past_v, v);
        auto kt     = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), kc);
        kt          = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), kt);
        auto qk     = mm->add_instruction(migraphx::make_op("dot"), q, kt);
        auto scores = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), qk);
        auto scale  = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::half_type}, {1.0 / std::sqrt(dim)}});
        scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_lens}}), scale);
        scores     = mm->add_instruction(migraphx::make_op("mul"), scores, scale);
        auto probs = mm->add_instruction(migraphx::make_op("softmax", {{"axis", 3}}), scores);
        mm->add_instruction(migraphx::make_op("dot"), probs, vc);
        return p;
    }

    bool ref_with_double() const { return true; }
    std::string section() const { return "gemm"; }
};
