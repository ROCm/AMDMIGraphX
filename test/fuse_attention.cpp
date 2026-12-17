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
#include <migraphx/generate.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/fuse_attention.hpp>
#include <migraphx/rewrite_reduce.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/instruction_ref.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/op/common.hpp>
#include <migraphx/program.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/param_utils.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/split_factor.hpp>
#include <migraphx/generic_float.hpp>
#include <migraphx/literal.hpp>
#include <cassert>
#include <numeric>
#include <migraphx/op/builder/insert.hpp>
#include <basic_ops.hpp>
#include <group.hpp>
#include <test.hpp>
#include <pointwise.hpp>
#include <reduce.hpp>
#include <utility>
#include <algorithm>
#include <limits>

static void run_pass(migraphx::program& p, const migraphx::fuse_attention& fa = {})
{
    migraphx::run_passes(p, {fa, migraphx::dead_code_elimination{}});
}

// Test helper functions used in fuse_attention pass
TEST_CASE(get_num_splits_from_member)
{
    // Test that member variable takes precedence over environment variable
    migraphx::fuse_attention fa;
    fa.flash_decoding_num_splits = 8;

    // Test that struct members are set correctly
    EXPECT(fa.flash_decoding_num_splits == 8);
    EXPECT(fa.flash_decoding_threshold == 32);      // default value
    EXPECT(fa.flash_decoding_max_splits == 16);     // default value
    EXPECT(fa.flash_decoding_min_chunk_size == 32); // default value
}

TEST_CASE(calculate_flash_decoding_splits_basic)
{
    // sequence_length that can be split evenly
    // 256 with min_chunk=32 should split to 8 (256/8 = 32)
    std::size_t seq_len1 = 256;
    std::size_t result1  = migraphx::split_dim(seq_len1, 32, 16);
    EXPECT(result1 == 8);

    // sequence_length with max_splits constraint
    // 1024 with min_chunk=64 and max_splits=8 should be limited to 8
    std::size_t seq_len2 = 1024;
    std::size_t result2  = migraphx::split_dim(seq_len2, 64, 8);
    EXPECT(result2 == 8);

    // small sequence that shouldn't be split
    // 32 with min_chunk=32 should return 1 (no split)
    std::size_t seq_len3 = 32;
    std::size_t result3  = migraphx::split_dim(seq_len3, 32, 16);
    EXPECT(result3 == 1);

    // prime number sequence length
    // 97 with min_chunk=10 should return 1 (can't split prime)
    std::size_t seq_len4 = 97;
    std::size_t result4  = migraphx::split_dim(seq_len4, 10, 16);
    EXPECT(result4 == 1);

    // typical attention sequence lengths
    // 2048 with min_chunk=128 and max_splits=16
    std::size_t seq_len5 = 2048;
    std::size_t result5  = migraphx::split_dim(seq_len5, 128, 16);
    EXPECT(result5 == 16);
}

TEST_CASE(padding_calculation)
{
    // not evenly divisible - padding needed
    std::size_t seq_len2 = 100;
    std::size_t groups2  = 8;
    // 100 % 8 != 0, so padding is needed
    std::size_t padding2 = migraphx::ceil_mul_of(seq_len2, groups2) - seq_len2;
    EXPECT(padding2 == 4); // 104 - 100 = 4

    // sequence length = 127, groups = 16
    std::size_t seq_len3 = 127;
    std::size_t groups3  = 16;
    // 127 % 16 != 0, so padding is needed
    std::size_t padding3 = migraphx::ceil_mul_of(seq_len3, groups3) - seq_len3;
    EXPECT(padding3 == 1); // 128 - 127 = 1

    // large sequence with padding
    std::size_t seq_len4 = 2049;
    std::size_t groups4  = 32;
    // 2049 % 32 != 0, so padding is needed
    std::size_t padding4 = migraphx::ceil_mul_of(seq_len4, groups4) - seq_len4;
    EXPECT(padding4 == 31); // 2080 - 2049 = 31
}

TEST_CASE(gemm_softmax_gemm)
{
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 256, 256}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("1", s1);
        auto b   = mm->add_parameter("2", s1);
        auto b1  = mm->add_parameter("3", s1);
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto a   = mm->add_parameter("1", s1);
        auto b   = mm->add_parameter("2", s1);
        auto b1  = mm->add_parameter("3", s1);
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto group = add_group(
            p2,
            "main:attn0",
            "attention",
            {a, b, b1},
            {"x0", "x1", "x2"},
            [=](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
                rmax = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                rsum = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group});
    }
    EXPECT(p1.sort() == p2.sort());
}

// Attention block the gate tests toggle: 2 * 32 = 64 q rows, a kv length of 32,
// and a configurable head dim
static migraphx::program make_gemm_softmax_gemm(std::size_t head_dim)
{
    migraphx::shape s1{migraphx::shape::half_type, {1, 2, 32, head_dim}};
    migraphx::shape s2{migraphx::shape::half_type, {1, 2, 32, 32}};

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto q   = mm->add_parameter("q", s1);
    auto k   = mm->add_parameter("k", s1);
    auto v   = mm->add_parameter("v", s1);
    auto kt =
        mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), k);
    auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), q, kt);
    auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
    rmax =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), rmax);
    auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
    auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
    auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
    rsum =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), rsum);
    auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
    auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, v);
    mm->add_return({gemm2});
    return p;
}

static bool has_attention_group(const migraphx::program& p)
{
    const auto* mm = p.get_main_module();
    return std::any_of(mm->begin(), mm->end(), [](const auto& ins) {
        return ins.name() == "group" and
               ins.get_operator().to_value()["tag"].template to<std::string>() == "attention";
    });
}

TEST_CASE(gemm_softmax_gemm_large_head_dim)
{
    migraphx::program p1 = make_gemm_softmax_gemm(512);
    migraphx::program p2 = p1;

    // Head dims past attn_max_head_dim run slower fused, so nothing is fused
    run_pass(p1, {.attn_enabled = true});
    EXPECT(p1.sort() == p2.sort());

    // Raising the limit fuses the block
    run_pass(p1, {.attn_enabled = true, .attn_max_head_dim = 512});
    EXPECT(has_attention_group(p1));
}

TEST_CASE(gemm_softmax_gemm_wide_head_kv_len)
{
    migraphx::program p1 = make_gemm_softmax_gemm(512);
    migraphx::program p2 = p1;

    // The head dim is past the limit and the kv length of 32 is past the
    // wide-head exception, so nothing is fused
    run_pass(p1, {.attn_enabled = true, .attn_wide_head_kv_len = 16});
    EXPECT(p1.sort() == p2.sort());

    // The exception is inclusive: a kv length of exactly 32 fuses at a limit of 32
    run_pass(p1, {.attn_enabled = true, .attn_wide_head_kv_len = 32});
    EXPECT(has_attention_group(p1));
}

TEST_CASE(gemm_softmax_gemm_min_q_rows)
{
    migraphx::program p1 = make_gemm_softmax_gemm(64);
    migraphx::program p2 = p1;

    // The block has 2 * 32 = 64 q rows and a head dim of 64, which halves the
    // row requirement: 64 rows fall under a limit of 256 (required 128)
    run_pass(p1, {.attn_enabled = true, .attn_min_q_rows = 256});
    EXPECT(p1.sort() == p2.sort());

    // The scaled requirement is inclusive: exactly 64 rows fuse at a limit of
    // 128 (required 64)
    run_pass(p1, {.attn_enabled = true, .attn_min_q_rows = 128});
    EXPECT(has_attention_group(p1));
}

// q.k^T scaled after a convert to fp32, as rewrite_reduce leaves an fp16 attention block.
// With batched, the gemm is 3-D (heads, seq, seq) and unsqueezed to 4-D like the dolly-v2-7b
// export.
static migraphx::program make_scaled_fp32_softmax_attention(bool batched = false)
{
    migraphx::shape s1{migraphx::shape::half_type, {1, 2, 32, 64}};
    migraphx::shape s3{migraphx::shape::half_type, {2, 32, 64}};
    migraphx::shape s2{migraphx::shape::float_type, {1, 2, 32, 32}};
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto q      = mm->add_parameter("q", batched ? s3 : s1);
    auto k      = mm->add_parameter("k", batched ? s3 : s1);
    auto v      = mm->add_parameter("v", s1);
    auto perm   = batched ? std::vector<int64_t>{0, 2, 1} : std::vector<int64_t>{0, 1, 3, 2};
    auto kt     = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", perm}}), k);
    auto scores = mm->add_instruction(migraphx::make_op("dot"), q, kt);
    if(batched)
        scores = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), scores);
    scores = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), scores);
    auto scale =
        mm->add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type}, {0.125f}});
    scale =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), scale);
    auto mul  = mm->add_instruction(migraphx::make_op("mul"), scores, scale);
    auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mul);
    rmax =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), rmax);
    auto sub  = mm->add_instruction(migraphx::make_op("sub"), mul, rmax);
    auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
    auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
    rsum =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), rsum);
    auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
    auto probs = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
    auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), probs, v);
    mm->add_return({gemm2});
    return p;
}

TEST_CASE(fused_attention_unsqueezed_scores)
{
    // The unsqueeze after the 3-D gemm does not stop the match
    for(bool batched : {false, true})
    {
        migraphx::program p1 = make_scaled_fp32_softmax_attention(batched);
        run_pass(p1, {.attn_enabled = true});
        EXPECT(has_attention_group(p1));
    }
}

TEST_CASE(unfused_attention_left_as_is)
{
    // A block below the row gate is left as it is, with the 3-D gemm unsqueezed as well
    for(bool batched : {false, true})
    {
        migraphx::program p1 = make_scaled_fp32_softmax_attention(batched);
        migraphx::program p2 = p1;
        run_pass(p1, {.attn_enabled = true, .attn_min_q_rows = 256});
        EXPECT(p1.sort() == p2.sort());
    }
}

TEST_CASE(kv_cache_decode_attention_left_unfused)
{
    // A decode step of a model whose kv cache is a plain concat of the past and the new key and
    // value (no GroupQueryAttention, so not find_kv_cache_attention). It has one q row per head,
    // which leaves it unfused by the row gate of find_attention.
    migraphx::shape sq{migraphx::shape::half_type, {1, 2, 1, 64}};
    migraphx::shape spast{migraphx::shape::half_type, {1, 2, 31, 64}};
    migraphx::shape s2{migraphx::shape::float_type, {1, 2, 1, 32}};
    migraphx::program p1;
    {
        auto* mm    = p1.get_main_module();
        auto q      = mm->add_parameter("q", sq);
        auto past_k = mm->add_parameter("past_k", spast);
        auto k      = mm->add_parameter("k", sq);
        auto past_v = mm->add_parameter("past_v", spast);
        auto v      = mm->add_parameter("v", sq);
        auto kc     = mm->add_instruction(migraphx::make_op("concat", {{"axis", 2}}), past_k, k);
        auto vc     = mm->add_instruction(migraphx::make_op("concat", {{"axis", 2}}), past_v, v);
        auto kt     = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), kc);
        auto gemm1  = mm->add_instruction(migraphx::make_op("dot"), q, kt);
        auto scores = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), gemm1);
        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), scores);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), scores, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto probs = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), probs, vc);
        mm->add_return({gemm2});
    }
    migraphx::program p2 = p1;
    run_pass(p1, {.attn_enabled = true, .attn_min_q_rows = 256});
    EXPECT(p1.sort() == p2.sort());
}

// An attention block with 2 * 32 = 64 q rows, which fuses, in module m
static void add_attention(migraphx::module& m,
                          migraphx::instruction_ref q,
                          migraphx::instruction_ref k,
                          migraphx::instruction_ref v)
{
    std::vector<std::size_t> lens = {1, 2, 32, 32};
    auto kt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), k);
    auto gemm1 = m.add_instruction(migraphx::make_op("dot"), q, kt);
    auto rmax  = m.add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
    rmax       = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}), rmax);
    auto sub   = m.add_instruction(migraphx::make_op("sub"), gemm1, rmax);
    auto exp   = m.add_instruction(migraphx::make_op("exp"), sub);
    auto rsum  = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
    rsum       = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}), rsum);
    auto div   = m.add_instruction(migraphx::make_op("div"), exp, rsum);
    auto gemm2 = m.add_instruction(migraphx::make_op("dot"), div, v);
    m.add_return({gemm2});
}

TEST_CASE(attention_submodule_names_unique)
{
    // The pass counts the attention submodules from 0 in every module, so the blocks of two
    // submodules (as split_sym_dim specializations make) each get a submodule of their own
    migraphx::shape s{migraphx::shape::half_type, {1, 2, 32, 64}};
    migraphx::program p;
    auto* mm       = p.get_main_module();
    auto cond      = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type});
    auto q         = mm->add_parameter("q", s);
    auto k         = mm->add_parameter("k", s);
    auto v         = mm->add_parameter("v", s);
    auto* then_mod = p.create_module("If_then");
    add_attention(*then_mod, q, k, v);
    auto* else_mod = p.create_module("If_else");
    add_attention(*else_mod, q, k, v);
    auto ret = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});
    mm->add_return({mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), ret)});
    run_pass(p, {.attn_enabled = true});

    auto attention_module = [](const migraphx::module* m) -> const migraphx::module* {
        auto group = std::find_if(
            m->begin(), m->end(), [](const auto& ins) { return ins.name() == "group"; });
        return group == m->end() ? nullptr : group->module_inputs().front();
    };
    const auto* then_attn = attention_module(then_mod);
    const auto* else_attn = attention_module(else_mod);
    EXPECT(then_attn != nullptr);
    EXPECT(else_attn != nullptr);
    EXPECT(then_attn != else_attn);
}

TEST_CASE(gemm_pw_softmax_gemm)
{
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 256, 256}};
    migraphx::shape s2{migraphx::shape::bool_type, {1, 12, 256, 256}};
    auto s1_elements = s1.elements();

    migraphx::program p1;
    {
        auto* mm    = p1.get_main_module();
        auto a      = mm->add_parameter("1", s1);
        auto b      = mm->add_parameter("2", s1);
        auto b1     = mm->add_parameter("3", s1);
        auto select = mm->add_parameter("4", s2);
        std::vector<float> eights(s1_elements, 0.125);
        std::vector<float> tens(s1_elements, 10);
        auto eight = mm->add_literal(migraphx::literal{s1, eights});
        auto ten   = mm->add_literal(migraphx::literal{s1, tens});
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto mul   = mm->add_instruction(migraphx::make_op("mul"), gemm1, eight);
        auto where = mm->add_instruction(migraphx::make_op("where"), select, mul, ten);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), where);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), where, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    run_pass(p1, {.attn_enabled = true});

    // Same result as gemm_softmax_gemm, but here the fused_reduce is unrolled into
    // pointwise ops + softmax
    migraphx::program p2;
    {
        auto* mm    = p2.get_main_module();
        auto a      = mm->add_parameter("1", s1);
        auto b      = mm->add_parameter("2", s1);
        auto b1     = mm->add_parameter("3", s1);
        auto select = mm->add_parameter("4", s2);
        std::vector<float> eights(s1_elements, 0.125);
        std::vector<float> tens(s1_elements, 10);
        auto eight = mm->add_literal(migraphx::literal{s1, eights});
        auto ten   = mm->add_literal(migraphx::literal{s1, tens});
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);

        auto group = add_group(
            p2,
            "main:attn0",
            "attention",
            {a, b, eight, select, ten, b1},
            [=](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto mul   = gm->add_instruction(migraphx::make_op("mul"), gemm1, inputs[2]);
                auto where =
                    gm->add_instruction(migraphx::make_op("where"), inputs[3], mul, inputs[4]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), where);
                rmax = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), where, rmax);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                rsum = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[5]);
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(gemm_causal_mask_softmax_gemm)
{
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 256, 256}};
    migraphx::shape s2{migraphx::shape::bool_type, {1, 12, 256, 256}};

    migraphx::program p1;
    {
        auto* mm    = p1.get_main_module();
        auto a      = mm->add_parameter("1", s1);
        auto b      = mm->add_parameter("2", s1);
        auto b1     = mm->add_parameter("3", s1);
        auto mask   = mm->add_parameter("4", s2);
        auto ninf   = mm->add_literal(-std::numeric_limits<float>::infinity());
        auto ninf_h = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), ninf);
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto ninf_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), ninf_h);
        auto where = mm->add_instruction(migraphx::make_op("where"), mask, gemm1, ninf_bc);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), where);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), where, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});

        ninf_h->eval().visit(
            [&](auto v) { EXPECT(std::isinf(static_cast<float>(v[0])) and v[0] < 0); });
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto a    = mm->add_parameter("1", s1);
        auto b    = mm->add_parameter("2", s1);
        auto b1   = mm->add_parameter("3", s1);
        auto mask = mm->add_parameter("4", s2);
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto group = add_group(
            p2, "main:attn0", "attention", {a, b, mask, b1}, [=](auto* gm, const auto& inputs) {
                auto ninf   = gm->add_literal(-std::numeric_limits<float>::infinity());
                auto ninf_h = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    ninf);
                auto ninf_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), ninf_h);
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto where =
                    gm->add_instruction(migraphx::make_op("where"), inputs[2], gemm1, ninf_bc);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), where);
                rmax = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), where, rmax);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                rsum = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[3]);
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(gemm_literal_capture_softmax_gemm)
{
    const std::size_t sl = 8;
    migraphx::shape s1{migraphx::shape::half_type, {1, 4, sl, sl}};
    migraphx::shape s_iota{migraphx::shape::half_type, {sl}};
    // Packed but non-standard strides, as produced by folding a transposed bias into a literal
    migraphx::shape s_bias{migraphx::shape::half_type, {1, 4, sl, sl}, {256, 64, 1, 8}};
    std::vector<float> iota_vec(sl);
    std::iota(iota_vec.begin(), iota_vec.end(), 0);
    // Steps of 0.5, so this is not an iota
    std::vector<float> bias_vec(s_bias.elements());
    std::generate(bias_vec.begin(), bias_vec.end(), [i = 0.0f]() mutable { return 0.5f * i++; });

    auto add_attention = [&](auto* m, const auto& inputs, auto bias) {
        auto iota    = m->add_literal(migraphx::literal{s_iota, iota_vec});
        auto gemm1   = m->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
        auto add     = m->add_instruction(migraphx::make_op("add"), gemm1, bias);
        auto iota_bc = m->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), iota);
        auto mul  = m->add_instruction(migraphx::make_op("mul"), add, iota_bc);
        auto rmax = m->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mul);
        rmax = m->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                  rmax);
        auto sub  = m->add_instruction(migraphx::make_op("sub"), mul, rmax);
        auto exp  = m->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = m->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = m->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                  rsum);
        auto div = m->add_instruction(migraphx::make_op("div"), exp, rsum);
        return m->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
    };

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto a    = mm->add_parameter("1", s1);
        auto b    = mm->add_parameter("2", s1);
        auto b1   = mm->add_parameter("3", s1);
        auto bias = mm->add_literal(migraphx::literal{s_bias, bias_vec});
        EXPECT(not bias->get_shape().standard());
        mm->add_return({add_attention(mm, std::vector<migraphx::instruction_ref>{a, b, b1}, bias)});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto a     = mm->add_parameter("1", s1);
        auto b     = mm->add_parameter("2", s1);
        auto b1    = mm->add_parameter("3", s1);
        auto bias  = mm->add_literal(migraphx::literal{s_bias, bias_vec});
        auto group = add_group(
            p2, "main:attn0", "attention", {a, b, bias, b1}, [&](auto* gm, const auto& inputs) {
                return std::vector<migraphx::instruction_ref>{add_attention(
                    gm,
                    std::vector<migraphx::instruction_ref>{inputs[0], inputs[1], inputs[3]},
                    inputs[2])};
            });
        mm->add_return({group});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(kv_cache_attention_shared_broadcasts)
{
    migraphx::shape s_half1{migraphx::shape::half_type, {1}};
    migraphx::shape s_range{migraphx::shape::int32_type, {1, 1, 1, 4}};
    migraphx::shape s_cmask{migraphx::shape::bool_type, {3, 4}};
    migraphx::shape s_rot{migraphx::shape::half_type, {3, 2}};
    migraphx::shape s_slk{migraphx::shape::int32_type, {1, 1}};
    migraphx::shape s_past{migraphx::shape::half_type, {1, 2, 4, 2}};
    migraphx::shape s_qkv0{migraphx::shape::half_type, {1, 3, 12}};
    migraphx::shape s_qkv1{migraphx::shape::half_type, {1, 3, 12}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto rot_lit =
            mm->add_literal(migraphx::literal{s_rot, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}});
        auto range_lit = mm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3}});
        auto cmask_lit =
            mm->add_literal(migraphx::literal{s_cmask, {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1}});
        auto scale_lit = mm->add_literal(migraphx::literal{s_half1, {0.125f}});
        auto ninf_lit =
            mm->add_literal(migraphx::literal{s_half1, {-std::numeric_limits<float>::infinity()}});
        auto slk     = mm->add_parameter("seqlens_k", s_slk);
        auto past_v0 = mm->add_parameter("past_value0", s_past);
        auto past_k0 = mm->add_parameter("past_key0", s_past);
        auto past_v1 = mm->add_parameter("past_value1", s_past);
        auto past_k1 = mm->add_parameter("past_key1", s_past);
        auto qkv0    = mm->add_parameter("qkv0", s_qkv0);
        auto qkv1    = mm->add_parameter("qkv1", s_qkv1);

        // Shared broadcasts of scalar literals
        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), scale_lit);
        auto bc_cmask = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), cmask_lit);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), ninf_lit);

        // Shared seqlens_k mask
        auto unsq_slk = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), slk);
        auto bc_slk   = mm->add_instruction(
            migraphx::make_op("broadcast", {{"out_lens", {1, 1, 1, 4}}}), unsq_slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), range_lit, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), conv_grtr);

        auto build_layer = [&](auto qkv, auto past_k, auto past_v) {
            auto rsp =
                mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 2}}}), qkv);
            auto tsp = mm->add_instruction(
                migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp);
            auto qk_part = mm->add_instruction(
                migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), tsp);
            auto v_part = mm->add_instruction(
                migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), tsp);
            auto slc_lo = mm->add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {1, 3}}, {"starts", {0, 0}}, {"ends", {4, 1}}}),
                tsp);
            auto slc_hi = mm->add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {1, 3}}, {"starts", {0, 1}}, {"ends", {4, 2}}}),
                tsp);
            auto cat =
                mm->add_instruction(migraphx::make_op("concat", {{"axis", 3}}), slc_hi, slc_lo);
            auto bc_rot = mm->add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 3, 2}}}), rot_lit);
            auto rot_mul = mm->add_instruction(migraphx::make_op("mul"), cat, bc_rot);
            auto rope    = mm->add_instruction(migraphx::make_op("add"), qk_part, rot_mul);

            auto slc_q = mm->add_instruction(
                migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), rope);
            auto slc_k = mm->add_instruction(
                migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
            auto cpp_k =
                mm->add_instruction(migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}),
                                    slc_k,
                                    slk,
                                    past_k);
            auto cpp_v =
                mm->add_instruction(migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}),
                                    v_part,
                                    slk,
                                    past_v);
            auto tsp_k = mm->add_instruction(
                migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
            auto gemm1  = mm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
            auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_scale);
            auto causal =
                mm->add_instruction(migraphx::make_op("where"), bc_cmask, bc_ninf, scaled);
            auto mask = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, causal);
            auto conv_mask = mm->add_instruction(
                migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
            auto rdc_max =
                mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
            auto bc_rm = mm->add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_max);
            auto sub = mm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
            auto exp = mm->add_instruction(migraphx::make_op("exp"), sub);
            auto rdc_sum =
                mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
            auto bc_rs = mm->add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_sum);
            auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
            auto conv_sm = mm->add_instruction(
                migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
            auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), conv_sm, cpp_v);
            auto tsp_out = mm->add_instruction(
                migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
            auto rsp_out =
                mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 4}}}), tsp_out);
            return std::make_tuple(rsp_out, cpp_k, cpp_v);
        };

        auto [out0, cpp_k0, cpp_v0] = build_layer(qkv0, past_k0, past_v0);
        auto [out1, cpp_k1, cpp_v1] = build_layer(qkv1, past_k1, past_v1);
        mm->add_return({out0, cpp_k0, cpp_v0, out1, cpp_k1, cpp_v1});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm     = p2.get_main_module();
        auto slk     = mm->add_parameter("seqlens_k", s_slk);
        auto past_v0 = mm->add_parameter("past_value0", s_past);
        auto past_k0 = mm->add_parameter("past_key0", s_past);
        auto past_v1 = mm->add_parameter("past_value1", s_past);
        auto past_k1 = mm->add_parameter("past_key1", s_past);
        auto qkv0    = mm->add_parameter("qkv0", s_qkv0);
        auto qkv1    = mm->add_parameter("qkv1", s_qkv1);

        auto rot_lit =
            mm->add_literal(migraphx::literal{s_rot, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}});

        auto build_layer_expected = [&](auto qkv,
                                        auto past_k,
                                        auto past_v,
                                        const std::string& attn_name) {
            auto rsp =
                mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 2}}}), qkv);
            auto tsp = mm->add_instruction(
                migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp);
            auto qk_part = mm->add_instruction(
                migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), tsp);
            auto v_part = mm->add_instruction(
                migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), tsp);
            auto slc_lo = mm->add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {1, 3}}, {"starts", {0, 0}}, {"ends", {4, 1}}}),
                tsp);
            auto slc_hi = mm->add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {1, 3}}, {"starts", {0, 1}}, {"ends", {4, 2}}}),
                tsp);
            auto cat =
                mm->add_instruction(migraphx::make_op("concat", {{"axis", 3}}), slc_hi, slc_lo);
            auto bc_rot = mm->add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 3, 2}}}), rot_lit);
            auto rot_mul = mm->add_instruction(migraphx::make_op("mul"), cat, bc_rot);
            auto rope    = mm->add_instruction(migraphx::make_op("add"), qk_part, rot_mul);
            auto slc_k   = mm->add_instruction(
                migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
            auto cpp_k =
                mm->add_instruction(migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}),
                                    slc_k,
                                    slk,
                                    past_k);
            auto cpp_v =
                mm->add_instruction(migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}),
                                    v_part,
                                    slk,
                                    past_v);
            auto group = add_group(
                p2,
                attn_name,
                "kv_cache_attention",
                {slk, rope, cpp_k, cpp_v},
                [=](auto* gm, const auto& inputs) {
                    auto range_lit = gm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3}});
                    auto cmask_lit = gm->add_literal(
                        migraphx::literal{s_cmask, {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1}});
                    auto scale_lit = gm->add_literal(migraphx::literal{s_half1, {0.125f}});
                    auto ninf_lit  = gm->add_literal(
                        migraphx::literal{s_half1, {-std::numeric_limits<float>::infinity()}});
                    auto slc_q = gm->add_instruction(
                        migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}),
                        inputs.at(1));
                    auto tsp_k = gm->add_instruction(
                        migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                        inputs.at(2));
                    auto gemm1   = gm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
                    auto bc_ninf = gm->add_instruction(
                        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}),
                        ninf_lit);
                    auto bc_scale = gm->add_instruction(
                        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}),
                        scale_lit);
                    auto scaled   = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_scale);
                    auto bc_cmask = gm->add_instruction(
                        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}),
                        cmask_lit);
                    auto causal =
                        gm->add_instruction(migraphx::make_op("where"), bc_cmask, bc_ninf, scaled);
                    auto unsq_slk = gm->add_instruction(
                        migraphx::make_op("unsqueeze", {{"axes", {2}}}), inputs.at(0));
                    auto bc_slk = gm->add_instruction(
                        migraphx::make_op("broadcast", {{"out_lens", {1, 1, 1, 4}}}), unsq_slk);
                    auto grtr =
                        gm->add_instruction(migraphx::make_op("greater"), range_lit, bc_slk);
                    auto conv_grtr = gm->add_instruction(
                        migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                        grtr);
                    auto bc_grtr = gm->add_instruction(
                        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}),
                        conv_grtr);
                    auto mask =
                        gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, causal);
                    auto conv_mask = gm->add_instruction(
                        migraphx::make_op("convert",
                                          {{"target_type", migraphx::shape::float_type}}),
                        mask);
                    auto rdc_max = gm->add_instruction(
                        migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
                    auto bc_rm = gm->add_instruction(
                        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_max);
                    auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                    auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                    auto rdc_sum =
                        gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                    auto bc_rs = gm->add_instruction(
                        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_sum);
                    auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                    auto conv_sm = gm->add_instruction(
                        migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                        div);
                    auto gemm2 =
                        gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(3));
                    auto tsp_out = gm->add_instruction(
                        migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                    auto rsp_out = gm->add_instruction(
                        migraphx::make_op("reshape", {{"dims", {1, 3, 4}}}), tsp_out);
                    return std::vector<migraphx::instruction_ref>{rsp_out};
                });
            return std::make_tuple(group, cpp_k, cpp_v);
        };

        auto [out0, cpp_k0, cpp_v0] = build_layer_expected(qkv0, past_k0, past_v0, "main:attn0");
        auto [out1, cpp_k1, cpp_v1] = build_layer_expected(qkv1, past_k1, past_v1, "main:attn1");
        mm->add_return({out0, cpp_k0, cpp_v0, out1, cpp_k1, cpp_v1});
    }
    EXPECT(p1.sort() == p2.sort());
}

// The attention output epilogue can be re-simplified by the reduce rewrite of
// the projection dot into unsqueeze+transpose+reshape; the match anchors on
// the second gemm and captures whatever view chain follows it
TEST_CASE(kv_cache_attention_unsqueezed_output)
{
    migraphx::shape s_half1{migraphx::shape::half_type, {1}};
    migraphx::shape s_range{migraphx::shape::int32_type, {1, 1, 1, 4}};
    migraphx::shape s_cmask{migraphx::shape::bool_type, {3, 4}};
    migraphx::shape s_slk{migraphx::shape::int32_type, {1, 1}};
    migraphx::shape s_past{migraphx::shape::half_type, {1, 2, 4, 2}};
    migraphx::shape s_q{migraphx::shape::half_type, {1, 2, 3, 2}};
    migraphx::shape s_kv{migraphx::shape::half_type, {1, 2, 1, 2}};

    migraphx::program p1;
    {
        auto* mm       = p1.get_main_module();
        auto range_lit = mm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3}});
        auto cmask_lit =
            mm->add_literal(migraphx::literal{s_cmask, {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1}});
        auto scale_lit = mm->add_literal(migraphx::literal{s_half1, {0.125f}});
        auto ninf_lit =
            mm->add_literal(migraphx::literal{s_half1, {-std::numeric_limits<float>::infinity()}});
        auto slk    = mm->add_parameter("seqlens_k", s_slk);
        auto past_v = mm->add_parameter("past_value", s_past);
        auto past_k = mm->add_parameter("past_key", s_past);
        auto q      = mm->add_parameter("q", s_q);
        auto k      = mm->add_parameter("k", s_kv);
        auto v      = mm->add_parameter("v", s_kv);

        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), scale_lit);
        auto bc_cmask = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), cmask_lit);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), ninf_lit);
        auto unsq_slk = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), slk);
        auto bc_slk   = mm->add_instruction(
            migraphx::make_op("broadcast", {{"out_lens", {1, 1, 1, 4}}}), unsq_slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), range_lit, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), conv_grtr);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), k, slk, past_k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v, slk, past_v);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1     = mm->add_instruction(migraphx::make_op("dot"), q, tsp_k);
        auto scaled    = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_scale);
        auto causal    = mm->add_instruction(migraphx::make_op("where"), bc_cmask, bc_ninf, scaled);
        auto mask      = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, causal);
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto rdc_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2    = mm->add_instruction(migraphx::make_op("dot"), conv_sm, cpp_v);
        auto unsq_out = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), gemm2);
        auto tsp_out  = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1, 4}}}), unsq_out);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm    = p2.get_main_module();
        auto slk    = mm->add_parameter("seqlens_k", s_slk);
        auto past_v = mm->add_parameter("past_value", s_past);
        auto past_k = mm->add_parameter("past_key", s_past);
        auto q      = mm->add_parameter("q", s_q);
        auto k      = mm->add_parameter("k", s_kv);
        auto v      = mm->add_parameter("v", s_kv);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), k, slk, past_k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v, slk, past_v);
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {slk, cpp_k, q, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto range_lit = gm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3}});
                auto cmask_lit = gm->add_literal(
                    migraphx::literal{s_cmask, {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1}});
                auto scale_lit = gm->add_literal(migraphx::literal{s_half1, {0.125f}});
                auto ninf_lit  = gm->add_literal(
                    migraphx::literal{s_half1, {-std::numeric_limits<float>::infinity()}});
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(1));
                auto gemm1   = gm->add_instruction(migraphx::make_op("dot"), inputs.at(2), tsp_k);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), ninf_lit);
                auto bc_scale = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), scale_lit);
                auto scaled   = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_scale);
                auto bc_cmask = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), cmask_lit);
                auto causal =
                    gm->add_instruction(migraphx::make_op("where"), bc_cmask, bc_ninf, scaled);
                auto unsq_slk = gm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}),
                                                    inputs.at(0));
                auto bc_slk   = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"out_lens", {1, 1, 1, 4}}}), unsq_slk);
                auto grtr = gm->add_instruction(migraphx::make_op("greater"), range_lit, bc_slk);
                auto conv_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), conv_grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, causal);
                auto conv_mask = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    mask);
                auto rdc_max = gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}),
                                                   conv_mask);
                auto bc_rm   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_sum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto conv_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(3));
                auto unsq_out =
                    gm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), gemm2);
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1, 4}}}), unsq_out);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 3, 1, 4}}}), tsp_out);
                return std::vector<migraphx::instruction_ref>{rsp_out};
            });
        mm->add_return({group, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(kv_flash_decoding_unsupported_seqlens_broadcast)
{
    migraphx::shape s_half1{migraphx::shape::half_type, {1}};
    migraphx::shape s_range{migraphx::shape::int32_type, {1, 1, 1, 4}};
    migraphx::shape s_cmask{migraphx::shape::bool_type, {3, 4}};
    migraphx::shape s_slk{migraphx::shape::int32_type, {1, 1}};
    migraphx::shape s_past{migraphx::shape::half_type, {1, 2, 4, 2}};
    migraphx::shape s_q{migraphx::shape::half_type, {1, 2, 3, 2}};
    migraphx::shape s_kv{migraphx::shape::half_type, {1, 2, 1, 2}};

    migraphx::program p;
    {
        auto* mm       = p.get_main_module();
        auto range_lit = mm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3}});
        auto cmask_lit =
            mm->add_literal(migraphx::literal{s_cmask, {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1}});
        auto scale_lit = mm->add_literal(migraphx::literal{s_half1, {0.125f}});
        auto ninf_lit =
            mm->add_literal(migraphx::literal{s_half1, {-std::numeric_limits<float>::infinity()}});
        auto slk    = mm->add_parameter("seqlens_k", s_slk);
        auto past_v = mm->add_parameter("past_value", s_past);
        auto past_k = mm->add_parameter("past_key", s_past);
        auto q      = mm->add_parameter("q", s_q);
        auto k      = mm->add_parameter("k", s_kv);
        auto v      = mm->add_parameter("v", s_kv);

        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), scale_lit);
        auto bc_cmask = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), cmask_lit);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), ninf_lit);
        auto unsq_slk = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), slk);
        auto bc_slk   = mm->add_instruction(
            migraphx::make_op("broadcast", {{"out_lens", {1, 1, 1, 4}}}), unsq_slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), range_lit, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), conv_grtr);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), k, slk, past_k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v, slk, past_v);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1     = mm->add_instruction(migraphx::make_op("dot"), q, tsp_k);
        auto scaled    = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_scale);
        auto causal    = mm->add_instruction(migraphx::make_op("where"), bc_cmask, bc_ninf, scaled);
        auto mask      = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, causal);
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto rdc_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2    = mm->add_instruction(migraphx::make_op("dot"), conv_sm, cpp_v);
        auto unsq_out = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), gemm2);
        auto tsp_out  = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1, 4}}}), unsq_out);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }

    run_pass(p,
             {.attn_enabled              = true,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = 2,
              .flash_decoding_threshold  = 1});

    const auto* mod                  = p.get_main_module();
    const bool has_kv_flash_decoding = std::any_of(mod->begin(), mod->end(), [](const auto& ins) {
        if(ins.name() != "group")
            return false;
        const auto& module_inputs = ins.module_inputs();
        return not module_inputs.empty() and
               module_inputs.front()->name().find("flash_decoding") != std::string::npos;
    });
    EXPECT(not has_kv_flash_decoding);
}

// Head size == cache length, so the sequence axis can't be found by size alone. The
// split rebuilds the views from the cache parameter instead, so it still finds the
// sequence axis and splits the grouped-query cache into 2 chunks of 2.
TEST_CASE(kv_flash_decoding_ambiguous_cache_axis)
{
    migraphx::shape s_half{migraphx::shape::half_type, {1}};
    migraphx::shape s_range{migraphx::shape::int32_type, {4}};
    migraphx::shape s_sl{migraphx::shape::int32_type, {1}};
    migraphx::shape s_rope{migraphx::shape::half_type, {1, 6, 1, 4}};
    migraphx::shape s_cur_v{migraphx::shape::half_type, {1, 2, 1, 4}};
    migraphx::shape s_cache{migraphx::shape::half_type, {1, 2, 4, 4}};

    migraphx::program p;
    {
        auto* mm = p.get_main_module();
        auto ninf =
            mm->add_literal(migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
        auto scale = mm->add_literal(migraphx::literal{s_half, {0.5}});
        auto range = mm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3}});
        auto sl    = mm->add_parameter("sl", s_sl);
        auto rope  = mm->add_parameter("rope", s_rope);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur_v);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_v, sl, past_v);
        auto slc_q = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), rope);
        auto unsq_v = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), cpp_v);
        auto bc_v   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 4, 4}}}), unsq_v);
        auto rsp_v =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 4, 4}}}), bc_v);
        auto unsq_k = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), cpp_k);
        auto tsp_k  = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}), unsq_k);
        auto bc_k = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 4, 4}}}), tsp_k);
        auto rsp_k =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 4, 4}}}), bc_k);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), slc_q, rsp_k);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 4}}}), ninf);
        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 4}}}), scale);
        auto cvt_scores = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), gemm1);
        auto cvt_scale = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_scale);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
        auto bc_sl =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4}}}), sl);
        auto grtr     = mm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
        auto cvt_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 4}}}), cvt_grtr);
        auto cvt_ninf = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_ninf);
        auto mask    = mm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
        auto rdc_max = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mask);
        auto bc_rm   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 4}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 4}}}), rdc_sum);
        auto div    = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto cvt_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), cvt_sm, rsp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 16}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p,
             {.attn_enabled              = true,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = 2,
              .flash_decoding_threshold  = 1});

    const auto* mod  = p.get_main_module();
    const auto group = std::find_if(mod->begin(), mod->end(), [](const auto& ins) {
        return ins.name() == "group" and not ins.module_inputs().empty() and
               ins.module_inputs().front()->name().find("flash_decoding") != std::string::npos;
    });
    EXPECT(group != mod->end());
    if(group == mod->end())
        return;
    EXPECT(group->get_shape().sub_shapes().front().lens() ==
           std::vector<std::size_t>{1, 4, 2, 1, 4});
}

TEST_CASE(gemm_multi_use_pw_softmax_gemm)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 4, 16, 8}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 4, 8, 16}};
    migraphx::shape s3{migraphx::shape::float_type, {2, 4, 16, 16}};
    migraphx::shape s_mask{migraphx::shape::int64_type, {2, 16}};
    auto s1_elements = s1.elements();

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto mask = mm->add_parameter("mask", s_mask);
        auto x    = mm->add_parameter("x", s1);

        std::vector<float> c1_vec(s1_elements, 0.125);
        std::vector<float> c2_vec(s1_elements, 10);
        auto c1       = mm->add_literal(migraphx::literal(s2, c1_vec));
        auto c2       = mm->add_literal(migraphx::literal(s1, c2_vec));
        auto ten      = mm->add_literal(migraphx::literal(10.0f));
        auto zero     = mm->add_literal(migraphx::literal(0.0f));
        auto zero_int = mm->add_literal(migraphx::literal(0));
        auto scale    = mm->add_literal(migraphx::literal(0.25f));

        mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), mask);
        mask     = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1, 2}}}), mask);
        zero_int = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", mask->get_shape().lens()}}),
            zero_int);
        auto eq = mm->add_instruction(migraphx::make_op("equal"), mask, zero_int);
        eq      = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), eq);

        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), x, c1);

        eq =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}), eq);
        ten  = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}),
                                   ten);
        zero = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}),
                                   zero);
        auto where = mm->add_instruction(migraphx::make_op("where"), eq, ten, zero);
        scale = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}),
                                    scale);
        auto add = mm->add_instruction(migraphx::make_op("add"), gemm1, where);
        auto mul = mm->add_instruction(migraphx::make_op("mul"), add, scale);

        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mul);
        rmax      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", mul->get_shape().lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), mul, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", mul->get_shape().lens()}}), rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, c2);
        mm->add_return({gemm2, zero, eq, scale});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto mask = mm->add_parameter("mask", s_mask);
        auto x    = mm->add_parameter("x", s1);

        std::vector<float> c1_vec(s1_elements, 0.125);
        std::vector<float> c2_vec(s1_elements, 10);
        auto c1       = mm->add_literal(migraphx::literal(s2, c1_vec));
        auto c2       = mm->add_literal(migraphx::literal(s1, c2_vec));
        auto ten      = mm->add_literal(migraphx::literal(10.0f));
        auto zero     = mm->add_literal(migraphx::literal(0.0f));
        auto zero_int = mm->add_literal(migraphx::literal(0));
        auto scale    = mm->add_literal(migraphx::literal(0.25f));

        mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), mask);
        mask     = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1, 2}}}), mask);
        zero_int = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", mask->get_shape().lens()}}),
            zero_int);
        auto eq = mm->add_instruction(migraphx::make_op("equal"), mask, zero_int);
        eq      = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), eq);

        eq =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}), eq);
        ten  = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}),
                                   ten);
        zero = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}),
                                   zero);
        auto where = mm->add_instruction(migraphx::make_op("where"), eq, ten, zero);
        scale = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}),
                                    scale);

        auto group = add_group(
            p2, "main:attn0", "attention", {x, c1, where, c2}, [=](auto* gm, const auto& inputs) {
                auto gemm1  = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto add    = gm->add_instruction(migraphx::make_op("add"), gemm1, inputs[2]);
                auto sc_lit = gm->add_literal(migraphx::literal(0.25f));
                auto sc_bc  = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}), sc_lit);
                auto mul = gm->add_instruction(migraphx::make_op("mul"), add, sc_bc);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mul);
                rmax = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), mul, rmax);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                rsum = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[3]);
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group, zero, eq, scale});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(gemm_pw_softmax_lse_gemm)
{
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 256, 256}};
    migraphx::shape s2{migraphx::shape::bool_type, {1, 12, 256, 256}};
    migraphx::shape s3{migraphx::shape::half_type, {1, 12, 256, 1}};
    auto s1_elements = s1.elements();
    auto s3_elements = s3.elements();

    migraphx::program p1;
    {
        auto* mm    = p1.get_main_module();
        auto a      = mm->add_parameter("1", s1);
        auto b      = mm->add_parameter("2", s1);
        auto b1     = mm->add_parameter("3", s1);
        auto select = mm->add_parameter("4", s2);
        std::vector<float> eights(s1_elements, 0.125);
        std::vector<float> tens(s1_elements, 10);
        std::vector<float> log2s(s3_elements, 1.44238);
        auto eight = mm->add_literal(migraphx::literal{s1, eights});
        auto ten   = mm->add_literal(migraphx::literal{s1, tens});
        auto log2  = mm->add_literal(migraphx::literal{s3, log2s});
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto mul     = mm->add_instruction(migraphx::make_op("mul"), gemm1, eight);
        auto where   = mm->add_instruction(migraphx::make_op("where"), select, mul, ten);
        auto rmax    = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), where);
        auto rmax_mb = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), where, rmax_mb);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto log  = mm->add_instruction(migraphx::make_op("log"), rsum);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rsum);
        auto div        = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto adjust_lse = mm->add_instruction(migraphx::make_op("add"), log, rmax);
        auto log2se     = mm->add_instruction(migraphx::make_op("mul"), adjust_lse, log2);

        auto convert = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), log2se);
        auto lse = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {3}}}), convert);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2, lse});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm    = p2.get_main_module();
        auto a      = mm->add_parameter("1", s1);
        auto b      = mm->add_parameter("2", s1);
        auto b1     = mm->add_parameter("3", s1);
        auto select = mm->add_parameter("4", s2);
        std::vector<float> eights(s1_elements, 0.125);
        std::vector<float> tens(s1_elements, 10);
        std::vector<float> log2s(s3_elements, 1.44238);
        auto eight = mm->add_literal(migraphx::literal{s1, eights});
        auto ten   = mm->add_literal(migraphx::literal{s1, tens});
        auto log2  = mm->add_literal(migraphx::literal{s3, log2s});
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);

        auto group = add_group(
            p2,
            "main:attn0",
            "attention",
            {a, b, eight, select, ten, b1},
            [=](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto mul   = gm->add_instruction(migraphx::make_op("mul"), gemm1, inputs[2]);
                auto where =
                    gm->add_instruction(migraphx::make_op("where"), inputs[3], mul, inputs[4]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), where);
                auto rmax_mb = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), where, rmax_mb);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto rsum_mb = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_mb);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[5]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), log, rmax);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });

        auto adjust_lse =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto log2se = mm->add_instruction(migraphx::make_op("mul"), adjust_lse, log2);

        auto convert = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), log2se);
        auto lse = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {3}}}), convert);
        auto gemm2 =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);

        mm->add_return({gemm2, lse});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(gemm_softmax_gemm_flash_decoding)
{
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 256, 256}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("1", s1);
        auto b   = mm->add_parameter("2", s1);
        auto b1  = mm->add_parameter("3", s1);
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    run_pass(
        p1, {.attn_enabled = true, .flash_decoding_enabled = true, .flash_decoding_num_splits = 2});
    migraphx::program p2;
    {
        auto* mm         = p2.get_main_module();
        auto a           = mm->add_parameter("1", s1);
        auto b           = mm->add_parameter("2", s1);
        auto b1          = mm->add_parameter("3", s1);
        auto a_unsqueeze = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), a);
        auto a_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 2, 256, 256}}}), a_unsqueeze);
        auto b_transpose =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        // K: [1, 12, 256, 256] -> [1, 12, 256, 2, 128] -> [1, 12, 2, 256, 128]
        auto b_reshape_intermediate = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 12, 256, 2, 128}}}), b_transpose);
        auto b_reshape =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2, 4}}}),
                                b_reshape_intermediate);
        auto b1_transpose = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b1);
        auto b1_reshape = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 12, 2, 128, 256}}}), b1_transpose);
        auto group = add_group(
            p2,
            "main:attn0_flash_decoding",
            "attention",
            {a_broadcast, b_reshape, b1_reshape},
            {"x0", "x1", "x2"},
            [=](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), gemm1);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 2, 256, 128}}}),
                    rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), gemm1, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {4}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 2, 256, 128}}}),
                    rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto k2_rmax   = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), lse);
        auto k2_broad1 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 2, 256, 1}}}), k2_rmax);
        auto k2_sub    = mm->add_instruction(migraphx::make_op("sub"), lse, k2_broad1);
        auto k2_exp    = mm->add_instruction(migraphx::make_op("exp"), k2_sub);
        auto k2_broad3 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 2, 256, 256}}}), k2_exp);
        auto k2_convert = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), k2_broad3);
        auto k2_mul = mm->add_instruction(migraphx::make_op("mul"), o_p, k2_convert);
        auto k2_rsum1 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_mul);
        auto k2_rsum2 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_convert);
        auto k2_div = mm->add_instruction(migraphx::make_op("div"), k2_rsum1, k2_rsum2);
        auto k2_squeeze =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), k2_div);
        mm->add_return({k2_squeeze});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(flash_decoding_3d_with_attention_literal)
{
    // Models BERT-like attention where find_attention fuses evaluable constants
    // (e.g. 1/sqrt(d) scale) into the attention submodule as @literal.
    migraphx::shape s_3d{migraphx::shape::half_type, {1, 256, 256}};
    migraphx::shape s_scalar{migraphx::shape::half_type, {1}};
    const std::size_t num_splits = 2;

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto q   = mm->add_parameter("q", s_3d);
        auto k   = mm->add_parameter("k", s_3d);
        auto v   = mm->add_parameter("v", s_3d);
        k = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), k);
        v = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), v);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), q, k);

        auto scale    = mm->add_literal(migraphx::literal{s_scalar, {0.125f}});
        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s_3d.lens()}}), scale);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_scale);

        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), scaled);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s_3d.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), scaled, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s_3d.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, v);
        mm->add_return({gemm2});
    }
    run_pass(p1,
             {.attn_enabled              = true,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = num_splits});

    // The scale {1} does not vary along N, so it stays as-is and its multibroadcast is
    // retargeted at the split score shape.
    migraphx::program p2;
    {
        auto* mm      = p2.get_main_module();
        auto q        = mm->add_parameter("q", s_3d);
        auto k        = mm->add_parameter("k", s_3d);
        auto v        = mm->add_parameter("v", s_3d);
        size_t g_axis = 1;

        const std::vector<size_t> q_split = {1, num_splits, 256, 256};
        const std::vector<size_t> k_split = {1, num_splits, 256, 128};
        const std::vector<size_t> v_split = {1, num_splits, 128, 256};
        const std::vector<size_t> o_split = {1, num_splits, 256, 256};
        const std::vector<size_t> lse_len = {1, num_splits, 256, 1};

        auto kt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), k);
        auto vt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), v);

        auto q_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), q);
        auto q_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_split}}), q_unsqueeze);

        // K: [1, 256, 256] -> [1, 256, G, 128] -> [1, G, 256, 128]
        auto k_reshape = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 256, num_splits, 128}}}), kt);
        auto k_split_ins = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), k_reshape);

        auto v_reshape = mm->add_instruction(migraphx::make_op("reshape", {{"dims", v_split}}), vt);

        auto group = add_group(
            p2,
            "main:attn0_flash_decoding",
            "attention",
            {q_broadcast, k_split_ins, v_reshape},
            {"x0", "x1", "x2"},
            [&](auto* gm, const auto& inputs) {
                auto scale    = gm->add_literal(migraphx::literal{s_scalar, {0.125f}});
                auto bc_scale = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), scale);
                auto gemm1  = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_scale);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), scaled);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), scaled, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);

        // Kernel 2
        auto lse_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto lse_max_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", lse_len}}), lse_max);
        auto lse_sub       = mm->add_instruction(migraphx::make_op("sub"), lse, lse_max_broad);
        auto lse_exp       = mm->add_instruction(migraphx::make_op("exp"), lse_sub);
        auto lse_exp_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", o_split}}), lse_exp);
        auto weights = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
            lse_exp_broad);
        auto weighted_o = mm->add_instruction(migraphx::make_op("mul"), o_p, weights);
        auto numerator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weighted_o);
        auto denominator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weights);
        auto final_o = mm->add_instruction(migraphx::make_op("div"), numerator, denominator);
        auto squeezed =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), final_o);
        mm->add_return({squeezed});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(flash_decoding_3d_with_range_literal)
{
    // An inlined range literal whose last axis is N is rewritten by split_literal.
    // {4, 4} -> {2, 4, 2}: group g reads columns [g * (N/G), (g + 1) * (N/G)).
    migraphx::shape s_3d{migraphx::shape::half_type, {1, 4, 4}};
    migraphx::shape s_iota{migraphx::shape::half_type, {4, 4}};
    const std::size_t num_splits = 2;
    std::vector<float> iota_vec(s_iota.elements());
    std::iota(iota_vec.begin(), iota_vec.end(), 0.0f);
    const std::vector<float> split_iota = {0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto q    = mm->add_parameter("q", s_3d);
        auto k    = mm->add_parameter("k", s_3d);
        auto v    = mm->add_parameter("v", s_3d);
        auto iota = mm->add_literal(migraphx::literal{s_iota, iota_vec});
        k = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), k);
        v = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), v);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), q, k);
        auto iota_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s_3d.lens()}}), iota);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, iota_bc);
        auto rmax   = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), scaled);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s_3d.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), scaled, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s_3d.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, v);
        mm->add_return({gemm2});
    }
    run_pass(p1,
             {.attn_enabled              = true,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = num_splits});

    migraphx::program p2;
    {
        auto* mm                          = p2.get_main_module();
        auto q                            = mm->add_parameter("q", s_3d);
        auto k                            = mm->add_parameter("k", s_3d);
        auto v                            = mm->add_parameter("v", s_3d);
        size_t g_axis                     = 1;
        const std::vector<size_t> q_split = {1, num_splits, 4, 4};
        const std::vector<size_t> k_split = {1, num_splits, 4, 2};
        const std::vector<size_t> v_split = {1, num_splits, 2, 4};
        const std::vector<size_t> lse_len = {1, num_splits, 4, 1};

        auto kt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), k);
        auto vt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), v);
        auto q_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), q);
        auto q_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_split}}), q_unsqueeze);
        auto k_reshape = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 4, num_splits, 2}}}), kt);
        auto k_split_ins = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), k_reshape);
        auto v_reshape = mm->add_instruction(migraphx::make_op("reshape", {{"dims", v_split}}), vt);

        auto group = add_group(
            p2,
            "main:attn0_flash_decoding",
            "attention",
            {q_broadcast, k_split_ins, v_reshape},
            {"x0", "x1", "x2"},
            [&](auto* gm, const auto& inputs) {
                auto iota    = gm->add_literal(migraphx::literal{
                    migraphx::shape{migraphx::shape::half_type, {num_splits, 4, 2}}, split_iota});
                auto iota_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), iota);
                auto gemm1  = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, iota_bc);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), scaled);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), scaled, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto lse_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto lse_max_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", lse_len}}), lse_max);
        auto lse_sub       = mm->add_instruction(migraphx::make_op("sub"), lse, lse_max_broad);
        auto lse_exp       = mm->add_instruction(migraphx::make_op("exp"), lse_sub);
        auto lse_exp_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_split}}), lse_exp);
        auto weights = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
            lse_exp_broad);
        auto weighted_o = mm->add_instruction(migraphx::make_op("mul"), o_p, weights);
        auto numerator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weighted_o);
        auto denominator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weights);
        auto final_o = mm->add_instruction(migraphx::make_op("div"), numerator, denominator);
        auto squeezed =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), final_o);
        mm->add_return({squeezed});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(flash_decoding_4d_with_broadcastable_mask_literal)
{
    // Broadcastable mask literal {1,1,M,N} is multibroadcast to score shape, then consumed
    // in where. find_attention only inlines scalar and iota literals, so this one stays in the
    // main module and reaches the submodule as a parameter.
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 384, 384}};
    migraphx::shape s_mask{migraphx::shape::bool_type, {1, 1, 384, 384}};
    const std::size_t num_splits = 2;

    std::vector<uint8_t> mask_data(s_mask.elements(), 1);

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto q    = mm->add_parameter("q", s1);
        auto k    = mm->add_parameter("k", s1);
        auto v    = mm->add_parameter("v", s1);
        auto mask = mm->add_literal(migraphx::literal{s_mask, mask_data});
        auto ninf = mm->add_literal(-std::numeric_limits<float>::infinity());
        auto ninf_h =
            mm->add_instruction(migraphx::make_op("convert", {{"target_type", s1.type()}}), ninf);
        k = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), k);
        v = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), v);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), q, k);
        auto mask_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), mask);
        auto ninf_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), ninf_h);
        auto masked = mm->add_instruction(migraphx::make_op("where"), mask_bc, gemm1, ninf_bc);
        auto rmax   = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), masked);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), masked, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, v);
        mm->add_return({gemm2});
    }
    run_pass(p1,
             {.attn_enabled              = true,
              .attn_max_head_dim         = 384,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = num_splits});

    // The mask parameter cannot multibroadcast to the split score shape, so rebuild broadcasts
    // to the original score shape and splits that with a reshape and transpose.
    migraphx::program p2;
    {
        auto* mm      = p2.get_main_module();
        auto q        = mm->add_parameter("q", s1);
        auto k        = mm->add_parameter("k", s1);
        auto v        = mm->add_parameter("v", s1);
        auto mask     = mm->add_literal(migraphx::literal{s_mask, mask_data});
        size_t g_axis = 2;

        const std::vector<size_t> q_split = {1, 12, num_splits, 384, 384};
        const std::vector<size_t> k_split = {1, 12, num_splits, 384, 192};
        const std::vector<size_t> v_split = {1, 12, num_splits, 192, 384};
        const std::vector<size_t> o_split = {1, 12, num_splits, 384, 384};
        const std::vector<size_t> lse_len = {1, 12, num_splits, 384, 1};

        auto kt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), k);
        auto vt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), v);

        auto q_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), q);
        auto q_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_split}}), q_unsqueeze);

        // K: [1, 12, 384, 384] -> [1, 12, 384, G, 192] -> [1, 12, G, 384, 192]
        auto k_reshape = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 12, 384, num_splits, 192}}}), kt);
        auto k_split_ins = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2, 4}}}), k_reshape);

        auto v_reshape = mm->add_instruction(migraphx::make_op("reshape", {{"dims", v_split}}), vt);

        auto group = add_group(
            p2,
            "main:attn0_flash_decoding",
            "attention",
            {mask, q_broadcast, k_split_ins, v_reshape},
            {"x0", "x1", "x2", "x3"},
            [&](auto* gm, const auto& inputs) {
                auto mask_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), inputs[0]);
                auto mask_reshape = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 12, 384, num_splits, 192}}}),
                    mask_bc);
                auto mask_split = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2, 4}}}),
                    mask_reshape);
                auto ninf   = gm->add_literal(-std::numeric_limits<float>::infinity());
                auto ninf_h = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", s1.type()}}), ninf);
                auto ninf_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), ninf_h);
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[1], inputs[2]);
                auto masked =
                    gm->add_instruction(migraphx::make_op("where"), mask_split, gemm1, ninf_bc);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), masked);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), masked, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {4}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[3]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);

        // Kernel 2
        auto lse_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto lse_max_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", lse_len}}), lse_max);
        auto lse_sub       = mm->add_instruction(migraphx::make_op("sub"), lse, lse_max_broad);
        auto lse_exp       = mm->add_instruction(migraphx::make_op("exp"), lse_sub);
        auto lse_exp_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", o_split}}), lse_exp);
        auto weights = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
            lse_exp_broad);
        auto weighted_o = mm->add_instruction(migraphx::make_op("mul"), o_p, weights);
        auto numerator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weighted_o);
        auto denominator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weights);
        auto final_o = mm->add_instruction(migraphx::make_op("div"), numerator, denominator);
        auto squeezed =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), final_o);
        mm->add_return({squeezed});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(flash_decoding_4d_with_broadcastable_mask_param)
{
    // Mask @param {1,1,M,N} lives in the attention submodule. It cannot multibroadcast directly to
    // the split score shape; rebuild broadcasts to the original score shape, then splits that
    // with a reshape and transpose.
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 256, 256}};
    migraphx::shape s_mask{migraphx::shape::bool_type, {1, 1, 256, 256}};
    const std::size_t num_splits = 2;

    migraphx::program p;
    {
        auto* mm  = p.get_main_module();
        auto q    = mm->add_parameter("q", s1);
        auto k    = mm->add_parameter("k", s1);
        auto v    = mm->add_parameter("v", s1);
        auto mask = mm->add_parameter("mask", s_mask);
        k = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), k);
        v = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), v);

        auto group = add_group(
            p,
            "attn0",
            "attention",
            {q, k, v, mask},
            {"x0", "x1", "x2", "x3"},
            [&](auto* gm, const auto& inputs) {
                auto ninf   = gm->add_literal(-std::numeric_limits<float>::infinity());
                auto ninf_h = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", s1.type()}}), ninf);
                auto gemm1   = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto mask_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), inputs[3]);
                auto ninf_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), ninf_h);
                auto masked =
                    gm->add_instruction(migraphx::make_op("where"), mask_bc, gemm1, ninf_bc);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), masked);
                rmax = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), masked, rmax);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                rsum = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group});
    }
    run_pass(p,
             {.attn_enabled              = false,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = num_splits});

    // The mask @param keeps its original shape and is broadcast to the score shape inside the
    // submodule, then split there: multibroadcast {1,12,M,N} -> reshape {1,12,M,G,N/G}
    // -> transpose {1,12,G,M,N/G}.
    migraphx::program p2;
    {
        auto* mm      = p2.get_main_module();
        auto q        = mm->add_parameter("q", s1);
        auto k        = mm->add_parameter("k", s1);
        auto v        = mm->add_parameter("v", s1);
        auto mask     = mm->add_parameter("mask", s_mask);
        size_t g_axis = 2;

        const std::vector<size_t> q_split    = {1, 12, num_splits, 256, 256};
        const std::vector<size_t> k_split    = {1, 12, num_splits, 256, 128};
        const std::vector<size_t> v_split    = {1, 12, num_splits, 128, 256};
        const std::vector<size_t> o_split    = {1, 12, num_splits, 256, 256};
        const std::vector<size_t> lse_len    = {1, 12, num_splits, 256, 1};
        const std::vector<size_t> mask_recut = {1, 12, 256, num_splits, 128};

        auto kt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), k);
        auto vt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), v);

        auto q_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), q);
        auto q_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_split}}), q_unsqueeze);

        auto k_reshape = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 12, 256, num_splits, 128}}}), kt);
        auto k_split_ins = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2, 4}}}), k_reshape);

        auto v_reshape = mm->add_instruction(migraphx::make_op("reshape", {{"dims", v_split}}), vt);

        auto group = add_group(
            p2,
            "attn0_flash_decoding",
            "attention",
            {q_broadcast, k_split_ins, v_reshape, mask},
            {"x0", "x1", "x2", "x3"},
            [&](auto* gm, const auto& inputs) {
                auto ninf   = gm->add_literal(-std::numeric_limits<float>::infinity());
                auto ninf_h = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", s1.type()}}), ninf);
                auto mask_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), inputs[3]);
                auto mask_reshape = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", mask_recut}}), mask_bc);
                auto mask_split = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2, 4}}}),
                    mask_reshape);
                auto ninf_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), ninf_h);
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto masked =
                    gm->add_instruction(migraphx::make_op("where"), mask_split, gemm1, ninf_bc);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), masked);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), masked, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {4}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", k_split}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);

        // Kernel 2
        auto lse_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto lse_max_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", lse_len}}), lse_max);
        auto lse_sub       = mm->add_instruction(migraphx::make_op("sub"), lse, lse_max_broad);
        auto lse_exp       = mm->add_instruction(migraphx::make_op("exp"), lse_sub);
        auto lse_exp_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", o_split}}), lse_exp);
        auto weights = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
            lse_exp_broad);
        auto weighted_o = mm->add_instruction(migraphx::make_op("mul"), o_p, weights);
        auto numerator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weighted_o);
        auto denominator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weights);
        auto final_o = mm->add_instruction(migraphx::make_op("div"), numerator, denominator);
        auto squeezed =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), final_o);
        mm->add_return({squeezed});
    }
    EXPECT(p.sort() == p2.sort());
}

TEST_CASE(flash_decoding_4d_with_query_key_mask)
{
    // Mask {M,N} broadcasts to scores {1,H,M,N} but not to the split scores. The sequence
    // split has to move the new group axis ahead of the existing query axis: {M,N} ->
    // {M,G,N/G} -> {G,M,N/G}. Unsqueezing instead yields {M,G,1,N/G}, which cannot broadcast.
    migraphx::shape s_q{migraphx::shape::half_type, {1, 2, 3, 4}};
    migraphx::shape s_k{migraphx::shape::half_type, {1, 2, 4, 8}};
    migraphx::shape s_v{migraphx::shape::half_type, {1, 2, 8, 4}};
    migraphx::shape s_scores{migraphx::shape::half_type, {1, 2, 3, 8}};
    migraphx::shape s_mask{migraphx::shape::bool_type, {3, 8}};
    const std::size_t num_splits = 2;

    migraphx::program p;
    {
        auto* mm   = p.get_main_module();
        auto q     = mm->add_parameter("q", s_q);
        auto k     = mm->add_parameter("k", s_k);
        auto v     = mm->add_parameter("v", s_v);
        auto mask  = mm->add_parameter("mask", s_mask);
        auto group = add_group(
            p,
            "attn0",
            "attention",
            {q, k, v, mask},
            {"x0", "x1", "x2", "x3"},
            [&](auto* gm, const auto& inputs) {
                auto ninf   = gm->add_literal(-std::numeric_limits<float>::infinity());
                auto ninf_h = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", s_q.type()}}), ninf);
                auto gemm1   = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto mask_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s_scores.lens()}}),
                    inputs[3]);
                auto ninf_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s_scores.lens()}}), ninf_h);
                auto masked =
                    gm->add_instruction(migraphx::make_op("where"), mask_bc, gemm1, ninf_bc);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), masked);
                rmax = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s_scores.lens()}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), masked, rmax);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                rsum = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s_scores.lens()}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group});
    }
    run_pass(p,
             {.attn_enabled              = false,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = num_splits});

    migraphx::program p2;
    {
        auto* mm      = p2.get_main_module();
        auto q        = mm->add_parameter("q", s_q);
        auto k        = mm->add_parameter("k", s_k);
        auto v        = mm->add_parameter("v", s_v);
        auto mask     = mm->add_parameter("mask", s_mask);
        size_t g_axis = 2;

        const std::vector<size_t> q_split = {1, 2, num_splits, 3, 4};
        const std::vector<size_t> v_split = {1, 2, num_splits, 4, 4};
        const std::vector<size_t> scores  = {1, 2, num_splits, 3, 4};
        const std::vector<size_t> o_split = {1, 2, num_splits, 3, 4};
        const std::vector<size_t> lse_len = {1, 2, num_splits, 3, 1};

        auto q_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), q);
        auto q_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_split}}), q_unsqueeze);
        auto k_reshape = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 2, 4, num_splits, 4}}}), k);
        auto k_split_ins = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2, 4}}}), k_reshape);
        auto v_reshape = mm->add_instruction(migraphx::make_op("reshape", {{"dims", v_split}}), v);

        auto group = add_group(
            p2,
            "attn0_flash_decoding",
            "attention",
            {q_broadcast, k_split_ins, v_reshape, mask},
            {"x0", "x1", "x2", "x3"},
            [&](auto* gm, const auto& inputs) {
                auto ninf   = gm->add_literal(-std::numeric_limits<float>::infinity());
                auto ninf_h = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", s_q.type()}}), ninf);
                auto mask_reshape = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {3, num_splits, 4}}}), inputs[3]);
                auto mask_split = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}), mask_reshape);
                auto mask_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", scores}}), mask_split);
                auto ninf_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", scores}}), ninf_h);
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto masked =
                    gm->add_instruction(migraphx::make_op("where"), mask_bc, gemm1, ninf_bc);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), masked);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", scores}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), masked, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {4}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", scores}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto lse_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto lse_max_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", lse_len}}), lse_max);
        auto lse_sub       = mm->add_instruction(migraphx::make_op("sub"), lse, lse_max_broad);
        auto lse_exp       = mm->add_instruction(migraphx::make_op("exp"), lse_sub);
        auto lse_exp_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", o_split}}), lse_exp);
        auto weights = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
            lse_exp_broad);
        auto weighted_o = mm->add_instruction(migraphx::make_op("mul"), o_p, weights);
        auto numerator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weighted_o);
        auto denominator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weights);
        auto final_o = mm->add_instruction(migraphx::make_op("div"), numerator, denominator);
        auto squeezed =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), final_o);
        mm->add_return({squeezed});
    }
    EXPECT(p.sort() == p2.sort());
}

TEST_CASE(flash_decoding_4d_with_unary_on_softmax_broadcast)
{
    // A unary op (contiguous) between multibroadcast(reduce_max) and sub must not stop the
    // multibroadcast from being rewritten to the split score shape.
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 384, 384}};
    migraphx::shape s_qv{migraphx::shape::half_type, {1, 12, 384, 64}};
    migraphx::shape s_k{migraphx::shape::half_type, {1, 12, 64, 384}};
    const std::size_t num_splits = 2;

    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto q     = mm->add_parameter("q", s_qv);
        auto k     = mm->add_parameter("k", s_k);
        auto v     = mm->add_parameter("v", s_qv);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), q, k);

        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rmax);
        auto rmax_cont = mm->add_instruction(migraphx::make_op("contiguous"), rmax);
        auto sub       = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax_cont);
        auto exp       = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum      = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, v);
        mm->add_return({gemm2});
    }
    run_pass(p1,
             {.attn_enabled              = true,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = num_splits});

    migraphx::program p2;
    {
        auto* mm      = p2.get_main_module();
        auto q        = mm->add_parameter("q", s_qv);
        auto k        = mm->add_parameter("k", s_k);
        auto v        = mm->add_parameter("v", s_qv);
        size_t g_axis = 2;

        const std::vector<size_t> q_split = {1, 12, num_splits, 384, 64};
        const std::vector<size_t> v_split = {1, 12, num_splits, 192, 64};
        const std::vector<size_t> scores  = {1, 12, num_splits, 384, 192};
        const std::vector<size_t> o_split = {1, 12, num_splits, 384, 64};
        const std::vector<size_t> lse_len = {1, 12, num_splits, 384, 1};

        auto q_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), q);
        auto q_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_split}}), q_unsqueeze);

        // K: [1, 12, 64, 384] -> [1, 12, 64, G, 192] -> [1, 12, G, 64, 192]
        auto k_reshape = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 12, 64, num_splits, 192}}}), k);
        auto k_split_ins = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2, 4}}}), k_reshape);

        auto v_reshape = mm->add_instruction(migraphx::make_op("reshape", {{"dims", v_split}}), v);

        auto group = add_group(
            p2,
            "main:attn0_flash_decoding",
            "attention",
            {q_broadcast, k_split_ins, v_reshape},
            {"x0", "x1", "x2"},
            [&](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), gemm1);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", scores}}), rmax);
                auto rmax_cont = gm->add_instruction(migraphx::make_op("contiguous"), rmax_broad);
                auto sub       = gm->add_instruction(migraphx::make_op("sub"), gemm1, rmax_cont);
                auto exp       = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {4}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", scores}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);

        // Kernel 2
        auto lse_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto lse_max_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", lse_len}}), lse_max);
        auto lse_sub       = mm->add_instruction(migraphx::make_op("sub"), lse, lse_max_broad);
        auto lse_exp       = mm->add_instruction(migraphx::make_op("exp"), lse_sub);
        auto lse_exp_broad = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", o_split}}), lse_exp);
        auto weights = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
            lse_exp_broad);
        auto weighted_o = mm->add_instruction(migraphx::make_op("mul"), o_p, weights);
        auto numerator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weighted_o);
        auto denominator =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), weights);
        auto final_o = mm->add_instruction(migraphx::make_op("div"), numerator, denominator);
        auto squeezed =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), final_o);
        mm->add_return({squeezed});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(flash_decoding_3d)
{
    // 3D Shape: [batch, sequence_length, head_dim]
    migraphx::shape s_3d{migraphx::shape::half_type, {1, 256, 256}};
    const std::size_t num_splits = 2;

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("q", s_3d);
        auto b   = mm->add_parameter("k", s_3d);
        auto b1  = mm->add_parameter("v", s_3d);
        b  = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), gemm1);
        rmax       = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    run_pass(
        p1, {.attn_enabled = true, .flash_decoding_enabled = true, .flash_decoding_num_splits = 2});

    migraphx::program p2;
    {
        auto* mm      = p2.get_main_module();
        auto a        = mm->add_parameter("q", s_3d);
        auto b        = mm->add_parameter("k", s_3d);
        auto b1       = mm->add_parameter("v", s_3d);
        size_t g_axis = 1;

        // New shapes for flash decoding
        std::vector<size_t> q_prime_shape = {1, num_splits, 256, 256};
        std::vector<size_t> v_prime_shape = {1, num_splits, 128, 256};

        auto a_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), a);
        auto a_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_prime_shape}}), a_unsqueeze);

        auto b_transpose =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b);
        // K: [1, 256, 256] -> [1, 256, 2, 128] -> [1, 2, 256, 128]
        auto b_reshape_intermediate = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 256, 2, 128}}}), b_transpose);
        auto b_reshape =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}),
                                b_reshape_intermediate);

        auto b1_transpose =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b1);
        auto b1_reshape = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", v_prime_shape}}), b1_transpose);

        auto group = add_group(
            p2,
            "main:attn0_flash_decoding",
            "attention",
            {a_broadcast, b_reshape, b1_reshape},
            {"x0", "x1", "x2"},
            [&](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, num_splits, 256, 128}}}),
                    rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), gemm1, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, num_splits, 256, 128}}}),
                    rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);

        // Kernel 2
        auto k2_rmax =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto k2_broad1 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, num_splits, 256, 1}}}), k2_rmax);
        auto k2_sub    = mm->add_instruction(migraphx::make_op("sub"), lse, k2_broad1);
        auto k2_exp    = mm->add_instruction(migraphx::make_op("exp"), k2_sub);
        auto k2_broad3 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_prime_shape}}), k2_exp);
        auto k2_convert = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), k2_broad3);
        auto k2_mul = mm->add_instruction(migraphx::make_op("mul"), o_p, k2_convert);
        auto k2_rsum1 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), k2_mul);
        auto k2_rsum2 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), k2_convert);
        auto k2_div = mm->add_instruction(migraphx::make_op("div"), k2_rsum1, k2_rsum2);
        auto k2_squeeze =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), k2_div);
        mm->add_return({k2_squeeze});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(flash_decoding_3d_rectangular)
{
    // 3D Shape: [batch, head_dim, sequence_length]
    migraphx::shape s_3d{migraphx::shape::half_type, {1, 256, 240}};
    migraphx::shape st_3d{migraphx::shape::half_type, {1, 240, 256}};
    const std::size_t num_splits = 2;

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("q", s_3d);  // [1, 256, 240]
        auto b   = mm->add_parameter("k", s_3d);  // [1, 256, 240]
        auto b1  = mm->add_parameter("v", st_3d); // [1, 240, 256]
        a        = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}),
                                       a); // [1, 240, 256]
        auto gemm1 = mm->add_instruction(
            migraphx::make_op("dot"), a, b); // [1, 240, 256] x [1, 256, 240] = [1, 240, 240]
        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}),
                                        gemm1); // [1, 240, 1]
        rmax      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}),
            rmax);                                                              // [1, 240, 240]
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax); // [1, 240, 240]
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);         // [1, 240, 240]
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}),
                                        exp); // [1, 240, 1]
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}),
            rsum);                                                             // [1, 240, 240]
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum); // [1, 240, 240]
        auto gemm2 = mm->add_instruction(
            migraphx::make_op("dot"), div, b1); // [1, 240, 240] x [1, 240, 256] = [1, 240, 256]
        mm->add_return({gemm2});
    }
    run_pass(p1,
             {.attn_enabled              = true,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = num_splits});

    migraphx::program p2;
    {
        auto* mm      = p2.get_main_module();
        auto a        = mm->add_parameter("q", s_3d);
        auto b        = mm->add_parameter("k", s_3d);
        auto b1       = mm->add_parameter("v", st_3d);
        size_t g_axis = 1;

        // New shapes for flash decoding - 240 split into 2x120
        std::vector<size_t> q_prime_shape = {1, num_splits, 240, 256};
        std::vector<size_t> v_prime_shape = {1, num_splits, 120, 256};

        auto a_transpose =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), a);
        auto a_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), a_transpose);
        auto a_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_prime_shape}}), a_unsqueeze);

        // K: [1, 256, 240] -> [1, 256, 2, 120] -> [1, 2, 256, 120]
        auto b_reshape_intermediate =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 256, 2, 120}}}), b);
        auto b_reshape =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}),
                                b_reshape_intermediate);

        // V: [1, 240, 256] -> [1, 2, 120, 256] -> [1, 2, 120, 256]
        auto b1_reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", v_prime_shape}}), b1);

        auto group = add_group(
            p2,
            "main:attn0_flash_decoding",
            "attention",
            {a_broadcast, b_reshape, b1_reshape},
            {"x0", "x1", "x2"},
            [&](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, num_splits, 240, 120}}}),
                    rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), gemm1, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, num_splits, 240, 120}}}),
                    rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);

        // Kernel 2
        auto k2_rmax =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto k2_broad1 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, num_splits, 240, 1}}}), k2_rmax);
        auto k2_sub    = mm->add_instruction(migraphx::make_op("sub"), lse, k2_broad1);
        auto k2_exp    = mm->add_instruction(migraphx::make_op("exp"), k2_sub);
        auto k2_broad3 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_prime_shape}}), k2_exp);
        auto k2_convert = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), k2_broad3);
        auto k2_mul = mm->add_instruction(migraphx::make_op("mul"), o_p, k2_convert);
        auto k2_rsum1 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), k2_mul);
        auto k2_rsum2 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), k2_convert);
        auto k2_div = mm->add_instruction(migraphx::make_op("div"), k2_rsum1, k2_rsum2);
        auto k2_squeeze =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), k2_div);
        mm->add_return({k2_squeeze});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE_SKIP(flash_decoding_3d_padding,
               "Uneven sequence padding not yet supported in flash decoding")
{
    // 3D Shape: [batch, head_dim, sequence_length]
    migraphx::shape s_3d{migraphx::shape::half_type, {1, 256, 241}};
    migraphx::shape st_3d{migraphx::shape::half_type, {1, 241, 256}};
    const std::size_t num_splits = 2;

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("q", s_3d);  // [1, 256, 241]
        auto b   = mm->add_parameter("k", s_3d);  // [1, 256, 241]
        auto b1  = mm->add_parameter("v", st_3d); // [1, 241, 256]
        a        = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}),
                                       a); // [1, 241, 256]
        auto gemm1 = mm->add_instruction(
            migraphx::make_op("dot"), a, b); // [1, 241, 256] x [1, 256, 241] = [1, 241, 241]
        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}),
                                        gemm1); // [1, 241, 1]
        rmax      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}),
            rmax);                                                              // [1, 241, 241]
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax); // [1, 241, 241]
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);         // [1, 241, 241]
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}),
                                        exp); // [1, 241, 1]
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}),
            rsum);                                                             // [1, 241, 241]
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum); // [1, 241, 241]
        auto gemm2 = mm->add_instruction(
            migraphx::make_op("dot"), div, b1); // [1, 241, 241] x [1, 241, 256] = [1, 241, 256]
        mm->add_return({gemm2});
    }
    run_pass(p1,
             {.attn_enabled              = true,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = num_splits});

    migraphx::program p2;
    {
        auto* mm      = p2.get_main_module();
        auto a        = mm->add_parameter("q", s_3d);
        auto b        = mm->add_parameter("k", s_3d);
        auto b1       = mm->add_parameter("v", st_3d);
        size_t g_axis = 1;

        // Padding 241 -> 242, split into 2x121
        std::vector<size_t> q_prime_shape = {1, num_splits, 242, 256};
        std::vector<size_t> v_prime_shape = {1, num_splits, 121, 256};

        // Q: [1, 256, 241] -> transpose -> [1, 241, 256] -> pad -> [1, 242, 256]
        auto a_transpose =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), a);
        auto a_padded = mm->add_instruction(
            migraphx::make_op("pad", {{"pads", {0, 0, 0, 0, 1, 0}}}), a_transpose);
        auto a_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), a_padded);
        auto a_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_prime_shape}}), a_unsqueeze);

        // K: [1, 256, 241] -> pad -> [1, 256, 242] -> reshape -> [1, 256, 2, 121] -> transpose ->
        // [1, 2, 256, 121]
        auto b_padded =
            mm->add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 0, 0, 0, 1}}}), b);
        auto b_reshape_intermediate = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 256, 2, 121}}}), b_padded);
        auto b_reshape =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}),
                                b_reshape_intermediate);

        // V: [1, 241, 256] -> pad -> [1, 242, 256] -> reshape -> [1, 2, 121, 256]
        auto b1_padded =
            mm->add_instruction(migraphx::make_op("pad", {{"pads", {0, 0, 0, 0, 1, 0}}}), b1);
        auto b1_reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", v_prime_shape}}), b1_padded);

        auto group = add_group(
            p2,
            "main:attn0_flash_decoding",
            "attention",
            {a_broadcast, b_reshape, b1_reshape},
            {"x0", "x1", "x2"},
            [&](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, num_splits, 242, 121}}}),
                    rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), gemm1, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, num_splits, 242, 121}}}),
                    rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);

        // Kernel 2
        auto k2_rmax =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto k2_broad1 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, num_splits, 242, 1}}}), k2_rmax);
        auto k2_sub    = mm->add_instruction(migraphx::make_op("sub"), lse, k2_broad1);
        auto k2_exp    = mm->add_instruction(migraphx::make_op("exp"), k2_sub);
        auto k2_broad3 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_prime_shape}}), k2_exp);
        auto k2_convert = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), k2_broad3);
        auto k2_mul = mm->add_instruction(migraphx::make_op("mul"), o_p, k2_convert);
        auto k2_rsum1 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), k2_mul);
        auto k2_rsum2 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), k2_convert);
        auto k2_div = mm->add_instruction(migraphx::make_op("div"), k2_rsum1, k2_rsum2);
        auto k2_squeeze =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), k2_div);

        // Slice to remove padding: [1, 242, 256] -> [1, 241, 256]
        auto sliced = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {241}}}),
            k2_squeeze);

        mm->add_return({sliced});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(kv_cache_attention)
{
    migraphx::shape s1{migraphx::shape::half_type, {1}};
    migraphx::shape s2{migraphx::shape::int32_type, {4}};
    migraphx::shape s3{migraphx::shape::half_type, {4, 1}};
    migraphx::shape s4{migraphx::shape::int32_type, {2, 1}};
    migraphx::shape s5{migraphx::shape::half_type, {2, 2, 4, 2}};
    migraphx::shape s6{migraphx::shape::half_type, {2, 1, 12}};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto half = mm->add_literal(migraphx::literal{s1, {0.5}});
        auto ninf =
            mm->add_literal(migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
        auto range     = mm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
        auto sin_cache = mm->add_parameter("sin_cache", s3);
        auto cos_cache = mm->add_parameter("cos_cache", s3);
        auto slk       = mm->add_parameter("slk", s4);
        auto v         = mm->add_parameter("v", s5);
        auto k         = mm->add_parameter("k", s5);
        auto query     = mm->add_parameter("query", s6);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 6, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto rope  = migraphx::op::builder::add("rotary_embedding",
                                                *mm,
                                                {tsp_q, slk, cos_cache, sin_cache},
                                                {{"interleaved", false}})
                         .at(0);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto slc_v = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_v, slk, v);
        auto slc_q = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), rope);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1    = mm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
        auto bc_range = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
        auto bc_half = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
        auto bc_slk =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto unsq_grtr = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
        auto mask      = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto rdc_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), conv_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm       = p2.get_main_module();
        auto sin_cache = mm->add_parameter("sin_cache", s3);
        auto cos_cache = mm->add_parameter("cos_cache", s3);
        auto slk       = mm->add_parameter("slk", s4);
        auto v         = mm->add_parameter("v", s5);
        auto k         = mm->add_parameter("k", s5);
        auto query     = mm->add_parameter("query", s6);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 6, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto rope  = migraphx::op::builder::add("rotary_embedding",
                                                *mm,
                                                {tsp_q, slk, cos_cache, sin_cache},
                                                {{"interleaved", false}})
                         .at(0);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto slc_v = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_v, slk, v);
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {rope, cpp_k, slk, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto half = gm->add_literal(migraphx::literal{s1, {0.5}});
                auto ninf = gm->add_literal(
                    migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
                auto range = gm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
                auto slc_q = gm->add_instruction(
                    migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}),
                    inputs.at(0));
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(1));
                auto gemm1    = gm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
                auto bc_range = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
                auto bc_half = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
                auto bc_slk = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), inputs.at(2));
                auto grtr = gm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
                auto conv_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto unsq_grtr = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
                auto conv_mask = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    mask);
                auto rdc_max = gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}),
                                                   conv_mask);
                auto bc_rm   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto conv_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(3));
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
                return std::vector<migraphx::instruction_ref>{rsp_out};
            });
        mm->add_return({group, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// A non-scalar literal on the Q path (a bias) cannot be inlined into the mlir
// module, so it stays in the main module as an input of the group while the
// broadcast and add that consume it are still captured.
TEST_CASE(kv_cache_attention_bias_literal_input)
{
    migraphx::shape s1{migraphx::shape::half_type, {1}};
    migraphx::shape s2{migraphx::shape::int32_type, {4}};
    migraphx::shape s3{migraphx::shape::half_type, {4, 1}};
    migraphx::shape s4{migraphx::shape::int32_type, {2, 1}};
    migraphx::shape s5{migraphx::shape::half_type, {2, 2, 4, 2}};
    migraphx::shape s6{migraphx::shape::half_type, {2, 1, 12}};
    migraphx::shape s7{migraphx::shape::half_type, {2}};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto half = mm->add_literal(migraphx::literal{s1, {0.5}});
        auto ninf =
            mm->add_literal(migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
        auto range     = mm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
        auto bias      = mm->add_literal(migraphx::literal{s7, {0.25, 0.5}});
        auto sin_cache = mm->add_parameter("sin_cache", s3);
        auto cos_cache = mm->add_parameter("cos_cache", s3);
        auto slk       = mm->add_parameter("slk", s4);
        auto v         = mm->add_parameter("v", s5);
        auto k         = mm->add_parameter("k", s5);
        auto query     = mm->add_parameter("query", s6);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 6, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto rope  = migraphx::op::builder::add("rotary_embedding",
                                                *mm,
                                                {tsp_q, slk, cos_cache, sin_cache},
                                                {{"interleaved", false}})
                         .at(0);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto slc_v = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_v, slk, v);
        auto slc_q = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), rope);
        auto bc_bias = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 2}}}), bias);
        auto q     = mm->add_instruction(migraphx::make_op("add"), slc_q, bc_bias);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1    = mm->add_instruction(migraphx::make_op("dot"), q, tsp_k);
        auto bc_range = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
        auto bc_half = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
        auto bc_slk =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto unsq_grtr = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
        auto mask      = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto rdc_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), conv_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm       = p2.get_main_module();
        auto bias      = mm->add_literal(migraphx::literal{s7, {0.25, 0.5}});
        auto sin_cache = mm->add_parameter("sin_cache", s3);
        auto cos_cache = mm->add_parameter("cos_cache", s3);
        auto slk       = mm->add_parameter("slk", s4);
        auto v         = mm->add_parameter("v", s5);
        auto k         = mm->add_parameter("k", s5);
        auto query     = mm->add_parameter("query", s6);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 6, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto rope  = migraphx::op::builder::add("rotary_embedding",
                                                *mm,
                                                {tsp_q, slk, cos_cache, sin_cache},
                                                {{"interleaved", false}})
                         .at(0);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto slc_v = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_v, slk, v);
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {rope, bias, cpp_k, slk, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto half = gm->add_literal(migraphx::literal{s1, {0.5}});
                auto ninf = gm->add_literal(
                    migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
                auto range = gm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
                auto slc_q = gm->add_instruction(
                    migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}),
                    inputs.at(0));
                auto bc_bias = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 2}}}),
                    inputs.at(1));
                auto q     = gm->add_instruction(migraphx::make_op("add"), slc_q, bc_bias);
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(2));
                auto gemm1    = gm->add_instruction(migraphx::make_op("dot"), q, tsp_k);
                auto bc_range = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
                auto bc_half = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
                auto bc_slk = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), inputs.at(3));
                auto grtr = gm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
                auto conv_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto unsq_grtr = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
                auto conv_mask = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    mask);
                auto rdc_max = gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}),
                                                   conv_mask);
                auto bc_rm   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto conv_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(4));
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
                return std::vector<migraphx::instruction_ref>{rsp_out};
            });
        mm->add_return({group, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// Verify kv-cache attention fuses when Q is not produced by a slice
// (separate Q/K/V projections instead of a packed QKV tensor). The Q path
// (reshape + transpose) feeds gemm1 directly and gets pulled into the group.
TEST_CASE(kv_cache_attention_no_slice_q)
{
    migraphx::shape s1{migraphx::shape::half_type, {1}};
    migraphx::shape s2{migraphx::shape::int32_type, {4}};
    migraphx::shape s4{migraphx::shape::int32_type, {2, 1}};
    migraphx::shape s5{migraphx::shape::half_type, {2, 2, 4, 2}};
    migraphx::shape s_q{migraphx::shape::half_type, {2, 1, 4}};
    migraphx::shape s_kv{migraphx::shape::half_type, {2, 2, 1, 2}};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto half = mm->add_literal(migraphx::literal{s1, {0.5}});
        auto ninf =
            mm->add_literal(migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
        auto range = mm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
        auto slk   = mm->add_parameter("slk", s4);
        auto v     = mm->add_parameter("v", s5);
        auto k     = mm->add_parameter("k", s5);
        auto query = mm->add_parameter("query", s_q);
        auto k_new = mm->add_parameter("k_new", s_kv);
        auto v_new = mm->add_parameter("v_new", s_kv);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 2, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), k_new, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v_new, slk, v);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1    = mm->add_instruction(migraphx::make_op("dot"), tsp_q, tsp_k);
        auto bc_range = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
        auto bc_half = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
        auto bc_slk =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto unsq_grtr = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
        auto mask      = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto rdc_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), conv_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto slk   = mm->add_parameter("slk", s4);
        auto v     = mm->add_parameter("v", s5);
        auto k     = mm->add_parameter("k", s5);
        auto query = mm->add_parameter("query", s_q);
        auto k_new = mm->add_parameter("k_new", s_kv);
        auto v_new = mm->add_parameter("v_new", s_kv);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), k_new, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v_new, slk, v);
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {query, cpp_k, slk, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto half = gm->add_literal(migraphx::literal{s1, {0.5}});
                auto ninf = gm->add_literal(
                    migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
                auto range = gm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
                auto rsp_q = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {2, 1, 2, 2}}}), inputs.at(0));
                auto tsp_q = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(1));
                auto gemm1    = gm->add_instruction(migraphx::make_op("dot"), tsp_q, tsp_k);
                auto bc_range = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
                auto bc_half = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
                auto bc_slk = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), inputs.at(2));
                auto grtr = gm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
                auto conv_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto unsq_grtr = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
                auto conv_mask = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    mask);
                auto rdc_max = gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}),
                                                   conv_mask);
                auto bc_rm   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto conv_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(3));
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
                return std::vector<migraphx::instruction_ref>{rsp_out};
            });
        mm->add_return({group, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// Verify kv-cache attention fuses when Q is a bare parameter feeding gemm1
// directly, with no slice or any other preprocessing in between.
TEST_CASE(kv_cache_attention_no_slice_q_direct)
{
    migraphx::shape s1{migraphx::shape::half_type, {1}};
    migraphx::shape s2{migraphx::shape::int32_type, {4}};
    migraphx::shape s4{migraphx::shape::int32_type, {2, 1}};
    migraphx::shape s5{migraphx::shape::half_type, {2, 2, 4, 2}};
    migraphx::shape s_kv{migraphx::shape::half_type, {2, 2, 1, 2}};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto half = mm->add_literal(migraphx::literal{s1, {0.5}});
        auto ninf =
            mm->add_literal(migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
        auto range = mm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
        auto slk   = mm->add_parameter("slk", s4);
        auto v     = mm->add_parameter("v", s5);
        auto k     = mm->add_parameter("k", s5);
        auto query = mm->add_parameter("query", s_kv);
        auto k_new = mm->add_parameter("k_new", s_kv);
        auto v_new = mm->add_parameter("v_new", s_kv);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), k_new, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v_new, slk, v);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1    = mm->add_instruction(migraphx::make_op("dot"), query, tsp_k);
        auto bc_range = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
        auto bc_half = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
        auto bc_slk =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto unsq_grtr = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
        auto mask      = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto rdc_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), conv_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto slk   = mm->add_parameter("slk", s4);
        auto v     = mm->add_parameter("v", s5);
        auto k     = mm->add_parameter("k", s5);
        auto query = mm->add_parameter("query", s_kv);
        auto k_new = mm->add_parameter("k_new", s_kv);
        auto v_new = mm->add_parameter("v_new", s_kv);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), k_new, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v_new, slk, v);
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {cpp_k, query, slk, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto half = gm->add_literal(migraphx::literal{s1, {0.5}});
                auto ninf = gm->add_literal(
                    migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
                auto range = gm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(0));
                auto gemm1    = gm->add_instruction(migraphx::make_op("dot"), inputs.at(1), tsp_k);
                auto bc_range = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
                auto bc_half = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
                auto bc_slk = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), inputs.at(2));
                auto grtr = gm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
                auto conv_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto unsq_grtr = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
                auto conv_mask = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    mask);
                auto rdc_max = gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}),
                                                   conv_mask);
                auto bc_rm   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto conv_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(3));
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
                return std::vector<migraphx::instruction_ref>{rsp_out};
            });
        mm->add_return({group, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// A Q rmsnorm (QK-norm) feeds only the attention, but its reduce must stay
// outside the fused group: MLIR only supports pointwise input fusions, so
// expand stops at the reduce and the pointwise tail is absorbed instead.
TEST_CASE(kv_cache_attention_q_rmsnorm_reduce_stays_outside)
{
    migraphx::shape s1{migraphx::shape::half_type, {1}};
    migraphx::shape s2{migraphx::shape::int32_type, {4}};
    migraphx::shape s4{migraphx::shape::int32_type, {2, 1}};
    migraphx::shape s5{migraphx::shape::half_type, {2, 2, 4, 2}};
    migraphx::shape s_kv{migraphx::shape::half_type, {2, 2, 1, 2}};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto half = mm->add_literal(migraphx::literal{s1, {0.5}});
        auto ninf =
            mm->add_literal(migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
        auto range = mm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
        auto slk   = mm->add_parameter("slk", s4);
        auto v     = mm->add_parameter("v", s5);
        auto k     = mm->add_parameter("k", s5);
        auto query = mm->add_parameter("query", s_kv);
        auto k_new = mm->add_parameter("k_new", s_kv);
        auto v_new = mm->add_parameter("v_new", s_kv);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), k_new, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v_new, slk, v);
        // Q rmsnorm: q * rsqrt(sum(q^2))
        auto q_sq     = mm->add_instruction(migraphx::make_op("mul"), query, query);
        auto q_rdc    = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), q_sq);
        auto bc_q_rdc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 2}}}), q_rdc);
        auto q_rsqrt = mm->add_instruction(migraphx::make_op("rsqrt"), bc_q_rdc);
        auto q_norm  = mm->add_instruction(migraphx::make_op("mul"), query, q_rsqrt);
        auto tsp_k   = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1    = mm->add_instruction(migraphx::make_op("dot"), q_norm, tsp_k);
        auto bc_range = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
        auto bc_half = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
        auto bc_slk =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto unsq_grtr = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
        auto mask      = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto rdc_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), conv_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto slk   = mm->add_parameter("slk", s4);
        auto v     = mm->add_parameter("v", s5);
        auto k     = mm->add_parameter("k", s5);
        auto query = mm->add_parameter("query", s_kv);
        auto k_new = mm->add_parameter("k_new", s_kv);
        auto v_new = mm->add_parameter("v_new", s_kv);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), k_new, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v_new, slk, v);
        auto q_sq  = mm->add_instruction(migraphx::make_op("mul"), query, query);
        auto q_rdc = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), q_sq);
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {q_rdc, query, cpp_k, slk, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto half = gm->add_literal(migraphx::literal{s1, {0.5}});
                auto ninf = gm->add_literal(
                    migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
                auto range    = gm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
                auto bc_q_rdc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 2}}}),
                    inputs.at(0));
                auto q_rsqrt = gm->add_instruction(migraphx::make_op("rsqrt"), bc_q_rdc);
                auto q_norm  = gm->add_instruction(migraphx::make_op("mul"), inputs.at(1), q_rsqrt);
                auto tsp_k   = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(2));
                auto gemm1    = gm->add_instruction(migraphx::make_op("dot"), q_norm, tsp_k);
                auto bc_range = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
                auto bc_half = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
                auto bc_slk = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), inputs.at(3));
                auto grtr = gm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
                auto conv_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto unsq_grtr = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
                auto conv_mask = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    mask);
                auto rdc_max = gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}),
                                                   conv_mask);
                auto bc_rm   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto conv_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(4));
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
                return std::vector<migraphx::instruction_ref>{rsp_out};
            });
        mm->add_return({group, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// Verify that rewrite_reduce's FP32 upcast (which inserts convert(f16->f32)
// after the dot output) does not break kv_cache_attention fusion.
//
// In the real pipeline, rewrite_reduce runs first and extends the FP32 upcast
// range from the dot output through softmax. This inserts a convert(f16->f32)
// between the dot and mul. Then fuse_attention runs and must still recognize
// the attention pattern despite the convert. The matcher's skip(convert)
// allows it to see through the convert to the dot.
//
// This test runs both passes in sequence on a clean GQA graph and verifies
// that attention fusion still produces a group{tag="kv_cache_attention"}.
TEST_CASE(kv_cache_attention_with_fp32_softmax_upcast)
{
    migraphx::shape s1{migraphx::shape::half_type, {1}};
    migraphx::shape s2{migraphx::shape::int32_type, {4}};
    migraphx::shape s3{migraphx::shape::half_type, {4, 1}};
    migraphx::shape s4{migraphx::shape::int32_type, {2, 1}};
    migraphx::shape s5{migraphx::shape::half_type, {2, 2, 4, 2}};
    migraphx::shape s6{migraphx::shape::half_type, {2, 1, 12}};

    // Build a clean GQA graph with softmax op (not decomposed).
    // This is the graph as it comes from the ONNX parser, before any passes.
    migraphx::program p;
    {
        auto* mm  = p.get_main_module();
        auto half = mm->add_literal(migraphx::literal{s1, {0.5}});
        auto ninf =
            mm->add_literal(migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
        auto range     = mm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
        auto sin_cache = mm->add_parameter("sin_cache", s3);
        auto cos_cache = mm->add_parameter("cos_cache", s3);
        auto slk       = mm->add_parameter("slk", s4);
        auto v         = mm->add_parameter("v", s5);
        auto k         = mm->add_parameter("k", s5);
        auto query     = mm->add_parameter("query", s6);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 6, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto rope  = migraphx::op::builder::add("rotary_embedding",
                                                *mm,
                                                {tsp_q, slk, cos_cache, sin_cache},
                                                {{"interleaved", false}})
                         .at(0);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto slc_v = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_v, slk, v);
        auto slc_q = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), rope);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1    = mm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
        auto bc_range = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
        auto bc_half = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
        auto bc_slk =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto unsq_grtr = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
        auto mask    = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
        auto softmax = mm->add_instruction(migraphx::make_op("softmax", {{"axis", 3}}), mask);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), softmax, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }

    // Run rewrite_reduce first: decomposes softmax, inserts convert(f16->f32)
    // after dot, extending the FP32 upcast range through the attention chain.
    migraphx::run_passes(*p.get_main_module(),
                         {migraphx::rewrite_reduce{}, migraphx::dead_code_elimination{}});

    // Run fuse_attention: must still match the kv_cache_attention pattern
    // despite the convert between dot and mul.
    run_pass(p, {.attn_enabled = true});

    // Verify fusion happened: the output should contain a group instruction
    // with tag "kv_cache_attention"
    const auto& main_mod = *p.get_main_module();
    const bool found_kv_cache_attention =
        std::any_of(main_mod.begin(), main_mod.end(), [](const migraphx::instruction& ins) {
            if(ins.name() != "group")
                return false;
            return ins.get_operator().to_value()["tag"].to<std::string>() == "kv_cache_attention";
        });
    EXPECT(found_kv_cache_attention);
}

// Attention sinks (an extra per-head logit column concatenated before the
// softmax and sliced off after it, e.g. GPT-OSS) are rewritten into a standard
// softmax whose {output, lse} become the fused group outputs, with the
// sigmoid(lse - sinks) correction applied as a pointwise epilogue after the
// group.
TEST_CASE(kv_cache_attention_sinks)
{
    migraphx::shape s1{migraphx::shape::half_type, {1}};
    migraphx::shape s2{migraphx::shape::int32_type, {4}};
    migraphx::shape s3{migraphx::shape::half_type, {4, 1}};
    migraphx::shape s4{migraphx::shape::int32_type, {2, 1}};
    migraphx::shape s5{migraphx::shape::half_type, {2, 2, 4, 2}};
    migraphx::shape s6{migraphx::shape::half_type, {2, 1, 12}};
    migraphx::shape s_sinks{migraphx::shape::float_type, {1, 2, 1, 1}};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto half = mm->add_literal(migraphx::literal{s1, {0.5}});
        auto ninf =
            mm->add_literal(migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
        auto range     = mm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
        auto sinks     = mm->add_literal(migraphx::literal{s_sinks, {0.25, -0.5}});
        auto sin_cache = mm->add_parameter("sin_cache", s3);
        auto cos_cache = mm->add_parameter("cos_cache", s3);
        auto slk       = mm->add_parameter("slk", s4);
        auto v         = mm->add_parameter("v", s5);
        auto k         = mm->add_parameter("k", s5);
        auto query     = mm->add_parameter("query", s6);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 6, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto rope  = migraphx::op::builder::add("rotary_embedding",
                                                *mm,
                                                {tsp_q, slk, cos_cache, sin_cache},
                                                {{"interleaved", false}})
                         .at(0);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto slc_v = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_v, slk, v);
        auto slc_q = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), rope);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1    = mm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
        auto bc_range = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
        auto bc_half = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
        auto bc_slk =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto unsq_grtr = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
        auto mask      = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto bc_sinks = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 1}}}), sinks);
        auto ext =
            mm->add_instruction(migraphx::make_op("concat", {{"axis", 3}}), conv_mask, bc_sinks);
        auto rdc_max = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), ext);
        auto bc_rm   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 5}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), ext, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 5}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto slc_sm = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {4}}}), conv_sm);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), slc_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm       = p2.get_main_module();
        auto sinks     = mm->add_literal(migraphx::literal{s_sinks, {0.25, -0.5}});
        auto sin_cache = mm->add_parameter("sin_cache", s3);
        auto cos_cache = mm->add_parameter("cos_cache", s3);
        auto slk       = mm->add_parameter("slk", s4);
        auto v         = mm->add_parameter("v", s5);
        auto k         = mm->add_parameter("k", s5);
        auto query     = mm->add_parameter("query", s6);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 6, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto rope  = migraphx::op::builder::add("rotary_embedding",
                                                *mm,
                                                {tsp_q, slk, cos_cache, sin_cache},
                                                {{"interleaved", false}})
                         .at(0);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto slc_v = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_v, slk, v);
        auto bc_sinks = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 1}}}), sinks);
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {rope, cpp_k, slk, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto half = gm->add_literal(migraphx::literal{s1, {0.5}});
                auto ninf = gm->add_literal(
                    migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
                auto range = gm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
                auto slc_q = gm->add_instruction(
                    migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}),
                    inputs.at(0));
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(1));
                auto gemm1    = gm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
                auto bc_range = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
                auto bc_half = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
                auto bc_slk = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), inputs.at(2));
                auto grtr = gm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
                auto conv_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto unsq_grtr = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
                auto conv_mask = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    mask);
                auto rdc_max = gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}),
                                                   conv_mask);
                auto bc_rm   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto conv_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(3));
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
                auto log_sum = gm->add_instruction(migraphx::make_op("log"), rdc_sum);
                auto lse     = gm->add_instruction(migraphx::make_op("add"), rdc_max, log_sum);
                return std::vector<migraphx::instruction_ref>{rsp_out, lse};
            });
        auto out  = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse  = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto diff = mm->add_instruction(migraphx::make_op("sub"), lse, bc_sinks);
        auto factor = mm->add_instruction(migraphx::make_op("sigmoid"), diff);
        factor      = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), factor);
        factor = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), factor);
        factor = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 1, 2, 2}}}), factor);
        factor = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), factor);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), out, factor);
        mm->add_return({scaled, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// The sequence-length mask comparison is shared with another consumer (in a
// full model the other layers). The shared chain is a common subexpression,
// not an output of the fusion: the group keeps an internal copy, the original
// stays alive outside, and the lse tuple output is still detected.
// Sinks attention where the mask chain is shared with other consumers (the
// extra @return output stands in for other layers). mask_before_gemm1 picks its
// program order, pinning which clause of find_required_outputs filters it.
static migraphx::program sinks_shared_mask_program(bool mask_before_gemm1)
{
    migraphx::shape s1{migraphx::shape::half_type, {1}};
    migraphx::shape s2{migraphx::shape::int32_type, {4}};
    migraphx::shape s3{migraphx::shape::half_type, {4, 1}};
    migraphx::shape s4{migraphx::shape::int32_type, {2, 1}};
    migraphx::shape s5{migraphx::shape::half_type, {2, 2, 4, 2}};
    migraphx::shape s6{migraphx::shape::half_type, {2, 1, 12}};
    migraphx::shape s_sinks{migraphx::shape::float_type, {1, 2, 1, 1}};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto half = mm->add_literal(migraphx::literal{s1, {0.5}});
        auto ninf =
            mm->add_literal(migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
        auto range     = mm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
        auto sinks     = mm->add_literal(migraphx::literal{s_sinks, {0.25, -0.5}});
        auto sin_cache = mm->add_parameter("sin_cache", s3);
        auto cos_cache = mm->add_parameter("cos_cache", s3);
        auto slk       = mm->add_parameter("slk", s4);
        auto v         = mm->add_parameter("v", s5);
        auto k         = mm->add_parameter("k", s5);
        auto query     = mm->add_parameter("query", s6);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 6, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto rope  = migraphx::op::builder::add("rotary_embedding",
                                                *mm,
                                                {tsp_q, slk, cos_cache, sin_cache},
                                                {{"interleaved", false}})
                         .at(0);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto slc_v = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_v, slk, v);
        auto slc_q = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), rope);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        migraphx::instruction_ref gemm1;
        if(not mask_before_gemm1)
            gemm1 = mm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
        auto bc_range = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
        auto bc_slk =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto unsq_grtr = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), conv_grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
        if(mask_before_gemm1)
            gemm1 = mm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
        auto bc_half = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
        auto scaled    = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
        auto mask      = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto bc_sinks = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 1}}}), sinks);
        auto ext =
            mm->add_instruction(migraphx::make_op("concat", {{"axis", 3}}), conv_mask, bc_sinks);
        auto rdc_max = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), ext);
        auto bc_rm   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 5}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), ext, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 5}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto slc_sm = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {4}}}), conv_sm);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), slc_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v, conv_grtr});
    }
    return p1;
}

static migraphx::program sinks_shared_mask_expected()
{
    migraphx::shape s1{migraphx::shape::half_type, {1}};
    migraphx::shape s2{migraphx::shape::int32_type, {4}};
    migraphx::shape s3{migraphx::shape::half_type, {4, 1}};
    migraphx::shape s4{migraphx::shape::int32_type, {2, 1}};
    migraphx::shape s5{migraphx::shape::half_type, {2, 2, 4, 2}};
    migraphx::shape s6{migraphx::shape::half_type, {2, 1, 12}};
    migraphx::shape s_sinks{migraphx::shape::float_type, {1, 2, 1, 1}};

    migraphx::program p2;
    {
        auto* mm       = p2.get_main_module();
        auto range     = mm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
        auto sinks     = mm->add_literal(migraphx::literal{s_sinks, {0.25, -0.5}});
        auto sin_cache = mm->add_parameter("sin_cache", s3);
        auto cos_cache = mm->add_parameter("cos_cache", s3);
        auto slk       = mm->add_parameter("slk", s4);
        auto v         = mm->add_parameter("v", s5);
        auto k         = mm->add_parameter("k", s5);
        auto query     = mm->add_parameter("query", s6);
        auto rsp_q =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 6, 2}}}), query);
        auto tsp_q = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp_q);
        auto rope  = migraphx::op::builder::add("rotary_embedding",
                                                *mm,
                                                {tsp_q, slk, cos_cache, sin_cache},
                                                {{"interleaved", false}})
                         .at(0);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto slc_v = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_v, slk, v);
        auto bc_range = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), range);
        auto bc_slk =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), bc_range, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_sinks = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 1}}}), sinks);
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {rope, cpp_k, slk, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto half = gm->add_literal(migraphx::literal{s1, {0.5}});
                auto ninf = gm->add_literal(
                    migraphx::literal{s1, {-std::numeric_limits<float>::infinity()}});
                auto grange = gm->add_literal(migraphx::literal{s2, {1, 2, 3, 4}});
                auto slc_q  = gm->add_instruction(
                    migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}),
                    inputs.at(0));
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(1));
                auto gemm1     = gm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
                auto gbc_range = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4}}}), grange);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), ninf);
                auto bc_half = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), half);
                auto scaled  = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_half);
                auto gbc_slk = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 4}}}), inputs.at(2));
                auto ggrtr = gm->add_instruction(migraphx::make_op("greater"), gbc_range, gbc_slk);
                auto gconv_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    ggrtr);
                auto unsq_grtr = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1, 2}}, {"steps", {}}}), gconv_grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), unsq_grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, scaled);
                auto conv_mask = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    mask);
                auto rdc_max = gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}),
                                                   conv_mask);
                auto bc_rm   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 1, 4}}}), rdc_sum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto conv_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(3));
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), tsp_out);
                auto log_sum = gm->add_instruction(migraphx::make_op("log"), rdc_sum);
                auto lse     = gm->add_instruction(migraphx::make_op("add"), rdc_max, log_sum);
                return std::vector<migraphx::instruction_ref>{rsp_out, lse};
            });
        auto out  = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse  = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto diff = mm->add_instruction(migraphx::make_op("sub"), lse, bc_sinks);
        auto sigma  = mm->add_instruction(migraphx::make_op("sigmoid"), diff);
        auto factor = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), sigma);
        factor = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), factor);
        factor = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 1, 2, 2}}}), factor);
        factor = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 4}}}), factor);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), out, factor);
        mm->add_return({scaled, cpp_k, cpp_v, conv_grtr});
    }
    return p2;
}

// Shared mask chain built after gemm1: the program-order check passes it, so
// the reaches check must filter it from the fusion outputs
TEST_CASE(kv_cache_attention_sinks_shared_mask)
{
    auto p1 = sinks_shared_mask_program(false);
    run_pass(p1);
    auto p2 = sinks_shared_mask_expected();
    EXPECT(p1.sort() == p2.sort());
}

// Shared mask chain built before gemm1: filtered by the program-order check,
// which also keeps reaches from being called with end preceding start
TEST_CASE(kv_cache_attention_sinks_shared_mask_before_gemm1)
{
    auto p1 = sinks_shared_mask_program(true);
    run_pass(p1);
    auto p2 = sinks_shared_mask_expected();
    EXPECT(p1.sort() == p2.sort());
}

// Attention sinks on the plain (non kv-cache) attention path: the rewritten
// block fuses through the existing lse machinery of find_attention and the
// sigmoid correction is applied right after the second gemm.
TEST_CASE(gemm_softmax_sinks_gemm)
{
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 256, 256}};
    migraphx::shape s_sinks{migraphx::shape::half_type, {1, 12, 1, 1}};

    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto a     = mm->add_parameter("1", s1);
        auto b     = mm->add_parameter("2", s1);
        auto b1    = mm->add_parameter("3", s1);
        auto sinks = mm->add_literal(migraphx::generate_literal(s_sinks, 0));
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto gemm1    = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto bc_sinks = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 256, 1}}}), sinks);
        auto ext = mm->add_instruction(migraphx::make_op("concat", {{"axis", 3}}), gemm1, bc_sinks);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), ext);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 256, 257}}}), rmax);
        auto sub   = mm->add_instruction(migraphx::make_op("sub"), ext, bc_rm);
        auto exp   = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum  = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 256, 257}}}), rsum);
        auto div = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto slc = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {256}}}), div);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), slc, b1);
        mm->add_return({gemm2});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto a     = mm->add_parameter("1", s1);
        auto b     = mm->add_parameter("2", s1);
        auto b1    = mm->add_parameter("3", s1);
        auto sinks = mm->add_literal(migraphx::generate_literal(s_sinks, 0));
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto bc_sinks = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 256, 1}}}), sinks);
        auto group = add_group(
            p2,
            "main:attn0",
            "attention",
            {a, b, b1},
            {"x0", "x1", "x2"},
            [=](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
                auto bc_rm = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), gemm1, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), rsum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log_sum = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto lse     = gm->add_instruction(migraphx::make_op("add"), rmax, log_sum);
                return std::vector<migraphx::instruction_ref>{gemm2, lse};
            });
        auto out  = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse  = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto diff = mm->add_instruction(migraphx::make_op("sub"), lse, bc_sinks);
        auto sigma  = mm->add_instruction(migraphx::make_op("sigmoid"), diff);
        auto factor = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), sigma);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), out, factor);
        mm->add_return({scaled});
    }
    EXPECT(p1.sort() == p2.sort());
}

// A slice that does not drop exactly the appended sink column is not an
// attention sink; the graph must be left untouched.
TEST_CASE(attention_sinks_slice_noop)
{
    migraphx::shape s_scores{migraphx::shape::float_type, {1, 2, 4, 8}};
    migraphx::shape s_v{migraphx::shape::float_type, {1, 2, 8, 4}};
    migraphx::shape s_sinks{migraphx::shape::float_type, {1, 2, 1, 1}};

    migraphx::program p1;
    {
        auto* mm      = p1.get_main_module();
        auto scores   = mm->add_parameter("scores", s_scores);
        auto v        = mm->add_parameter("v", s_v);
        auto sinks    = mm->add_literal(migraphx::generate_literal(s_sinks, 0));
        auto bc_sinks = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 4, 1}}}), sinks);
        auto ext =
            mm->add_instruction(migraphx::make_op("concat", {{"axis", 3}}), scores, bc_sinks);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), ext);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 4, 9}}}), rmax);
        auto sub   = mm->add_instruction(migraphx::make_op("sub"), ext, bc_rm);
        auto exp   = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum  = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 4, 9}}}), rsum);
        auto div = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        // keeps the sink column and drops the first score column instead
        auto slc = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {1}}, {"ends", {9}}}), div);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), slc, v);
        mm->add_return({gemm2});
    }
    migraphx::program p2 = p1;
    run_pass(p1);
    EXPECT(p1.sort() == p2.sort());
}

// Verify that pointwise ops (add/mul from rotary embedding) that feed both
// the attention Q path and the K cache path are NOT fused into the attention
// group. Based on build/attn.py model structure.
TEST_CASE(kv_cache_attention_external_pointwise)
{
    migraphx::shape s_half1{migraphx::shape::half_type, {1}};
    migraphx::shape s_range{migraphx::shape::int32_type, {1, 1, 1, 4}};
    migraphx::shape s_cmask{migraphx::shape::bool_type, {3, 4}};
    migraphx::shape s_rot{migraphx::shape::half_type, {3, 2}};
    migraphx::shape s_slk{migraphx::shape::int32_type, {1, 1}};
    migraphx::shape s_past{migraphx::shape::half_type, {1, 2, 4, 2}};
    migraphx::shape s_qkv{migraphx::shape::half_type, {1, 3, 12}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto rot_lit =
            mm->add_literal(migraphx::literal{s_rot, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}});
        auto range_lit = mm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3}});
        auto cmask_lit =
            mm->add_literal(migraphx::literal{s_cmask, {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1}});
        auto scale_lit = mm->add_literal(migraphx::literal{s_half1, {0.125f}});
        auto ninf_lit =
            mm->add_literal(migraphx::literal{s_half1, {-std::numeric_limits<float>::infinity()}});
        auto slk    = mm->add_parameter("seqlens_k", s_slk);
        auto past_v = mm->add_parameter("past_value", s_past);
        auto past_k = mm->add_parameter("past_key", s_past);
        auto qkv    = mm->add_parameter("qkv", s_qkv);

        // QKV: reshape -> transpose -> split into QK and V heads
        auto rsp = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 2}}}), qkv);
        auto tsp = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp);
        auto qk_part = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), tsp);
        auto v_part = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), tsp);

        // Rotary-like: slice halves, swap-concat, mul by rotation, add to original
        auto slc_lo = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 3}}, {"starts", {0, 0}}, {"ends", {4, 1}}}),
            tsp);
        auto slc_hi = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 3}}, {"starts", {0, 1}}, {"ends", {4, 2}}}),
            tsp);
        auto cat = mm->add_instruction(migraphx::make_op("concat", {{"axis", 3}}), slc_hi, slc_lo);
        auto bc_rot = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 3, 2}}}), rot_lit);
        auto rot_mul = mm->add_instruction(migraphx::make_op("mul"), cat, bc_rot);
        // rope feeds BOTH slc_q (attention) AND slc_k (key cache) — the bug scenario
        auto rope = mm->add_instruction(migraphx::make_op("add"), qk_part, rot_mul);

        auto slc_q = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), rope);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);

        // KV cache
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, past_k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v_part, slk, past_v);

        // Attention: Q @ K^T
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), ninf_lit);
        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), scale_lit);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), gemm1, bc_scale);

        // Causal mask (first where)
        auto bc_cmask = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), cmask_lit);
        auto causal = mm->add_instruction(migraphx::make_op("where"), bc_cmask, bc_ninf, scaled);

        // KV cache length mask (greater + second where)
        auto unsq_slk = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), slk);
        auto bc_slk   = mm->add_instruction(
            migraphx::make_op("broadcast", {{"out_lens", {1, 1, 1, 4}}}), unsq_slk);
        auto grtr      = mm->add_instruction(migraphx::make_op("greater"), range_lit, bc_slk);
        auto conv_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), conv_grtr);
        auto mask = mm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, causal);

        // Softmax
        auto conv_mask = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mask);
        auto rdc_max =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), conv_mask);
        auto bc_rm = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_sum);
        auto div     = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto conv_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);

        // Gemm2 + output reshape
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), conv_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 4}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p1, {.attn_enabled = true});

    // Expected: rope and its upstream ops stay outside the fused group
    migraphx::program p2;
    {
        auto* mm    = p2.get_main_module();
        auto slk    = mm->add_parameter("seqlens_k", s_slk);
        auto past_v = mm->add_parameter("past_value", s_past);
        auto past_k = mm->add_parameter("past_key", s_past);
        auto qkv    = mm->add_parameter("qkv", s_qkv);

        auto rsp = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 6, 2}}}), qkv);
        auto tsp = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp);
        auto qk_part = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), tsp);
        auto v_part = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), tsp);
        auto slc_lo = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 3}}, {"starts", {0, 0}}, {"ends", {4, 1}}}),
            tsp);
        auto slc_hi = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 3}}, {"starts", {0, 1}}, {"ends", {4, 2}}}),
            tsp);
        auto cat = mm->add_instruction(migraphx::make_op("concat", {{"axis", 3}}), slc_hi, slc_lo);
        auto rot_lit =
            mm->add_literal(migraphx::literal{s_rot, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f}});
        auto bc_rot = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 3, 2}}}), rot_lit);
        auto rot_mul = mm->add_instruction(migraphx::make_op("mul"), cat, bc_rot);
        auto rope    = mm->add_instruction(migraphx::make_op("add"), qk_part, rot_mul);

        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), rope);
        auto cpp_k = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, slk, past_k);
        auto cpp_v = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), v_part, slk, past_v);

        // Group inputs: {rope, cpp_k, slk, cpp_v}
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {rope, cpp_k, slk, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto range_lit = gm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3}});
                auto cmask_lit = gm->add_literal(
                    migraphx::literal{s_cmask, {0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1}});
                auto scale_lit = gm->add_literal(migraphx::literal{s_half1, {0.125f}});
                auto ninf_lit  = gm->add_literal(
                    migraphx::literal{s_half1, {-std::numeric_limits<float>::infinity()}});

                auto slc_q = gm->add_instruction(
                    migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}),
                    inputs.at(0));
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(1));
                auto gemm1   = gm->add_instruction(migraphx::make_op("dot"), slc_q, tsp_k);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), ninf_lit);
                auto bc_scale = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), scale_lit);
                auto scaled   = gm->add_instruction(migraphx::make_op("mul"), gemm1, bc_scale);
                auto bc_cmask = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), cmask_lit);
                auto causal =
                    gm->add_instruction(migraphx::make_op("where"), bc_cmask, bc_ninf, scaled);
                auto unsq_slk = gm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}),
                                                    inputs.at(2));
                auto bc_slk   = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"out_lens", {1, 1, 1, 4}}}), unsq_slk);
                auto grtr = gm->add_instruction(migraphx::make_op("greater"), range_lit, bc_slk);
                auto conv_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), conv_grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, causal);
                auto conv_mask = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    mask);
                auto rdc_max = gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}),
                                                   conv_mask);
                auto bc_rm   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), conv_mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3, 4}}}), rdc_sum);
                auto div     = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto conv_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), conv_sm, inputs.at(3));
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 3, 4}}}), tsp_out);
                return std::vector<migraphx::instruction_ref>{rsp_out};
            });
        mm->add_return({group, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(flash_decoding_3d_auto_split_large_sequence)
{
    // 3D Shape: [batch, sequence_length, head_dim] - Use larger sequence to trigger auto-splitting
    migraphx::shape s_3d{migraphx::shape::half_type, {1, 512, 512}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("q", s_3d);
        auto b   = mm->add_parameter("k", s_3d);
        auto b1  = mm->add_parameter("v", s_3d);
        b  = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), gemm1);
        rmax       = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    // Use auto-splitting: num_splits = 0, with sequence length 512 > threshold 32
    run_pass(p1,
             {.attn_enabled              = true,
              .attn_max_head_dim         = 512,
              .flash_decoding_enabled    = true,
              .flash_decoding_num_splits = 0});

    // Expected program with automatic splitting (should calculate 16 splits for 512 sequence)
    const std::size_t expected_splits = 16; // 512 = 2^9, split until chunk = 32, so 512/16 = 32
    migraphx::program p2;
    {
        auto* mm      = p2.get_main_module();
        auto a        = mm->add_parameter("q", s_3d);
        auto b        = mm->add_parameter("k", s_3d);
        auto b1       = mm->add_parameter("v", s_3d);
        size_t g_axis = 1;

        // New shapes for flash decoding with calculated splits
        std::vector<size_t> q_prime_shape = {1, expected_splits, 512, 512};
        std::vector<size_t> v_prime_shape = {1, expected_splits, 32, 512};

        auto a_unsqueeze =
            mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {g_axis}}}), a);
        auto a_broadcast = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_prime_shape}}), a_unsqueeze);

        auto b_transpose =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b);
        // K: [1, 512, 512] -> [1, 512, 16, 32] -> [1, 16, 512, 32]
        auto b_reshape_intermediate = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 512, expected_splits, 32}}}), b_transpose);
        auto b_reshape =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}),
                                b_reshape_intermediate);

        auto b1_transpose =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b1);
        auto b1_reshape = mm->add_instruction(
            migraphx::make_op("reshape", {{"dims", v_prime_shape}}), b1_transpose);

        auto group = add_group(
            p2,
            "main:attn0_flash_decoding",
            "attention",
            {a_broadcast, b_reshape, b1_reshape},
            {"x0", "x1", "x2"},
            [&](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast",
                                      {{"out_lens", {1, expected_splits, 512, 32}}}),
                    rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), gemm1, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast",
                                      {{"out_lens", {1, expected_splits, 512, 32}}}),
                    rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto add   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, add};
            });
        auto o_p = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);

        // Kernel 2
        auto k2_rmax =
            mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {g_axis}}}), lse);
        auto k2_broad1 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, expected_splits, 512, 1}}}),
            k2_rmax);
        auto k2_sub    = mm->add_instruction(migraphx::make_op("sub"), lse, k2_broad1);
        auto k2_exp    = mm->add_instruction(migraphx::make_op("exp"), k2_sub);
        auto k2_broad3 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", q_prime_shape}}), k2_exp);
        auto k2_convert = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), k2_broad3);
        auto k2_mul = mm->add_instruction(migraphx::make_op("mul"), o_p, k2_convert);
        auto k2_rsum1 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), k2_mul);
        auto k2_rsum2 =
            mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {g_axis}}}), k2_convert);
        auto k2_div = mm->add_instruction(migraphx::make_op("div"), k2_rsum1, k2_rsum2);
        auto k2_squeeze =
            mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {g_axis}}}), k2_div);
        mm->add_return({k2_squeeze});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(flash_decoding_3d_auto_split_small_sequence)
{
    // 3D Shape: [batch, sequence_length, head_dim] - Small sequence that should NOT trigger
    // splitting
    migraphx::shape s_3d{migraphx::shape::half_type, {1, 16, 16}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("q", s_3d);
        auto b   = mm->add_parameter("k", s_3d);
        auto b1  = mm->add_parameter("v", s_3d);
        b  = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), gemm1);
        rmax       = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    // Use auto-splitting: num_splits = 0, with small sequence length 16 < threshold 32
    run_pass(
        p1, {.attn_enabled = true, .flash_decoding_enabled = true, .flash_decoding_num_splits = 0});

    // Expected program with regular attention (no flash decoding for small sequence)
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto a   = mm->add_parameter("q", s_3d);
        auto b   = mm->add_parameter("k", s_3d);
        auto b1  = mm->add_parameter("v", s_3d);
        b  = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b1);
        auto group = add_group(
            p2,
            "main:attn0",
            "attention",
            {a, b, b1},
            {"x0", "x1", "x2"},
            [=](auto* gm, const auto& inputs) {
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), gemm1);
                auto rmax_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}),
                    rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), gemm1, rmax_broad);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
                auto rsum_broad = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}),
                    rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, rsum_broad);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(flash_decoding_4d_auto_split_custom_params)
{
    // 4D Shape: [batch, heads, sequence_length, head_dim] - Test with custom parameters
    migraphx::shape s1{migraphx::shape::half_type, {1, 12, 256, 256}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("1", s1);
        auto b   = mm->add_parameter("2", s1);
        auto b1  = mm->add_parameter("3", s1);
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    // Test with custom min_chunk_size and max_splits
    run_pass(p1,
             {.attn_enabled                  = true,
              .flash_decoding_enabled        = true,
              .flash_decoding_num_splits     = 0, // Auto-calculate
              .flash_decoding_threshold      = 32,
              .flash_decoding_max_splits     = 4,    // Smaller max splits
              .flash_decoding_min_chunk_size = 64}); // Larger chunk size

    // Check for flash decoding
    auto* mod                 = p1.get_main_module();
    bool found_flash_decoding = std::any_of(mod->begin(), mod->end(), [](const auto& ins) {
        return ins.name().find("group") != std::string::npos;
    });

    EXPECT(found_flash_decoding);
}

TEST_CASE(flash_decoding_auto_split_threshold_behavior)
{
    // Test threshold behavior - sequence right at the threshold boundary
    migraphx::shape s_3d{migraphx::shape::half_type, {1, 127, 127}};

    migraphx::program p1;
    migraphx::program p2;

    // Test 1: sequence length below threshold - should NOT split
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("q", s_3d);
        auto b   = mm->add_parameter("k", s_3d);
        auto b1  = mm->add_parameter("v", s_3d);
        b  = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), gemm1);
        rmax       = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    run_pass(p1,
             {.attn_enabled                  = true,
              .flash_decoding_enabled        = true,
              .flash_decoding_num_splits     = 0,
              .flash_decoding_threshold      = 128, // Greater than sequence length (127)
              .flash_decoding_max_splits     = 8,
              .flash_decoding_min_chunk_size = 32});

    // Test 2: sequence length at threshold - should split
    migraphx::shape s_3d_larger{migraphx::shape::half_type, {1, 128, 128}};
    {
        auto* mm = p2.get_main_module();
        auto a   = mm->add_parameter("q", s_3d_larger);
        auto b   = mm->add_parameter("k", s_3d_larger);
        auto b1  = mm->add_parameter("v", s_3d_larger);
        b  = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), gemm1);
        rmax       = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    run_pass(p2,
             {.attn_enabled                  = true,
              .flash_decoding_enabled        = true,
              .flash_decoding_num_splits     = 0,
              .flash_decoding_threshold      = 128, // Equal to sequence length (128)
              .flash_decoding_max_splits     = 8,
              .flash_decoding_min_chunk_size = 32});

    // Check results - look for flash decoding by checking module names
    const auto is_flash_decoding_group = [](const auto& ins) {
        if(ins.name().find("group") == std::string::npos)
            return false;
        const auto& module_inputs = ins.module_inputs();
        if(module_inputs.empty())
            return false;
        return module_inputs[0]->name().find("flash_decoding") != std::string::npos;
    };
    const auto& main_mod_p1 = *p1.get_main_module();
    const bool found_flash_decoding_p1 =
        std::any_of(main_mod_p1.begin(), main_mod_p1.end(), is_flash_decoding_group);
    const bool found_regular_attention_p1 =
        std::any_of(main_mod_p1.begin(), main_mod_p1.end(), [&](const auto& ins) {
            if(ins.name().find("group") == std::string::npos)
                return false;
            const auto& module_inputs = ins.module_inputs();
            if(module_inputs.empty())
                return false;
            return module_inputs[0]->name().find("flash_decoding") == std::string::npos;
        });
    const auto& main_mod_p2 = *p2.get_main_module();
    const bool found_flash_decoding_p2 =
        std::any_of(main_mod_p2.begin(), main_mod_p2.end(), is_flash_decoding_group);

    // Below threshold: should have regular attention, not flash decoding
    EXPECT(not found_flash_decoding_p1);
    EXPECT(found_regular_attention_p1); // Should have regular attention instead
    // At threshold: should have flash decoding
    EXPECT(found_flash_decoding_p2);
}

TEST_CASE(flash_decoding_auto_split_max_splits_constraint)
{
    // Test that max_splits constraint is respected
    migraphx::shape s_3d{migraphx::shape::half_type, {1, 2048, 2048}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("q", s_3d);
        auto b   = mm->add_parameter("k", s_3d);
        auto b1  = mm->add_parameter("v", s_3d);
        b  = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), gemm1);
        rmax       = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), exp);
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", gemm1->get_shape().lens()}}), rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    // Use small max_splits to test constraint
    run_pass(p1,
             {.attn_enabled                  = true,
              .attn_max_head_dim             = 2048,
              .flash_decoding_enabled        = true,
              .flash_decoding_num_splits     = 0, // Auto-calculate
              .flash_decoding_threshold      = 32,
              .flash_decoding_max_splits     = 4, // Small max_splits
              .flash_decoding_min_chunk_size = 64});

    // Check that flash decoding was applied
    auto* mod                 = p1.get_main_module();
    bool found_flash_decoding = std::any_of(mod->begin(), mod->end(), [](const auto& ins) {
        return ins.name().find("group") != std::string::npos;
    });

    EXPECT(found_flash_decoding);
}

TEST_CASE(ceil_mul_of_function)
{
    // Test the ceil_mul_of function used for padding calculations

    // Test exact multiples - no padding needed
    EXPECT(migraphx::ceil_mul_of(16, 4) == 16);    // 16 is multiple of 4
    EXPECT(migraphx::ceil_mul_of(32, 8) == 32);    // 32 is multiple of 8
    EXPECT(migraphx::ceil_mul_of(100, 10) == 100); // 100 is multiple of 10

    // Test non-multiples - padding needed
    EXPECT(migraphx::ceil_mul_of(17, 4) == 20);    // 17 -> 20 (next multiple of 4)
    EXPECT(migraphx::ceil_mul_of(33, 8) == 40);    // 33 -> 40 (next multiple of 8)
    EXPECT(migraphx::ceil_mul_of(101, 10) == 110); // 101 -> 110 (next multiple of 10)

    // Test edge cases
    EXPECT(migraphx::ceil_mul_of(1, 4) == 4); // 1 -> 4
    EXPECT(migraphx::ceil_mul_of(0, 4) == 0); // 0 -> 0

    // Test specific cases from attention fusion
    EXPECT(migraphx::ceil_mul_of(100, 8) == 104);    // 100 -> 104 (padding = 4)
    EXPECT(migraphx::ceil_mul_of(127, 16) == 128);   // 127 -> 128 (padding = 1)
    EXPECT(migraphx::ceil_mul_of(2049, 32) == 2080); // 2049 -> 2080 (padding = 31)
}

// Attention block with 8-bit quantization should have q/dq pairs removed to allow for fusion
TEST_CASE(fp8_quant_gemm_softmax_gemm)
{
    migraphx::shape s{migraphx::shape::half_type, {1, 12, 256, 256}};

    auto quantize = [](migraphx::module* mm, migraphx::instruction_ref x) {
        auto scale = mm->add_literal(
            migraphx::literal{migraphx::shape{x->get_shape().type(), {1}}, {0.05f}});
        scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), scale);
        auto zp = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::fp8e4m3fn_type, {1}}, {0}});
        zp = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), zp);
        return mm->add_instruction(migraphx::make_op("quantizelinear"), x, scale, zp);
    };
    auto dequantize = [](migraphx::module* mm,
                         migraphx::instruction_ref x,
                         migraphx::shape::type_t out_type) {
        auto scale = mm->add_literal(migraphx::literal{migraphx::shape{out_type, {1}}, {0.0025f}});
        scale      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), scale);
        return mm->add_instruction(migraphx::make_op("dequantizelinear"), x, scale);
    };

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto q   = mm->add_parameter("q", s);
        auto k   = mm->add_parameter("k", s);
        auto v   = mm->add_parameter("v", s);
        auto kt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), k);

        auto gemm1 =
            mm->add_instruction(migraphx::make_op("quant_dot"), quantize(mm, q), quantize(mm, kt));
        auto deq1 = dequantize(mm, gemm1, migraphx::shape::float_type);

        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), deq1);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), deq1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}),
                                   rsum);
        auto div = mm->add_instruction(migraphx::make_op("div"), exp, rsum);

        auto gemm2 =
            mm->add_instruction(migraphx::make_op("quant_dot"), quantize(mm, div), quantize(mm, v));
        auto deq2 = dequantize(mm, gemm2, migraphx::shape::half_type);
        mm->add_return({deq2});
    }
    run_pass(p1, {.attn_enabled = true});

    auto* mm = p1.get_main_module();
    // The attention gemms must be de-quantized (no quant_dot left) ...
    EXPECT(std::none_of(
        mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "quant_dot"; }));
    // ... and fused into an attention group.
    EXPECT(std::any_of(mm->begin(), mm->end(), [](const auto& ins) {
        return ins.name() == "group" and
               ins.get_operator().to_value()["tag"].template to<std::string>() == "attention";
    }));
}

TEST_CASE(fp8_gemm_softmax_gemm)
{
    migraphx::shape s1{migraphx::shape::fp8e4m3fn_type, {1, 12, 256, 256}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("1", s1);
        auto b   = mm->add_parameter("2", s1);
        auto b1  = mm->add_parameter("3", s1);
        b = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), b);
        b1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                 b1);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), a, b);
        auto rmax  = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), gemm1);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), gemm1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}),
                                   rsum);
        auto div   = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto gemm2 = mm->add_instruction(migraphx::make_op("dot"), div, b1);
        mm->add_return({gemm2});
    }
    migraphx::program p2 = p1;
    run_pass(p1, {.attn_enabled = true, .unsupported_types = {migraphx::shape::fp8e4m3fn_type}});
    EXPECT(p1.sort() == p2.sort());
}

// Quantized attention with a head dim past attn_max_head_dim will not be fused, so the
// q/dq pairs must be kept
TEST_CASE(fp8_quant_gemm_softmax_gemm_large_head_dim)
{
    migraphx::shape s1{migraphx::shape::half_type, {1, 2, 32, 512}};
    migraphx::shape s2{migraphx::shape::float_type, {1, 2, 32, 32}};

    auto quantize = [](migraphx::module* mm, migraphx::instruction_ref x) {
        auto scale = mm->add_literal(
            migraphx::literal{migraphx::shape{x->get_shape().type(), {1}}, {0.05f}});
        scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), scale);
        auto zp = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::fp8e4m3fn_type, {1}}, {0}});
        zp = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), zp);
        return mm->add_instruction(migraphx::make_op("quantizelinear"), x, scale, zp);
    };
    auto dequantize = [](migraphx::module* mm,
                         migraphx::instruction_ref x,
                         migraphx::shape::type_t out_type) {
        auto scale = mm->add_literal(migraphx::literal{migraphx::shape{out_type, {1}}, {0.0025f}});
        scale      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), scale);
        return mm->add_instruction(migraphx::make_op("dequantizelinear"), x, scale);
    };

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto q   = mm->add_parameter("q", s1);
        auto k   = mm->add_parameter("k", s1);
        auto v   = mm->add_parameter("v", s1);
        auto kt =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), k);

        auto gemm1 =
            mm->add_instruction(migraphx::make_op("quant_dot"), quantize(mm, q), quantize(mm, kt));
        auto deq1 = dequantize(mm, gemm1, migraphx::shape::float_type);

        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), deq1);
        rmax = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                   rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), deq1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                   rsum);
        auto div = mm->add_instruction(migraphx::make_op("div"), exp, rsum);

        auto gemm2 =
            mm->add_instruction(migraphx::make_op("quant_dot"), quantize(mm, div), quantize(mm, v));
        auto deq2 = dequantize(mm, gemm2, migraphx::shape::half_type);
        mm->add_return({deq2});
    }
    migraphx::program p2 = p1;
    run_pass(p1, {.attn_enabled = true});
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(transposed_attention)
{
    migraphx::shape query_shape{migraphx::shape::half_type, {1, 4, 400, 32}};
    migraphx::shape key_shape{migraphx::shape::half_type, {1, 4, 32, 400}};
    migraphx::shape value_shape{migraphx::shape::half_type, {1, 4, 32, 400}};
    migraphx::shape softmax_shape{migraphx::shape::half_type, {1, 4, 400, 400}};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto q    = mm->add_parameter("q", query_shape);
        auto k    = mm->add_parameter("k", key_shape);
        auto v    = mm->add_parameter("v", value_shape);
        auto dot1 = mm->add_instruction(migraphx::make_op("dot"), q, k);
        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), dot1);
        rmax      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", softmax_shape.lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), dot1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", softmax_shape.lens()}}), rsum);
        auto div                = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto transposed_softmax = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), div);
        auto dot2 = mm->add_instruction(migraphx::make_op("dot"), v, transposed_softmax);
        mm->add_return({dot2});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto q   = mm->add_parameter("q", query_shape);
        auto k   = mm->add_parameter("k", key_shape);
        auto v   = mm->add_parameter("v", value_shape);
        auto transposed_v =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), v);
        auto group = add_group(
            p2, "main:attn0", "attention", {q, k, transposed_v}, [=](auto* gm, const auto& inputs) {
                auto dot1 = gm->add_instruction(migraphx::make_op("dot"), inputs[0], inputs[1]);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), dot1);
                rmax = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", softmax_shape.lens()}}),
                    rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), dot1, rmax);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                rsum = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", softmax_shape.lens()}}),
                    rsum);
                auto div  = gm->add_instruction(migraphx::make_op("div"), exp, rsum);
                auto dot2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs[2]);
                return std::vector<migraphx::instruction_ref>{dot2};
            });
        auto result = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), group);
        mm->add_return({result});
    }
    EXPECT(p1.sort() == p2.sort());
}

// Packed post-RoPE query and key, with the grouped key/value head repeat, as fused
// from the decode graphs of Deepseek, llama3.1, qwen3, and SmolVLM. Flash decoding
// stays off: the pass is asked only to fuse the attention.
TEST_CASE(kv_cache_attention_packed_gqa)
{
    // q_heads 4, kv_heads 2, head 4, cache length 8. The packed tensor is Q then K.
    migraphx::shape s_half{migraphx::shape::half_type, {1}};
    migraphx::shape s_range{migraphx::shape::int32_type, {8}};
    migraphx::shape s_sl{migraphx::shape::int32_type, {1}};
    migraphx::shape s_rope{migraphx::shape::half_type, {1, 6, 1, 4}};
    migraphx::shape s_cur_v{migraphx::shape::half_type, {1, 2, 1, 4}};
    migraphx::shape s_cache{migraphx::shape::half_type, {1, 2, 8, 4}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto ninf =
            mm->add_literal(migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
        auto scale = mm->add_literal(migraphx::literal{s_half, {0.5}});
        auto range = mm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
        auto sl    = mm->add_parameter("sl", s_sl);
        auto rope  = mm->add_parameter("rope", s_rope);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur_v);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_v, sl, past_v);
        auto slc_q = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), rope);
        auto unsq_v = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {2}}, {"steps", {}}}), cpp_v);
        auto bc_v = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 8, 4}}}), unsq_v);
        auto rsp_v =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 8, 4}}}), bc_v);
        auto unsq_k = mm->add_instruction(
            migraphx::make_op("unsqueeze", {{"axes", {2}}, {"steps", {}}}), cpp_k);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}), unsq_k);
        auto bc_k = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 4, 8}}}), tsp_k);
        auto rsp_k =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 4, 8}}}), bc_k);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), slc_q, rsp_k);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), ninf);
        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), scale);
        auto cvt_scores = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), gemm1);
        auto cvt_scale = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_scale);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
        auto bc_sl =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8}}}), sl);
        auto grtr     = mm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
        auto cvt_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), cvt_grtr);
        auto cvt_ninf = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_ninf);
        auto mask    = mm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
        auto rdc_max = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mask);
        auto bc_rm   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), rdc_sum);
        auto div    = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto cvt_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), cvt_sm, rsp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 16}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(p1, {.attn_enabled = true});

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto sl    = mm->add_parameter("sl", s_sl);
        auto rope  = mm->add_parameter("rope", s_rope);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur_v);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_v, sl, past_v);
        auto group = add_group(
            p2,
            "main:attn0",
            "kv_cache_attention",
            {rope, cpp_v, cpp_k, sl},
            [=](auto* gm, const auto& inputs) {
                auto ninf = gm->add_literal(
                    migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
                auto scale = gm->add_literal(migraphx::literal{s_half, {0.5}});
                auto range = gm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
                auto slc_q = gm->add_instruction(
                    migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}),
                    inputs.at(0));
                auto unsq_v = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {2}}, {"steps", {}}}), inputs.at(1));
                auto bc_v = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 8, 4}}}), unsq_v);
                auto rsp_v = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 4, 8, 4}}}), bc_v);
                auto unsq_k = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {2}}, {"steps", {}}}), inputs.at(2));
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}), unsq_k);
                auto bc_k = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 4, 8}}}), tsp_k);
                auto rsp_k = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 4, 4, 8}}}), bc_k);
                auto gemm1   = gm->add_instruction(migraphx::make_op("dot"), slc_q, rsp_k);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), ninf);
                auto bc_scale = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), scale);
                auto cvt_scores = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    gemm1);
                auto cvt_scale = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    bc_scale);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
                auto bc_sl  = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {8}}}), inputs.at(3));
                auto grtr     = gm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
                auto cvt_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), cvt_grtr);
                auto cvt_ninf = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    bc_ninf);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
                auto rdc_max =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mask);
                auto bc_rm = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), rdc_max);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), mask, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rdc_sum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), rdc_sum);
                auto div    = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto cvt_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2   = gm->add_instruction(migraphx::make_op("dot"), cvt_sm, rsp_v);
                auto tsp_out = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
                auto rsp_out = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 1, 16}}}), tsp_out);
                return std::vector<migraphx::instruction_ref>{rsp_out};
            });
        mm->add_return({group, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// GQA cache (4 q heads, 2 kv heads). The cache is split along the sequence and each
// chunk keeps the kv head repeat, so rocMLIR sees GQA + split-kv.
TEST_CASE(kv_flash_decoding_packed_gqa)
{
    migraphx::shape s_half{migraphx::shape::half_type, {1}};
    migraphx::shape s_range{migraphx::shape::int32_type, {8}};
    migraphx::shape s_sl{migraphx::shape::int32_type, {1}};
    migraphx::shape s_rope{migraphx::shape::half_type, {1, 6, 1, 4}};
    migraphx::shape s_cur_v{migraphx::shape::half_type, {1, 2, 1, 4}};
    migraphx::shape s_cache{migraphx::shape::half_type, {1, 2, 8, 4}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto ninf =
            mm->add_literal(migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
        auto scale = mm->add_literal(migraphx::literal{s_half, {0.5}});
        auto range = mm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
        auto sl    = mm->add_parameter("sl", s_sl);
        auto rope  = mm->add_parameter("rope", s_rope);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur_v);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_v, sl, past_v);
        auto slc_q = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), rope);
        auto unsq_v = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), cpp_v);
        auto bc_v   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 8, 4}}}), unsq_v);
        auto rsp_v =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 8, 4}}}), bc_v);
        auto unsq_k = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), cpp_k);
        auto tsp_k  = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}), unsq_k);
        auto bc_k = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 4, 8}}}), tsp_k);
        auto rsp_k =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 4, 8}}}), bc_k);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), slc_q, rsp_k);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), ninf);
        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), scale);
        auto cvt_scores = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), gemm1);
        auto cvt_scale = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_scale);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
        auto bc_sl =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8}}}), sl);
        auto grtr     = mm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
        auto cvt_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), cvt_grtr);
        auto cvt_ninf = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_ninf);
        auto mask    = mm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
        auto rdc_max = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mask);
        auto bc_rm   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 1, 8}}}), rdc_sum);
        auto div    = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto cvt_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), cvt_sm, rsp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 16}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(
        p1, {.attn_enabled = true, .flash_decoding_enabled = true, .flash_decoding_num_splits = 2});

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto sl    = mm->add_parameter("sl", s_sl);
        auto rope  = mm->add_parameter("rope", s_rope);
        auto slc_k = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {6}}}), rope);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), slc_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur_v);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_v, sl, past_v);
        auto group = add_group(
            p2,
            "main:attn0_kv_flash_decoding",
            "kv_cache_attention",
            {rope, cpp_v, cpp_k, sl},
            [=](auto* gm, const auto& inputs) {
                auto ninf = gm->add_literal(
                    migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
                auto scale = gm->add_literal(migraphx::literal{s_half, {0.5}});
                auto range = gm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
                // K and V: split the sequence into 2 chunks, then repeat each kv head 2x
                // like the unsplit graph: [1, 2, 8, 4] -> [1, 2, 1, 2, 4, 4] -> [1, 4, 2, 4, 4]
                auto k_split = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 2, 1, 2, 4, 4}}}), inputs.at(2));
                auto k_tsp = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 3, 5, 4}}}), k_split);
                auto k_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 2, 4, 4}}}), k_tsp);
                auto k = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 4, 2, 4, 4}}}), k_bc);
                auto v_split = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 2, 1, 2, 4, 4}}}), inputs.at(1));
                auto v_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 2, 4, 4}}}),
                    v_split);
                auto v = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 4, 2, 4, 4}}}), v_bc);
                auto q = gm->add_instruction(
                    migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}),
                    inputs.at(0));
                auto q_unsq =
                    gm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), q);
                auto q_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 2, 1, 4}}}), q_unsq);
                auto gemm1   = gm->add_instruction(migraphx::make_op("dot"), q_bc, k);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 2, 1, 4}}}), ninf);
                auto bc_scale = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 2, 1, 4}}}), scale);
                auto cvt_scores = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    gemm1);
                auto cvt_scale = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    bc_scale);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
                auto bc_sl  = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {8}}}), inputs.at(3));
                auto grtr     = gm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
                auto cvt_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto mask_split =
                    gm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4}}}), cvt_grtr);
                auto mask_unsq = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1}}}), mask_split);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 2, 1, 4}}}),
                    mask_unsq);
                auto cvt_ninf = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    bc_ninf);
                auto where =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), where);
                auto bc_rm = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 2, 1, 4}}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), where, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {4}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 2, 1, 4}}}), rsum);
                auto div    = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto cvt_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), cvt_sm, v);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto lse   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, lse};
            });
        auto o_prime =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto k2_max    = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), lse);
        auto k2_max_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 2, 1, 1}}}), k2_max);
        auto k2_sub    = mm->add_instruction(migraphx::make_op("sub"), lse, k2_max_bc);
        auto k2_exp    = mm->add_instruction(migraphx::make_op("exp"), k2_sub);
        auto k2_exp_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 2, 1, 4}}}), k2_exp);
        auto k2_cvt = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), k2_exp_bc);
        auto k2_mul = mm->add_instruction(migraphx::make_op("mul"), o_prime, k2_cvt);
        auto k2_num = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_mul);
        auto k2_den = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_cvt);
        auto k2_div = mm->add_instruction(migraphx::make_op("div"), k2_num, k2_den);
        auto squeezed = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), k2_div);
        auto tsp_out  = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), squeezed);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 16}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// One key/value head per query head. K is a transpose of the cache and V is the cache.
TEST_CASE(kv_flash_decoding_nongrouped)
{
    migraphx::shape s_half{migraphx::shape::half_type, {1}};
    migraphx::shape s_range{migraphx::shape::int32_type, {8}};
    migraphx::shape s_sl{migraphx::shape::int32_type, {1}};
    migraphx::shape s_q{migraphx::shape::half_type, {1, 2, 1, 4}};
    migraphx::shape s_cur{migraphx::shape::half_type, {1, 2, 1, 4}};
    migraphx::shape s_cache{migraphx::shape::half_type, {1, 2, 8, 4}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto ninf =
            mm->add_literal(migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
        auto scale  = mm->add_literal(migraphx::literal{s_half, {0.5}});
        auto range  = mm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
        auto sl     = mm->add_parameter("sl", s_sl);
        auto q      = mm->add_parameter("q", s_q);
        auto cur_k  = mm->add_parameter("cur_k", s_cur);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_v, sl, past_v);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), q, tsp_k);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), ninf);
        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), scale);
        auto cvt_scores = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), gemm1);
        auto cvt_scale = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_scale);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
        auto bc_sl =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8}}}), sl);
        auto grtr     = mm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
        auto cvt_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), cvt_grtr);
        auto cvt_ninf = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_ninf);
        auto mask    = mm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
        auto rdc_max = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mask);
        auto bc_rm   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), rdc_sum);
        auto div    = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto cvt_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), cvt_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 8}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(
        p1, {.attn_enabled = true, .flash_decoding_enabled = true, .flash_decoding_num_splits = 2});

    migraphx::program p2;
    {
        auto* mm    = p2.get_main_module();
        auto sl     = mm->add_parameter("sl", s_sl);
        auto q      = mm->add_parameter("q", s_q);
        auto cur_k  = mm->add_parameter("cur_k", s_cur);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_v, sl, past_v);
        auto group = add_group(
            p2,
            "main:attn0_kv_flash_decoding",
            "kv_cache_attention",
            {cpp_k, q, sl, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto ninf = gm->add_literal(
                    migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
                auto scale  = gm->add_literal(migraphx::literal{s_half, {0.5}});
                auto range  = gm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
                auto q_unsq = gm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}),
                                                  inputs.at(1));
                auto q_bc   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), q_unsq);
                auto k_split = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 2, 2, 4, 4}}}), inputs.at(0));
                auto k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}), k_split);
                auto v = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 2, 2, 4, 4}}}), inputs.at(3));
                auto gemm1   = gm->add_instruction(migraphx::make_op("dot"), q_bc, k);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), ninf);
                auto bc_scale = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), scale);
                auto cvt_scores = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    gemm1);
                auto cvt_scale = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    bc_scale);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
                auto bc_sl  = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {8}}}), inputs.at(2));
                auto grtr     = gm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
                auto cvt_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto mask_split =
                    gm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4}}}), cvt_grtr);
                auto mask_unsq = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1}}}), mask_split);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}),
                    mask_unsq);
                auto cvt_ninf = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    bc_ninf);
                auto where =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), where);
                auto bc_rm = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), where, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {4}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), rsum);
                auto div    = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto cvt_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), cvt_sm, v);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto lse   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, lse};
            });
        auto o_prime =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto k2_max    = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), lse);
        auto k2_max_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 1}}}), k2_max);
        auto k2_sub    = mm->add_instruction(migraphx::make_op("sub"), lse, k2_max_bc);
        auto k2_exp    = mm->add_instruction(migraphx::make_op("exp"), k2_sub);
        auto k2_exp_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), k2_exp);
        auto k2_cvt = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), k2_exp_bc);
        auto k2_mul = mm->add_instruction(migraphx::make_op("mul"), o_prime, k2_cvt);
        auto k2_num = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_mul);
        auto k2_den = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_cvt);
        auto k2_div = mm->add_instruction(migraphx::make_op("div"), k2_num, k2_den);
        auto squeezed = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), k2_div);
        auto tsp_out  = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), squeezed);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 8}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// RoPE broadcasts a head-sized table onto the query. The table is a parameter so
// attention fusion leaves the broadcast in place. It does not carry the key
// sequence, so flash decoding still splits the cache.
TEST_CASE(kv_flash_decoding_query_broadcast)
{
    migraphx::shape s_half{migraphx::shape::half_type, {1}};
    migraphx::shape s_cos{migraphx::shape::half_type, {4}};
    migraphx::shape s_range{migraphx::shape::int32_type, {8}};
    migraphx::shape s_sl{migraphx::shape::int32_type, {1}};
    migraphx::shape s_q{migraphx::shape::half_type, {1, 2, 1, 4}};
    migraphx::shape s_cur{migraphx::shape::half_type, {1, 2, 1, 4}};
    migraphx::shape s_cache{migraphx::shape::half_type, {1, 2, 8, 4}};

    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto ninf =
            mm->add_literal(migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
        auto scale  = mm->add_literal(migraphx::literal{s_half, {0.5}});
        auto cos    = mm->add_parameter("cos", s_cos);
        auto range  = mm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
        auto sl     = mm->add_parameter("sl", s_sl);
        auto q      = mm->add_parameter("q", s_q);
        auto cur_k  = mm->add_parameter("cur_k", s_cur);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_v, sl, past_v);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto bc_q = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 3}, {"out_lens", {1, 2, 1, 4}}}), cos);
        auto rot_q   = mm->add_instruction(migraphx::make_op("mul"), q, bc_q);
        auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), rot_q, tsp_k);
        auto bc_ninf = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), ninf);
        auto bc_scale = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), scale);
        auto cvt_scores = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), gemm1);
        auto cvt_scale = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_scale);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
        auto bc_sl =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8}}}), sl);
        auto grtr     = mm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
        auto cvt_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), cvt_grtr);
        auto cvt_ninf = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_ninf);
        auto mask    = mm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
        auto rdc_max = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mask);
        auto bc_rm   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), rdc_sum);
        auto div    = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto cvt_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), cvt_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 8}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    run_pass(
        p1, {.attn_enabled = true, .flash_decoding_enabled = true, .flash_decoding_num_splits = 2});

    migraphx::program p2;
    {
        auto* mm    = p2.get_main_module();
        auto cos    = mm->add_parameter("cos", s_cos);
        auto sl     = mm->add_parameter("sl", s_sl);
        auto q      = mm->add_parameter("q", s_q);
        auto cur_k  = mm->add_parameter("cur_k", s_cur);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), cur_v, sl, past_v);
        auto group = add_group(
            p2,
            "main:attn0_kv_flash_decoding",
            "kv_cache_attention",
            {cpp_k, cos, q, sl, cpp_v},
            [=](auto* gm, const auto& inputs) {
                auto ninf = gm->add_literal(
                    migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
                auto scale = gm->add_literal(migraphx::literal{s_half, {0.5}});
                auto range = gm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
                auto bc_q  = gm->add_instruction(
                    migraphx::make_op("broadcast", {{"axis", 3}, {"out_lens", {1, 2, 1, 4}}}),
                    inputs.at(1));
                auto rot_q = gm->add_instruction(migraphx::make_op("mul"), inputs.at(2), bc_q);
                auto q_unsq =
                    gm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), rot_q);
                auto q_bc = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), q_unsq);
                auto k_split = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 2, 2, 4, 4}}}), inputs.at(0));
                auto k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}), k_split);
                auto v = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 2, 2, 4, 4}}}), inputs.at(4));
                auto gemm1   = gm->add_instruction(migraphx::make_op("dot"), q_bc, k);
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), ninf);
                auto bc_scale = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), scale);
                auto cvt_scores = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    gemm1);
                auto cvt_scale = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    bc_scale);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
                auto bc_sl  = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {8}}}), inputs.at(3));
                auto grtr     = gm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
                auto cvt_grtr = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
                    grtr);
                auto mask_split =
                    gm->add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4}}}), cvt_grtr);
                auto mask_unsq = gm->add_instruction(
                    migraphx::make_op("unsqueeze", {{"axes", {1}}}), mask_split);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}),
                    mask_unsq);
                auto cvt_ninf = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
                    bc_ninf);
                auto where =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), where);
                auto bc_rm = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), where, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {4}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), rsum);
                auto div    = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto cvt_sm = gm->add_instruction(
                    migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}),
                    div);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), cvt_sm, v);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto lse   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, lse};
            });
        auto o_prime =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto k2_max    = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), lse);
        auto k2_max_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 1}}}), k2_max);
        auto k2_sub    = mm->add_instruction(migraphx::make_op("sub"), lse, k2_max_bc);
        auto k2_exp    = mm->add_instruction(migraphx::make_op("exp"), k2_sub);
        auto k2_exp_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 2, 1, 4}}}), k2_exp);
        auto k2_cvt = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), k2_exp_bc);
        auto k2_mul = mm->add_instruction(migraphx::make_op("mul"), o_prime, k2_cvt);
        auto k2_num = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_mul);
        auto k2_den = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_cvt);
        auto k2_div = mm->add_instruction(migraphx::make_op("div"), k2_num, k2_den);
        auto squeezed = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), k2_div);
        auto tsp_out  = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), squeezed);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 8}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
    }
    EXPECT(p1.sort() == p2.sort());
}

// The scale is a parameter with the score shape and is multiplied into the first
// dot directly. Its uses are split inside the module; the group input is not.
TEST_CASE(kv_flash_decoding_score_scale_param)
{
    migraphx::shape s_q{migraphx::shape::half_type, {1, 4, 1, 4}};
    migraphx::shape s_cache{migraphx::shape::half_type, {1, 4, 8, 4}};
    migraphx::shape s_scale{migraphx::shape::half_type, {1, 4, 1, 8}};
    const std::vector<std::size_t> split = {1, 4, 2, 1, 4};

    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto q     = mm->add_parameter("q", s_q);
        auto k     = mm->add_parameter("k", s_cache);
        auto v     = mm->add_parameter("v", s_cache);
        auto scale = mm->add_parameter("scale", s_scale);
        auto group = add_group(
            p1, "attn0", "kv_cache_attention", {q, k, v, scale}, [=](auto* gm, const auto& inputs) {
                auto tsp_k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), inputs.at(1));
                auto gemm1  = gm->add_instruction(migraphx::make_op("dot"), inputs.at(0), tsp_k);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, inputs.at(3));
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), scaled);
                auto bc_rm = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s_scale.lens()}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), scaled, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s_scale.lens()}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, inputs.at(2));
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group});
    }
    run_pass(
        p1,
        {.attn_enabled = false, .flash_decoding_enabled = true, .flash_decoding_num_splits = 2});

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto q     = mm->add_parameter("q", s_q);
        auto k     = mm->add_parameter("k", s_cache);
        auto v     = mm->add_parameter("v", s_cache);
        auto scale = mm->add_parameter("scale", s_scale);
        auto group = add_group(
            p2,
            "attn0_kv_flash_decoding",
            "kv_cache_attention",
            {q, k, v, scale},
            [=](auto* gm, const auto& inputs) {
                auto q_unsq = gm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}),
                                                  inputs.at(0));
                auto q_bc   = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", split}}), q_unsq);
                auto k_split = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 4, 2, 4, 4}}}), inputs.at(1));
                auto k = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}), k_split);
                auto v_split = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 4, 2, 4, 4}}}), inputs.at(2));
                auto scale_reshape = gm->add_instruction(
                    migraphx::make_op("reshape", {{"dims", {1, 4, 1, 2, 4}}}), inputs.at(3));
                auto scale_split = gm->add_instruction(
                    migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2, 4}}}),
                    scale_reshape);
                auto gemm1  = gm->add_instruction(migraphx::make_op("dot"), q_bc, k);
                auto scaled = gm->add_instruction(migraphx::make_op("mul"), gemm1, scale_split);
                auto rmax =
                    gm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), scaled);
                auto bc_rm = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", split}}), rmax);
                auto sub = gm->add_instruction(migraphx::make_op("sub"), scaled, bc_rm);
                auto exp = gm->add_instruction(migraphx::make_op("exp"), sub);
                auto rsum =
                    gm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {4}}}), exp);
                auto bc_rs = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", split}}), rsum);
                auto div   = gm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), div, v_split);
                auto log   = gm->add_instruction(migraphx::make_op("log"), rsum);
                auto lse   = gm->add_instruction(migraphx::make_op("add"), rmax, log);
                return std::vector<migraphx::instruction_ref>{gemm2, lse};
            });
        auto o_prime =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), group);
        auto lse = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), group);
        auto k2_max    = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {2}}}), lse);
        auto k2_max_bc = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 2, 1, 1}}}), k2_max);
        auto k2_sub = mm->add_instruction(migraphx::make_op("sub"), lse, k2_max_bc);
        auto k2_exp = mm->add_instruction(migraphx::make_op("exp"), k2_sub);
        auto k2_exp_bc =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", split}}), k2_exp);
        auto k2_cvt = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), k2_exp_bc);
        auto k2_mul = mm->add_instruction(migraphx::make_op("mul"), o_prime, k2_cvt);
        auto k2_num = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_mul);
        auto k2_den = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), k2_cvt);
        auto k2_div = mm->add_instruction(migraphx::make_op("div"), k2_num, k2_den);
        auto squeezed = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), k2_div);
        mm->add_return({squeezed});
    }
    EXPECT(p1.sort() == p2.sort());
}

// Head width equals the cache length, so this query broadcast has the score shape.
// Flash decoding leaves the module unchanged.
TEST_CASE(kv_flash_decoding_query_score_shape)
{
    migraphx::shape s_q{migraphx::shape::half_type, {1, 2, 1, 8}};
    migraphx::shape s_kv{migraphx::shape::half_type, {1, 2, 8, 8}};
    migraphx::shape s_cos{migraphx::shape::half_type, {8}};

    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto q     = mm->add_parameter("q", s_q);
        auto k     = mm->add_parameter("k", s_kv);
        auto v     = mm->add_parameter("v", s_kv);
        auto cos   = mm->add_parameter("cos", s_cos);
        auto group = add_group(
            p1, "attn0", "kv_cache_attention", {q, k, v, cos}, [=](auto* gm, const auto& inputs) {
                auto bc_q = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s_q.lens()}}), inputs.at(3));
                auto rot   = gm->add_instruction(migraphx::make_op("mul"), inputs.at(0), bc_q);
                auto gemm1 = gm->add_instruction(migraphx::make_op("dot"), rot, inputs.at(1));
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), gemm1, inputs.at(2));
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group});
    }
    migraphx::program p2 = p1;
    run_pass(
        p1,
        {.attn_enabled = false, .flash_decoding_enabled = true, .flash_decoding_num_splits = 2});
    EXPECT(p1.sort() == p2.sort());
}

// The range is {1, N} and is compared before it is broadcast to the scores.
// Flash decoding leaves the module unchanged.
TEST_CASE(kv_flash_decoding_range_before_scores)
{
    migraphx::shape s_q{migraphx::shape::half_type, {1, 2, 1, 8}};
    migraphx::shape s_kv{migraphx::shape::half_type, {1, 2, 8, 8}};
    migraphx::shape s_range{migraphx::shape::int32_type, {1, 8}};
    migraphx::shape s_sl{migraphx::shape::int32_type, {1}};
    migraphx::shape s_half{migraphx::shape::half_type, {1}};

    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto q     = mm->add_parameter("q", s_q);
        auto k     = mm->add_parameter("k", s_kv);
        auto v     = mm->add_parameter("v", s_kv);
        auto sl    = mm->add_parameter("sl", s_sl);
        auto group = add_group(
            p1, "attn0", "kv_cache_attention", {q, k, v, sl}, [=](auto* gm, const auto& inputs) {
                auto range = gm->add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
                auto ninf  = gm->add_literal(
                    migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
                auto bc_ninf = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s_q.lens()}}), ninf);
                auto gemm1 =
                    gm->add_instruction(migraphx::make_op("dot"), inputs.at(0), inputs.at(1));
                auto bc_sl = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", {1, 8}}}), inputs.at(3));
                auto grtr    = gm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
                auto bc_grtr = gm->add_instruction(
                    migraphx::make_op("multibroadcast", {{"out_lens", s_q.lens()}}), grtr);
                auto mask =
                    gm->add_instruction(migraphx::make_op("where"), bc_grtr, bc_ninf, gemm1);
                auto gemm2 = gm->add_instruction(migraphx::make_op("dot"), mask, inputs.at(2));
                return std::vector<migraphx::instruction_ref>{gemm2};
            });
        mm->add_return({group});
    }
    migraphx::program p2 = p1;
    run_pass(
        p1,
        {.attn_enabled = false, .flash_decoding_enabled = true, .flash_decoding_num_splits = 2});
    EXPECT(p1.sort() == p2.sort());
}

// A transposed value head dim past attn_max_head_dim will not be fused, so the
// attention block must not be rewritten into canonical form either
TEST_CASE(transposed_attention_large_head_dim)
{
    migraphx::shape query_shape{migraphx::shape::half_type, {1, 4, 400, 32}};
    migraphx::shape key_shape{migraphx::shape::half_type, {1, 4, 32, 400}};
    migraphx::shape value_shape{migraphx::shape::half_type, {1, 4, 512, 400}};
    migraphx::shape softmax_shape{migraphx::shape::half_type, {1, 4, 400, 400}};

    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto q    = mm->add_parameter("q", query_shape);
        auto k    = mm->add_parameter("k", key_shape);
        auto v    = mm->add_parameter("v", value_shape);
        auto dot1 = mm->add_instruction(migraphx::make_op("dot"), q, k);
        auto rmax = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), dot1);
        rmax      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", softmax_shape.lens()}}), rmax);
        auto sub  = mm->add_instruction(migraphx::make_op("sub"), dot1, rmax);
        auto exp  = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        rsum      = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", softmax_shape.lens()}}), rsum);
        auto div                = mm->add_instruction(migraphx::make_op("div"), exp, rsum);
        auto transposed_softmax = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), div);
        auto dot2 = mm->add_instruction(migraphx::make_op("dot"), v, transposed_softmax);
        mm->add_return({dot2});
    }
    migraphx::program p2 = p1;
    run_pass(p1, {.attn_enabled = true});
    EXPECT(p1.sort() == p2.sort());
}

// One kv-cache attention layer, as in kv_flash_decoding_nongrouped: two query heads,
// head size 4, cache length 8, masked by the past length sl. Ungrouped by default;
// grouped has one kv head, repeated for both query heads.
static migraphx::instruction_ref add_kv_attention_layer(migraphx::module& m,
                                                        migraphx::instruction_ref sl,
                                                        const std::string& prefix,
                                                        bool grouped = false)
{
    const std::size_t kv_heads = grouped ? 1 : 2;
    migraphx::shape s_half{migraphx::shape::half_type, {1}};
    migraphx::shape s_range{migraphx::shape::int32_type, {8}};
    migraphx::shape s_q{migraphx::shape::half_type, {1, 2, 1, 4}};
    migraphx::shape s_cur{migraphx::shape::half_type, {1, kv_heads, 1, 4}};
    migraphx::shape s_cache{migraphx::shape::half_type, {1, kv_heads, 8, 4}};

    auto ninf = m.add_literal(migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
    auto scale  = m.add_literal(migraphx::literal{s_half, {0.5}});
    auto range  = m.add_literal(migraphx::literal{s_range, {0, 1, 2, 3, 4, 5, 6, 7}});
    auto q      = m.add_parameter(prefix + "q", s_q);
    auto cur_k  = m.add_parameter(prefix + "cur_k", s_cur);
    auto past_k = m.add_parameter(prefix + "past_k", s_cache);
    auto cpp_k  = m.add_instruction(
        migraphx::make_op("concat_past_present", {{"kv_num_heads", kv_heads}}), cur_k, sl, past_k);
    auto cur_v  = m.add_parameter(prefix + "cur_v", s_cur);
    auto past_v = m.add_parameter(prefix + "past_v", s_cache);
    auto cpp_v  = m.add_instruction(
        migraphx::make_op("concat_past_present", {{"kv_num_heads", kv_heads}}), cur_v, sl, past_v);
    migraphx::instruction_ref tsp_k;
    if(grouped)
    {
        auto unsq_k = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), cpp_k);
        auto t_k    = m.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}), unsq_k);
        auto bc_k = m.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 2, 4, 8}}}), t_k);
        tsp_k = m.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 4, 8}}}), bc_k);
        auto unsq_v = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), cpp_v);
        auto bc_v   = m.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 2, 8, 4}}}), unsq_v);
        cpp_v = m.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 8, 4}}}), bc_v);
    }
    else
    {
        tsp_k = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                  cpp_k);
    }
    auto gemm1 = m.add_instruction(migraphx::make_op("dot"), q, tsp_k);
    auto bc_ninf =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), ninf);
    auto bc_scale =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), scale);
    auto cvt_scores = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), gemm1);
    auto cvt_scale = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_scale);
    auto scaled   = m.add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
    auto bc_sl    = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8}}}), sl);
    auto grtr     = m.add_instruction(migraphx::make_op("greater"), range, bc_sl);
    auto cvt_grtr = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
    auto bc_grtr = m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), cvt_grtr);
    auto cvt_ninf = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_ninf);
    auto mask    = m.add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
    auto rdc_max = m.add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mask);
    auto bc_rm   = m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), rdc_max);
    auto sub     = m.add_instruction(migraphx::make_op("sub"), mask, bc_rm);
    auto exp     = m.add_instruction(migraphx::make_op("exp"), sub);
    auto rdc_sum = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
    auto bc_rs   = m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 1, 8}}}), rdc_sum);
    auto div    = m.add_instruction(migraphx::make_op("div"), exp, bc_rs);
    auto cvt_sm = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
    auto gemm2 = m.add_instruction(migraphx::make_op("dot"), cvt_sm, cpp_v);
    auto tsp_out =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
    return m.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 8}}}), tsp_out);
}

// Split selection without a forced split: the cache length of 8 splits in 2 with
// these settings, and min_past picks the split from past length 4 up.
static migraphx::fuse_attention kv_select_options(std::size_t min_past,
                                                   std::size_t min_kv_width = 0)
{
    return {.attn_enabled                   = true,
            .flash_decoding_threshold       = 8,
            .flash_decoding_max_splits      = 2,
            .flash_decoding_min_chunk_size  = 4,
            .kv_flash_decoding_min_past     = min_past,
            .kv_flash_decoding_min_kv_width = min_kv_width};
}

static std::vector<migraphx::instruction_ref> find_all_named(const migraphx::module& m,
                                                             const std::string& name)
{
    std::vector<migraphx::instruction_ref> result;
    for(auto ins : migraphx::iterator_for(m))
    {
        if(ins->name() == name)
            result.push_back(ins);
    }
    return result;
}

// The name of the module run by the only group in m
static std::string group_module_name(const migraphx::module& m)
{
    auto groups = find_all_named(m, "group");
    if(groups.size() != 1)
        return "";
    return groups.front()->module_inputs().front()->name();
}

// The attention keeps its unsplit form and gains a split form; select_module_index
// runs the split form when the past length reaches min_past.
TEST_CASE(kv_flash_decoding_select)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto sl  = mm->add_parameter("sl", migraphx::shape{migraphx::shape::int32_type, {1}});
    mm->add_return({add_kv_attention_layer(*mm, sl, "")});
    run_pass(p, kv_select_options(4));

    EXPECT(find_all_named(*mm, "group").empty());
    auto selects = find_all_named(*mm, "select_module_index");
    EXPECT(selects.size() == 1);
    auto select = selects.front();
    EXPECT(select->module_inputs().size() == 2);
    EXPECT(group_module_name(*select->module_inputs().at(0)) == "main:attn0");
    EXPECT(group_module_name(*select->module_inputs().at(1)) == "main:attn0_kv_flash_decoding");
    EXPECT(select->outputs().size() == 1 and select->outputs().front()->name() == "get_tuple_elem");

    // index = convert(greater(convert(sl), 3)), 1 from past length 4 up
    auto index = select->inputs().front();
    EXPECT(index->name() == "convert");
    EXPECT(index->get_shape() == migraphx::shape{migraphx::shape::int64_type, {1}});
    auto cmp = index->inputs().front();
    EXPECT(cmp->name() == "greater");
    EXPECT(cmp->inputs().front()->name() == "convert");
    EXPECT(cmp->inputs().front()->inputs().front() == sl);
    EXPECT(cmp->inputs().back()->get_literal() ==
           migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {3}});
}

// Layers that read the same past length share one index, so the gpu reads it back once
TEST_CASE(kv_flash_decoding_select_shared_index)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto sl     = mm->add_parameter("sl", migraphx::shape{migraphx::shape::int32_type, {1}});
    auto layer0 = add_kv_attention_layer(*mm, sl, "l0_");
    auto layer1 = add_kv_attention_layer(*mm, sl, "l1_");
    mm->add_return({layer0, layer1});
    run_pass(p, kv_select_options(4));

    auto selects = find_all_named(*mm, "select_module_index");
    EXPECT(selects.size() == 2);
    EXPECT(selects.front()->inputs().front() == selects.back()->inputs().front());
}

// A past length of at most 7 fits the cache, so with min_past 8 the split would never
// run: the attention is left as it is, without a select
TEST_CASE(kv_flash_decoding_select_short_cache)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto sl  = mm->add_parameter("sl", migraphx::shape{migraphx::shape::int32_type, {1}});
    mm->add_return({add_kv_attention_layer(*mm, sl, "")});
    run_pass(p, kv_select_options(8));

    EXPECT(find_all_named(*mm, "select_module_index").empty());
    EXPECT(group_module_name(*mm) == "main:attn0");
}

// The literal a select's index compares the past length against: min_past - 1
static int64_t select_last_short(migraphx::instruction_ref select)
{
    auto cmp = select->inputs().front()->inputs().front();
    return cmp->inputs().back()->get_literal().at<int64_t>();
}

// kv width = kv heads x head size: 8 for the ungrouped layer, 4 for the grouped one
// (two query heads over one kv head). An attention below min_kv_width is left
// unsplit, without a select, while a wide enough one gets its select.
TEST_CASE(kv_flash_decoding_select_min_kv_width)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    auto sl      = mm->add_parameter("sl", migraphx::shape{migraphx::shape::int32_type, {1}});
    auto grouped = add_kv_attention_layer(*mm, sl, "g_", true);
    auto plain   = add_kv_attention_layer(*mm, sl, "p_");
    mm->add_return({grouped, plain});
    run_pass(p, kv_select_options(4, 8));

    auto selects = find_all_named(*mm, "select_module_index");
    EXPECT(selects.size() == 1);
    EXPECT(select_last_short(selects.front()) == 3);
    EXPECT(migraphx::reaches(selects.front(), mm->get_returns().at(1)));
    EXPECT(find_all_named(*mm, "group").size() == 1);
}

// The grouped layer's width is its kv heads x head size (4), not the repeated heads' (8)
TEST_CASE(kv_flash_decoding_select_min_kv_width_grouped)
{
    for(std::size_t width : {4, 5})
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto sl  = mm->add_parameter("sl", migraphx::shape{migraphx::shape::int32_type, {1}});
        mm->add_return({add_kv_attention_layer(*mm, sl, "", true)});
        run_pass(p, kv_select_options(4, width));
        EXPECT(find_all_named(*mm, "select_module_index").size() == (width <= 4 ? 1 : 0));
    }
}

// min_kv_width 0 splits every size
TEST_CASE(kv_flash_decoding_select_min_kv_width_off)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto sl  = mm->add_parameter("sl", migraphx::shape{migraphx::shape::int32_type, {1}});
    mm->add_return({add_kv_attention_layer(*mm, sl, "", true)});
    run_pass(p, kv_select_options(4, 0));
    EXPECT(find_all_named(*mm, "select_module_index").size() == 1);
}

// A forced split is not filtered by size
TEST_CASE(kv_flash_decoding_forced_split_ignores_min_kv_width)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto sl  = mm->add_parameter("sl", migraphx::shape{migraphx::shape::int32_type, {1}});
    mm->add_return({add_kv_attention_layer(*mm, sl, "", true)});
    auto options                      = kv_select_options(0, 1000);
    options.flash_decoding_num_splits = 2;
    run_pass(p, options);
    EXPECT(group_module_name(*mm) == "main:attn0_kv_flash_decoding");
}

int main(int argc, const char* argv[])
{
    test::run(argc, argv);
    return 0;
}
