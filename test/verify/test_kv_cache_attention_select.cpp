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
#include <migraphx/program.hpp>
#include <migraphx/make_op.hpp>
#include <limits>
#include <numeric>
#include <vector>

// Ungrouped kv-cache attention with a cache longer than the gpu target's default
// kv_flash_decoding_min_past (1024), and 8 heads of size 128 to reach its default
// kv_flash_decoding_min_kv_width (1024), so the gpu compiles the unsplit and the split
// attention behind select_module_index. The fixed past length picks one per run:
// 100 runs the unsplit attention, 6000 the split one. The reference target does not
// fuse attention.
template <int PastLength>
struct test_kv_cache_attention_select : verify_program<test_kv_cache_attention_select<PastLength>>
{
    static constexpr std::size_t cache_length = 8192;
    static constexpr std::size_t heads        = 8;
    static constexpr std::size_t head_size    = 128;

    migraphx::parameter_map get_inputs() const
    {
        return {{"sl", migraphx::fill_argument({migraphx::shape::int32_type, {1}}, PastLength)}};
    }

    migraphx::program create_program() const
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        migraphx::shape s_half{migraphx::shape::half_type, {1}};
        migraphx::shape s_range{migraphx::shape::int32_type, {cache_length}};
        migraphx::shape s_sl{migraphx::shape::int32_type, {1}};
        migraphx::shape s_q{migraphx::shape::half_type, {1, heads, 1, head_size}};
        migraphx::shape s_cur{migraphx::shape::half_type, {1, heads, 1, head_size}};
        migraphx::shape s_cache{migraphx::shape::half_type, {1, heads, cache_length, head_size}};
        const std::vector<std::size_t> scores{1, heads, 1, cache_length};

        std::vector<int> positions(cache_length);
        std::iota(positions.begin(), positions.end(), 0);
        auto ninf =
            mm->add_literal(migraphx::literal{s_half, {-std::numeric_limits<float>::infinity()}});
        auto scale  = mm->add_literal(migraphx::literal{s_half, {0.125}});
        auto range  = mm->add_literal(migraphx::literal{s_range, positions});
        auto sl     = mm->add_parameter("sl", s_sl);
        auto q      = mm->add_parameter("q", s_q);
        auto cur_k  = mm->add_parameter("cur_k", s_cur);
        auto past_k = mm->add_parameter("past_k", s_cache);
        auto cpp_k  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", heads}}), cur_k, sl, past_k);
        auto cur_v  = mm->add_parameter("cur_v", s_cur);
        auto past_v = mm->add_parameter("past_v", s_cache);
        auto cpp_v  = mm->add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", heads}}), cur_v, sl, past_v);
        auto tsp_k = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), cpp_k);
        auto gemm1 = mm->add_instruction(migraphx::make_op("dot"), q, tsp_k);
        auto bc_ninf =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", scores}}), ninf);
        auto bc_scale =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", scores}}), scale);
        auto cvt_scores = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), gemm1);
        auto cvt_scale = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_scale);
        auto scaled = mm->add_instruction(migraphx::make_op("mul"), cvt_scores, cvt_scale);
        auto bc_sl  = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {cache_length}}}), sl);
        auto grtr     = mm->add_instruction(migraphx::make_op("greater"), range, bc_sl);
        auto cvt_grtr = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), grtr);
        auto bc_grtr = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores}}), cvt_grtr);
        auto cvt_ninf = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), bc_ninf);
        auto mask    = mm->add_instruction(migraphx::make_op("where"), bc_grtr, cvt_ninf, scaled);
        auto rdc_max = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {3}}}), mask);
        auto bc_rm   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores}}), rdc_max);
        auto sub     = mm->add_instruction(migraphx::make_op("sub"), mask, bc_rm);
        auto exp     = mm->add_instruction(migraphx::make_op("exp"), sub);
        auto rdc_sum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {3}}}), exp);
        auto bc_rs   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores}}), rdc_sum);
        auto div    = mm->add_instruction(migraphx::make_op("div"), exp, bc_rs);
        auto cvt_sm = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::half_type}}), div);
        auto gemm2   = mm->add_instruction(migraphx::make_op("dot"), cvt_sm, cpp_v);
        auto tsp_out = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), gemm2);
        auto rsp_out =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, heads * head_size}}}), tsp_out);
        mm->add_return({rsp_out, cpp_k, cpp_v});
        return p;
    }
};

template struct test_kv_cache_attention_select<100>;
template struct test_kv_cache_attention_select<6000>;
