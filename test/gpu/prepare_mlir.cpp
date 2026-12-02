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

#include <vector>
#include <cstdint>
#include <numeric>
#include <migraphx/gpu/prepare_mlir.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/module.hpp>
#include <migraphx/make_op.hpp>
#include <test.hpp>
#include "make_triangle_literal.hpp"

static void run_pass(migraphx::module& m)
{
    migraphx::run_passes(m, {migraphx::gpu::prepare_mlir{}, migraphx::dead_code_elimination{}});
}

// A non-standard-strided literal (as folded from a transposed constant, which mlir rejects) is
// rewritten to a standard shape, preserving the logical values.
TEST_CASE(nonstandard_literal_normalized)
{
    const auto f = migraphx::shape::float_type;

    migraphx::module m1;
    {
        migraphx::shape s{f, {2, 2}, {1, 2}};
        auto lit = m1.add_literal(migraphx::literal{s, {1, 3, 2, 4}});
        m1.add_return({lit});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto lit = m2.add_literal(migraphx::literal{migraphx::shape{f, {2, 2}}, {1, 3, 2, 4}});
        m2.add_return({lit});
    }

    EXPECT(m1.sort() == m2.sort());
}

// A unit-axis reduction cannot be collapsed into an empty-axes reduction. Keep it
// intact because reduce_any/all normalize values and reduce_max has an initializer.
TEST_CASE(reduce_unit_axis)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 32, 128, 1, 1}};

    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s);
        auto max = m1.add_instruction(migraphx::make_op("reduce_max", {{"axes", {4}}}), x);
        auto any = m1.add_instruction(migraphx::make_op("reduce_any", {{"axes", {4}}}), x);
        auto all = m1.add_instruction(migraphx::make_op("reduce_all", {{"axes", {4}}}), x);
        m1.add_return({max, any, all});
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// An already-standard literal is left untouched.
TEST_CASE(standard_literal_unchanged)
{
    const auto f = migraphx::shape::float_type;

    migraphx::module m1;
    {
        auto lit = m1.add_literal(migraphx::literal{migraphx::shape{f, {2, 2}}, {1, 2, 3, 4}});
        m1.add_return({lit});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// The kv-cache mask sequence length is broadcast over the leading batch and
// heads dimensions in a separate step so rocMLIR can bind a {batch, heads}
// tensor that matches the attention batch.
TEST_CASE(kv_cache_mask_seq_len)
{
    const auto f = migraphx::shape::float_type;
    const auto i = migraphx::shape::int32_type;
    migraphx::shape ss{i, {1, 1}};
    migraphx::shape scores_s{f, {1, 3, 1, 4}};

    migraphx::module m1;
    {
        auto scores  = m1.add_parameter("scores", scores_s);
        auto seq_len = m1.add_parameter("seq_len", ss);
        auto iota    = m1.add_literal(migraphx::literal{migraphx::shape{i, {4}}, {0, 1, 2, 3}});
        auto biota   = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 1, 4}}}), iota);
        auto rsl = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 1}}}), seq_len);
        auto bsl = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {1, 1, 1, 4}}}), rsl);
        auto gt  = m1.add_instruction(migraphx::make_op("greater"), biota, bsl);
        auto cvt = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto bcond = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), cvt);
        auto ninf = m1.add_literal(migraphx::literal{migraphx::shape{f, {1}}, {-1e9f}});
        auto binf = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), ninf);
        auto w = m1.add_instruction(migraphx::make_op("where"), bcond, binf, scores);
        m1.add_return({w});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto scores  = m2.add_parameter("scores", scores_s);
        auto seq_len = m2.add_parameter("seq_len", ss);
        auto iota    = m2.add_literal(migraphx::literal{migraphx::shape{i, {4}}, {0, 1, 2, 3}});
        auto biota   = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), iota);
        auto flat = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1}}}), seq_len);
        auto lead =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 3}}}), flat);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2, 3}}}), lead);
        auto bsl  = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), unsq);
        auto gt  = m2.add_instruction(migraphx::make_op("greater"), biota, bsl);
        auto cvt = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto bcond = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), cvt);
        auto ninf = m2.add_literal(migraphx::literal{migraphx::shape{f, {1}}, {-1e9f}});
        auto binf = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), ninf);
        auto w = m2.add_instruction(migraphx::make_op("where"), bcond, binf, scores);
        m2.add_return({w});
    }

    EXPECT(m1.sort() == m2.sort());
}

// Running the pass a second time makes no further changes
TEST_CASE(kv_cache_mask_seq_len_idempotent)
{
    const auto f = migraphx::shape::float_type;
    const auto i = migraphx::shape::int32_type;
    migraphx::shape ss{i, {1, 1}};
    migraphx::shape scores_s{f, {1, 3, 1, 4}};

    migraphx::module m1;
    {
        auto scores  = m1.add_parameter("scores", scores_s);
        auto seq_len = m1.add_parameter("seq_len", ss);
        auto iota    = m1.add_literal(migraphx::literal{migraphx::shape{i, {4}}, {0, 1, 2, 3}});
        auto biota   = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 1, 4}}}), iota);
        auto rsl = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 1}}}), seq_len);
        auto bsl = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {1, 1, 1, 4}}}), rsl);
        auto gt  = m1.add_instruction(migraphx::make_op("greater"), biota, bsl);
        auto cvt = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto bcond = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), cvt);
        auto ninf = m1.add_literal(migraphx::literal{migraphx::shape{f, {1}}, {-1e9f}});
        auto binf = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), ninf);
        auto w = m1.add_instruction(migraphx::make_op("where"), bcond, binf, scores);
        m1.add_return({w});
    }
    run_pass(m1);
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// A batched sequence length holds one value per batch; it is broadcast over
// the heads only, so each batch keeps its own length after rocMLIR folds the
// heads into the attention batch.
TEST_CASE(kv_cache_mask_seq_len_batched)
{
    const auto f = migraphx::shape::float_type;
    const auto i = migraphx::shape::int32_type;
    migraphx::shape ss{i, {2, 1}};
    migraphx::shape scores_s{f, {2, 3, 1, 4}};

    migraphx::module m1;
    {
        auto scores  = m1.add_parameter("scores", scores_s);
        auto seq_len = m1.add_parameter("seq_len", ss);
        auto iota    = m1.add_literal(migraphx::literal{migraphx::shape{i, {4}}, {0, 1, 2, 3}});
        auto biota   = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), iota);
        auto rsl =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 1, 1}}}), seq_len);
        auto bsl = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), rsl);
        auto gt  = m1.add_instruction(migraphx::make_op("greater"), biota, bsl);
        auto cvt = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto ninf = m1.add_literal(migraphx::literal{migraphx::shape{f, {1}}, {-1e9f}});
        auto binf = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), ninf);
        auto w = m1.add_instruction(migraphx::make_op("where"), cvt, binf, scores);
        m1.add_return({w});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto scores  = m2.add_parameter("scores", scores_s);
        auto seq_len = m2.add_parameter("seq_len", ss);
        auto iota    = m2.add_literal(migraphx::literal{migraphx::shape{i, {4}}, {0, 1, 2, 3}});
        auto biota   = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), iota);
        auto flat = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1}}}), seq_len);
        auto lead =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3}}}), flat);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2, 3}}}), lead);
        auto bsl  = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), unsq);
        auto gt  = m2.add_instruction(migraphx::make_op("greater"), biota, bsl);
        auto cvt = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto ninf = m2.add_literal(migraphx::literal{migraphx::shape{f, {1}}, {-1e9f}});
        auto binf = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), ninf);
        auto w = m2.add_instruction(migraphx::make_op("where"), cvt, binf, scores);
        m2.add_return({w});
    }

    EXPECT(m1.sort() == m2.sort());
}

// A mask with no heads to broadcast over is left untouched
TEST_CASE(kv_cache_mask_seq_len_no_heads)
{
    const auto f = migraphx::shape::float_type;
    const auto i = migraphx::shape::int32_type;
    migraphx::shape ss{i, {1, 1}};
    migraphx::shape scores_s{f, {1, 1, 1, 4}};

    migraphx::module m1;
    {
        auto scores  = m1.add_parameter("scores", scores_s);
        auto seq_len = m1.add_parameter("seq_len", ss);
        auto iota    = m1.add_literal(migraphx::literal{migraphx::shape{i, {4}}, {0, 1, 2, 3}});
        auto biota   = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 1, 4}}}), iota);
        auto rsl = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 1}}}), seq_len);
        auto bsl = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {1, 1, 1, 4}}}), rsl);
        auto gt  = m1.add_instruction(migraphx::make_op("greater"), biota, bsl);
        auto cvt = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto ninf = m1.add_literal(migraphx::literal{migraphx::shape{f, {1}}, {-1e9f}});
        auto binf = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", scores_s.lens()}}), ninf);
        auto w = m1.add_instruction(migraphx::make_op("where"), cvt, binf, scores);
        m1.add_return({w});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// Scaled decode attention scores dot(q, k) under a kv-cache mask, with the
// sequence length already broadcast the way find_kv_cache_mask_seq_len leaves it
static void add_kv_cache_scores(migraphx::module& m, migraphx::instruction_ref q)
{
    const auto f      = migraphx::shape::float_type;
    const auto i      = migraphx::shape::int32_type;
    const auto& lens  = q->get_shape().lens();
    const auto batch  = lens[0];
    const auto heads  = lens[1];
    const auto seq    = lens[2];
    const auto dim    = lens[3];
    const auto kv_len = std::size_t{8};
    std::vector<std::size_t> scores_lens{batch, heads, seq, kv_len};

    auto k       = m.add_parameter("k", {f, {batch, heads, dim, kv_len}});
    auto seq_len = m.add_parameter("seq_len", {i, {batch, 1}});
    auto gemm    = m.add_instruction(migraphx::make_op("dot"), q, k);
    auto scale   = m.add_literal(migraphx::literal{migraphx::shape{f, {1}}, {0.125f}});
    auto bscale =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", scores_lens}}), scale);
    auto scaled = m.add_instruction(migraphx::make_op("mul"), gemm, bscale);
    auto iota =
        m.add_literal(migraphx::literal{migraphx::shape{i, {kv_len}}, {0, 1, 2, 3, 4, 5, 6, 7}});
    auto biota =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", scores_lens}}), iota);
    auto flat = m.add_instruction(migraphx::make_op("reshape", {{"dims", {batch, 1}}}), seq_len);
    auto lead = m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", {batch, heads}}}), flat);
    auto unsq = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2, 3}}}), lead);
    auto bsl =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", scores_lens}}), unsq);
    auto gt  = m.add_instruction(migraphx::make_op("greater"), biota, bsl);
    auto cvt = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
    auto ninf = m.add_literal(migraphx::literal{migraphx::shape{f, {1}}, {-1e9f}});
    auto binf =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", scores_lens}}), ninf);
    auto w = m.add_instruction(migraphx::make_op("where"), cvt, binf, scaled);
    m.add_return({w});
}

// A plain decode-shaped Q parameter gets a transpose producer that swaps its
// unit sequence dimension, so rocMLIR keeps the collapse it reads the
// per-head sequence length broadcast from.
TEST_CASE(kv_cache_plain_q)
{
    migraphx::shape q_s{migraphx::shape::float_type, {1, 4, 1, 4}};

    migraphx::module m1;
    {
        auto q = m1.add_parameter("q", q_s);
        add_kv_cache_scores(m1, q);
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto q   = m2.add_parameter("q", q_s);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 4, 4}}}), q);
        auto tsp = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), rsp);
        add_kv_cache_scores(m2, tsp);
    }

    EXPECT(m1.sort() == m2.sort());
}

// Running the pass a second time makes no further changes
TEST_CASE(kv_cache_plain_q_idempotent)
{
    migraphx::shape q_s{migraphx::shape::float_type, {2, 4, 1, 4}};

    migraphx::module m1;
    {
        auto q = m1.add_parameter("q", q_s);
        add_kv_cache_scores(m1, q);
    }
    run_pass(m1);
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// A Q that already has a producer is left untouched
TEST_CASE(kv_cache_q_with_producer)
{
    migraphx::shape q_s{migraphx::shape::float_type, {1, 1, 4, 4}};

    migraphx::module m1;
    {
        auto q_in = m1.add_parameter("q", q_s);
        auto q = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}),
                                    q_in);
        add_kv_cache_scores(m1, q);
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// A prefill-shaped Q has no unit dimension to swap for free, so it is left alone
TEST_CASE(kv_cache_plain_q_prefill)
{
    migraphx::shape q_s{migraphx::shape::float_type, {1, 4, 3, 4}};

    migraphx::module m1;
    {
        auto q = m1.add_parameter("q", q_s);
        add_kv_cache_scores(m1, q);
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// With a single head the sequence length already matches the attention batch
TEST_CASE(kv_cache_plain_q_single_head)
{
    migraphx::shape q_s{migraphx::shape::float_type, {2, 1, 1, 4}};

    migraphx::module m1;
    {
        auto q = m1.add_parameter("q", q_s);
        add_kv_cache_scores(m1, q);
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

static migraphx::literal make_iota_literal(std::size_t n)
{
    std::vector<std::int32_t> iota_vals(n);
    std::iota(iota_vals.begin(), iota_vals.end(), 0);
    return migraphx::literal{{migraphx::shape::int32_type, {n}}, iota_vals};
}

TEST_CASE(is_causal_mask_literal_detection)
{
    migraphx::shape bs{migraphx::shape::bool_type, {4, 4}};
    migraphx::shape hs{migraphx::shape::half_type, {4, 4}};
    // boolean zero-mask: ones strictly above the diagonal
    EXPECT(migraphx::gpu::is_causal_mask_literal(make_triangle_literal(bs, 1.0f, 0.0f)));
    // multiplicative keep-mask: ones on and below the diagonal
    EXPECT(migraphx::gpu::is_causal_mask_literal(make_triangle_literal(hs, 0.0f, 1.0f)));
    // wrong polarity for the type
    EXPECT(not migraphx::gpu::is_causal_mask_literal(make_triangle_literal(bs, 0.0f, 1.0f)));
    EXPECT(not migraphx::gpu::is_causal_mask_literal(make_triangle_literal(hs, 1.0f, 0.0f)));
    // not a 0/1 triangle mask
    EXPECT(not migraphx::gpu::is_causal_mask_literal(make_triangle_literal(bs, 1.0f, 1.0f)));
    EXPECT(not migraphx::gpu::is_causal_mask_literal(make_triangle_literal(hs, 0.0f, 2.0f)));
    // not square, not 2d
    EXPECT(not migraphx::gpu::is_causal_mask_literal(
        make_triangle_literal({migraphx::shape::half_type, {4, 2}}, 0.0f, 1.0f)));
    EXPECT(not migraphx::gpu::is_causal_mask_literal(make_iota_literal(4)));
    // a (1, 1) literal has no strictly-upper element to evidence causality
    EXPECT(not migraphx::gpu::is_causal_mask_literal(
        make_triangle_literal({migraphx::shape::half_type, {1, 1}}, 0.0f, 1.0f)));
}

// An inlined boolean triangle mask feeding a where predicate becomes a
// compare of index iotas sunk to the mask's broadcast shape
TEST_CASE(causal_mask_literal_where)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {2, 4, 4}});
        auto mask =
            m1.add_literal(make_triangle_literal({migraphx::shape::bool_type, {4, 4}}, 1.0f, 0.0f));
        auto mask_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), mask);
        auto zero   = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0.0}});
        auto zero_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), zero);
        auto w = m1.add_instruction(migraphx::make_op("where"), mask_b, zero_b, x);
        m1.add_return({w});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::float_type, {2, 4, 4}});
        auto zero = m2.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0.0}});
        auto iota = m2.add_literal(make_iota_literal(4));
        auto rows = m2.insert_instruction(x, migraphx::make_op("unsqueeze", {{"axes", {1}}}), iota);
        auto cols_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), iota);
        auto rows_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), rows);
        auto gt   = m2.add_instruction(migraphx::make_op("greater"), cols_b, rows_b);
        auto pred = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto zero_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), zero);
        auto w = m2.add_instruction(migraphx::make_op("where"), pred, zero_b, x);
        m2.add_return({w});
    }
    EXPECT(m1 == m2);
}

// An inlined multiplicative triangle mask feeding a mul becomes
// where(compare, 0, x) over a compare of index iotas
TEST_CASE(causal_mask_literal_mul)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::half_type, {2, 4, 4}});
        auto mask =
            m1.add_literal(make_triangle_literal({migraphx::shape::half_type, {4, 4}}, 0.0f, 1.0f));
        auto mask_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), mask);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), x, mask_b);
        m1.add_return({mul});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", {migraphx::shape::half_type, {2, 4, 4}});
        auto iota = m2.add_literal(make_iota_literal(4));
        auto zero = m2.add_literal(migraphx::literal{{migraphx::shape::half_type, {1}}, {0.0}});
        auto rows = m2.insert_instruction(x, migraphx::make_op("unsqueeze", {{"axes", {1}}}), iota);
        auto cols_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), iota);
        auto rows_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), rows);
        auto gt   = m2.add_instruction(migraphx::make_op("greater"), cols_b, rows_b);
        auto pred = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto zero_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), zero);
        auto w = m2.add_instruction(migraphx::make_op("where"), pred, zero_b, x);
        m2.add_return({w});
    }
    EXPECT(m1 == m2);
}

// A mul by a broadcast where(pred, 0, 1) mask folds into where(pred, 0, x)
// with the predicate rebuilt at the mul's shape
TEST_CASE(masked_mul_fold)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::half_type, {2, 4, 4}});
        auto iota = m1.add_literal(make_iota_literal(4));
        auto rows = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), iota);
        auto rows_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 4}}}), rows);
        auto cols_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 4}}}), iota);
        auto gt   = m1.add_instruction(migraphx::make_op("greater"), cols_b, rows_b);
        auto pred = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto zero = m1.add_literal(migraphx::literal{{migraphx::shape::half_type, {1}}, {0.0}});
        auto one  = m1.add_literal(migraphx::literal{{migraphx::shape::half_type, {1}}, {1.0}});
        auto zero_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 4}}}), zero);
        auto one_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 4}}}), one);
        auto mask   = m1.add_instruction(migraphx::make_op("where"), pred, zero_b, one_b);
        auto mask_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), mask);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), x, mask_b);
        m1.add_return({mul});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", {migraphx::shape::half_type, {2, 4, 4}});
        auto iota   = m2.add_literal(make_iota_literal(4));
        auto zero   = m2.add_literal(migraphx::literal{{migraphx::shape::half_type, {1}}, {0.0}});
        auto rows   = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), iota);
        auto cols_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), iota);
        auto rows_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), rows);
        auto gt   = m2.add_instruction(migraphx::make_op("greater"), cols_b, rows_b);
        auto pred = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto zero_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), zero);
        auto w = m2.add_instruction(migraphx::make_op("where"), pred, zero_b, x);
        m2.add_return({w});
    }
    EXPECT(m1 == m2);
}

// A broadcast of a compare of broadcast iotas is pushed onto the compare's
// operands so the consumer sees the compare directly
TEST_CASE(broadcast_of_compare_sink)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::float_type, {2, 4, 4}});
        auto y    = m1.add_parameter("y", {migraphx::shape::float_type, {2, 4, 4}});
        auto iota = m1.add_literal(make_iota_literal(4));
        auto rows = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), iota);
        auto rows_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 4}}}), rows);
        auto cols_b =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 4}}}), iota);
        auto gt   = m1.add_instruction(migraphx::make_op("greater"), cols_b, rows_b);
        auto pred = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto pred_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), pred);
        auto w = m1.add_instruction(migraphx::make_op("where"), pred_b, x, y);
        m1.add_return({w});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", {migraphx::shape::float_type, {2, 4, 4}});
        auto y      = m2.add_parameter("y", {migraphx::shape::float_type, {2, 4, 4}});
        auto iota   = m2.add_literal(make_iota_literal(4));
        auto rows   = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), iota);
        auto cols_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), iota);
        auto rows_b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), rows);
        auto gt   = m2.add_instruction(migraphx::make_op("greater"), cols_b, rows_b);
        auto pred = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto w = m2.add_instruction(migraphx::make_op("where"), pred, x, y);
        m2.add_return({w});
    }
    EXPECT(m1 == m2);
}

// A dense bool literal that is not a causal mask is left alone
TEST_CASE(non_triangle_literal_unchanged)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {2, 4, 4}});
        auto mask =
            m1.add_literal(make_triangle_literal({migraphx::shape::bool_type, {4, 4}}, 1.0f, 1.0f));
        auto mask_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), mask);
        auto zero   = m1.add_literal(migraphx::literal{{migraphx::shape::float_type, {1}}, {0.0}});
        auto zero_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), zero);
        auto w = m1.add_instruction(migraphx::make_op("where"), mask_b, zero_b, x);
        m1.add_return({w});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// A mul by a triangle of other values than 0/1 is not a causal mask
TEST_CASE(non_unit_mul_mask_unchanged)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::half_type, {2, 4, 4}});
        auto mask =
            m1.add_literal(make_triangle_literal({migraphx::shape::half_type, {4, 4}}, 0.0f, 2.0f));
        auto mask_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), mask);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), x, mask_b);
        m1.add_return({mul});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// The sink only applies when the compare's operands are broadcasts that can
// be rebuilt at the outer shape
TEST_CASE(compare_without_broadcast_inputs_unchanged)
{
    migraphx::module m1;
    {
        auto x    = m1.add_parameter("x", {migraphx::shape::float_type, {2, 4, 4}});
        auto y    = m1.add_parameter("y", {migraphx::shape::float_type, {2, 4, 4}});
        auto a    = m1.add_parameter("a", {migraphx::shape::int32_type, {4, 4}});
        auto b    = m1.add_parameter("b", {migraphx::shape::int32_type, {4, 4}});
        auto gt   = m1.add_instruction(migraphx::make_op("greater"), a, b);
        auto pred = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), gt);
        auto pred_b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 4}}}), pred);
        auto w = m1.add_instruction(migraphx::make_op("where"), pred_b, x, y);
        m1.add_return({w});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// A reshape that splits the unpacked axis of an int4 weight into groups is
// moved in front of the unpack so rocMLIR never reshapes an i4 unpack result
TEST_CASE(unpack_int4_reshape_split)
{
    migraphx::shape ps{migraphx::shape::uint8_type, {4, 16}};

    migraphx::module m1;
    {
        auto wp  = m1.add_parameter("wp", ps);
        auto up  = m1.add_instruction(migraphx::make_op("unpack_int4"), wp);
        auto rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 4, 8}}}), up);
        m1.add_return({rsp});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto wp  = m2.add_parameter("wp", ps);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 4, 4}}}), wp);
        auto up  = m2.add_instruction(migraphx::make_op("unpack_int4"), rsp);
        m2.add_return({up});
    }

    EXPECT(m1.sort() == m2.sort());
}

// Merging the unpacked axis into the leading axes keeps the nibble order
TEST_CASE(unpack_int4_reshape_merge)
{
    migraphx::shape ps{migraphx::shape::uint8_type, {4, 16}};

    migraphx::module m1;
    {
        auto wp  = m1.add_parameter("wp", ps);
        auto up  = m1.add_instruction(migraphx::make_op("unpack_int4"), wp);
        auto rsp = m1.add_instruction(migraphx::make_op("flatten", {{"axis", 0}}), up);
        m1.add_return({rsp});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto wp  = m2.add_parameter("wp", ps);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 64}}}), wp);
        auto up  = m2.add_instruction(migraphx::make_op("unpack_int4"), rsp);
        m2.add_return({up});
    }

    EXPECT(m1.sort() == m2.sort());
}

// Running the pass a second time makes no further changes
TEST_CASE(unpack_int4_reshape_idempotent)
{
    migraphx::shape ps{migraphx::shape::uint8_type, {4, 16}};

    migraphx::module m1;
    {
        auto wp  = m1.add_parameter("wp", ps);
        auto up  = m1.add_instruction(migraphx::make_op("unpack_int4"), wp);
        auto rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 4, 8}}}), up);
        m1.add_return({rsp});
    }
    run_pass(m1);
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// A reshape whose last dim is odd cannot hold both nibbles of a byte, so the
// unpack has to stay on the unpacked layout
TEST_CASE(unpack_int4_reshape_odd_last_dim)
{
    migraphx::shape ps{migraphx::shape::uint8_type, {4, 16}};

    migraphx::module m1;
    {
        auto wp  = m1.add_parameter("wp", ps);
        auto up  = m1.add_instruction(migraphx::make_op("unpack_int4"), wp);
        auto rsp = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), up);
        m1.add_return({rsp});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

// Only an unpack along the last axis interleaves nibbles in memory order
TEST_CASE(unpack_int4_reshape_inner_axis)
{
    migraphx::shape ps{migraphx::shape::uint8_type, {4, 16}};

    migraphx::module m1;
    {
        auto wp  = m1.add_parameter("wp", ps);
        auto up  = m1.add_instruction(migraphx::make_op("unpack_int4", {{"axis", 0}}), wp);
        auto rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4, 16}}}), up);
        m1.add_return({rsp});
    }
    auto m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
