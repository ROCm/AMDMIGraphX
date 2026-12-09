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

#include <algorithm>
#include <functional>
#include <string>
#include <vector>
#include <migraphx/gpu/prepare_mlir.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/module.hpp>
#include <migraphx/make_op.hpp>
#include <test.hpp>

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

static migraphx::instruction_ref add_clip(migraphx::module& m,
                                          migraphx::instruction_ref x,
                                          const migraphx::literal& lo,
                                          const migraphx::literal& hi)
{
    auto lens = x->get_shape().lens();
    auto lo_b = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}),
                                  m.add_literal(lo));
    auto hi_b = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}),
                                  m.add_literal(hi));
    return m.add_instruction(migraphx::make_op("clip"), x, lo_b, hi_b);
}

static migraphx::instruction_ref
add_clip(migraphx::module& m, migraphx::instruction_ref x, float lo, float hi)
{
    return add_clip(m, x, migraphx::literal{lo}, migraphx::literal{hi});
}

static std::size_t count_ops(const migraphx::module& m, const std::string& name)
{
    return std::count_if(m.begin(), m.end(), [&](const auto& ins) { return ins.name() == name; });
}

// Runs prepare_mlir on a copy of p and checks that both give the same results on the ref target.
static migraphx::program run_pass_and_compare(const migraphx::program& p)
{
    migraphx::program p2 = p;
    run_pass(*p2.get_main_module());

    migraphx::shape sx{migraphx::shape::float_type, {2, 5}};
    std::vector<float> xv = {-100.0f, -6.5f, -3.0f, -1.0f, -0.25f, 0.0f, 0.5f, 3.0f, 5.5f, 100.0f};
    migraphx::parameter_map params{{"x", migraphx::argument{sx, xv.data()}}};
    auto p1c = p;
    auto p2c = p2;
    p1c.compile(migraphx::make_target("ref"));
    p2c.compile(migraphx::make_target("ref"));
    auto r1 = p1c.eval(params).back().to_vector<float>();
    auto r2 = p2c.eval(params).back().to_vector<float>();
    EXPECT(r1 == r2);
    return p2;
}

static migraphx::program make_program(
    const std::function<migraphx::instruction_ref(migraphx::module&, migraphx::instruction_ref)>& f)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {2, 5}});
    mm->add_return({f(*mm, x)});
    return p;
}

// Two clips in a row lower to an alternating max/min chain that rocMLIR's clamp folding cannot
// handle; they are merged into one clip with the intersected range.
TEST_CASE(clip_clip_merged)
{
    auto p =
        make_program([](auto& m, auto x) { return add_clip(m, add_clip(m, x, -2, 4), -1, 6); });
    auto p2 = run_pass_and_compare(p);
    EXPECT(count_ops(*p2.get_main_module(), "clip") == 1);
}

TEST_CASE(clip_clip_chain_merged)
{
    auto p  = make_program([](auto& m, auto x) {
        return add_clip(m, add_clip(m, add_clip(m, x, -6, 6), -3, 5), -4, 3);
    });
    auto p2 = run_pass_and_compare(p);
    EXPECT(count_ops(*p2.get_main_module(), "clip") == 1);
}

// The inner clip has another use: it stays for that use, and the outer clip no longer chains.
TEST_CASE(clip_clip_inner_multiple_uses)
{
    auto p         = make_program([](auto& m, auto x) {
        auto c1 = add_clip(m, x, -2, 4);
        auto c2 = add_clip(m, c1, -1, 6);
        return m.add_instruction(migraphx::make_op("add"), c1, c2);
    });
    auto p2        = run_pass_and_compare(p);
    const auto& m2 = *p2.get_main_module();
    EXPECT(std::none_of(m2.begin(), m2.end(), [](const auto& ins) {
        return ins.name() == "clip" and ins.inputs().front()->name() == "clip";
    }));
}

// Disjoint ranges: the result is a constant; left unchanged.
TEST_CASE(clip_clip_disjoint_unchanged)
{
    auto p  = make_program([](auto& m, auto x) { return add_clip(m, add_clip(m, x, 0, 1), 2, 3); });
    auto p2 = run_pass_and_compare(p);
    EXPECT(count_ops(*p2.get_main_module(), "clip") == 2);
}

// Per-element bounds are not merged.
TEST_CASE(clip_clip_non_scalar_bounds_unchanged)
{
    auto p  = make_program([](auto& m, auto x) {
        migraphx::shape sb{migraphx::shape::float_type, {2, 5}};
        std::vector<float> lo(10, -2.0f);
        std::vector<float> hi(10, 4.0f);
        lo[3]   = -1.0f;
        auto c1 = m.add_instruction(migraphx::make_op("clip"),
                                    x,
                                    m.add_literal(migraphx::literal{sb, lo}),
                                    m.add_literal(migraphx::literal{sb, hi}));
        return add_clip(m, c1, -1, 6);
    });
    auto p2 = run_pass_and_compare(p);
    EXPECT(count_ops(*p2.get_main_module(), "clip") == 2);
}

TEST_CASE(relu_clip_merged)
{
    auto p  = make_program([](auto& m, auto x) {
        return m.add_instruction(migraphx::make_op("relu"), add_clip(m, x, -3, 5));
    });
    auto p2 = run_pass_and_compare(p);
    EXPECT(count_ops(*p2.get_main_module(), "clip") == 1);
    EXPECT(count_ops(*p2.get_main_module(), "relu") == 0);
}

TEST_CASE(relu_clip_negative_range)
{
    auto p  = make_program([](auto& m, auto x) {
        return m.add_instruction(migraphx::make_op("relu"), add_clip(m, x, -5, -1));
    });
    auto p2 = run_pass_and_compare(p);
    EXPECT(count_ops(*p2.get_main_module(), "relu") == 0);
}

// A relu before a clip is a max/max/min chain and is left alone.
TEST_CASE(clip_relu_unchanged)
{
    auto p  = make_program([](auto& m, auto x) {
        return add_clip(m, m.add_instruction(migraphx::make_op("relu"), x), -3, 5);
    });
    auto p2 = run_pass_and_compare(p);
    EXPECT(count_ops(*p2.get_main_module(), "relu") == 1);
    EXPECT(count_ops(*p2.get_main_module(), "clip") == 1);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
