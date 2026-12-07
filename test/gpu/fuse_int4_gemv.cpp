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

#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/fuse_int4_gemv.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/op/builder/insert.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <test.hpp>

namespace {
void run_pass(migraphx::program& p)
{
    // The pass declines when it has no context (it needs the gfx name to check for fdot2),
    // so a real one is required here or every expectation below would trivially pass.
    auto ctx = migraphx::gpu::context{};
    migraphx::run_passes(p,
                         {migraphx::gpu::fuse_int4_gemv{&ctx}, migraphx::dead_code_elimination{}});
}

std::size_t count_op(const migraphx::program& p, const std::string& name)
{
    const auto* mm = p.get_main_module();
    return std::count_if(
        mm->begin(), mm->end(), [&](const auto& ins) { return ins.name() == name; });
}

// A decode-shaped INT4 weight-only GEMV:  A{batch,1,K} x dequant(unpack_int4(W)){K,N}
// K and N default to Llama-3.2-1B's fused gate_up (16384x2048), the shape that dominates the
// decode step in practice. `zp` selects the asymmetric form -- symmetry is the axis the matcher
// branches on, so both are exercised below.
migraphx::program make_int4_gemv_program(std::size_t k             = 2048,
                                         std::size_t n             = 16384,
                                         std::size_t batch         = 1,
                                         std::size_t m             = 1,
                                         bool zp                   = true,
                                         migraphx::shape::type_t t = migraphx::shape::half_type)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    const std::size_t block = 32;
    auto a                  = mm->add_parameter("a", {t, {batch, m, k}});
    auto w     = mm->add_parameter("w", {migraphx::shape::uint8_type, {n, k / block, block / 2}});
    auto scale = mm->add_parameter("scale", {t, {n * (k / block)}});
    std::vector<migraphx::instruction_ref> args{a, w, scale};
    if(zp)
        args.push_back(mm->add_parameter("zp", {migraphx::shape::uint8_type, {n, k / block / 2}}));

    migraphx::value options;
    options.insert({"N", n});
    options.insert({"K", k});
    options.insert({"bits", 4});
    options.insert({"block_size", block});
    auto dot = migraphx::op::builder::add("matmulnbits", *mm, args, options).at(0);
    mm->add_return({dot});
    return p;
}
} // namespace

TEST_CASE(fuses_m1_int4_gemv)
{
    auto p = make_int4_gemv_program();
    run_pass(p);
    // The dot is replaced, not merely annotated -- assert both directions so a pass that inserts
    // the fused op while leaving the original dot behind is still a failure.
    EXPECT(count_op(p, "gpu::int4_gemv") == 1);
    EXPECT(count_op(p, "dot") == 0);
}

TEST_CASE(fuses_symmetric_int4_gemv)
{
    auto p = make_int4_gemv_program(2048, 16384, 1, 1, false);
    run_pass(p);
    EXPECT(count_op(p, "gpu::int4_gemv") == 1);
    EXPECT(count_op(p, "dot") == 0);
}

// --- negative cases -------------------------------------------------------------------------
// These exist so the assertions above can actually fail. A matcher that fired unconditionally
// would satisfy every positive case and still be wrong; each test below is a shape the kernel
// does not implement, and must be left for the default codegen path.

TEST_CASE(skips_when_m_is_not_one)
{
    auto p = make_int4_gemv_program(2048, 16384, 1, 8);
    run_pass(p);
    EXPECT(count_op(p, "gpu::int4_gemv") == 0);
    EXPECT(count_op(p, "dot") == 1);
}

TEST_CASE(skips_when_batch_makes_gm_exceed_one)
{
    // The gate is on the product of the batch dims and M, not on M alone: {4,1,K} is four
    // independent GEMVs, which this kernel does not handle.
    auto p = make_int4_gemv_program(2048, 16384, 4, 1);
    run_pass(p);
    EXPECT(count_op(p, "gpu::int4_gemv") == 0);
    EXPECT(count_op(p, "dot") == 1);
}

TEST_CASE(skips_fp32_int4_gemv)
{
    auto p = make_int4_gemv_program(2048, 16384, 1, 1, true, migraphx::shape::float_type);
    run_pass(p);
    EXPECT(count_op(p, "gpu::int4_gemv") == 0);
    EXPECT(count_op(p, "dot") == 1);
}

TEST_CASE(skips_plain_half_dot)
{
    // No unpack_int4/dequantizelinear in the B chain -- an ordinary fp16 GEMV must be untouched.
    migraphx::program p;
    {
        auto* mm = p.get_main_module();
        auto a   = mm->add_parameter("a", {migraphx::shape::half_type, {1, 1, 2048}});
        auto b   = mm->add_parameter("b", {migraphx::shape::half_type, {2048, 16384}});
        auto bb  = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2048, 16384}}}), b);
        auto dot = mm->add_instruction(migraphx::make_op("dot"), a, bb);
        mm->add_return({dot});
    }
    run_pass(p);
    EXPECT(count_op(p, "gpu::int4_gemv") == 0);
    EXPECT(count_op(p, "dot") == 1);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
