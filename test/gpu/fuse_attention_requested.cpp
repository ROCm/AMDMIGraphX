/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include <migraphx/compile_options.hpp>
#include <migraphx/gpu/fuse_mlir.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/shape.hpp>
#include <test.hpp>

// Runs the GPU passes up to fuse_attention on an attention block with attention requested,
// as the ONNX Runtime EP does, and reports whether the block was fused
static bool fuses_requested_attention(std::size_t seq_len, std::size_t head_dim)
{
    migraphx::shape s{migraphx::shape::half_type, {1, 2, seq_len, head_dim}};
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto q   = mm->add_parameter("q", s);
    auto k   = mm->add_parameter("k", s);
    auto v   = mm->add_parameter("v", s);
    auto kt =
        mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), k);
    auto gemm1   = mm->add_instruction(migraphx::make_op("dot"), q, kt);
    auto softmax = mm->add_instruction(migraphx::make_op("softmax", {{"axis", 3}}), gemm1);
    mm->add_return({mm->add_instruction(migraphx::make_op("dot"), softmax, v)});

    migraphx::compile_options options;
    options.backend_options["mlir_use_specific_ops"] =
        migraphx::to_value(std::vector<std::string>{"attention"});
    auto t      = migraphx::make_target("gpu");
    auto ctx    = t.get_context();
    auto passes = t.get_passes(ctx, options);
    auto last   = std::find_if(passes.begin(), passes.end(), [](const migraphx::pass& pass) {
        return pass.name() == "fuse_attention";
    });
    EXPECT(last != passes.end());
    passes.erase(std::next(last), passes.end());
    migraphx::run_passes(p, passes);
    return std::any_of(mm->begin(), mm->end(), [](const migraphx::instruction& ins) {
        return ins.name() == "group" and
               ins.get_operator().to_value()["tag"].to<std::string>() == "attention";
    });
}

// A requested attention block is fused however few q rows it has
TEST_CASE(requested_attention_few_q_rows)
{
    if(not migraphx::gpu::mlir_enabled())
        return;
    EXPECT(fuses_requested_attention(32, 64));
}

// A head dim of 1024 is past the head-dim limit of every device, and a kv length of 2048 past
// the wide-head exception, so the block is not fused even though attention is requested
TEST_CASE(requested_attention_head_dim_limit)
{
    if(not migraphx::gpu::mlir_enabled())
        return;
    EXPECT(not fuses_requested_attention(2048, 1024));
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
