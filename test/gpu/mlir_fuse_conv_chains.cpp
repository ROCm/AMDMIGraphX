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
#include <migraphx/errors.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/gpu/code_object_op.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/fuse_mlir.hpp>
#include <migraphx/gpu/mlir.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/verify_args.hpp>
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <string>
#include <vector>
#include <test.hpp>

namespace {

migraphx::program make_conv_chain(std::size_t h, std::size_t w)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {migraphx::shape::half_type, {1, 8, h, w}});
    auto w1  = mm->add_parameter("w1", {migraphx::shape::half_type, {8, 8, 3, 3}});
    auto w2  = mm->add_parameter("w2", {migraphx::shape::half_type, {8, 8, 3, 3}});
    auto op  = migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}});
    auto c1  = mm->add_instruction(op, x, w1);
    auto r1  = mm->add_instruction(migraphx::make_op("relu"), c1);
    auto c2  = mm->add_instruction(op, r1, w2);
    mm->add_return({c2});
    return p;
}

migraphx::program make_single_conv(std::size_t h, std::size_t w)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {migraphx::shape::half_type, {1, 8, h, w}});
    auto f   = mm->add_parameter("w", {migraphx::shape::half_type, {8, 8, 3, 3}});
    auto op  = migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}});
    mm->add_return({mm->add_instruction(op, x, f)});
    return p;
}

// The shapes mlir_fuses_conv_chain expects: parameters in sorted-name order, then the output
std::vector<migraphx::shape> kernel_shapes(const migraphx::module& m)
{
    auto names = m.get_parameter_names();
    std::sort(names.begin(), names.end());
    std::vector<migraphx::shape> shapes;
    std::transform(names.begin(),
                   names.end(),
                   std::back_inserter(shapes),
                   [&](const std::string& name) { return m.get_parameter_shape(name); });
    shapes.push_back(m.get_output_shapes().front());
    return shapes;
}

migraphx::program
compile_gpu(migraphx::program p, const migraphx::value& fuse, const migraphx::value& num_ctas)
{
    migraphx::compile_options options;
    if(not fuse.is_null())
        options.backend_options["mlir_fuse_conv_chains"] = fuse;
    if(not num_ctas.is_null())
        options.backend_options["mlir_num_ctas"] = num_ctas;
    p.compile(migraphx::make_target("gpu"), options);
    return p;
}

const migraphx::gpu::context& gpu_context(migraphx::program& p)
{
    auto* ctx = p.get_context().any_cast<migraphx::gpu::context>();
    if(ctx == nullptr)
        MIGRAPHX_THROW("The program was not compiled for the gpu target");
    return *ctx;
}

std::vector<migraphx::gpu::code_object_op> mlir_code_objects(const migraphx::program& p)
{
    std::vector<migraphx::gpu::code_object_op> ops;
    const auto& mm = *p.get_main_module();
    for(const auto& ins : mm)
    {
        if(ins.name() != "gpu::code_object")
            continue;
        const auto& op = migraphx::any_cast<migraphx::gpu::code_object_op>(ins.get_operator());
        if(migraphx::starts_with(op.symbol_name, "mlir"))
            ops.push_back(op);
    }
    return ops;
}

void verify_against_ref(const migraphx::program& ref_src, migraphx::program& gpu_prog)
{
    migraphx::parameter_map ref_inputs;
    std::size_t seed = 0;
    for(const auto& [name, s] : ref_src.get_parameter_shapes())
        ref_inputs[name] = migraphx::generate_argument(s, seed++);

    auto ref_prog = ref_src;
    ref_prog.compile(migraphx::make_target("ref"));
    auto ref_out = ref_prog.eval(ref_inputs).front();

    auto gpu_target = migraphx::make_target("gpu");
    migraphx::parameter_map gpu_inputs;
    for(const auto& [name, arg] : ref_inputs)
        gpu_inputs[name] = gpu_target.copy_to(arg);
    for(const auto& [name, s] : gpu_prog.get_parameter_shapes())
    {
        if(gpu_inputs.count(name) == 0)
            gpu_inputs[name] = gpu_target.allocate(s);
    }
    auto gpu_out = gpu_target.copy_from(gpu_prog.eval(gpu_inputs).front());

    EXPECT(migraphx::verify_args_with_tolerance(
        "mlir_fuse_conv_chains", gpu_out, migraphx::verify::expected{ref_out}));
}

} // namespace

TEST_CASE(defaults_and_context_serialization)
{
    migraphx::gpu::context ctx;
    EXPECT(not ctx.get_mlir_fuse_conv_chains());
    EXPECT(not ctx.to_value().contains("mlir_fuse_conv_chains"));

    ctx.set_mlir_fuse_conv_chains(true);
    auto v = ctx.to_value();
    EXPECT(v.contains("mlir_fuse_conv_chains"));
    EXPECT(v.at("mlir_fuse_conv_chains").to<bool>());

    migraphx::gpu::context restored;
    restored.from_value(v);
    EXPECT(restored.get_mlir_fuse_conv_chains());
}

TEST_CASE(option_reaches_context)
{
    auto p = compile_gpu(make_single_conv(16, 16), true, migraphx::value{});
    EXPECT(gpu_context(p).get_mlir_fuse_conv_chains() ==
           migraphx::gpu::mlir_supports_conv_chains());
}

TEST_CASE(conv_chain_off_and_num_ctas_1_stay_unfused)
{
    if(not migraphx::gpu::mlir_enabled())
        return;

    auto src = make_conv_chain(64, 64);

    auto p_off   = compile_gpu(src, false, 0);
    auto ops_off = mlir_code_objects(p_off);
    EXPECT(ops_off.size() == 2);

    auto p_one   = compile_gpu(src, true, 1);
    auto ops_one = mlir_code_objects(p_one);
    EXPECT(ops_one.size() == 2);
    for(const auto& op : ops_one)
        EXPECT(op.cluster_size <= 1);
}

TEST_CASE(conv_chain_pinned_and_tuned_verify)
{
    if(not migraphx::gpu::mlir_enabled())
        return;

    auto src = make_conv_chain(64, 64);

    for(int num_ctas : {2, 0})
    {
        auto p   = compile_gpu(src, true, num_ctas);
        auto ops = mlir_code_objects(p);
        EXPECT(not ops.empty());

        const auto& ctx = gpu_context(p);
        const bool expected_fused =
            ctx.get_mlir_fuse_conv_chains() and
            migraphx::gpu::mlir_fuses_conv_chain(
                ctx, *src.get_main_module(), kernel_shapes(*src.get_main_module()));
        if(expected_fused)
        {
            EXPECT(ops.size() == 1);
            if(num_ctas > 1)
                EXPECT(ops.front().cluster_size == static_cast<std::size_t>(num_ctas));
            else
                EXPECT(ops.front().cluster_size >= 2);
        }
        else
        {
            EXPECT(ops.size() == 2);
            for(const auto& op : ops)
                EXPECT(op.cluster_size <= 1);
        }

        verify_against_ref(src, p);
    }
}

TEST_CASE(ineligible_conv_chain_stays_unfused)
{
    if(not migraphx::gpu::mlir_enabled())
        return;

    auto src = make_conv_chain(48, 64);
    auto p   = compile_gpu(src, true, 0);
    auto ops = mlir_code_objects(p);
    EXPECT(ops.size() == 2);
    for(const auto& op : ops)
        EXPECT(op.cluster_size <= 1);
    verify_against_ref(src, p);
}

TEST_CASE(conv_chain_nhwc_input_verify)
{
    if(not migraphx::gpu::mlir_enabled())
        return;

    migraphx::program src;
    {
        auto* mm = src.get_main_module();
        // Packed NHWC, which the kernel keeps rather than copying to NCHW
        auto x = mm->add_parameter(
            "x", {migraphx::shape::half_type, {1, 8, 64, 64}, {32768, 1, 512, 8}});
        auto w1 = mm->add_parameter("w1", {migraphx::shape::half_type, {8, 8, 3, 3}});
        auto w2 = mm->add_parameter("w2", {migraphx::shape::half_type, {8, 8, 3, 3}});
        auto op = migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}});
        auto c1 = mm->add_instruction(op, x, w1);
        auto r1 = mm->add_instruction(migraphx::make_op("relu"), c1);
        mm->add_return({mm->add_instruction(op, r1, w2)});
    }
    auto p   = compile_gpu(src, true, 2);
    auto ops = mlir_code_objects(p);

    // The fusion check sees standard parameters plus the real input layouts, as in fuse_mlir,
    // so the chain is fused exactly when the check says so for the NHWC input
    auto standard = make_conv_chain(64, 64);
    auto inputs   = kernel_shapes(*standard.get_main_module());
    // Sorted names are w1, w2, x
    inputs.at(2)    = src.get_main_module()->get_parameter_shape("x");
    const auto& ctx = gpu_context(p);
    const bool expected_fused =
        ctx.get_mlir_fuse_conv_chains() and
        migraphx::gpu::mlir_fuses_conv_chain(ctx, *standard.get_main_module(), inputs);
    EXPECT(ops.size() == (expected_fused ? 1 : 2));
    verify_against_ref(src, p);
}

TEST_CASE(non_chain_kernels_unaffected)
{
    if(not migraphx::gpu::mlir_enabled())
        return;

    auto single_src = make_single_conv(16, 16);
    auto single_gpu = compile_gpu(single_src, true, 2);
    auto single_ops = mlir_code_objects(single_gpu);
    EXPECT(single_ops.size() == 1);
    EXPECT(single_ops.front().cluster_size <= 1);
    verify_against_ref(single_src, single_gpu);

    migraphx::program dot_src;
    {
        auto* mm = dot_src.get_main_module();
        auto a   = mm->add_parameter("a", {migraphx::shape::half_type, {1, 64, 32}});
        auto b   = mm->add_parameter("b", {migraphx::shape::half_type, {1, 32, 48}});
        mm->add_return({mm->add_instruction(migraphx::make_op("dot"), a, b)});
    }
    auto dot_gpu = compile_gpu(dot_src, true, 2);
    auto dot_ops = mlir_code_objects(dot_gpu);
    EXPECT(dot_ops.size() == 1);
    verify_against_ref(dot_src, dot_gpu);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
