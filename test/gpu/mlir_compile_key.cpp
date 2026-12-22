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
 *
 */
#include <migraphx/gpu/mlir.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/module.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/stringutils.hpp>
#include <numeric>
#include <test.hpp>

// The binary cache addresses MLIR kernels by mlir_compile_key, so the key for a module must not
// depend on what the process has compiled before it. rocMLIR sets global printer options when it
// is registered and its linker resets them during the first compile, so this test only means
// something while no MLIR kernel has been compiled yet. It must stay the first test in this
// file, and this file must stay its own executable.
TEST_CASE(mlir_compile_key_is_stable_across_compiles)
{
    migraphx::module m;
    auto arg0 = m.add_parameter("arg0", {migraphx::shape::half_type, {1, 64, 32}});
    auto arg1 = m.add_parameter("arg1", {migraphx::shape::half_type, {1, 32, 48}});
    auto arg2 = m.add_parameter("arg2", {migraphx::shape::half_type, {1, 64, 48}});
    auto dot  = m.add_instruction(migraphx::make_op("dot"), arg0, arg1);
    auto add  = m.add_instruction(migraphx::make_op("add"), dot, arg2);
    m.add_return({add});
    std::vector<migraphx::shape> shapes = {{migraphx::shape::half_type, {1, 64, 32}},
                                           {migraphx::shape::half_type, {1, 32, 48}},
                                           {migraphx::shape::half_type, {1, 64, 48}},
                                           {migraphx::shape::half_type, {1, 64, 48}}};

    migraphx::gpu::context ctx;
    auto tc = migraphx::gpu::get_tuning_config_mlir(ctx, m, shapes, false);
    // Skip when MLIR is not enabled
    if(tc.solutions.empty())
        return;
    const auto& solution = tc.solutions.front();

    auto before  = migraphx::gpu::mlir_compile_key(ctx, m, shapes, solution);
    auto between = migraphx::gpu::mlir_compile_key(ctx, m, shapes, solution);
    migraphx::gpu::compile_mlir(ctx, m, shapes, solution);
    auto after = migraphx::gpu::mlir_compile_key(ctx, m, shapes, solution);

    EXPECT(before == between);
    EXPECT(before == after);
    // The key is printed in local scope, the form rocMLIR selects before any compile, so keys
    // stored by earlier builds still match. A top-level print would end with a newline.
    EXPECT(not migraphx::ends_with(after, "\n"));
    // Locations never reach the key
    EXPECT(after.find("loc(") == std::string::npos);
}

// Kernels that differ only in the value of a literal must not share a key, however large the
// literal is, since the printer can elide large constants.
TEST_CASE(mlir_compile_key_distinguishes_literals)
{
    migraphx::shape ws{migraphx::shape::float_type, {1, 64, 32}};
    std::vector<float> weights(ws.elements());
    std::iota(weights.begin(), weights.end(), 0.0f);

    migraphx::module m1;
    {
        auto arg0 = m1.add_parameter("arg0", {migraphx::shape::float_type, {1, 16, 64}});
        auto lit  = m1.add_literal(migraphx::literal{ws, weights});
        auto dot  = m1.add_instruction(migraphx::make_op("dot"), arg0, lit);
        m1.add_return({dot});
    }
    weights.back() += 1.0f;
    migraphx::module m2;
    {
        auto arg0 = m2.add_parameter("arg0", {migraphx::shape::float_type, {1, 16, 64}});
        auto lit  = m2.add_literal(migraphx::literal{ws, weights});
        auto dot  = m2.add_instruction(migraphx::make_op("dot"), arg0, lit);
        m2.add_return({dot});
    }
    std::vector<migraphx::shape> shapes = {{migraphx::shape::float_type, {1, 16, 64}},
                                           {migraphx::shape::float_type, {1, 16, 32}}};

    migraphx::gpu::context ctx;
    auto key1 = migraphx::gpu::mlir_compile_key(ctx, m1, shapes, migraphx::value{});
    // Skip when MLIR is not enabled
    if(key1.empty())
        return;
    auto key2 = migraphx::gpu::mlir_compile_key(ctx, m2, shapes, migraphx::value{});
    EXPECT(key1 != key2);
}

// A kernel compiled with 16-bit accumulation must not be reused for one without it. rocMLIR
// ignores the attribute unless it is exactly an i64 of 1, so the form is checked too.
TEST_CASE(mlir_compile_key_distinguishes_float16_accumulation)
{
    migraphx::module m;
    auto arg0 = m.add_parameter("arg0", {migraphx::shape::half_type, {1, 64, 32}});
    auto arg1 = m.add_parameter("arg1", {migraphx::shape::half_type, {1, 32, 48}});
    auto dot  = m.add_instruction(migraphx::make_op("dot"), arg0, arg1);
    m.add_return({dot});
    std::vector<migraphx::shape> shapes = {{migraphx::shape::half_type, {1, 64, 32}},
                                           {migraphx::shape::half_type, {1, 32, 48}},
                                           {migraphx::shape::half_type, {1, 64, 48}}};

    migraphx::gpu::context ctx;
    auto key_default = migraphx::gpu::mlir_compile_key(ctx, m, shapes, migraphx::value{});
    // Skip when MLIR is not enabled
    if(key_default.empty())
        return;
    ctx.set_mlir_float16_accumulation(true);
    auto key_float16 = migraphx::gpu::mlir_compile_key(ctx, m, shapes, migraphx::value{});

    EXPECT(key_default != key_float16);
    EXPECT(not migraphx::contains(key_default, "rock.float16_accumulation"));
    EXPECT(migraphx::contains(key_float16, "rock.float16_accumulation = 1 : i64"));
}

// Only a chain rocMLIR accepts is lowered with convolve, so only its keys change with
// mlir_fuse_conv_chains, and nothing changes when no clusters are requested.
TEST_CASE(mlir_keys_distinguish_fuse_conv_chains_for_chains_only)
{
    migraphx::module m;
    auto x0 = m.add_parameter("x0", {migraphx::shape::half_type, {1, 8, 64, 64}});
    auto x1 = m.add_parameter("x1", {migraphx::shape::half_type, {8, 8, 3, 3}});
    auto x2 = m.add_parameter("x2", {migraphx::shape::half_type, {8, 8, 3, 3}});
    auto op = migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}});
    auto c1 = m.add_instruction(op, x0, x1);
    auto r1 = m.add_instruction(migraphx::make_op("relu"), c1);
    m.add_return({m.add_instruction(op, r1, x2)});
    std::vector<migraphx::shape> shapes = {{migraphx::shape::half_type, {1, 8, 64, 64}},
                                           {migraphx::shape::half_type, {8, 8, 3, 3}},
                                           {migraphx::shape::half_type, {8, 8, 3, 3}},
                                           {migraphx::shape::half_type, {1, 8, 64, 64}}};

    migraphx::gpu::context ctx;
    auto key_default = migraphx::gpu::mlir_compile_key(ctx, m, shapes, migraphx::value{});
    // Skip when MLIR is not enabled
    if(key_default.empty())
        return;
    EXPECT(not migraphx::contains(key_default, "fuse_conv_chains"));

    ctx.set_mlir_fuse_conv_chains(true);
    EXPECT(migraphx::gpu::mlir_compile_key(ctx, m, shapes, migraphx::value{}) == key_default);

    ctx.set_mlir_num_ctas(2);
    ctx.set_mlir_fuse_conv_chains(false);
    auto key_off = migraphx::gpu::mlir_compile_key(ctx, m, shapes, migraphx::value{});
    ctx.set_mlir_fuse_conv_chains(true);
    auto key_on = migraphx::gpu::mlir_compile_key(ctx, m, shapes, migraphx::value{});
    // Only an accepted chain can be tuned: rocMLIR lowers two convolutions in one module only
    // with convolve
    if(migraphx::gpu::mlir_fuses_conv_chain(ctx, m, shapes))
    {
        EXPECT(migraphx::contains(key_on, "fuse_conv_chains=1\n"));
        EXPECT(key_on != key_off);
        auto problem = migraphx::gpu::get_tuning_config_mlir(ctx, m, shapes, false).problem;
        EXPECT(migraphx::ends_with(problem.to<std::string>(), " -convolve"));
    }
    else
    {
        EXPECT(key_on == key_off);
    }
}

// A single convolution and a dot are not chains, so the option leaves their keys alone at any
// cluster size
TEST_CASE(mlir_keys_ignore_fuse_conv_chains_outside_chains)
{
    migraphx::module conv;
    {
        auto x0 = conv.add_parameter("x0", {migraphx::shape::half_type, {1, 8, 64, 64}});
        auto x1 = conv.add_parameter("x1", {migraphx::shape::half_type, {8, 8, 3, 3}});
        conv.add_return({conv.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1, 1, 1}}}), x0, x1)});
    }
    std::vector<migraphx::shape> conv_shapes = {{migraphx::shape::half_type, {1, 8, 64, 64}},
                                                {migraphx::shape::half_type, {8, 8, 3, 3}},
                                                {migraphx::shape::half_type, {1, 8, 64, 64}}};
    migraphx::module dot;
    {
        auto x0 = dot.add_parameter("x0", {migraphx::shape::half_type, {1, 64, 32}});
        auto x1 = dot.add_parameter("x1", {migraphx::shape::half_type, {1, 32, 48}});
        dot.add_return({dot.add_instruction(migraphx::make_op("dot"), x0, x1)});
    }
    std::vector<migraphx::shape> dot_shapes = {{migraphx::shape::half_type, {1, 64, 32}},
                                               {migraphx::shape::half_type, {1, 32, 48}},
                                               {migraphx::shape::half_type, {1, 64, 48}}};

    migraphx::gpu::context ctx;
    // Skip when MLIR is not enabled
    if(migraphx::gpu::mlir_compile_key(ctx, conv, conv_shapes, migraphx::value{}).empty())
        return;
    for(int num_ctas : {1, 2})
    {
        ctx.set_mlir_num_ctas(num_ctas);
        ctx.set_mlir_fuse_conv_chains(false);
        auto conv_key = migraphx::gpu::mlir_compile_key(ctx, conv, conv_shapes, migraphx::value{});
        auto conv_problem =
            migraphx::gpu::get_tuning_config_mlir(ctx, conv, conv_shapes, false).problem;
        auto dot_key = migraphx::gpu::mlir_compile_key(ctx, dot, dot_shapes, migraphx::value{});
        auto dot_problem =
            migraphx::gpu::get_tuning_config_mlir(ctx, dot, dot_shapes, false).problem;
        ctx.set_mlir_fuse_conv_chains(true);
        EXPECT(migraphx::gpu::mlir_compile_key(ctx, conv, conv_shapes, migraphx::value{}) ==
               conv_key);
        EXPECT(migraphx::gpu::get_tuning_config_mlir(ctx, conv, conv_shapes, false).problem ==
               conv_problem);
        EXPECT(migraphx::gpu::mlir_compile_key(ctx, dot, dot_shapes, migraphx::value{}) == dot_key);
        EXPECT(migraphx::gpu::get_tuning_config_mlir(ctx, dot, dot_shapes, false).problem ==
               dot_problem);
    }
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
