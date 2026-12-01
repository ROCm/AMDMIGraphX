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
// The mlir_num_ctas and mlir_warp_specialize backend options are requests: MIGraphX checks the
// value, keeps it on the context and passes it to rocMLIR, which builds the candidates. So these
// tests cover the option values and that a compile with each request still produces MLIR
// kernels. What a request does to the candidates is rocMLIR's to test.
#include <migraphx/compile_options.hpp>
#include <migraphx/errors.hpp>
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
#include <algorithm>
#include <string>
#include <vector>
#include <test.hpp>

namespace {

using migraphx::gpu::warp_specialize_mode;

migraphx::program compile_conv(const migraphx::value& num_ctas, const migraphx::value& warp_spec)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {1, 8, 8, 8}});
    auto w   = mm->add_parameter("w", {migraphx::shape::float_type, {8, 8, 3, 3}});
    mm->add_return({mm->add_instruction(migraphx::make_op("convolution"), x, w)});

    migraphx::compile_options options;
    if(not num_ctas.is_null())
        options.backend_options["mlir_num_ctas"] = num_ctas;
    if(not warp_spec.is_null())
        options.backend_options["mlir_warp_specialize"] = warp_spec;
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

// The request must not keep the convolution from being compiled by MLIR
bool has_mlir_kernel(const migraphx::program& p)
{
    if(not migraphx::gpu::mlir_enabled())
        return true;
    const auto& mm = *p.get_main_module();
    return std::any_of(mm.begin(), mm.end(), [](const auto& ins) {
        if(ins.name() != "gpu::code_object")
            return false;
        const auto& op = migraphx::any_cast<migraphx::gpu::code_object_op>(ins.get_operator());
        return migraphx::starts_with(op.symbol_name, "mlir");
    });
}

} // namespace

TEST_CASE(defaults)
{
    auto p          = compile_conv(migraphx::value{}, migraphx::value{});
    const auto& ctx = gpu_context(p);
    EXPECT(ctx.get_mlir_num_ctas() == 1);
    EXPECT(ctx.get_mlir_warp_specialize() == warp_specialize_mode::off);
    EXPECT(has_mlir_kernel(p));
}

// Every allowed value is accepted with no device check and reaches the context
TEST_CASE(mlir_num_ctas_valid_values)
{
    for(int v : {0, 1, 2, 4, 8, 16})
    {
        auto p = compile_conv(v, migraphx::value{});
        EXPECT(gpu_context(p).get_mlir_num_ctas() == v);
        EXPECT(has_mlir_kernel(p));
    }
}

TEST_CASE(mlir_num_ctas_invalid_values)
{
    for(int v : {-1, 3, 32})
        EXPECT(test::throws<migraphx::exception>([&] { compile_conv(v, migraphx::value{}); },
                                                 "mlir_num_ctas must be"));
}

TEST_CASE(mlir_warp_specialize_valid_values)
{
    for(auto mode :
        {warp_specialize_mode::off, warp_specialize_mode::tune, warp_specialize_mode::force})
    {
        auto p = compile_conv(migraphx::value{}, to_string(mode));
        EXPECT(gpu_context(p).get_mlir_warp_specialize() == mode);
        EXPECT(has_mlir_kernel(p));
    }
}

TEST_CASE(mlir_warp_specialize_invalid_value)
{
    EXPECT(test::throws([] { compile_conv(migraphx::value{}, std::string{"always"}); }));
}

// An integer is converted to the enum without a name lookup, so out-of-range values must be
// rejected by the option check
TEST_CASE(mlir_warp_specialize_invalid_integer)
{
    for(int v : {-1, 3, 100})
        EXPECT(test::throws<migraphx::exception>([&] { compile_conv(migraphx::value{}, v); },
                                                 "mlir_warp_specialize must be"));
}

// Both requests together
TEST_CASE(both_requests)
{
    auto p          = compile_conv(4, std::string{"tune"});
    const auto& ctx = gpu_context(p);
    EXPECT(ctx.get_mlir_num_ctas() == 4);
    EXPECT(ctx.get_mlir_warp_specialize() == warp_specialize_mode::tune);
    EXPECT(has_mlir_kernel(p));
}

// A value set on the context directly skips the option's check. rocMLIR then validates the
// request itself, and its rejection is reported. A rocMLIR library too old to take the requests
// ignores them and still returns its candidates.
TEST_CASE(rocmlir_validates_the_request)
{
    migraphx::module m;
    auto a   = m.add_parameter("a", {migraphx::shape::half_type, {1, 64, 32}});
    auto b   = m.add_parameter("b", {migraphx::shape::half_type, {1, 32, 48}});
    auto dot = m.add_instruction(migraphx::make_op("dot"), a, b);
    m.add_return({dot});
    std::vector<migraphx::shape> shapes = {a->get_shape(), b->get_shape(), dot->get_shape()};

    migraphx::gpu::context ctx;
    // Skip when MLIR is not enabled
    if(migraphx::gpu::get_tuning_config_mlir(ctx, m, shapes, false).solutions.empty())
        return;

    ctx.set_mlir_num_ctas(3);
    migraphx::gpu::tuning_config tc;
    if(test::throws<migraphx::exception>(
           [&] { tc = migraphx::gpu::get_tuning_config_mlir(ctx, m, shapes, false); },
           "rocMLIR rejected the tuning space request: mlir_num_ctas=3"))
        return;
    EXPECT(not tc.solutions.empty());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
