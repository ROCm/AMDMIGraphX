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
#include <migraphx/gpu/code_object_op.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/mlir.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/stringutils.hpp>
#include <algorithm>
#include <sstream>
#include <string>
#include <vector>
#include <test.hpp>

namespace {

std::string print(const migraphx::gpu::code_object_op& op)
{
    std::stringstream ss;
    ss << op;
    return ss.str();
}

} // namespace

// The carveout is kept on the op, and nothing is recorded when it is unset
TEST_CASE(code_object_op_default)
{
    migraphx::gpu::code_object_op op;
    EXPECT(op.lds_carveout == -1);
    EXPECT(not migraphx::contains(print(op), "lds_carveout"));
}

TEST_CASE(code_object_op_unset_value_records_nothing)
{
    migraphx::gpu::code_object_op op;
    op.lds_carveout = -1;
    EXPECT(op.lds_carveout == -1);
}

TEST_CASE(code_object_op_set)
{
    migraphx::gpu::code_object_op op;
    op.lds_carveout = 100;
    EXPECT(op.lds_carveout == 100);
    EXPECT(migraphx::contains(print(op), "lds_carveout"));
}

// 0 is a real request (all of the storage as L1), not the same as unset
TEST_CASE(code_object_op_zero_is_not_unset)
{
    migraphx::gpu::code_object_op op;
    op.lds_carveout = 0;
    EXPECT(op.lds_carveout == 0);
}

// The value is what is saved in and loaded from a program, and a program without it loads as
// unset
TEST_CASE(code_object_op_round_trip)
{
    migraphx::gpu::code_object_op op;
    op.symbol_name  = "kernel";
    op.lds_carveout = 50;
    auto loaded     = migraphx::from_value<migraphx::gpu::code_object_op>(migraphx::to_value(op));
    EXPECT(loaded.lds_carveout == 50);
    EXPECT(loaded.symbol_name == "kernel");

    migraphx::gpu::code_object_op unset;
    unset.symbol_name = "kernel";
    auto loaded_unset =
        migraphx::from_value<migraphx::gpu::code_object_op>(migraphx::to_value(unset));
    EXPECT(loaded_unset.lds_carveout == -1);
}

namespace {

migraphx::program compile_conv(const migraphx::value& carveout)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {1, 8, 8, 8}});
    auto w   = mm->add_parameter("w", {migraphx::shape::float_type, {8, 8, 3, 3}});
    mm->add_return({mm->add_instruction(migraphx::make_op("convolution"), x, w)});

    migraphx::compile_options options;
    if(not carveout.is_null())
        options.backend_options["lds_carveout"] = carveout;
    p.compile(migraphx::make_target("gpu"), options);
    return p;
}

struct kernel_carveout
{
    std::string symbol_name;
    int carveout;
};

std::vector<kernel_carveout> carveouts(const migraphx::program& p)
{
    std::vector<kernel_carveout> result;
    for(const auto& ins : *p.get_main_module())
    {
        if(ins.name() != "gpu::code_object")
            continue;
        const auto& op = migraphx::any_cast<migraphx::gpu::code_object_op>(ins.get_operator());
        result.push_back({op.symbol_name, op.lds_carveout});
    }
    return result;
}

bool is_mlir_kernel(const kernel_carveout& k)
{
    return migraphx::starts_with(k.symbol_name, "mlir");
}

// rocMLIR owns the carveout. Where it does not support the requested value, compiling fails with
// its rejection instead of silently using another split, and there is nothing further to check.
// True when `f` fails that way; any other outcome is left to the checks that follow.
template <class F>
bool rocmlir_rejects_carveout(F f)
{
    return test::throws<migraphx::exception>(f, "rocMLIR rejected lds_carveout");
}

// A gemm for the tests that go to MLIR directly
struct mlir_dot
{
    migraphx::module m;
    std::vector<migraphx::shape> shapes;

    mlir_dot()
    {
        auto a   = m.add_parameter("a", {migraphx::shape::half_type, {1, 64, 32}});
        auto b   = m.add_parameter("b", {migraphx::shape::half_type, {1, 32, 48}});
        auto dot = m.add_instruction(migraphx::make_op("dot"), a, b);
        m.add_return({dot});
        shapes = {a->get_shape(), b->get_shape(), dot->get_shape()};
    }
};

} // namespace

// Leaving lds_carveout unset means no request, on every device: every kernel stays -1.
// MIGraphX does not infer a default from the device; a real value is only ever set when the
// caller explicitly requests one.
void expect_unset_carveouts(const std::vector<kernel_carveout>& ks)
{
    EXPECT(not ks.empty());
    EXPECT(std::all_of(ks.begin(), ks.end(), [](const auto& k) { return k.carveout == -1; }));
}

TEST_CASE(compile_without_setting)
{
    expect_unset_carveouts(carveouts(compile_conv(migraphx::value{})));
}

TEST_CASE(compile_with_unset_value) { expect_unset_carveouts(carveouts(compile_conv(-1))); }

// An explicitly requested, in-range value is forwarded unconditionally; MIGraphX does not check
// the device. Only MLIR kernels take the setting: rocMLIR either accepts it, and they launch with
// it, or rejects it, and the compile fails.
TEST_CASE(compile_with_setting)
{
    std::vector<kernel_carveout> ks;
    if(rocmlir_rejects_carveout([&] { ks = carveouts(compile_conv(100)); }))
        return;
    EXPECT(not ks.empty());
    const auto non_mlir_unset = std::all_of(
        ks.begin(), ks.end(), [](const auto& k) { return is_mlir_kernel(k) or k.carveout == -1; });
    EXPECT(non_mlir_unset);
    const auto mlir_count = std::count_if(ks.begin(), ks.end(), is_mlir_kernel);
    EXPECT(mlir_count > 0);
    EXPECT(std::all_of(ks.begin(), ks.end(), [](const auto& k) {
        return not is_mlir_kernel(k) or k.carveout == 100;
    }));
}

TEST_CASE(invalid_setting)
{
    EXPECT(test::throws([] { compile_conv(101); }));
    EXPECT(test::throws([] { compile_conv(-2); }));
}

// Tuning results are stored under the problem key, and the fastest config depends on the split
// the kernel is launched with. So the key changes with the carveout, 0 included, and a context
// without a carveout keeps the key it had.
TEST_CASE(tuning_problem_key)
{
    mlir_dot dot;
    migraphx::gpu::context ctx;
    auto tc_default = migraphx::gpu::get_tuning_config_mlir(ctx, dot.m, dot.shapes, false);
    // Skip when MLIR is not enabled
    if(tc_default.solutions.empty())
        return;
    ctx.set_lds_carveout(-1);
    auto tc_unset = migraphx::gpu::get_tuning_config_mlir(ctx, dot.m, dot.shapes, false);
    EXPECT(tc_unset.problem == tc_default.problem);

    migraphx::gpu::tuning_config tc_half;
    migraphx::gpu::tuning_config tc_zero;
    if(rocmlir_rejects_carveout([&] {
           ctx.set_lds_carveout(50);
           tc_half = migraphx::gpu::get_tuning_config_mlir(ctx, dot.m, dot.shapes, false);
           ctx.set_lds_carveout(0);
           tc_zero = migraphx::gpu::get_tuning_config_mlir(ctx, dot.m, dot.shapes, false);
       }))
        return;

    EXPECT(migraphx::ends_with(tc_half.problem.to<std::string>(), " -lds_carveout 50"));
    EXPECT(migraphx::ends_with(tc_zero.problem.to<std::string>(), " -lds_carveout 0"));
    EXPECT(tc_half.problem != tc_default.problem);
    EXPECT(tc_zero.problem != tc_default.problem);
    EXPECT(tc_half.problem != tc_zero.problem);
}

// The code object carries the LDS carveout it is launched with, so a kernel compiled for one
// carveout must not be reused for another or for none. 0 is a real request, not unset.
TEST_CASE(compile_key)
{
    mlir_dot dot;
    migraphx::gpu::context ctx;
    auto key_default = migraphx::gpu::mlir_compile_key(ctx, dot.m, dot.shapes, migraphx::value{});
    // Skip when MLIR is not enabled
    if(key_default.empty())
        return;
    EXPECT(not migraphx::contains(key_default, "lds_carveout"));

    std::string key_half;
    std::string key_zero;
    if(rocmlir_rejects_carveout([&] {
           ctx.set_lds_carveout(50);
           key_half = migraphx::gpu::mlir_compile_key(ctx, dot.m, dot.shapes, migraphx::value{});
           ctx.set_lds_carveout(0);
           key_zero = migraphx::gpu::mlir_compile_key(ctx, dot.m, dot.shapes, migraphx::value{});
       }))
        return;

    EXPECT(migraphx::contains(key_half, "lds_carveout=50\n"));
    EXPECT(migraphx::contains(key_zero, "lds_carveout=0\n"));
    EXPECT(key_default != key_half);
    EXPECT(key_default != key_zero);
    EXPECT(key_half != key_zero);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
