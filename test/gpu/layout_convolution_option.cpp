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
#include <migraphx/generate.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/shape.hpp>
#include <migraphx/stringutils.hpp>
#include <test.hpp>

static migraphx::program compile_conv(const std::string& order)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {1, 8, 8, 8}});
    auto w   = mm->add_parameter("w", {migraphx::shape::float_type, {8, 8, 3, 3}});
    mm->add_return({mm->add_instruction(migraphx::make_op("convolution"), x, w)});

    migraphx::compile_options options;
    options.backend_options["convolution_layout"] = order;
    p.compile(migraphx::make_target("gpu"), options);
    return p;
}

static bool has_channels_last(const migraphx::program& p)
{
    const auto* mm = p.get_main_module();
    return std::any_of(mm->begin(), mm->end(), [](const migraphx::instruction& ins) {
        const auto& s = ins.get_shape();
        return s.ndim() == 4 and
               migraphx::find_permutation(s) == std::vector<std::int64_t>{0, 2, 3, 1};
    });
}

TEST_CASE(channels_first) { EXPECT(not has_channels_last(compile_conv("channels_first"))); }

TEST_CASE(channels_last) { EXPECT(has_channels_last(compile_conv("channels_last"))); }

TEST_CASE(unknown_order)
{
    EXPECT(test::throws([] { compile_conv("nhwc"); }));
}

// Flattening the NHWC conv output copies it, so channels_last needs two runtime copies: x in
// and the flatten out. Counting, that fits the allowance of two per parameter; by bytes
// (24576 B against 2 x 8192 B of x) it does not. The two scoring rules disagree here.
static migraphx::program compile_conv_flatten(const std::string& order)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {1, 8, 16, 16}});
    auto w =
        mm->add_literal(migraphx::generate_literal({migraphx::shape::float_type, {16, 8, 3, 3}}));
    auto conv = mm->add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), x, w);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), conv);
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4096}}}), relu)});

    migraphx::compile_options options;
    if(not order.empty())
        options.backend_options["convolution_layout"] = order;
    p.compile(migraphx::make_target("gpu"), options);
    return p;
}

// The GPU target weighs channels_auto copies by bytes only on gfx11/gfx12 and counts them
// elsewhere, so the default layout of this graph depends on the device.
TEST_CASE(channels_auto_scoring_by_arch)
{
    // The check below must be able to see a channels_last program after the full compile.
    EXPECT(has_channels_last(compile_conv_flatten("channels_last")));
    const auto gfx = migraphx::gpu::get_gfx_name(migraphx::gpu::get_device_name());
    const bool by_bytes =
        migraphx::starts_with(gfx, "gfx11") or migraphx::starts_with(gfx, "gfx12");
    EXPECT(has_channels_last(compile_conv_flatten("")) == not by_bytes);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
