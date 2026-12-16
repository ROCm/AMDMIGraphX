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
#include <migraphx/compile_options.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/verify.hpp>
#include <migraphx/gpu/context.hpp>
#include <test.hpp>

using migraphx::shape;
using lens_t = std::vector<std::size_t>;

enum class post_op
{
    none,
    bias_silu,
    bias_relu,
    residual_add
};

static bool is_gfx12()
{
    auto ctx = migraphx::gpu::context{};
    return migraphx::starts_with(ctx.get_current_device().get_gfx_name(), "gfx12");
}

static migraphx::program
make_program(const lens_t& x_lens, std::size_t k, post_op post = post_op::bias_silu)
{
    auto type = shape::float_type;
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {type, x_lens});
    auto w   = mm->add_literal(migraphx::generate_literal({type, {k, x_lens[1], 3, 3}}, 4));
    auto y   = mm->add_instruction(
        migraphx::make_op("convolution", {{"padding", {1, 1}}, {"stride", {2, 2}}}), x, w);
    const auto& out_lens = y->get_shape().lens();
    if(post == post_op::bias_silu or post == post_op::bias_relu)
    {
        auto b  = mm->add_literal(migraphx::generate_literal({type, {k}}, 5));
        auto bb = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", out_lens}}), b);
        y = mm->add_instruction(migraphx::make_op("add"), y, bb);
        if(post == post_op::bias_silu)
            y = mm->add_instruction(
                migraphx::make_op("mul"), y, mm->add_instruction(migraphx::make_op("sigmoid"), y));
        else
            y = mm->add_instruction(migraphx::make_op("relu"), y);
    }
    else if(post == post_op::residual_add)
    {
        auto r = mm->add_parameter("r", {type, out_lens});
        y      = mm->add_instruction(migraphx::make_op("add"), y, r);
    }
    mm->add_return({y});
    return p;
}

static std::vector<float>
run(migraphx::program p, const std::string& target, const migraphx::parameter_map& params)
{
    migraphx::compile_options options;
    options.offload_copy = true;
    if(target == "gpu")
    {
        options.compile_mode = migraphx::compile_modes::eager;
        migraphx::set_backend_options(options, {{"convolution_layout", "channels_first"}});
    }
    p.compile(migraphx::make_target(target), options);
    auto result = p.eval(params).back();
    std::vector<float> out;
    result.visit([&](auto v) { out.assign(v.begin(), v.end()); });
    return out;
}

static bool check(const migraphx::program& p)
{
    migraphx::parameter_map params;
    std::size_t seed = 6;
    for(const auto& [name, s] : p.get_parameter_shapes())
        params[name] = migraphx::generate_argument(s, seed++);
    auto gpu = run(p, "gpu", params);
    auto ref = run(p, "ref", params);
    return migraphx::verify::verify_rms_range(gpu, ref);
}

TEST_CASE(direct_conv_stride2_fp32_shapes)
{
    if(not is_gfx12())
        test::skip("Requires gfx12");
    const std::vector<std::pair<lens_t, std::size_t>> cases = {{{1, 24, 30, 22}, 20},
                                                               {{2, 8, 16, 16}, 16},
                                                               {{1, 17, 10, 14}, 5},
                                                               {{1, 32, 2, 2}, 8},
                                                               {{1, 8, 64, 6}, 40},
                                                               {{3, 16, 12, 20}, 33},
                                                               {{1, 64, 4, 70}, 24},
                                                               {{1, 8, 8, 8}, 1}};
    for(const auto& [x_lens, k] : cases)
    {
        EXPECT(check(make_program(x_lens, k)));
    }
}

TEST_CASE(direct_conv_stride2_fp32_fused_post_ops)
{
    if(not is_gfx12())
        test::skip("Requires gfx12");
    for(auto post : {post_op::none, post_op::bias_relu, post_op::residual_add})
    {
        EXPECT(check(make_program({2, 12, 18, 26}, 20, post)));
    }
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
