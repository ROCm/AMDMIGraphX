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
#include <migraphx/gpu/target.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/compiler.hpp>
#include <migraphx/gpu/write_literals.hpp>
#include <migraphx/program.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/verify_args.hpp>
#include <migraphx/value.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/gpu/device_description.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <numeric>
#include <test.hpp>
#include "make_precompile_op.hpp"

// Compiles the direct conv kernel with a chosen tuning solution and layout and checks the
// result against the reference target. Going through the target's passes would let the
// heuristic decide whether the kernel runs and the tuner pick the solution.

struct direct_conv_gpu_target : migraphx::gpu::target
{
    std::string name() const { return "direct_conv"; }
    std::vector<migraphx::pass> get_passes(migraphx::context&,
                                           const migraphx::compile_options&) const
    {
        return {migraphx::gpu::write_literals{}};
    }
};

// Conv attributes shared by the reference conv and the kernel; an omitted stride or
// dilation means ones
struct conv_attrs
{
    std::vector<std::size_t> padding;
    std::vector<std::size_t> stride;
    std::vector<std::size_t> dilation;

    conv_attrs(std::vector<std::size_t> p,
               const std::vector<std::size_t>& s = {},
               const std::vector<std::size_t>& d = {})
        : padding(std::move(p)), stride(or_ones(s)), dilation(or_ones(d))
    {
    }

    migraphx::value to_value() const
    {
        return {{"padding", padding}, {"stride", stride}, {"dilation", dilation}};
    }

    migraphx::operation conv_op() const { return migraphx::make_op("convolution", to_value()); }

    private:
    std::vector<std::size_t> or_ones(const std::vector<std::size_t>& attr) const
    {
        return attr.empty() ? std::vector<std::size_t>(padding.size() / 2, 1) : attr;
    }
};

static migraphx::shape channels_last(migraphx::shape::type_t t,
                                     const std::vector<std::size_t>& lens)
{
    std::vector<int64_t> perm(lens.size());
    std::iota(perm.begin() + 1, perm.end() - 1, 2);
    perm.back() = 1;
    return migraphx::shape::from_permutation(t, lens, perm);
}

static migraphx::argument run_ref(const migraphx::shape& x_shape,
                                  const migraphx::shape& w_shape,
                                  const conv_attrs& attrs,
                                  const migraphx::parameter_map& inputs)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", x_shape);
    auto w   = mm->add_parameter("w", w_shape);
    mm->add_instruction(attrs.conv_op(), x, w);
    p.compile(migraphx::make_target("ref"));
    return p.eval(inputs).front();
}

static migraphx::argument run_program(migraphx::program p,
                                      const migraphx::shape& out_shape,
                                      const migraphx::parameter_map& inputs)
{
    direct_conv_gpu_target t;
    p.compile(t);
    migraphx::parameter_map m;
    for(const auto& [name, arg] : inputs)
        m[name] = t.copy_to(arg);
    m["output"] = t.allocate(out_shape);
    return t.copy_from(p.eval(m).front());
}

// Compile the kernel with `solution` (the default one when empty) and run it on the gpu
static migraphx::argument run_gpu(const migraphx::shape& x_shape,
                                  const migraphx::shape& w_shape,
                                  const conv_attrs& attrs,
                                  const migraphx::parameter_map& inputs,
                                  migraphx::value solution)
{
    auto out_shape = attrs.conv_op().compute_shape({x_shape, w_shape});
    for(const auto& attr : attrs.to_value())
        solution.insert(attr);

    migraphx::gpu::context ctx;
    auto op =
        migraphx::gpu::compile_op("direct_conv", ctx, {x_shape, w_shape, out_shape}, solution);

    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", x_shape);
    auto w      = mm->add_parameter("w", w_shape);
    auto output = mm->add_parameter("output", out_shape);
    mm->add_return({mm->add_instruction(op, x, w, output)});
    return run_program(std::move(p), out_shape, inputs);
}

static bool verify_solution(const std::string& name,
                            const migraphx::shape& x_shape,
                            const migraphx::shape& w_shape,
                            const conv_attrs& attrs,
                            const migraphx::value& solution)
{
    migraphx::parameter_map inputs;
    inputs["x"] = migraphx::generate_argument(x_shape, 0);
    inputs["w"] = migraphx::generate_argument(w_shape, 1);
    return migraphx::verify_args_with_tolerance(
        name,
        run_gpu(x_shape, w_shape, attrs, inputs, solution),
        migraphx::verify::expected{run_ref(x_shape, w_shape, attrs, inputs)});
}

// Blocks are tile_h * tile_w * tile_k / kvec lanes; the tests keep them a multiple of 64 so
// every solution is valid on wave32 and wave64 devices
static migraphx::value config(std::size_t tile_h,
                              std::size_t tile_w,
                              std::size_t noutputs,
                              std::size_t nrows,
                              std::size_t tile_k,
                              std::size_t kvec,
                              std::size_t tile_c,
                              std::size_t csplit = 1)
{
    return {{"tile_h", tile_h},
            {"tile_w", tile_w},
            {"noutputs", noutputs},
            {"nrows", nrows},
            {"tile_k", tile_k},
            {"kvec", kvec},
            {"tile_c", tile_c},
            {"csplit", csplit}};
}

// Several input channel stages, row runs and output channel vectors with padding and a
// partial tile on channels-first tensors
TEST_CASE(direct_conv_channels_first)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 6, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 6, 3, 3}};
    EXPECT(verify_solution("direct_conv_channels_first",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           config(4, 8, 2, 2, 8, 4, 2)));
}

// Channels-last float tensors: the halo copies channel vectors and the lanes run over the
// output channels first
TEST_CASE(direct_conv_channels_last)
{
    auto x_shape = channels_last(migraphx::shape::float_type, {2, 8, 9, 10});
    auto w_shape = channels_last(migraphx::shape::float_type, {16, 8, 3, 3});
    EXPECT(verify_solution("direct_conv_channels_last",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           config(2, 8, 2, 2, 16, 2, 8)));
}

// Channels-last half tensors staging 4 of the 16 input channels at a time, with wide output
// channel vectors
TEST_CASE(direct_conv_channels_last_half)
{
    auto x_shape = channels_last(migraphx::shape::half_type, {1, 16, 11, 12});
    auto w_shape = channels_last(migraphx::shape::half_type, {16, 16, 3, 3});
    EXPECT(verify_solution("direct_conv_channels_last_half",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           config(2, 16, 1, 2, 16, 8, 4)));
}

// Three output channels per lane are not a power of two, so their weights load one at a time
TEST_CASE(direct_conv_three_outputs)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 12, 13, 17}};
    migraphx::shape w_shape{migraphx::shape::float_type, {3, 12, 5, 5}};
    EXPECT(verify_solution("direct_conv_three_outputs",
                           x_shape,
                           w_shape,
                           {{2, 2, 2, 2}},
                           config(8, 8, 2, 4, 3, 3, 4)));
}

// Half input channel pairs for three output channels per lane, which load their weight
// pairs one at a time
TEST_CASE(direct_conv_three_outputs_half)
{
    migraphx::shape x_shape{migraphx::shape::half_type, {1, 12, 13, 17}};
    migraphx::shape w_shape{migraphx::shape::half_type, {3, 12, 5, 5}};
    EXPECT(verify_solution("direct_conv_three_outputs_half",
                           x_shape,
                           w_shape,
                           {{2, 2, 2, 2}},
                           config(8, 8, 2, 4, 3, 3, 4)));
}

// An odd half input channel tile has no channel pairs and reduces one channel at a time
TEST_CASE(direct_conv_odd_channels_half)
{
    migraphx::shape x_shape{migraphx::shape::half_type, {1, 3, 17, 18}};
    migraphx::shape w_shape{migraphx::shape::half_type, {8, 3, 4, 4}};
    EXPECT(verify_solution("direct_conv_odd_channels_half",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}, {2, 2}},
                           config(2, 16, 1, 2, 8, 2, 3)));
}

// A 1x1 convolution reads no halo around the tile
TEST_CASE(direct_conv_1x1)
{
    auto x_shape = channels_last(migraphx::shape::half_type, {2, 16, 7, 9});
    auto w_shape = channels_last(migraphx::shape::half_type, {4, 16, 1, 1});
    EXPECT(verify_solution(
        "direct_conv_1x1", x_shape, w_shape, {{0, 0, 0, 0}}, config(8, 8, 2, 2, 4, 4, 8)));
}

// Stride 2 with a 4x4 filter, as in encoder downsampling
TEST_CASE(direct_conv_stride)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 3, 17, 18}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 3, 4, 4}};
    EXPECT(verify_solution("direct_conv_stride",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}, {2, 2}},
                           config(2, 16, 1, 2, 8, 2, 3)));
}

// Dilation 2: each output row of a row run reads every other halo row
TEST_CASE(direct_conv_dilation)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 4, 12, 12}};
    migraphx::shape w_shape{migraphx::shape::float_type, {4, 4, 3, 3}};
    EXPECT(verify_solution("direct_conv_dilation",
                           x_shape,
                           w_shape,
                           {{2, 2, 2, 2}, {1, 1}, {2, 2}},
                           config(8, 8, 1, 2, 4, 4, 2)));
}

// Asymmetric padding with a stride that skips the last end-padding row
TEST_CASE(direct_conv_asymmetric_padding)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 2, 10, 11}};
    migraphx::shape w_shape{migraphx::shape::float_type, {2, 2, 3, 2}};
    EXPECT(verify_solution("direct_conv_asymmetric_padding",
                           x_shape,
                           w_shape,
                           {{0, 1, 2, 0}, {2, 2}},
                           config(4, 8, 1, 1, 2, 1, 1)));
}

// 1-D convolution with stride 2
TEST_CASE(direct_conv_1d)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 8, 101}};
    migraphx::shape w_shape{migraphx::shape::float_type, {4, 8, 5}};
    EXPECT(verify_solution(
        "direct_conv_1d", x_shape, w_shape, {{2, 2}, {2}}, config(1, 32, 2, 1, 4, 2, 4)));
}

// The last block's channel tile runs past the 12 output channels; the lanes of its missing
// channel vector skip their stores
TEST_CASE(direct_conv_partial_channel_tile)
{
    auto x_shape = channels_last(migraphx::shape::float_type, {1, 6, 9, 10});
    auto w_shape = channels_last(migraphx::shape::float_type, {12, 6, 3, 3});
    EXPECT(verify_solution("direct_conv_partial_channel_tile",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           config(4, 8, 2, 2, 8, 4, 3)));
}

// Ten output channels split a lane's channel vector, so its stores are masked one by one
TEST_CASE(direct_conv_partial_channel_vector)
{
    migraphx::shape x_shape{migraphx::shape::half_type, {2, 4, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::half_type, {10, 4, 3, 3}};
    EXPECT(verify_solution("direct_conv_partial_channel_vector",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           config(4, 8, 1, 2, 8, 4, 2)));
}

// Four copies of a block's lanes each accumulate 2 of the 8 input channels staged at a
// time, over two stages of a 3x3 stride-2 filter
TEST_CASE(direct_conv_channel_split)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 16, 18, 20}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 16, 3, 3}};
    EXPECT(verify_solution("direct_conv_channel_split",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}, {2, 2}},
                           config(2, 16, 1, 2, 8, 4, 2, 4)));
}

// Two lane copies reduce half channel pairs on channels-last tensors, with a partial last
// channel tile
TEST_CASE(direct_conv_channel_split_half)
{
    auto x_shape = channels_last(migraphx::shape::half_type, {1, 16, 11, 12});
    auto w_shape = channels_last(migraphx::shape::half_type, {12, 16, 3, 3});
    EXPECT(verify_solution("direct_conv_channel_split_half",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           config(2, 16, 2, 2, 8, 4, 4, 2)));
}

// The partial sums of eight lane copies need more shared memory than the halo
TEST_CASE(direct_conv_channel_split_partials)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 8, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {4, 8, 1, 1}};
    EXPECT(verify_solution("direct_conv_channel_split_partials",
                           x_shape,
                           w_shape,
                           {{0, 0, 0, 0}},
                           config(4, 16, 2, 2, 4, 4, 1, 8)));
}

// The lanes read the input from global memory instead of a shared-memory halo.
static bool supports_direct_input()
{
    migraphx::gpu::context ctx;
    return migraphx::gpu::supports_direct_conv_buffer_loads(
        ctx.get_current_device().get_gfx_name());
}

static migraphx::value direct_input(migraphx::value solution)
{
    solution["direct_input"] = true;
    return solution;
}

// Padding on every side, a partial tile, two batches and three stages of weights
TEST_CASE(direct_conv_direct_input)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 6, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 6, 3, 3}};
    EXPECT(verify_solution("direct_conv_direct_input",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           direct_input(config(4, 8, 2, 2, 8, 4, 2))));
}

TEST_CASE(direct_conv_direct_input_channels_last)
{
    if(not supports_direct_input())
        return;
    auto x_shape = channels_last(migraphx::shape::float_type, {2, 8, 9, 10});
    auto w_shape = channels_last(migraphx::shape::float_type, {16, 8, 3, 3});
    EXPECT(verify_solution("direct_conv_direct_input_channels_last",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           direct_input(config(2, 8, 2, 2, 16, 2, 8))));
}

// Channels-last half channel pairs are adjacent, so a pair is one load
TEST_CASE(direct_conv_direct_input_channels_last_half)
{
    if(not supports_direct_input())
        return;
    auto x_shape = channels_last(migraphx::shape::half_type, {1, 16, 11, 12});
    auto w_shape = channels_last(migraphx::shape::half_type, {12, 16, 3, 3});
    EXPECT(verify_solution("direct_conv_direct_input_channels_last_half",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           direct_input(config(2, 16, 2, 2, 8, 4, 4, 2))));
}

// Channels-first half channel pairs load one channel at a time, for a 5x5 filter with
// padding 2
TEST_CASE(direct_conv_direct_input_half)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::half_type, {1, 12, 13, 17}};
    migraphx::shape w_shape{migraphx::shape::half_type, {3, 12, 5, 5}};
    EXPECT(verify_solution("direct_conv_direct_input_half",
                           x_shape,
                           w_shape,
                           {{2, 2, 2, 2}},
                           direct_input(config(8, 8, 2, 4, 3, 3, 4))));
}

// Four lane copies over one stage and over two stages of a 3x3 stride-2 filter
TEST_CASE(direct_conv_direct_input_channel_split)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 16, 18, 20}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 16, 3, 3}};
    EXPECT(verify_solution("direct_conv_direct_input_channel_split",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}, {2, 2}},
                           direct_input(config(2, 16, 1, 2, 8, 4, 4, 4))));
    EXPECT(verify_solution("direct_conv_direct_input_channel_split",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}, {2, 2}},
                           direct_input(config(2, 16, 1, 2, 8, 4, 2, 4))));
}

// Odd input sizes with a 4x4 stride-2 filter
TEST_CASE(direct_conv_direct_input_stride)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 3, 17, 19}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 3, 4, 4}};
    EXPECT(verify_solution("direct_conv_direct_input_stride",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}, {2, 2}},
                           direct_input(config(2, 16, 1, 2, 8, 2, 3))));
}

TEST_CASE(direct_conv_direct_input_dilation)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 4, 12, 12}};
    migraphx::shape w_shape{migraphx::shape::float_type, {4, 4, 3, 3}};
    EXPECT(verify_solution("direct_conv_direct_input_dilation",
                           x_shape,
                           w_shape,
                           {{2, 2, 2, 2}, {1, 1}, {2, 2}},
                           direct_input(config(8, 8, 1, 2, 4, 4, 2))));
}

// Padding only at the end of the rows and the start of the columns
TEST_CASE(direct_conv_direct_input_asymmetric_padding)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 2, 10, 11}};
    migraphx::shape w_shape{migraphx::shape::float_type, {2, 2, 3, 2}};
    EXPECT(verify_solution("direct_conv_direct_input_asymmetric_padding",
                           x_shape,
                           w_shape,
                           {{0, 1, 2, 0}, {2, 2}},
                           direct_input(config(4, 8, 1, 1, 2, 1, 1))));
}

// Without padding the lanes of a partial tile read past the input unchecked
TEST_CASE(direct_conv_direct_input_no_padding)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 4, 11, 13}};
    migraphx::shape w_shape{migraphx::shape::float_type, {10, 4, 3, 3}};
    EXPECT(verify_solution("direct_conv_direct_input_no_padding",
                           x_shape,
                           w_shape,
                           {{0, 0, 0, 0}},
                           direct_input(config(4, 8, 2, 2, 8, 4, 4))));
}

// Three spatial dims: the window's columns cover the two dims after the rows
TEST_CASE(direct_conv_direct_input_3d)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 4, 5, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {4, 4, 3, 3, 3}};
    EXPECT(verify_solution("direct_conv_direct_input_3d",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1, 1, 1}},
                           direct_input(config(8, 8, 1, 2, 4, 4, 2, 2))));
}

// Nothing is staged in shared memory: the waves also read their weights from global memory
static migraphx::value scalar_weights(migraphx::value solution)
{
    solution["scalar_weights"] = true;
    return direct_input(solution);
}

// One lane copy uses no shared memory at all; each 3x3 filter loads as 8 taps and 1
TEST_CASE(direct_conv_scalar_weights)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 6, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 6, 3, 3}};
    EXPECT(verify_solution("direct_conv_scalar_weights",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           scalar_weights(config(4, 16, 2, 2, 4, 4, 2))));
}

// Four lane copies split the channels of a 3x3 stride-2 filter
TEST_CASE(direct_conv_scalar_weights_channel_split)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 16, 18, 20}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 16, 3, 3}};
    EXPECT(verify_solution("direct_conv_scalar_weights_channel_split",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}, {2, 2}},
                           scalar_weights(config(2, 32, 1, 2, 4, 4, 4, 4))));
}

// The 25 taps of a 5x5 filter load as 16, 8 and 1 for three output channels per lane
TEST_CASE(direct_conv_scalar_weights_5x5)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 12, 13, 17}};
    migraphx::shape w_shape{migraphx::shape::float_type, {3, 12, 5, 5}};
    EXPECT(verify_solution("direct_conv_scalar_weights_5x5",
                           x_shape,
                           w_shape,
                           {{2, 2, 2, 2}},
                           scalar_weights(config(8, 8, 2, 4, 3, 3, 4))));
}

// Eight output channels per lane, wider than a staged float channel vector
TEST_CASE(direct_conv_scalar_weights_eight_outputs)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 8, 12, 12}};
    migraphx::shape w_shape{migraphx::shape::float_type, {16, 8, 3, 3}};
    EXPECT(verify_solution("direct_conv_scalar_weights_eight_outputs",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           scalar_weights(config(8, 8, 1, 2, 8, 8, 8))));
}

// Channels-last weights do not keep a filter's taps together, so they load one at a time
TEST_CASE(direct_conv_scalar_weights_channels_last)
{
    if(not supports_direct_input())
        return;
    auto x_shape = channels_last(migraphx::shape::float_type, {2, 8, 9, 10});
    auto w_shape = channels_last(migraphx::shape::float_type, {16, 8, 3, 3});
    EXPECT(verify_solution("direct_conv_scalar_weights_channels_last",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           scalar_weights(config(8, 8, 1, 2, 4, 4, 8))));
}

TEST_CASE(direct_conv_scalar_weights_3d)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 4, 5, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {4, 4, 3, 3, 3}};
    EXPECT(verify_solution("direct_conv_scalar_weights_3d",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1, 1, 1}},
                           scalar_weights(config(8, 8, 1, 2, 4, 4, 2, 2))));
}

// Weights stored as (C, k..., K), so the output channels of a tap are adjacent
static migraphx::shape channel_runs(migraphx::shape::type_t t, const std::vector<std::size_t>& lens)
{
    std::vector<int64_t> perm(lens.size(), 0);
    std::iota(perm.begin(), perm.end() - 1, 1);
    return migraphx::shape::from_permutation(t, lens, perm);
}

// Each tap loads the 16 output channels of a lane as one run
TEST_CASE(direct_conv_scalar_weights_channel_runs)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 8, 9, 10}};
    auto w_shape = channel_runs(migraphx::shape::float_type, {32, 8, 3, 3});
    EXPECT(verify_solution("direct_conv_scalar_weights_channel_runs",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           scalar_weights(config(8, 8, 1, 2, 16, 16, 8))));
}

// Runs of 8 output channels with four lane copies and a stride
TEST_CASE(direct_conv_scalar_weights_channel_runs_split)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 16, 18, 20}};
    auto w_shape = channel_runs(migraphx::shape::float_type, {16, 16, 3, 3});
    EXPECT(verify_solution("direct_conv_scalar_weights_channel_runs_split",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}, {2, 2}},
                           scalar_weights(config(2, 32, 1, 2, 8, 8, 4, 4))));
}

TEST_CASE(direct_conv_stride2_gfx12_tuning)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 64, 120, 160}};
    auto ws = channel_runs(migraphx::shape::float_type, {64, 64, 3, 3});
    conv_attrs attrs{{1, 1, 1, 1}, {2, 2}};
    auto op = migraphx::make_op("gpu::direct_conv", attrs.to_value());
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", xs);
    auto w      = mm->add_parameter("w", ws);
    auto output = mm->add_parameter("output", attrs.conv_op().compute_shape({xs, ws}));
    auto ins    = mm->add_instruction(make_precompile_op(op), x, w, output);

    // Hold the device capacity constant to compare the selected configurations.
    migraphx::gpu::context a{migraphx::gpu::device_description{.arch = "gfx1200", .num_cu = 32}};
    migraphx::gpu::context b{migraphx::gpu::device_description{.arch = "gfx1201", .num_cu = 32}};
    auto first  = migraphx::gpu::get_tuning_config(a, ins, op, false).value();
    auto second = migraphx::gpu::get_tuning_config(b, ins, op, false).value();
    EXPECT(first.solutions.size() == 1);
    EXPECT(first.solutions == second.solutions);
}

// Ten input channels can be split across two waves but not four.
TEST_CASE(direct_conv_default_stride2_channel_runs)
{
    if(not supports_direct_input())
        test::skip("Direct input needs out-of-range buffer loads to return zero");
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 10, 17, 19}};
    auto w_shape = channel_runs(migraphx::shape::float_type, {16, 10, 3, 3});
    EXPECT(verify_solution(
        "direct_conv_default_stride2_channel_runs", x_shape, w_shape, {{1, 1, 1, 1}, {2, 2}}, {}));
}

// Staged weights copy from any layout
TEST_CASE(direct_conv_channel_runs_staged)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 6, 9, 10}};
    auto w_shape = channel_runs(migraphx::shape::float_type, {16, 6, 3, 3});
    EXPECT(verify_solution("direct_conv_channel_runs_staged",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           config(4, 8, 2, 2, 8, 4, 2)));
    if(not supports_direct_input())
        return;
    EXPECT(verify_solution("direct_conv_channel_runs_staged",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           direct_input(config(4, 8, 2, 2, 8, 4, 2))));
}

static migraphx::value k_fastest(migraphx::value solution)
{
    solution["k_fastest"] = true;
    return solution;
}

// Blocks numbered with the output channels fastest: three channel tiles with a partial
// last one, two batches and partial spatial tiles
TEST_CASE(direct_conv_k_fastest)
{
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 6, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {20, 6, 3, 3}};
    EXPECT(verify_solution("direct_conv_k_fastest",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           k_fastest(config(4, 8, 2, 2, 8, 4, 2))));
}

TEST_CASE(direct_conv_k_fastest_scalar_weights)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 6, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {12, 6, 3, 3}};
    EXPECT(verify_solution("direct_conv_k_fastest_scalar_weights",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           k_fastest(scalar_weights(config(4, 16, 2, 2, 4, 4, 2, 3)))));
}

// A block's lanes are consecutive row runs across the whole output instead of a tile
static migraphx::value raster(migraphx::value solution)
{
    solution["raster"] = true;
    return solution;
}

// 5 row runs of 10 columns leave 14 lanes of each channel block outside the output, the
// last run holds one row, and two batches follow each other
TEST_CASE(direct_conv_raster)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 6, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 6, 3, 3}};
    EXPECT(verify_solution("direct_conv_raster",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           raster(scalar_weights(config(1, 64, 1, 2, 4, 4, 6)))));
}

// Several blocks per channel vector with a stride and no padding, where the lanes outside
// the output read past the input unchecked
TEST_CASE(direct_conv_raster_stride_no_padding)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 4, 37, 45}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 4, 3, 3}};
    EXPECT(verify_solution("direct_conv_raster_stride_no_padding",
                           x_shape,
                           w_shape,
                           {{0, 0, 0, 0}, {2, 2}},
                           raster(k_fastest(scalar_weights(config(1, 64, 1, 2, 4, 4, 4))))));
}

// Staged weights with lanes in row order
TEST_CASE(direct_conv_raster_staged_weights)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::half_type, {1, 4, 13, 17}};
    migraphx::shape w_shape{migraphx::shape::half_type, {8, 4, 3, 3}};
    EXPECT(verify_solution("direct_conv_raster_staged_weights",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           raster(direct_input(config(1, 64, 1, 4, 4, 4, 2)))));
}

// The row runs cover the two dims after the rows
TEST_CASE(direct_conv_raster_3d)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 4, 5, 9, 10}};
    migraphx::shape w_shape{migraphx::shape::float_type, {4, 4, 3, 3, 3}};
    EXPECT(verify_solution("direct_conv_raster_3d",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1, 1, 1}},
                           raster(scalar_weights(config(1, 64, 1, 2, 4, 4, 2, 2)))));
}

// Every lane copy adds the partial sums of a share of the accumulators and stores them
static migraphx::value split_store(migraphx::value solution)
{
    solution["split_store"] = true;
    return solution;
}

// Four copies share the eight accumulators of a lane
TEST_CASE(direct_conv_split_store)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {2, 16, 18, 20}};
    migraphx::shape w_shape{migraphx::shape::float_type, {8, 16, 3, 3}};
    EXPECT(verify_solution("direct_conv_split_store",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}, {2, 2}},
                           split_store(scalar_weights(config(2, 32, 1, 2, 4, 4, 4, 4)))));
}

// Eight copies of three accumulators leave copies without a share, in row order
TEST_CASE(direct_conv_split_store_raster)
{
    if(not supports_direct_input())
        return;
    migraphx::shape x_shape{migraphx::shape::float_type, {1, 16, 13, 17}};
    migraphx::shape w_shape{migraphx::shape::float_type, {3, 16, 5, 5}};
    EXPECT(verify_solution("direct_conv_split_store_raster",
                           x_shape,
                           w_shape,
                           {{2, 2, 2, 2}},
                           split_store(raster(scalar_weights(config(1, 64, 1, 1, 3, 3, 2, 8))))));
}

// A staged halo with two columns per lane and a partial last channel tile, whose missing
// channels are not stored
TEST_CASE(direct_conv_split_store_staged)
{
    auto x_shape = channels_last(migraphx::shape::float_type, {2, 16, 11, 12});
    auto w_shape = channels_last(migraphx::shape::float_type, {12, 16, 3, 3});
    EXPECT(verify_solution("direct_conv_split_store_staged",
                           x_shape,
                           w_shape,
                           {{1, 1, 1, 1}},
                           split_store(config(2, 16, 2, 2, 8, 4, 4, 2))));
}

// Without a solution the kernel compiles with the first default candidate
TEST_CASE(direct_conv_default_solution)
{
    migraphx::shape x_shape{migraphx::shape::half_type, {1, 48, 20, 21}};
    migraphx::shape w_shape{migraphx::shape::half_type, {47, 48, 3, 3}};
    EXPECT(verify_solution("direct_conv_default_solution", x_shape, w_shape, {{1, 1, 1, 1}}, {}));
}

// A fused add + relu reads a broadcast bias at each output, mirroring
// find_tiled_conv_pointwise
TEST_CASE(direct_conv_fused_bias_relu)
{
    auto x_shape = channels_last(migraphx::shape::float_type, {1, 4, 9, 10});
    auto w_shape = channels_last(migraphx::shape::float_type, {8, 4, 3, 3});
    conv_attrs attrs{{1, 1, 1, 1}};
    auto out_shape = attrs.conv_op().compute_shape({x_shape, w_shape});
    migraphx::shape b_shape{migraphx::shape::float_type, {8}};

    migraphx::parameter_map inputs;
    inputs["x"] = migraphx::generate_argument(x_shape, 0);
    inputs["w"] = migraphx::generate_argument(w_shape, 1);
    inputs["b"] = migraphx::generate_argument(b_shape, 2);

    migraphx::program ref;
    {
        auto* mm  = ref.get_main_module();
        auto x    = mm->add_parameter("x", x_shape);
        auto w    = mm->add_parameter("w", w_shape);
        auto b    = mm->add_parameter("b", b_shape);
        auto conv = mm->add_instruction(attrs.conv_op(), x, w);
        auto bb   = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", out_shape.lens()}}), b);
        auto add = mm->add_instruction(migraphx::make_op("add"), conv, bb);
        mm->add_instruction(migraphx::make_op("relu"), add);
    }
    ref.compile(migraphx::make_target("ref"));

    migraphx::program p;
    {
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter("x", x_shape);
        auto w   = mm->add_parameter("w", w_shape);
        auto b   = mm->add_parameter("b", b_shape);
        auto bb  = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", out_shape.lens()}}), b);
        auto output = mm->add_parameter("output", out_shape);

        auto* pm = p.create_module("post");
        pm->set_bypass();
        auto c   = pm->add_parameter("x0", migraphx::shape{migraphx::shape::float_type});
        auto pb  = pm->add_parameter("x1", migraphx::shape{migraphx::shape::float_type});
        auto add = pm->add_instruction(migraphx::make_op("add"), c, pb);
        pm->add_return({pm->add_instruction(migraphx::make_op("relu"), add)});

        auto conv_op = migraphx::make_op("gpu::direct_conv", attrs.to_value());
        auto pre     = migraphx::make_op(
            "gpu::precompile_op",
            {{"op", migraphx::to_value(conv_op)}, {"output_shape", migraphx::to_value(out_shape)}});
        auto ins = mm->add_instruction(pre, {x, w, bb, output}, {pm});
        mm->add_return({ins});

        migraphx::gpu::context ctx;
        auto cr = migraphx::gpu::compile(ctx, ins, conv_op, config(4, 8, 2, 2, 8, 4, 4));
        cr.replace(*mm, ins);
        migraphx::run_passes(*mm, {migraphx::dead_code_elimination{}});
    }

    EXPECT(
        migraphx::verify_args_with_tolerance("direct_conv_fused_bias_relu",
                                             run_program(std::move(p), out_shape, inputs),
                                             migraphx::verify::expected{ref.eval(inputs).front()}));
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
