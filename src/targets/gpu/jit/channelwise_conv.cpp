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
#include <migraphx/gpu/compiler.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/compile_hip_code_object.hpp>
#include <migraphx/gpu/compile_hip.hpp>
#include <migraphx/gpu/compile_gen.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/algorithm.hpp>
#include <algorithm>
#include <array>
#include <numeric>
#include <set>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

using namespace migraphx::gpu::gen; // NOLINT

// NOLINTNEXTLINE
static const char* const channelwise_conv_kernel = R"__migraphx__(
#include <migraphx/kernels/channelwise_conv.hpp>
#include <migraphx/kernels/integral_constant.hpp>
#include <migraphx/kernels/generic_constant.hpp>
#include <migraphx/kernels/ops.hpp>
#include <args.hpp>

namespace migraphx {

${preamble}

extern "C" {

MIGRAPHX_GLOBAL void ${kernel}(${params})
{
    transform_args(make_tensors(), rotate_last())(${args})([](auto output, auto x, auto w, auto... inputs) {
        channelwise_conv<index_ints<${tile}>, ${ntiles}, ${tile_c}, ${nrows}, ${cvec}>(index_ints<${tile}>{}, index_ints<${padding}>{}, index_ints<${stride}>{}, index_ints<${dilation}>{}, ${post}, output, x, w, inputs...);
    });
}

}

} // namespace migraphx

)__migraphx__";

// Divisors of `n` up to `max_value`, ascending
static std::vector<std::size_t> divisors_up_to(std::size_t n, std::size_t max_value)
{
    std::vector<std::size_t> candidates(std::min(n, max_value));
    std::iota(candidates.begin(), candidates.end(), std::size_t{1});
    std::vector<std::size_t> result;
    std::copy_if(candidates.begin(), candidates.end(), std::back_inserter(result), [&](auto d) {
        return n % d == 0;
    });
    return result;
}

// Conv padding as (begin..., end...); a single value per spatial dim pads both ends
static std::vector<std::size_t> begin_end_padding(std::vector<std::size_t> padding,
                                                  std::size_t num_spatial)
{
    if(padding.size() == num_spatial)
    {
        auto begin = padding;
        padding.insert(padding.end(), begin.begin(), begin.end());
    }
    if(padding.size() != 2 * num_spatial)
        MIGRAPHX_THROW("channelwise_conv: padding needs one or two values per spatial dim");
    return padding;
}

// Per-lane spatial tile: tile_h on the first spatial dim, tile_w on the last
static std::vector<std::size_t>
spatial_tile(std::size_t num_spatial, std::size_t tile_h, std::size_t tile_w)
{
    std::vector<std::size_t> result(num_spatial, 1);
    if(num_spatial > 1)
        result.front() = tile_h;
    result.back() = tile_w;
    return result;
}

struct channelwise_conv_problem
{
    std::vector<shape> inputs;
    std::size_t num_spatial = 2;
    std::vector<std::size_t> stride;
    std::vector<std::size_t> dilation;
    // Begin padding per spatial dim followed by end padding
    std::vector<std::size_t> padding;
    // Shared memory one block may use for the halo
    std::size_t max_lds_bytes = 0;

    static channelwise_conv_problem
    from_value(const std::vector<shape>& inputs, const value& v, std::size_t max_lds_bytes)
    {
        auto num_spatial = inputs.front().ndim() - 2;
        auto stride      = v.at("stride").to_vector<std::size_t>();
        auto dilation    = v.at("dilation").to_vector<std::size_t>();
        if(stride.size() != num_spatial or dilation.size() != num_spatial)
            MIGRAPHX_THROW("channelwise_conv: stride and dilation need one value per spatial dim");
        return {inputs,
                num_spatial,
                std::move(stride),
                std::move(dilation),
                begin_end_padding(v.at("padding").to_vector<std::size_t>(), num_spatial),
                max_lds_bytes};
    }

    // Tuning cache key. Stride, dilation and padding change the halo and the indexing, so
    // convolutions with equal shapes can still need different solutions.
    value key() const
    {
        return {{"inputs", to_value(inputs)},
                {"padding", padding},
                {"stride", stride},
                {"dilation", dilation}};
    }

    std::size_t channels() const { return inputs.back().lens()[1]; }
    // Input extent one output reads along spatial dim i: the dilated filter
    std::size_t reach(std::size_t i) const
    {
        return (inputs[1].lens()[i + 2] - 1) * dilation[i] + 1;
    }
    // Output channels per input channel
    std::size_t multiplier() const { return channels() / inputs.front().lens()[1]; }
    // Channel is the fastest dim in memory, so tile over channels to coalesce accesses
    bool channels_last() const { return find_permutation(inputs.back()).back() == 1; }
    // Filter taps along the first spatial dim; more than one lets row runs reuse the halo
    std::size_t row_taps() const { return num_spatial > 1 ? inputs[1].lens()[2] : 1; }

    // Channel tiles must divide the channels and stay within one input channel
    std::vector<std::size_t> channel_tiles(std::size_t max_tile) const
    {
        if(not channels_last())
            return {1};
        return divisors_up_to(multiplier() > 1 ? multiplier() : channels(), max_tile);
    }

    // The largest channel tile whose halo for a 4-row, 128-column output tile fits in
    // shared memory
    std::size_t default_channel_tile() const
    {
        auto tiles = channel_tiles(32);
        auto it    = std::find_if(tiles.rbegin(), tiles.rend(), [&](auto tile_c) {
            return halo_bytes(4, 32, 4, tile_c, 1) <= max_lds_bytes;
        });
        return it == tiles.rend() ? tiles.front() : *it;
    }

    // Channel tiles for the default search. When the reference halo does not fit with the
    // largest tile, the next smaller tile lets the tuner trade channels for wider tiles,
    // and the largest tile keeps its smaller lane tiles whose own halo still fits.
    std::vector<std::size_t> default_channel_tiles() const
    {
        auto tiles = channel_tiles(32);
        auto it    = std::find(tiles.rbegin(), tiles.rend(), default_channel_tile());
        std::vector<std::size_t> result = {*it};
        if(it == tiles.rbegin())
            return result;
        if(std::next(it) != tiles.rend())
            result.push_back(*std::next(it));
        result.push_back(tiles.back());
        return result;
    }

    // Filter taps per channel
    std::size_t taps() const
    {
        const auto& w_lens = inputs[1].lens();
        return std::accumulate(
            w_lens.begin() + 2, w_lens.end(), std::size_t{1}, std::multiplies<>{});
    }

    // Channels per lane that form a native (at most 16-byte) vector along a contiguous
    // channel dim and divide the channel tile
    std::vector<std::size_t> channel_vectors(std::size_t tile_c) const
    {
        std::vector<std::size_t> result = {1};
        if(not channels_last())
            return result;
        auto type_size = inputs.front().type_size();
        for(auto v : {2, 4, 8})
        {
            if(tile_c % v == 0 and v * type_size <= 16)
                result.push_back(v);
        }
        return result;
    }

    // Widest channel vector whose per-lane weights stay within a register budget
    std::size_t default_channel_vector(std::size_t tile_c) const
    {
        auto candidates = channel_vectors(tile_c);
        auto type_size  = inputs.front().type_size();
        auto it         = std::find_if(candidates.rbegin(), candidates.rend(), [&](auto v) {
            return v * taps() * type_size <= 256;
        });
        return it == candidates.rend() ? 1 : *it;
    }

    // Shared memory needed for the input halo of one block
    std::size_t halo_bytes(std::size_t tile_h,
                           std::size_t tile_w,
                           std::size_t noutputs,
                           std::size_t tile_c,
                           std::size_t nrows) const
    {
        auto tile = spatial_tile(num_spatial, tile_h, tile_w);
        if(num_spatial > 1)
            tile.front() *= nrows;
        tile.back() *= noutputs;
        auto dims = range(num_spatial);
        auto halo = transform_accumulate(
            dims.begin(), dims.end(), std::size_t{1}, std::multiplies<>{}, [&](auto i) {
                return (tile[i] - 1) * stride[i] + reach(i);
            });
        return halo * (multiplier() > 1 ? 1 : tile_c) * inputs.front().type_size();
    }

    // Elements one step of the halo copy moves. Like halo_vector_for in spatial_tiler.hpp, a
    // whole channel vector when the halo has every input channel, contiguous and vector
    // aligned; this returns one element whenever that is not certain, so it never undercounts
    // the copy loop.
    std::size_t halo_copy_vector(std::size_t tile_w,
                                 std::size_t noutputs,
                                 std::size_t tile_c,
                                 std::size_t cvec) const
    {
        const auto& x = inputs.front();
        if(cvec < 2 or multiplier() > 1 or not channels_last() or tile_c != x.lens()[1])
            return 1;
        // A halo one column wide has a contiguous span of only the channels, which the
        // kernel copies element by element
        auto last = num_spatial - 1;
        if((tile_w * noutputs - 1) * stride[last] + reach(last) == 1)
            return 1;
        const auto& strides = x.strides();
        if(strides[1] != 1 or strides.back() != x.lens()[1] or x.lens()[1] % cvec != 0)
            return 1;
        // The channel stride is 1 by the check above, so only the other strides must align
        for(std::size_t d = 0; d < strides.size(); d++)
        {
            if(d != 1 and strides[d] % cvec != 0)
                return 1;
        }
        return cvec;
    }

    // Iterations each lane runs to copy the halo into shared memory
    std::size_t halo_copy_iterations(std::size_t tile_h,
                                     std::size_t tile_w,
                                     std::size_t noutputs,
                                     std::size_t tile_c,
                                     std::size_t nrows,
                                     std::size_t cvec,
                                     std::size_t block_size) const
    {
        auto elements = halo_bytes(tile_h, tile_w, noutputs, tile_c, nrows) /
                        inputs.front().type_size() /
                        halo_copy_vector(tile_w, noutputs, tile_c, cvec);
        return (elements - 1) / block_size + 1;
    }
};

// Candidate tuning solutions for a channelwise conv problem
struct channelwise_conv_solutions
{
    channelwise_conv_problem problem;
    std::size_t wave;
    std::vector<value> solutions              = {};
    std::set<std::array<std::size_t, 6>> seen = {};

    static constexpr std::size_t max_block = 1024;
    // The kernel unrolls the halo copy and allows fewer iterations per lane than this
    // (max_stride_iterations in index.hpp)
    static constexpr std::size_t max_copy_iterations = 256;

    // Add a solution when its block fills whole waves and its halo fits in shared memory and
    // can be copied by the kernel
    void add(std::size_t tile_h,
             std::size_t tile_w,
             std::size_t noutputs,
             std::size_t tile_c,
             std::size_t nrows,
             std::size_t cvec)
    {
        // 1-D convolutions have no row dim, so count the threads the kernel launches
        if(problem.num_spatial < 2)
        {
            tile_h = 1;
            nrows  = 1;
        }
        auto block_size = tile_h * tile_w * (tile_c / cvec);
        if(block_size < wave or block_size > max_block or (block_size % wave) != 0)
            return;
        if(problem.halo_bytes(tile_h, tile_w, noutputs, tile_c, nrows) > problem.max_lds_bytes)
            return;
        if(problem.halo_copy_iterations(
               tile_h, tile_w, noutputs, tile_c, nrows, cvec, block_size) >= max_copy_iterations)
            return;
        // Clamping can collapse distinct candidates into the same solution
        if(not seen.insert({tile_h, tile_w, noutputs, tile_c, nrows, cvec}).second)
            return;
        solutions.push_back({{"tile_h", tile_h},
                             {"tile_w", tile_w},
                             {"noutputs", noutputs},
                             {"tile_c", tile_c},
                             {"nrows", nrows},
                             {"cvec", cvec}});
    }

    void add(std::size_t tile_h,
             std::size_t tile_w,
             std::size_t noutputs,
             std::size_t tile_c,
             std::size_t nrows)
    {
        add(tile_h, tile_w, noutputs, tile_c, nrows, problem.default_channel_vector(tile_c));
    }

    // Row runs only pay off when the filter extends along the rows
    std::vector<std::size_t> row_runs() const
    {
        if(problem.row_taps() > 1)
            return {1, 2, 4, 8};
        return {1};
    }

    // The default solutions plus a power-of-two grid of lane tiles; every solution is compiled
    // and benchmarked, so a finer grid over every channel tile is too slow to tune
    void add_exhaustive()
    {
        if(problem.channels_last())
            add_channels_last();
        else
            add_channels_first();
        std::vector<std::size_t> sizes = {1, 2, 4, 8, 16, 32, 64, 128, 256};
        // 1-D convolutions have no row dim to tile
        std::vector<std::size_t> hsizes = {1};
        if(problem.num_spatial > 1)
            hsizes = sizes;
        auto tile_cs = problem.default_channel_tiles();
        if(not contains(tile_cs, 1))
            tile_cs.push_back(1);
        for(auto tile_c : tile_cs)
        {
            for(auto tile_h : hsizes)
            {
                for(auto tile_w : sizes)
                {
                    for(auto opt : {1, 2, 4, 8})
                    {
                        for(auto nrows : row_runs())
                            add(tile_h, tile_w, opt, tile_c, nrows);
                    }
                }
            }
        }
    }

    void add_channels_last()
    {
        // Lanes run over channels first, so blocks need fewer spatial lanes and
        // more outputs per lane to amortize the per-lane setup
        auto tile_cs = problem.default_channel_tiles();
        for(auto tile_c : tile_cs)
        {
            auto lanes = tile_c / problem.default_channel_vector(tile_c);
            for(auto tile_h : {2, 4, 8, 16})
            {
                for(auto tile_w : {16, 32, 64})
                {
                    if(tile_h * tile_w * lanes < 128)
                        continue;
                    for(auto opt : {2, 4, 8, 16})
                        add(tile_h, tile_w, opt, tile_c, 1);
                }
            }
        }
        // Strided single-channel tiles still win when the data stays in cache and the
        // filter is large enough for per-lane weights to dominate
        add(8, 32, 1, 1, 1);
        add(16, 16, 16, 1, 1);
        add(32, 16, 8, 1, 1);
        if(problem.row_taps() > 1)
        {
            auto tile_c = tile_cs.front();
            add(4, 32, 4, tile_c, 2);
            add(4, 32, 4, tile_c, 4);
            add(2, 32, 4, tile_c, 4);
            add(4, 16, 8, tile_c, 4);
            add(8, 32, 1, 1, 2);
            add(8, 32, 1, 1, 4);
        }
    }

    void add_channels_first()
    {
        // The lane geometries of the original kernel: it swept the (rows, columns) tile
        // row-major, so a block of L lanes over a row of R columns gave each lane a run
        // of consecutive rows. Wide rows keep every wave inside one row.
        add(8, 32, 1, 1, 1);
        add(1, 64, 1, 1, 8);
        add(4, 32, 1, 1, 2);
        add(2, 256, 1, 1, 4);
        add(1, 512, 1, 1, 8);
        add(4, 32, 1, 1, 4);
        add(8, 32, 1, 1, 2);
        add(4, 256, 1, 1, 4);
        add(4, 128, 1, 1, 8);
        add(32, 32, 1, 1, 1);
        add(40, 12, 1, 1, 1);
        add(48, 16, 1, 1, 1);
        add(56, 4, 1, 1, 1);
        add(4, 64, 1, 1, 8);
        add(8, 64, 1, 1, 8);
        add(16, 64, 1, 1, 8);
        if(problem.row_taps() > 1)
        {
            // Longer row runs reuse more halo rows when the filter extends along them
            add(8, 32, 1, 1, 4);
            add(4, 32, 1, 1, 8);
            add(8, 64, 1, 1, 4);
        }
    }
};

struct channelwise_conv_compiler : compiler<channelwise_conv_compiler>
{
    std::vector<std::string> names() const { return {"gpu::channelwise_conv", "channelwise_conv"}; }

    operation compile_op(context& ctx, const std::vector<shape>& inputs, const value& v) const
    {
        hip_compile_options options;
        auto problem = channelwise_conv_problem::from_value(
            inputs, v, ctx.get_current_device().get_max_shared_memory_per_block());
        auto num_spatial       = problem.num_spatial;
        const auto& out_s      = inputs.back();
        options.inputs         = inputs;
        options.output         = out_s;
        options.kernel_name    = v.get("kernel", std::string{"channelwise_conv_kernel"});
        options.virtual_inputs = inputs;

        const auto& out_lens = out_s.lens();

        // Thread block tile dimensions; 1-D convolutions have no row dim to tile
        auto tile_h = v.get("tile_h", num_spatial == 1 ? std::size_t{1} : std::size_t{8});
        if(num_spatial == 1 and tile_h != 1)
            MIGRAPHX_THROW("channelwise_conv: tile_h must be 1 for 1-D convolution");
        auto tile_sizes =
            spatial_tile(num_spatial, tile_h, v.get("tile_w", num_spatial == 1 ? 256 : 32));

        // Outputs per lane along W (last spatial dim)
        auto noutputs = v.get("noutputs", std::size_t{4});
        // Channels per block
        auto tile_c = v.get("tile_c", problem.default_channel_tile());
        // Consecutive output rows per lane
        auto nrows = v.get("nrows", std::size_t{1});
        // Channels per lane
        auto cvec = v.get("cvec", problem.default_channel_vector(tile_c));
        if(tile_c % cvec != 0)
            MIGRAPHX_THROW("channelwise_conv: channel vector must divide the channel tile");

        // Output tile = lane tile with the first spatial dim scaled by nrows and the
        // last one by noutputs
        std::vector<std::size_t> output_tile_sizes = tile_sizes;
        if(num_spatial > 1)
            output_tile_sizes.front() *= nrows;
        output_tile_sizes.back() *= noutputs;

        std::size_t block_size = std::accumulate(
            tile_sizes.begin(), tile_sizes.end(), tile_c / cvec, std::multiplies<>());

        // Blocks: N * (C_out / tile_c) * prod(ceil(out_spatial / output_tile))
        auto num_blocks = std::inner_product(
            out_lens.begin() + 2,
            out_lens.end(),
            output_tile_sizes.begin(),
            out_lens[0] * (out_lens[1] / tile_c),
            std::multiplies<>{},
            [](auto out_spatial, auto tile) { return (out_spatial + tile - 1) / tile; });

        options.set_launch_params(v, num_blocks * block_size, block_size);

        auto src = interpolate_string(channelwise_conv_kernel,
                                      {{"tile", to_string_range(tile_sizes)},
                                       {"ntiles", std::to_string(noutputs)},
                                       {"tile_c", std::to_string(tile_c)},
                                       {"nrows", std::to_string(nrows)},
                                       {"cvec", std::to_string(cvec)},
                                       {"padding", to_string_range(problem.padding)},
                                       {"stride", to_string_range(problem.stride)},
                                       {"dilation", to_string_range(problem.dilation)},
                                       {"kernel", options.kernel_name},
                                       {"params", enum_params(inputs.size(), "void * private_p")},
                                       {"args", enum_params(inputs.size(), "private_p")},
                                       {"post", v.get("post", std::string{"op::id{}"})},
                                       {"preamble", v.get("preamble", std::string{})}});

        return compile_hip_code_object(ctx, src, options);
    }

    compiler_replace
    compile(context& ctx, instruction_ref ins, const operation& op, const value& solution) const
    {
        auto v = op.to_value();
        for(const auto& x : solution)
            v.insert(x);
        if(not ins->module_inputs().empty())
        {
            auto* pm      = ins->module_inputs().front();
            v["preamble"] = generate_pointwise(*pm, "post_channelwise_conv");
            v["post"]     = "MIGRAPHX_LIFT(post_channelwise_conv)";
            v["kernel"]   = "channelwise_conv_" + generate_name_from_ops(*pm) + "_kernel";
        }
        return compile_op(ctx, to_shapes(ins->inputs()), v);
    }

    optional<tuning_config> get_tuning_config(const context& ctx,
                                              instruction_ref ins,
                                              const operation& op,
                                              bool exhaustive) const
    {
        channelwise_conv_solutions solutions{
            channelwise_conv_problem::from_value(
                to_shapes(ins->inputs()),
                op.to_value(),
                ctx.get_current_device().get_max_shared_memory_per_block()),
            ctx.get_current_device().get_wavefront_size()};
        tuning_config tc;
        tc.problem = solutions.problem.key();
        if(exhaustive)
            solutions.add_exhaustive();
        else if(solutions.problem.channels_last())
            solutions.add_channels_last();
        else
            solutions.add_channels_first();
        tc.solutions = std::move(solutions.solutions);
        return tc;
    }
};

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
