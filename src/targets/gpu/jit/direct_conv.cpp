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
#include <migraphx/gpu/compiler.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <migraphx/gpu/compile_hip_code_object.hpp>
#include <migraphx/gpu/compile_hip.hpp>
#include <migraphx/gpu/compile_gen.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/math.hpp>
#include <migraphx/reflect.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/stringutils.hpp>
#include <numeric>
#include <set>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

using namespace migraphx::gpu::gen; // NOLINT

// NOLINTNEXTLINE
static const char* const direct_conv_kernel = R"__migraphx__(
#include <migraphx/kernels/direct_conv.hpp>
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
        direct_conv<index_ints<${tile}>, ${noutputs}, ${tile_k}, ${nrows}, ${kvec}, ${tile_c}, ${csplit}, ${direct_input}, ${scalar_weights}, ${k_fastest}, ${raster}, ${split_store}>(index_ints<${tile}>{}, index_ints<${padding}>{}, index_ints<${stride}>{}, index_ints<${dilation}>{}, ${post}, output, x, w, inputs...);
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

static bool is_power_of_2(std::size_t n) { return n > 0 and (n & (n - 1)) == 0; }

// Threads of the largest block the kernel launches
static const std::size_t max_block_size = 1024;

// One tuning solution: a lane computes kvec output channels of nrows rows by noutputs
// columns spaced tile_w apart; a block covers tile_k output channels over a
// (tile_h * nrows, tile_w * noutputs) spatial tile. It holds csplit copies of the tile's
// lanes, each accumulating its own tile_c of the tile_c * csplit input channels staged at a
// time. With direct_input only the weights are staged and the lanes read the input from
// global memory.
struct direct_conv_config
{
    std::size_t tile_h   = 1;
    std::size_t tile_w   = 64;
    std::size_t noutputs = 1;
    std::size_t nrows    = 1;
    std::size_t tile_k   = 1;
    std::size_t kvec     = 1;
    std::size_t tile_c   = 1;
    std::size_t csplit   = 1;
    bool direct_input    = false;
    // Nothing is staged: each wave reads the weights of its one lane vector of output
    // channels from global memory
    bool scalar_weights = false;
    // Blocks are numbered with the output channels fastest instead of the spatial tiles, so
    // the blocks that read the same input positions run together
    bool k_fastest = false;
    // A block's tile_h * tile_w lanes are consecutive row runs in row order across the whole
    // output instead of a tile
    bool raster = false;
    // Every lane copy adds the partial sums of a share of the accumulators and stores them,
    // instead of the first copy finishing all of them
    bool split_store = false;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.tile_h, "tile_h"),
                    f(self.tile_w, "tile_w"),
                    f(self.noutputs, "noutputs"),
                    f(self.nrows, "nrows"),
                    f(self.tile_k, "tile_k"),
                    f(self.kvec, "kvec"),
                    f(self.tile_c, "tile_c"),
                    f(self.csplit, "csplit"),
                    f(self.direct_input, "direct_input"),
                    f(self.scalar_weights, "scalar_weights"),
                    f(self.k_fastest, "k_fastest"),
                    f(self.raster, "raster"),
                    f(self.split_store, "split_store"));
    }

    std::size_t lanes() const { return tile_h * tile_w * (tile_k / kvec); }
    std::size_t block_size() const { return lanes() * csplit; }
    // Input channels staged in shared memory at a time
    std::size_t stage_c() const { return tile_c * csplit; }
    std::size_t accumulators() const { return kvec * nrows * noutputs; }
};

struct direct_conv_problem
{
    std::vector<shape> inputs;
    std::size_t num_spatial = 2;
    std::vector<std::size_t> stride;
    std::vector<std::size_t> dilation;
    // Begin padding per spatial dim followed by end padding
    std::vector<std::size_t> padding;
    std::size_t max_lds_bytes = 0;
    // Whether the device zero-fills out-of-range buffer loads in the format the kernel
    // builds, which the direct input reads rely on for the padding
    bool buffer_loads = false;

    static direct_conv_problem from_value(const std::vector<shape>& inputs,
                                          const value& v,
                                          std::size_t max_lds_bytes,
                                          bool buffer_loads)
    {
        auto num_spatial = inputs.front().ndim() - 2;
        auto stride      = v.at("stride").to_vector<std::size_t>();
        auto dilation    = v.at("dilation").to_vector<std::size_t>();
        auto padding     = v.at("padding").to_vector<std::size_t>();
        if(stride.size() != num_spatial or dilation.size() != num_spatial)
            MIGRAPHX_THROW("direct_conv: stride and dilation need one value per spatial dim");
        if(padding.size() == num_spatial)
        {
            auto begin = padding;
            padding.insert(padding.end(), begin.begin(), begin.end());
        }
        if(padding.size() != 2 * num_spatial)
            MIGRAPHX_THROW("direct_conv: padding needs one or two values per spatial dim");
        return {inputs,
                num_spatial,
                std::move(stride),
                std::move(dilation),
                std::move(padding),
                max_lds_bytes,
                buffer_loads};
    }

    static direct_conv_problem
    from_value(const context& ctx, const std::vector<shape>& inputs, const value& v)
    {
        const auto& device = ctx.get_current_device();
        return from_value(inputs,
                          v,
                          device.get_max_shared_memory_per_block(),
                          supports_direct_conv_buffer_loads(device.get_gfx_name()));
    }

    // Tuning cache key: stride, dilation and padding change the halo and indexing
    value key() const
    {
        return {{"inputs", to_value(inputs)},
                {"padding", padding},
                {"stride", stride},
                {"dilation", dilation}};
    }

    std::size_t in_channels() const { return inputs.front().lens()[1]; }
    std::size_t out_channels() const { return inputs.back().lens()[1]; }
    std::size_t type_size() const { return inputs.front().type_size(); }
    const std::vector<std::size_t>& weight_lens() const { return inputs[1].lens(); }

    // Input channels the input channel tile should be a multiple of: the kernel reduces
    // half channel pairs with one dot2 instruction when the tile is even
    std::size_t channel_step() const
    {
        if(inputs.front().type() == shape::half_type and in_channels() % 2 == 0)
            return 2;
        return 1;
    }

    // Filter taps per input channel
    std::size_t taps() const
    {
        return std::accumulate(
            weight_lens().begin() + 2, weight_lens().end(), std::size_t{1}, std::multiplies<>{});
    }

    // Input extent one output reads along spatial dim i: the dilated filter
    std::size_t reach(std::size_t i) const { return (weight_lens()[i + 2] - 1) * dilation[i] + 1; }

    // Filter taps along the first spatial dim; more than one lets row runs reuse the halo
    std::size_t row_taps() const { return num_spatial > 1 ? weight_lens()[2] : 1; }

    // Halo rows a lane keeps in registers per filter column and output column: those its
    // row run's taps read
    std::size_t halo_rows(std::size_t nrows) const
    {
        auto span = (nrows - 1) * stride.front() + (row_taps() - 1) * dilation.front() + 1;
        return std::min(span, nrows * row_taps());
    }

    // Lanes of a block along the spatial dims: tile_h on the first, tile_w on the last
    std::vector<std::size_t> lane_tile(const direct_conv_config& c) const
    {
        std::vector<std::size_t> result(num_spatial, 1);
        if(num_spatial > 1)
            result.front() = c.tile_h;
        result.back() = c.tile_w;
        return result;
    }

    // Output tile of a block: the lane tile with the rows and columns per lane
    std::vector<std::size_t> output_tile(const direct_conv_config& c) const
    {
        auto result = lane_tile(c);
        if(num_spatial > 1)
            result.front() *= c.nrows;
        result.back() *= c.noutputs;
        return result;
    }

    // Shared-memory halo elements of one input channel: none when the lanes read the input
    // from global memory
    std::size_t halo_elements(const direct_conv_config& c) const
    {
        if(c.direct_input)
            return 0;
        auto tile = output_tile(c);
        auto dims = range(num_spatial);
        return transform_accumulate(
            dims.begin(), dims.end(), std::size_t{1}, std::multiplies<>{}, [&](auto i) {
                return (tile[i] - 1) * stride[i] + reach(i);
            });
    }

    // Shared memory for the halo of the staged input channels plus their weights. The
    // partial sums of the lane copies reuse the halo's memory. The buffers align to 16
    // bytes, or to a lane's weight vector when it is a wider power of two.
    std::size_t lds_bytes(const direct_conv_config& c) const
    {
        std::size_t dot_size =
            inputs.front().type() == shape::half_type and c.tile_c % 2 == 0 ? 2 : 1;
        auto w_vec        = c.kvec * dot_size * type_size();
        std::size_t align = w_vec > 16 and is_power_of_2(w_vec) ? w_vec : 16;
        auto halo         = std::max(halo_elements(c) * c.stage_c(), std::size_t{1}) * type_size();
        auto copies       = c.split_store ? c.csplit : c.csplit - 1;
        auto partials     = copies * c.accumulators() * c.lanes() * sizeof(float);
        auto weights      = c.scalar_weights ? 1 : c.tile_k * taps() * c.stage_c();
        return ceil_mul_of(std::max(halo, partials), align) +
               ceil_mul_of(weights * type_size(), align);
    }

    // Whether the waves can read the weights from global memory: every lane of a block
    // computes the same whole vector of output channels, the lanes read the input directly
    // so nothing waits on shared memory, and the type has no channel pairs
    bool supports_scalar_weights(const direct_conv_config& c) const
    {
        return c.direct_input and c.tile_k == c.kvec and out_channels() % c.kvec == 0 and
               inputs.front().type() == shape::float_type;
    }

    // Whether the lanes can read the input from global memory: the kernel needs a row and a
    // column dim, and its padding offsets need the input to fit in 2^30 bytes
    bool supports_direct_input() const
    {
        return buffer_loads and num_spatial > 1 and
               inputs.front().bytes() <= (std::size_t{1} << 30);
    }

    // Whether a block's lanes can run in row order across the output: they read the input
    // from global memory, as no halo covers them, and take one column each
    bool supports_raster(const direct_conv_config& c) const
    {
        return c.direct_input and c.noutputs == 1 and c.tile_k == c.kvec;
    }

    // Row runs of one output channel
    std::size_t row_runs(const direct_conv_config& c) const
    {
        const auto& out_lens = inputs.back().lens();
        return std::accumulate(out_lens.begin() + 3,
                               out_lens.end(),
                               integer_divide_ceil(out_lens[2], c.nrows),
                               std::multiplies<>{});
    }

    std::size_t num_blocks(const direct_conv_config& c) const
    {
        const auto& out_lens = inputs.back().lens();
        auto channel_blocks  = out_lens[0] * integer_divide_ceil(out_lens[1], c.tile_k);
        if(c.raster)
            return channel_blocks * integer_divide_ceil(row_runs(c), c.tile_h * c.tile_w);
        auto tile = output_tile(c);
        return std::inner_product(out_lens.begin() + 2,
                                  out_lens.end(),
                                  tile.begin(),
                                  channel_blocks,
                                  std::multiplies<>{},
                                  integer_divide_ceil);
    }

    // Whether the kernel can run the configuration and keeps its registers in budget
    bool valid(const direct_conv_config& c, std::size_t wave) const
    {
        // A solution read from a problem cache may hold zeros
        if(c.kvec == 0 or c.tile_c == 0 or c.csplit == 0)
            return false;
        if(num_spatial < 2 and (c.tile_h != 1 or c.nrows != 1))
            return false;
        if(c.tile_k % c.kvec != 0)
            return false;
        if(in_channels() % c.stage_c() != 0)
            return false;
        if(c.direct_input and not supports_direct_input())
            return false;
        if(c.scalar_weights and not supports_scalar_weights(c))
            return false;
        if(c.raster and not supports_raster(c))
            return false;
        if(c.split_store and c.csplit < 2)
            return false;
        // Power-of-two channel vectors staged in shared memory load as one vector, which it
        // only aligns up to 16 bytes; other widths load element by element. Weights read
        // from global memory stay in scalar registers, which leaves room for wider lanes.
        if(c.kvec > (c.scalar_weights ? 16 : 8))
            return false;
        if(not c.scalar_weights and is_power_of_2(c.kvec) and c.kvec * type_size() > 16)
            return false;
        if(c.accumulators() > 64 or c.noutputs * halo_rows(c.nrows) > 64)
            return false;
        // Whole waves per lane copy, so a wave accumulates one set of input channels
        if(c.lanes() < wave or c.lanes() % wave != 0 or c.block_size() > max_block_size)
            return false;
        return lds_bytes(c) <= max_lds_bytes;
    }
};

struct direct_conv_solutions
{
    direct_conv_problem problem;
    std::size_t wave;
    // Threads that fill the device
    std::size_t max_threads;
    std::vector<value> solutions = {};
    std::set<value> seen         = {};

    // A 1-D convolution has no rows: its lanes all lie along the one spatial dim
    direct_conv_config normalize(direct_conv_config config) const
    {
        if(problem.num_spatial < 2)
        {
            config.tile_w *= config.tile_h;
            config.tile_h = 1;
            config.nrows  = 1;
        }
        return config;
    }

    void add(direct_conv_config config)
    {
        config = normalize(config);
        if(not problem.valid(config, wave))
            return;
        auto v = to_value(config);
        if(seen.insert(v).second)
            solutions.push_back(std::move(v));
    }

    // Largest input channel tile up to max_tile that is a multiple of the channel step,
    // whose staged channels divide the input channels and whose shared memory fits, else 1
    std::size_t fit_tile_c(direct_conv_config c, std::size_t max_tile) const
    {
        if(problem.in_channels() % c.csplit != 0)
            return 1;
        auto tiles = divisors_up_to(problem.in_channels() / c.csplit, max_tile);
        auto it    = std::find_if(tiles.rbegin(), tiles.rend(), [&](auto tile_c) {
            c.tile_c = tile_c;
            return tile_c % problem.channel_step() == 0 and
                   problem.lds_bytes(c) <= problem.max_lds_bytes;
        });
        return it == tiles.rend() ? 1 : *it;
    }

    // Output channels per lane for blocks of tile_k channels: short vectors that load
    // natively
    std::vector<std::size_t> kvecs(std::size_t tile_k) const
    {
        const std::vector<std::size_t> candidates = {4, 8};
        std::vector<std::size_t> result;
        std::copy_if(candidates.begin(), candidates.end(), std::back_inserter(result), [&](auto v) {
            return tile_k % v == 0 and v * problem.type_size() <= 16;
        });
        if(result.empty())
            result.push_back(divisors_up_to(tile_k, 4).back());
        return result;
    }

    // Lane copies worth tuning for a configuration: none, and the two largest counts that
    // divide the input channels, fit a block and keep its threads within the device's. More
    // copies than fill the device only add staging, and every pick of a full sweep on
    // gfx1201 was one of these.
    std::vector<std::size_t> csplits(const direct_conv_config& c) const
    {
        const std::vector<std::size_t> copies = {8, 4, 2};
        auto threads                          = problem.num_blocks(c) * c.lanes();
        std::vector<std::size_t> fits;
        std::copy_if(copies.begin(), copies.end(), std::back_inserter(fits), [&](auto csplit) {
            return problem.in_channels() % csplit == 0 and c.lanes() * csplit <= max_block_size and
                   threads * csplit <= max_threads;
        });
        std::vector<std::size_t> result = {1};
        std::copy_n(
            fits.begin(), std::min<std::size_t>(2, fits.size()), std::back_inserter(result));
        return result;
    }

    // Add the configuration with the largest input channel tile up to each of max_cs that
    // fits, for each number of lane copies worth tuning from min_csplit
    void add_channel_tiles(direct_conv_config c,
                           const std::vector<std::size_t>& max_cs,
                           std::size_t min_csplit = 1)
    {
        c = normalize(c);
        for(auto csplit : csplits(c))
        {
            if(csplit < min_csplit)
                continue;
            c.csplit = csplit;
            for(auto max_c : max_cs)
            {
                c.tile_c = fit_tile_c(c, max_c);
                add(c);
            }
        }
    }

    // Few output channels: lanes compute all of them, or a native vector of them when that
    // is narrower, over wide spatial blocks
    void add_few_outputs()
    {
        auto k    = problem.out_channels();
        auto kvec = k;
        if(is_power_of_2(k) and k * problem.type_size() > 16)
            kvec = 16 / problem.type_size();
        std::vector<std::size_t> row_runs = {1, 2};
        if(problem.row_taps() > 1)
            row_runs.push_back(4);
        for(auto [tile_h, tile_w] : {std::pair<std::size_t, std::size_t>{8, 16}, {4, 32}, {8, 32}})
        {
            for(auto nrows : row_runs)
                add_channel_tiles({tile_h, tile_w, 1, nrows, k, kvec}, {4, 8, 16});
        }
        // Lane copies fill the device with smaller blocks, whose partial sums leave more
        // shared memory for the staged channels (gfx1201 fp32 48->3 5x5 and 64->3 7x7 at
        // 64x64: 1.3x faster than the wide blocks)
        for(auto [tile_h, tile_w] : {std::pair<std::size_t, std::size_t>{8, 8}, {4, 8}, {2, 32}})
        {
            for(auto nrows : row_runs)
            {
                if(nrows > 1)
                    add_channel_tiles({tile_h, tile_w, 1, nrows, k, kvec}, {4, 8, 16}, 2);
            }
        }
    }

    // Blocks of 16 or 32 output channels (8 or 16 below 16) over narrow spatial tiles;
    // multi-row filters reuse long row runs, 1-row filters take two columns per lane
    void add_many_outputs()
    {
        std::vector<std::size_t> tile_ks = {16, 32};
        if(problem.out_channels() < 16)
            tile_ks = {8, 16};
        std::vector<std::size_t> row_runs = {4, 8};
        std::size_t noutputs              = 1;
        if(problem.row_taps() == 1)
        {
            row_runs = {1, 2};
            noutputs = 2;
        }
        for(auto tile_k : tile_ks)
        {
            for(auto kvec : kvecs(tile_k))
            {
                for(auto [tile_h, tile_w] :
                    {std::pair<std::size_t, std::size_t>{1, 32}, {2, 16}, {2, 32}})
                {
                    for(auto nrows : row_runs)
                        add_channel_tiles({tile_h, tile_w, noutputs, nrows, tile_k, kvec}, {4, 8});
                }
            }
        }
        // Lane copies fill the device with one-wave tiles, down to blocks of a single lane
        // vector of output channels, and two columns per lane (gfx1201 fp32 48->12 5x5 at
        // 64x64 and 64->16 5x5 at 128x128: the fastest of 148 configurations)
        for(std::size_t tile_k : {4, 16})
        {
            for(auto kvec : kvecs(tile_k))
            {
                for(auto [tile_h, tile_w] : {std::pair<std::size_t, std::size_t>{2, 16}, {1, 32}})
                {
                    for(std::size_t columns : {1, 2})
                        add_channel_tiles(
                            {tile_h, tile_w, columns, row_runs.front(), tile_k, kvec}, {4, 8}, 2);
                }
            }
        }
    }

    // Lanes that read the input from global memory, for inputs whose rows are contiguous
    // there. The weights are read from global memory too when the waves can share them;
    // otherwise only the weights are staged, so every channel of a lane copy fits one stage
    // and blocks stay small: all the output channels when they are few, else one or two lane
    // vectors. On gfx1201 fp32 channels-first, with staged weights, these beat the staged
    // halo at any stride (3x3 stride 2 1.3-2.8x, 48->3 5x5 and 64->3 7x7 at 64x64 1.7-1.9x);
    // channels-last they lose with few output channels (48->3 5x5 0.6-0.9x).
    // Output channels per lane for blocks whose waves read their weights from global memory:
    // all of them when they are few, else 4 or 8 when they divide the output channels. A
    // lane vector's filters are held in scalar registers, measured up to 147 weights (64->3
    // 7x7). A filter must load as a few wide runs: its taps are adjacent in standard weights,
    // and one load per weight was slower than staged weights, which rules out few taps.
    // In weights whose output channels are adjacent instead, each tap loads a lane vector
    // as one run where it is used, so lanes take 8 or 16 channels (gfx1201 3x3 with 16
    // against 8 of standard weights: 256->256 stride 2 at 128x128 1.18x, 128->128 at
    // 128x128 1.11x; 16 of standard weights lose 10-35% with lane copies).
    std::vector<std::size_t> scalar_kvecs() const
    {
        if(problem.inputs.front().type() != shape::float_type or problem.taps() < 9)
            return {};
        const auto& w                       = problem.inputs[1];
        std::vector<std::size_t> candidates = {4, 8};
        std::size_t max_weights             = 150;
        if(not w.standard())
        {
            if(w.strides().front() != 1)
                return {};
            candidates  = {8, 16};
            max_weights = 200;
        }
        if(problem.out_channels() <= 8)
            candidates = {problem.out_channels()};
        std::vector<std::size_t> result;
        std::copy_if(
            candidates.begin(), candidates.end(), std::back_inserter(result), [&](auto kvec) {
                return problem.out_channels() % kvec == 0 and kvec * problem.taps() <= max_weights;
            });
        return result;
    }

    // A scalar-weight configuration with each number of lane copies worth tuning, and the
    // options that pay for the problem's size (gfx1201 fp32 3x3, alone):
    //   - Blocks numbered with the output channels fastest once the input is larger than
    //     16MB (stride 2 128->256 at 400x400 1.4-2.4x, 64->64 at 512x512 1.05x; smaller
    //     inputs tie or lose up to 6%).
    //   - The store split over the most lane copies when the output has up to two elements
    //     per device thread (96->3 at 128x128 1.09x, 48->3 5x5 at 128x128 1.12x; 128->32 at
    //     128x128 0.98x).
    void add_scalar_variants(direct_conv_config c)
    {
        auto copies = csplits(c);
        for(auto csplit : copies)
        {
            c.csplit = csplit;
            c.tile_c = fit_tile_c(c, problem.in_channels());
            add(c);
            if(problem.inputs.front().bytes() > (std::size_t{1} << 24))
            {
                auto fastest      = c;
                fastest.k_fastest = true;
                add(fastest);
            }
            if(csplit >= 4 and csplit == copies[1] and
               problem.inputs.back().elements() <= 2 * max_threads)
            {
                auto split        = c;
                split.split_store = true;
                add(split);
            }
        }
    }

    // Lanes that read the input and the weights from global memory, so nothing is staged:
    // blocks of one lane vector of output channels over tiles of one or two waves. On gfx1201
    // fp32 channels-first these beat staged weights on all 18 shapes tuned (3x3 stride 2
    // 1.2-1.4x, 48->3 5x5 1.1-1.5x, 64->3 7x7 1.1x). One wave of lanes in row order across
    // the output instead of a tile is the tuner's pick where tiles do not divide the output
    // or the input is large (3x3 stride 2 128->128 at 40x30 1.1x with a split store, 3x3
    // 128->128 at 256x256).
    void add_scalar_weights(const std::vector<std::size_t>& kvecs,
                            const std::vector<std::size_t>& row_runs)
    {
        std::vector<std::pair<std::size_t, std::size_t>> tiles = {{2, 32}, {4, 16}, {8, 8}};
        // Few output channels leave room for one-row tiles (64->3 7x7 at 64x64 1.1x)
        if(problem.out_channels() <= 8)
            tiles.emplace_back(1, 32);
        for(auto kvec : kvecs)
        {
            for(auto [tile_h, tile_w] : tiles)
            {
                for(auto nrows : row_runs)
                    add_scalar_variants({tile_h, tile_w, 1, nrows, kvec, kvec, 1, 1, true, true});
            }
            for(auto nrows : row_runs)
            {
                direct_conv_config c{1, wave, 1, nrows, kvec, kvec, 1, 1, true, true};
                c.raster = true;
                add_scalar_variants(c);
            }
        }
    }

    void add_direct_input()
    {
        if(not problem.supports_direct_input() or problem.inputs.front().strides().back() != 1)
            return;
        std::vector<std::size_t> row_runs = {1};
        if(problem.row_taps() > 1)
            row_runs = {2, 4};
        auto scalar = scalar_kvecs();
        if(not scalar.empty())
        {
            add_scalar_weights(scalar, row_runs);
            return;
        }
        std::vector<std::pair<std::size_t, std::size_t>> channel_tiles;
        if(problem.out_channels() <= 8)
        {
            auto k    = problem.out_channels();
            auto kvec = k;
            if(is_power_of_2(k) and k * problem.type_size() > 16)
                kvec = 16 / problem.type_size();
            channel_tiles.emplace_back(k, kvec);
        }
        else
        {
            for(auto kvec : kvecs(8))
            {
                channel_tiles.emplace_back(kvec, kvec);
                channel_tiles.emplace_back(2 * kvec, kvec);
            }
        }
        for(auto [tile_k, kvec] : channel_tiles)
        {
            for(auto [tile_h, tile_w] : {std::pair<std::size_t, std::size_t>{2, 32}, {4, 16}})
            {
                for(auto nrows : row_runs)
                    add_channel_tiles({tile_h, tile_w, 1, nrows, tile_k, kvec, 1, 1, true},
                                      {problem.in_channels()});
            }
        }
    }

    // Split the reduction across waves until there are enough threads for the device.
    void split_channels(direct_conv_config& c, std::size_t max_split, std::size_t target) const
    {
        const auto threads = problem.num_blocks(c) * c.lanes();
        while(c.csplit < max_split and threads * c.csplit < target and
              problem.in_channels() % (2 * c.csplit) == 0)
            c.csplit *= 2;
    }

    // Four-row runs that fit in one wave can split the reduction over up to eight waves.
    void add_stride2_channel_runs()
    {
        direct_conv_config c{1, wave, 1, 4, 8, 8, 1, 1, true, true};
        if(problem.row_runs(c) > wave or problem.in_channels() % 8 != 0)
            c.nrows = 2;
        // On large inputs group blocks that reuse the same patch of the input.
        c.k_fastest = problem.inputs.front().bytes() > (std::size_t{1} << 23);
        c.raster    = not c.k_fastest;
        if(c.k_fastest)
            c.tile_h = 2;
        split_channels(c, c.nrows == 4 ? 8 : 4, max_threads / 2);
        c.split_store = c.csplit > 1;
        // Interleave four waves over consecutive channels to keep their weight reads close.
        c.tile_c = c.csplit == 4 ? 1 : problem.in_channels() / c.csplit;
        add(c);
    }

    // On gfx1200 and gfx1201, use wider vectors when there are enough output elements to keep
    // the device busy. For large outputs, one row per lane needs fewer lane copies.
    void add_gfx12_stride2_channel_runs()
    {
        const auto outputs = problem.inputs.back().elements();
        const bool wide    = outputs > 2 * max_threads;
        const auto kvec    = wide ? 16u : 8u;
        const auto rows    = outputs > 4 * max_threads ? 1u : 2u;
        direct_conv_config c{1, wave, 1, rows, kvec, kvec, 1, 1, true, true};
        c.raster = true;
        split_channels(c, 8, wide ? max_threads / 2 : max_threads / 4);
        c.split_store = c.csplit > 1 and rows > 1;
        // With eight copies, let each wave read a contiguous run of input channels.
        c.k_fastest = not wide and c.csplit < 8;
        c.tile_c    = c.k_fastest or rows == 1 ? 1 : problem.in_channels() / c.csplit;
        add(c);
    }

    void add_default(const context& ctx)
    {
        const auto& gfx  = ctx.get_current_device().get_gfx_name();
        const bool gfx12 = contains({"gfx1200", "gfx1201"}, gfx);
        if((gfx12 or contains({"gfx1100", "gfx1151"}, gfx)) and
           problem.stride == std::vector<std::size_t>{2, 2} and problem.row_taps() == 3 and
           problem.taps() == 9 and problem.inputs[1].strides().front() == 1 and
           problem.inputs.front().standard() and problem.dilation == std::vector<std::size_t>{1, 1})
        {
            if(gfx12 and problem.inputs.front().bytes() <= (std::size_t{1} << 23))
                add_gfx12_stride2_channel_runs();
            else
                add_stride2_channel_runs();
            if(not solutions.empty())
                return;
        }
        if(problem.out_channels() <= 8)
            add_few_outputs();
        else
            add_many_outputs();
        add_direct_input();
        add_fallback();
    }

    // A small tile that fits whenever one input channel of an 8x64 output tile does,
    // so every convolution prefuse_ops offloads has a solution
    void add_fallback() { add({8, 32, 2, 1, 1, 1, 1}); }

    // Every row run, outputs per lane and input channel tile of a lane tile
    void add_variants(std::size_t tile_h, std::size_t tile_w, std::size_t tile_k, std::size_t kvec)
    {
        for(std::size_t nrows : {1, 2, 4, 8})
        {
            for(std::size_t noutputs : {1, 2, 4, 8})
                add_channel_tiles({tile_h, tile_w, noutputs, nrows, tile_k, kvec},
                                  {1, 4, 8, 16, 32});
        }
    }

    void add_exhaustive()
    {
        auto tile_ks = divisors_up_to(problem.out_channels(), 64);
        for(std::size_t t : {8, 16, 32, 64})
        {
            if(not contains(tile_ks, t))
                tile_ks.push_back(t);
        }
        for(auto tile_k : tile_ks)
        {
            for(auto kvec : divisors_up_to(tile_k, 8))
            {
                for(std::size_t tile_h : {1, 2, 4, 8, 16})
                {
                    for(std::size_t tile_w : {8, 16, 32, 64})
                        add_variants(tile_h, tile_w, tile_k, kvec);
                }
            }
        }
        add_direct_input();
        add_fallback();
    }
};

// Threads that fill the device
static std::size_t device_threads(const context& ctx)
{
    const auto& device = ctx.get_current_device();
    return device.get_cu_count() * device.get_max_workitems_per_cu();
}

struct direct_conv_compiler : compiler<direct_conv_compiler>
{
    std::vector<std::string> names() const { return {"gpu::direct_conv", "direct_conv"}; }

    operation compile_op(context& ctx, const std::vector<shape>& inputs, const value& v) const
    {
        auto problem = direct_conv_problem::from_value(ctx, inputs, v);
        auto wave    = ctx.get_current_device().get_wavefront_size();

        direct_conv_config config;
        if(v.contains("tile_k"))
        {
            config = from_value<direct_conv_config>(v);
        }
        else
        {
            direct_conv_solutions solutions{problem, wave, device_threads(ctx)};
            solutions.add_default(ctx);
            if(solutions.solutions.empty())
                MIGRAPHX_THROW("direct_conv: no valid configuration");
            config = from_value<direct_conv_config>(solutions.solutions.front());
        }
        if(not problem.valid(config, wave))
            MIGRAPHX_THROW("direct_conv: invalid configuration " + to_string(to_value(config)));

        hip_compile_options options;
        options.inputs         = inputs;
        options.output         = inputs.back();
        options.kernel_name    = v.get("kernel", std::string{"direct_conv_kernel"});
        options.virtual_inputs = inputs;
        options.set_launch_params(
            v, problem.num_blocks(config) * config.block_size(), config.block_size());

        auto src = interpolate_string(direct_conv_kernel,
                                      {{"tile", to_string_range(problem.lane_tile(config))},
                                       {"noutputs", std::to_string(config.noutputs)},
                                       {"tile_k", std::to_string(config.tile_k)},
                                       {"nrows", std::to_string(config.nrows)},
                                       {"kvec", std::to_string(config.kvec)},
                                       {"tile_c", std::to_string(config.tile_c)},
                                       {"csplit", std::to_string(config.csplit)},
                                       {"direct_input", config.direct_input ? "true" : "false"},
                                       {"scalar_weights", config.scalar_weights ? "true" : "false"},
                                       {"k_fastest", config.k_fastest ? "true" : "false"},
                                       {"raster", config.raster ? "true" : "false"},
                                       {"split_store", config.split_store ? "true" : "false"},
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
            v["preamble"] = generate_pointwise(*pm, "post_direct_conv");
            v["post"]     = "MIGRAPHX_LIFT(post_direct_conv)";
            v["kernel"]   = "direct_conv_" + generate_name_from_ops(*pm) + "_kernel";
        }
        return compile_op(ctx, to_shapes(ins->inputs()), v);
    }

    optional<tuning_config> get_tuning_config(const context& ctx,
                                              instruction_ref ins,
                                              const operation& op,
                                              bool exhaustive) const
    {
        direct_conv_solutions solutions{
            direct_conv_problem::from_value(ctx, to_shapes(ins->inputs()), op.to_value()),
            ctx.get_current_device().get_wavefront_size(),
            device_threads(ctx)};
        tuning_config tc;
        tc.problem = solutions.problem.key();
        if(exhaustive)
            solutions.add_exhaustive();
        else
            solutions.add_default(ctx);
        tc.solutions = std::move(solutions.solutions);
        return tc;
    }
};

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
