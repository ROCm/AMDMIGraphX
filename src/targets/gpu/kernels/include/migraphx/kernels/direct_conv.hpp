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
#ifndef MIGRAPHX_GUARD_KERNELS_DIRECT_CONV_HPP
#define MIGRAPHX_GUARD_KERNELS_DIRECT_CONV_HPP

#include <migraphx/kernels/tiled_conv.hpp>
#include <migraphx/kernels/buffer_load.hpp>

namespace migraphx {

// Input channels a lane reduces per dot product: half channel pairs map onto
// v_dot2_f32_f16
template <class T, index_int CTile>
constexpr index_int direct_conv_dot_size()
{
    return is_same<T, half>{} and CTile % 2 == 0 ? 2 : 1;
}

// Shared-memory layout of the staged (CTile, KTile, k...) weights with dim 1 fastest, so a
// lane reads its KVec output channels as one vector. With dot products of D channels, dim 1
// holds D input channels per output channel, so an operand's values are adjacent.
template <index_int CTile, index_int KTile, class Weights>
constexpr auto direct_conv_weights_shape(Weights)
{
    constexpr auto lens    = return_array_c([] {
        auto result = get_shape_c<Weights>{}.lens;
        result[0]   = CTile;
        result[1]   = KTile;
        return result;
    });
    constexpr index_int nd = lens.size();
    constexpr auto perm    = generate_const_array<index_int>(_c<nd>, [](auto i) {
        if constexpr(i == 0)
            return index_c<0>;
        else if constexpr(i == nd - 1)
            return index_c<1>;
        else
            return index_c<i + 1>;
    });
    return make_shape_from_permutation(lens, perm);
}

// Stage the block's weights for the input channels starting at `channel` in the
// direct_conv_weights_shape layout. Elements are visited in global memory order so the loads
// coalesce; output channels past the end of a partial tile get zeros.
template <index_int D, class Tiler, class Weights, class WeightsLds>
__device__ void
direct_conv_copy_weights(const Tiler& tiler, Weights w, WeightsLds w_lds, index_int channel)
{
    constexpr auto lds_lens   = get_shape_c<WeightsLds>{}.lens;
    constexpr auto chunk_lens = return_array_c([] {
        auto result = get_shape_c<WeightsLds>{}.lens;
        result[0]   = get_shape_c<WeightsLds>{}.lens[1] / D;
        result[1]   = get_shape_c<WeightsLds>{}.lens[0] * D;
        return result;
    });
    constexpr auto dot_shape  = make_shape(index_ints<lds_lens[0], D>{});
    constexpr auto perm       = find_permutation(get_shape_c<Weights>{});
    array<index_int, lds_lens.size()> start{};
    start[0] = tiler.origin[1];
    start[1] = channel;
    tiler.idx.local_stride(_c<chunk_lens.product()>, [&](auto i) {
        auto multi     = multi_from_permutation(chunk_lens, perm, i);
        auto dot_multi = dot_shape.multi(multi[1]);
        auto lds_multi = multi;
        lds_multi[0]   = dot_multi[0];
        lds_multi[1]   = multi[0] * D + dot_multi[1];
        if constexpr(Tiler::partial_channel_tile())
        {
            constexpr index_int out_channels = get_shape_c<Weights>{}.lens[0];
            using type                       = typename WeightsLds::type;
            auto pos                         = start + multi;
            w_lds[lds_multi]                 = pos[0] < out_channels ? type{w[pos]} : type{0};
        }
        else
        {
            w_lds[lds_multi] = w[start + multi];
        }
    });
}

// A lane's input window in global memory, for reading the input without staging it: the
// byte offsets of the halo rows of its row run and of every filter column of its column
// tiles. An element in the padding gets an offset that keeps the sum of a row, a column and
// a channel offset past the end of the buffer, where loads return zero.
template <class Input, index_int D, index_int Rows, index_int Cols>
struct direct_conv_window
{
    using type = typename Input::type;

    __amdgpu_buffer_rsrc_t rsrc;
    array<index_int, Rows> rows;
    array<index_int, Cols> cols;
    // Byte offset of the block's batch and the first staged channel
    index_int stage;

    static constexpr index_int channel_bytes()
    {
        return get_shape_c<Input>{}.strides[1] * sizeof(type);
    }

    // The D channels `channel` bytes into the input at halo row `row` of column `col`
    __device__ auto load(index_int channel, index_int row, index_int col) const
    {
        auto offset = rows[row] + cols[col];
        if constexpr(D == 1)
            return buffer_load<type>(rsrc, offset, channel);
        else if constexpr(get_shape_c<Input>{}.strides[1] == 1)
            return buffer_load_vec<type, D>(rsrc, offset, channel);
        else
            return vec_generate<D>([&](auto d) {
                return buffer_load<type>(rsrc, offset, channel + d * channel_bytes());
            });
    }
};

// The window of a lane computing NRows rows by NTiles columns TileW apart, reading D
// channels per element
template <index_int NTiles,
          index_int NRows,
          index_int D,
          index_int TileW,
          class Tiler,
          class Input,
          class Weights,
          class Dilation>
__device__ auto make_direct_conv_window(const Tiler& tiler, Input x, Weights, Dilation)
{
    using type               = typename Input::type;
    constexpr auto s         = get_shape_c<Input>{};
    constexpr index_int ndim = s.lens.size();
    static_assert(ndim > 3, "Window needs a row dim and a column dim");
    constexpr auto stride   = Tiler::get_stride();
    constexpr auto dilation = Dilation{};
    constexpr auto pad      = Tiler::left_padding();
    constexpr index_int halo_rows =
        run_halo_rows<NRows, get_shape_c<Weights>{}.lens[2], stride[2], dilation[2]>();
    constexpr auto col_shape  = make_shape(return_array_c([] {
        auto result = get_shape_c<Weights>{}.lens;
        result[0]   = 1;
        result[1]   = 1;
        result[2]   = 1;
        return result;
    }));
    constexpr auto cols_shape = make_shape(index_ints<col_shape.elements(), NTiles>{});
    constexpr index_int bytes = s.element_space() * sizeof(type);
    // Two of these plus an offset inside the buffer do not wrap
    constexpr index_int outside = index_int{1} << 30;
    static_assert(bytes <= outside, "Input too large for the padding offsets");

    // The lane's first position in the padded input
    auto start = (tiler.tile_origin + tiler.lane) * stride;
    direct_conv_window<Input, D, halo_rows, cols_shape.elements()> result;
    result.rsrc  = make_oob_buffer_rsrc(x.data(), bytes);
    result.stage = tiler.origin[0] * s.strides[0] * sizeof(type);
    repeat(_c<halo_rows>, [&](auto i) {
        index_int row  = start[2] + i - pad[2];
        result.rows[i] = row * s.strides[2] * sizeof(type);
        // Without padding a row past the input belongs to an output that is not stored
        if constexpr(Tiler::total_padding()[2] != 0)
        {
            if(row >= s.lens[2])
                result.rows[i] = outside;
        }
    });
    repeat(col_shape.elements(), [&](auto j) {
        auto col_multi = col_shape.multi(j);
        repeat(_c<NTiles>, [&](auto t) {
            auto pos = start + col_multi * dilation - pad;
            pos[ndim - 1] += t * TileW * stride[ndim - 1];
            index_int offset = 0;
            bool inside      = true;
            repeat(_c<ndim - 3>, [&](auto i) {
                constexpr index_int d = i + 3;
                offset += pos[d] * s.strides[d] * sizeof(type);
                if constexpr(Tiler::total_padding()[d] != 0)
                    inside = inside and pos[d] < s.lens[d];
            });
            result.cols[cols_shape.index(array<index_int, 2>{j, t})] = inside ? offset : outside;
        });
    });
    return result;
}

// Halo values of one filter column for each of the lane's NTiles column tiles, keeping the
// rows that the taps of its row runs read. in_multi is the lane's first halo position and
// col_offset the column's offset from it.
template <index_int NTiles,
          index_int NRows,
          index_int Taps,
          index_int TileStep,
          class Halo,
          class Pos,
          class Offset,
          class Stride,
          class Dilation>
__device__ auto
direct_conv_load_column(Halo x_ch, Pos in_multi, Offset col_offset, index_int, Stride, Dilation)
{
    using type                    = typename Halo::type;
    constexpr index_int ndim      = get_shape_c<Halo>{}.lens.size();
    constexpr auto stride         = Stride{};
    constexpr auto dilation       = Dilation{};
    constexpr index_int halo_rows = run_halo_rows<NRows, Taps, stride[2], dilation[2]>();
    static_assert(halo_rows <= get_shape_c<Halo>{}.lens[2], "Row run reads past the halo");
    constexpr auto col_rows = make_shape(index_ints<NTiles, halo_rows>{});
    auto origin             = in_multi + col_offset;
    array<type, col_rows.elements()> col;
    repeat(_c<NTiles>, [&](auto t) {
        repeat(_c<halo_rows>, [&](auto i) {
            if constexpr(halo_row_used<NRows, Taps, stride[2], dilation[2]>(decltype(i){}))
            {
                auto pos = origin;
                pos[2] += i;
                pos[ndim - 1] += t * TileStep;
                col[col_rows.index(array<index_int, 2>{t, i})] = x_ch[pos];
            }
        });
    });
    return col;
}

// The same values read through the lane's window, for filter column j of channel group
// in_multi[1] of the stage
template <index_int NTiles,
          index_int NRows,
          index_int Taps,
          index_int TileStep,
          class Input,
          index_int D,
          index_int Rows,
          index_int Cols,
          class Pos,
          class Offset,
          class Stride,
          class Dilation>
__device__ auto direct_conv_load_column(const direct_conv_window<Input, D, Rows, Cols>& x,
                                        Pos in_multi,
                                        Offset,
                                        index_int j,
                                        Stride,
                                        Dilation)
{
    constexpr auto stride   = Stride{};
    constexpr auto dilation = Dilation{};
    static_assert(Rows == run_halo_rows<NRows, Taps, stride[2], dilation[2]>() and
                      Cols % NTiles == 0,
                  "Window of another lane shape");
    constexpr auto col_rows = make_shape(index_ints<NTiles, Rows>{});
    index_int channel       = x.stage + in_multi[1] * D * x.channel_bytes();
    array<decltype(x.load(0, 0, 0)), col_rows.elements()> col;
    repeat(_c<NTiles>, [&](auto t) {
        repeat(_c<Rows>, [&](auto i) {
            if constexpr(halo_row_used<NRows, Taps, stride[2], dilation[2]>(decltype(i){}))
                col[col_rows.index(array<index_int, 2>{t, i})] = x.load(channel, i, j * NTiles + t);
        });
    });
    return col;
}

// The weight operands of a lane's KVec output channels at w_multi, D input channels each,
// as one vector load when they are aligned
template <index_int KVec, index_int D, class Weights, class Pos>
__device__ auto direct_conv_load_weights(Weights w_ch, Pos w_multi)
{
    using type = typename Weights::type;
    array<type, KVec * D> values;
    if constexpr(channel_vector_aligned<KVec * D>(get_shape_c<Weights>{}))
    {
        values = load_channels<KVec * D>(w_ch, w_multi);
    }
    else
    {
        repeat(_c<KVec>, [&](auto v) {
            auto pos = w_multi;
            pos[1] += v * D;
            auto operand = load_channels<D>(w_ch, pos);
            repeat(_c<D>, [&](auto d) { values[v * D + d] = operand[d]; });
        });
    }
    if constexpr(D == 1)
    {
        return values;
    }
    else
    {
        array<vec<type, D>, KVec> result;
        repeat(_c<KVec>, [&](auto v) {
            result[v] = vec_generate<D>([&](auto d) { return values[v * D + d]; });
        });
        return result;
    }
}

// The (K, C, k...) weights of a block whose lanes all compute the same output channels,
// read from global memory. The weights of a wave's lanes are then the same, so they load
// once per wave into scalar registers instead of through shared memory.
template <class Weights>
struct direct_conv_block_weights
{
    using type       = typename Weights::type;
    using shape_type = get_shape_c<Weights>;

    Weights w;
    // The block's first output channel and the first input channel of the stage
    index_int k;
    index_int channel;
};

// N consecutive values read with the widest loads that cover them exactly, so nothing past
// the run is read. The loads assume only the alignment of T.
template <index_int N, class T>
__device__ array<T, N> direct_conv_load_run(const T* p)
{
    array<T, N> result;
    repeat_down_by_2_c<16>([&](auto width) {
        constexpr index_int w     = width;
        constexpr index_int count = w == 16 ? N / 16 : (N % (2 * w)) / w;
        constexpr index_int start = w == 16 ? 0 : N / (2 * w) * (2 * w);
        repeat(_c<count>, [&](auto j) {
            constexpr index_int first = start + j * w;
            if constexpr(w == 1)
            {
                result[first] = p[first];
            }
            else
            {
                vec<T, w> v;
                __builtin_memcpy(&v, p + first, sizeof(v));
                for(index_int i = 0; i < w; i++)
                    result[first + i] = v[i];
            }
        });
    });
    return result;
}

// The filter taps of the weights in the order of a standard layout: (1, 1, k...)
template <class Weights>
constexpr auto direct_conv_tap_shape()
{
    return make_shape(return_array_c([] {
        auto result = get_shape_c<Weights>{}.lens;
        result[0]   = 1;
        result[1]   = 1;
        return result;
    }));
}

// Whether the taps of one output and input channel are consecutive in memory
template <class Weights>
constexpr bool direct_conv_taps_contiguous()
{
    constexpr auto taps = direct_conv_tap_shape<Weights>();
    for(index_int i = 0; i < taps.elements(); i++)
    {
        if(get_shape_c<Weights>{}.index(taps.multi(i)) != i)
            return false;
    }
    return true;
}

// The filters of a block's KVec output channels for one input channel, held in registers
// as (output channel, tap)
template <class Weights, index_int KVec>
struct direct_conv_filters
{
    using type       = typename Weights::type;
    using shape_type = get_shape_c<Weights>;

    array<type, KVec * direct_conv_tap_shape<Weights>().elements()> values;
};

// Whether the output channels of one input channel and tap are consecutive in memory
template <class Weights>
constexpr bool direct_conv_channels_contiguous()
{
    return get_shape_c<Weights>{}.strides[0] == 1;
}

// The weights of a block's output channels for one input channel, left in global memory
// where each tap's channels are one run
template <class Weights>
struct direct_conv_channel_runs
{
    using type       = typename Weights::type;
    using shape_type = get_shape_c<Weights>;

    // The block's first output channel at the first tap
    const type* taps;
};

// Staged weights are read tap by tap
template <index_int KVec, class Weights>
__device__ auto direct_conv_channel_weights(Weights w_ch, index_int)
{
    return w_ch;
}

// Global weights load a whole filter per output channel when its taps are consecutive, as
// each separate load computes its own address. When the output channels are consecutive
// instead, they stay in memory and each tap loads its channels as one run where it is used.
template <index_int KVec, class Weights>
__device__ auto direct_conv_channel_weights(const direct_conv_block_weights<Weights>& w_blk,
                                            index_int channel)
{
    using type               = typename Weights::type;
    constexpr auto s         = get_shape_c<Weights>{};
    constexpr auto tap_shape = direct_conv_tap_shape<Weights>();
    constexpr index_int taps = tap_shape.elements();
    if constexpr(direct_conv_channels_contiguous<Weights>() and
                 not direct_conv_taps_contiguous<Weights>())
    {
        auto first = tap_shape.multi(0);
        first[0]   = w_blk.k;
        first[1]   = w_blk.channel + channel;
        return direct_conv_channel_runs<Weights>{w_blk.w.data() + s.index(first)};
    }
    else
    {
        direct_conv_filters<Weights, KVec> result;
        repeat(_c<KVec>, [&](auto v) {
            auto pos = tap_shape.multi(0);
            pos[0]   = w_blk.k + v;
            pos[1]   = w_blk.channel + channel;
            if constexpr(direct_conv_taps_contiguous<Weights>())
            {
                const type* filter = w_blk.w.data() + s.index(pos);
                auto values        = direct_conv_load_run<taps>(filter);
                repeat(_c<taps>, [&](auto i) { result.values[v * taps + i] = values[i]; });
            }
            else
            {
                repeat(_c<taps>, [&](auto i) {
                    result.values[v * taps + i] = w_blk.w[pos + tap_shape.multi(i)];
                });
            }
        });
        return result;
    }
}

// The weights of the block's KVec output channels at the taps of w_multi
template <index_int KVec, index_int D, class Weights, class Pos>
__device__ auto direct_conv_load_weights(const direct_conv_filters<Weights, KVec>& filters,
                                         Pos w_multi)
{
    static_assert(D == 1, "Channel pairs are not adjacent in the weights");
    constexpr auto tap_shape = direct_conv_tap_shape<Weights>();
    auto tap                 = w_multi;
    tap[0]                   = 0;
    tap[1]                   = 0;
    array<typename Weights::type, KVec> values;
    repeat(_c<KVec>, [&](auto v) {
        values[v] = filters.values[v * tap_shape.elements() + tap_shape.index(tap)];
    });
    return values;
}

// The weights of the block's KVec output channels at the taps of w_multi, read as one run
template <index_int KVec, index_int D, class Weights, class Pos>
__device__ auto direct_conv_load_weights(const direct_conv_channel_runs<Weights>& runs, Pos w_multi)
{
    static_assert(D == 1, "Channel pairs are not adjacent in the weights");
    auto tap = w_multi;
    tap[0]   = 0;
    tap[1]   = 0;
    return direct_conv_load_run<KVec>(runs.taps + get_shape_c<Weights>{}.index(tap));
}

// The weights the lanes read for the stage of input channels starting at `channel`: staged
// in shared memory, or with Scalar left in global memory
template <bool Scalar, index_int D, class Tiler, class Weights, class WeightsLds>
__device__ auto
direct_conv_stage_weights(const Tiler& tiler, Weights w, WeightsLds w_lds, index_int channel)
{
    if constexpr(Scalar)
    {
        return direct_conv_block_weights<Weights>{w, tiler.origin[1], channel};
    }
    else
    {
        direct_conv_copy_weights<D>(tiler, w, w_lds, channel);
        __syncthreads();
        return w_lds;
    }
}

// Multiply the KVec weight operands of filter row r with the column values each of the
// lane's outputs reads for that row
template <index_int NTiles,
          index_int NRows,
          index_int KVec,
          index_int Taps,
          class Acc,
          class Col,
          class Values,
          class R,
          class Stride,
          class Dilation>
__device__ Acc direct_conv_fma(Acc acc, const Col& col, const Values& wv, R r, Stride, Dilation)
{
    constexpr auto stride    = Stride{};
    constexpr auto dilation  = Dilation{};
    constexpr auto acc_shape = make_shape(index_ints<NTiles, NRows, KVec>{});
    constexpr auto col_rows  = make_shape(index_ints<NTiles, decltype(col.size()){} / NTiles>{});
    repeat(_c<KVec>, [&](auto v) {
        repeat(_c<NTiles>, [&](auto t) {
            repeat(_c<NRows>, [&](auto q) {
                constexpr index_int row = q * stride[2] + r * dilation[2];
                static_assert(row < col_rows.lens[1] and
                                  halo_row_used<NRows, Taps, stride[2], dilation[2]>(row),
                              "Tap reads an unloaded halo row");
                auto i = acc_shape.index(array<index_int, 3>{t, q, v});
                acc[i] = vec_dot(col[col_rows.index(array<index_int, 2>{t, row})], wv[v], acc[i]);
            });
        });
    });
    return acc;
}

// Accumulate one staged channel group (D input channels) over every filter tap into the
// lane's NTiles x NRows x KVec outputs. in_multi is the lane's first halo position with the
// group in dim 1. A column's halo rows load once for all its taps, and each weight operand
// serves all the lane's outputs.
template <index_int NTiles,
          index_int NRows,
          index_int KVec,
          index_int TileW,
          index_int D,
          class Acc,
          class Halo,
          class Weights,
          class Pos,
          class Stride,
          class Dilation>
__device__ Acc direct_conv_accumulate(Acc acc,
                                      Halo x_ch,
                                      Weights w_ch,
                                      Pos in_multi,
                                      index_int lane_k,
                                      Stride stride,
                                      Dilation dilation)
{
    constexpr auto k_lens         = get_shape_c<Weights>{}.lens;
    constexpr index_int kh        = k_lens[2];
    constexpr auto col_shape      = make_shape(return_array_c([] {
        auto result = get_shape_c<Weights>{}.lens;
        result[0]   = 1;
        result[1]   = 1;
        result[2]   = 1;
        return result;
    }));
    constexpr index_int tile_step = TileW * Stride{}[k_lens.size() - 1];
    auto w_c                      = direct_conv_channel_weights<KVec>(w_ch, in_multi[1]);
    repeat(col_shape.elements(), [&](auto j) {
        auto col_multi = col_shape.multi(j);
        auto col       = direct_conv_load_column<NTiles, NRows, kh, tile_step>(
            x_ch, in_multi, col_multi * dilation, j, stride, dilation);
        repeat(_c<kh>, [&](auto r) {
            auto w_multi = col_multi;
            w_multi[0]   = in_multi[1];
            w_multi[1]   = lane_k * D;
            w_multi[2]   = r;
            acc          = direct_conv_fma<NTiles, NRows, KVec, kh>(
                acc, col, direct_conv_load_weights<KVec, D>(w_c, w_multi), r, stride, dilation);
        });
    });
    return acc;
}

// Apply the fused op to row r of the lane's accumulators and store its channels. A partial
// channel tile stores only the channels the tiler contains, element by element.
template <index_int KVec,
          class ConvType,
          class Tiler,
          class F,
          class Output,
          class Pack,
          class Pos,
          class Acc,
          class R>
__device__ void direct_conv_store(
    const Tiler& tiler, F f, Output out_ch, Pack xs_pack, Pos pos, const Acc& acc, R r)
{
    if constexpr(not Tiler::partial_channel_tile())
    {
        tiled_conv_store<KVec, ConvType>(f, out_ch, xs_pack, pos, acc, r);
    }
    else
    {
        constexpr auto acc_shape = make_shape(index_ints<decltype(acc.size()){} / KVec, KVec>{});
        xs_pack([&](auto... xs) {
            repeat(_c<KVec>, [&](auto v) {
                auto p = pos;
                p[1] += v;
                if(not tiler.contains(p))
                    return;
                out_ch[p] =
                    f(static_cast<ConvType>(acc[acc_shape.index(array<index_int, 2>{r, v})]),
                      xs[p]...);
            });
        });
    }
}

// Add the partial sums of a block's CSplit lane copies through shared memory. Only the first
// copy returns the totals; the others return their own partial sums.
template <index_int CSplit, index_int Lanes, index_int N>
__device__ array<float, N> direct_conv_sum_splits(index idx, array<float, N> acc, float* partials)
{
    // Lane innermost so a wave writes consecutive words
    constexpr auto shape  = make_shape(index_ints<CSplit - 1, N, Lanes>{});
    const index_int split = idx.local / Lanes;
    const index_int lane  = idx.local % Lanes;
    if(split > 0)
    {
        repeat(_c<N>, [&](auto i) {
            partials[shape.index(array<index_int, 3>{split - 1, i, lane})] = acc[i];
        });
    }
    __syncthreads();
    if(split == 0)
    {
        repeat(_c<N>, [&](auto i) {
            repeat(_c<CSplit - 1>, [&](auto s) {
                acc[i] += partials[shape.index(array<index_int, 3>{s, i, lane})];
            });
        });
    }
    return acc;
}

// Add the partial sums of a block's CSplit lane copies through shared memory, with every copy
// finishing a share of the lane's accumulators: it adds their partial sums, applies the fused
// op and stores them. The waves of the first copy then do no more than the others.
template <index_int CSplit,
          index_int NTiles,
          index_int NRows,
          index_int KVec,
          bool Checked,
          class ConvType,
          class Tiler,
          class TileLens,
          class F,
          class Output,
          class Pack,
          index_int N>
__device__ void direct_conv_split_store(const Tiler& tiler,
                                        TileLens,
                                        F f,
                                        Output out_ch,
                                        Pack xs_pack,
                                        const array<float, N>& acc,
                                        float* partials)
{
    static_assert(N == NTiles * NRows * KVec, "Accumulators of another lane shape");
    constexpr index_int lanes = Tiler::lane_lens().product();
    // Lane innermost so a wave writes consecutive words
    constexpr auto shape     = make_shape(index_ints<CSplit, N, lanes>{});
    constexpr auto acc_shape = make_shape(index_ints<NTiles, NRows, KVec>{});
    // A wave holds lanes of one copy, so its share is a scalar
    const index_int split = __builtin_amdgcn_readfirstlane(tiler.idx.local / lanes);
    const index_int lane  = tiler.idx.local % lanes;
    repeat(_c<N>,
           [&](auto i) { partials[shape.index(array<index_int, 3>{split, i, lane})] = acc[i]; });
    __syncthreads();
    xs_pack([&](auto... xs) {
        repeat(_c<(N + CSplit - 1) / CSplit>, [&](auto j) {
            const index_int i = split + j * CSplit;
            if(i >= N)
                return;
            float sum = 0;
            repeat(_c<CSplit>,
                   [&](auto s) { sum += partials[shape.index(array<index_int, 3>{s, i, lane})]; });
            auto multi = acc_shape.multi(i);
            auto pos   = tiler.tile_origin + tiler.lane;
            pos[pos.size() - 1] += multi[0] * TileLens{}.back();
            pos[2] += multi[1];
            pos[1] += multi[2];
            if constexpr(Checked)
            {
                if(not tiler.contains(pos))
                    return;
            }
            out_ch[pos] = f(static_cast<ConvType>(sum), xs[pos]...);
        });
    });
}

// Dense convolution: a block computes KTile output channels over a spatial tile and a lane
// computes KVec output channels of NRows rows by NTiles strided columns. The input channels
// are staged CTile * CSplit at a time in shared memory, as halos for the tile and as the
// weights of the block's output channels, and reduced in dot products of
// direct_conv_dot_size. A block holds CSplit copies of the tile's lanes: each copy
// accumulates its own CTile of the staged channels, so small outputs still fill the device,
// and the copies' partial sums are added before the store. With DirectInput only the weights
// are staged and the lanes read the input from global memory. With ScalarWeights nothing is
// staged: a block is one lane vector of output channels, so each wave reads its weights
// from global memory once. KFastest numbers the blocks with the output channels fastest, so
// the blocks that read the same input run together. With Raster a block's lanes are
// consecutive row runs across the whole output instead of a tile. With SplitStore every lane
// copy finishes a share of the accumulators instead of the first copy finishing all of them.
template <class TileLens,
          index_int NTiles,
          index_int KTile    = 1,
          index_int NRows    = 1,
          index_int KVec     = 1,
          index_int CTile    = 1,
          index_int CSplit   = 1,
          bool DirectInput   = false,
          bool ScalarWeights = false,
          bool KFastest      = false,
          bool Raster        = false,
          bool SplitStore    = false,
          class Padding,
          class Stride,
          class Dilation,
          class F,
          class Output,
          class Input,
          class Weights,
          class... Inputs>
__device__ void direct_conv(
    TileLens, Padding, Stride, Dilation, F f, Output output, Input x, Weights w, Inputs... inputs)
{
    using type                       = typename Input::type;
    using input_shape                = get_shape_c<Input>;
    constexpr index_int ndim         = get_shape_c<Output>{}.lens.size();
    constexpr index_int channels     = input_shape{}.lens[1];
    constexpr index_int out_channels = get_shape_c<Output>{}.lens[1];
    constexpr index_int stage_c      = CTile * CSplit;
    static_assert(channels % stage_c == 0, "Staged channels must divide the input channels");
    static_assert(get_shape_c<Weights>{}.lens[0] == out_channels and
                      get_shape_c<Weights>{}.lens[1] == channels,
                  "Weights must be (K, C, k...) for a dense convolution");
    static_assert(is_same<typename Weights::type, type>{}, "Weights must have the input type");
    constexpr auto dilation = spatial_steps<ndim>(Dilation{});
    constexpr auto reach    = conv_reach<Weights>(dilation);
    auto idx                = make_index();
    auto tiler = make_spatial_tiler<NTiles, KTile, NRows, KVec, CSplit, KFastest, Raster>(
        idx, TileLens{}, get_shape_c<Output>{}, Padding{}, Stride{}, reach);
    using tiler_type          = decltype(tiler);
    constexpr auto stride     = tiler_type::get_stride();
    constexpr index_int lanes = tiler_type::lane_lens().product();
    constexpr index_int naccs = NTiles * NRows * KVec;
    // Widest halo copy that fits in 16 bytes
    constexpr index_int halo_vec =
        tiler_type::template halo_channel_vector<input_shape, stage_c, 16 / sizeof(type)>();
    constexpr index_int dot_size = direct_conv_dot_size<type, CTile>();
    constexpr auto w_lds_shape =
        direct_conv_weights_shape<stage_c / dot_size, KTile * dot_size>(get_shape_c<Weights>{});
    // Halos are staged channel-major whatever the input layout, so lanes along the last
    // spatial dim read consecutive shared-memory words. Each element packs the dot_size
    // channels of one dot product operand.
    constexpr auto halo_shape =
        make_shape(tiler_type::template halo_lens_for<input_shape, stage_c / dot_size>());

    // The partial sums of the lane copies reuse the halo's memory after the last channels
    constexpr index_int halo_elements =
        DirectInput ? 1 : tiler_type::template halo_lens_for<input_shape, stage_c>().product();
    constexpr index_int partial_copies = SplitStore ? CSplit : CSplit - 1;
    constexpr index_int partial_elements =
        (partial_copies * naccs * lanes * sizeof(float) + sizeof(type) - 1) / sizeof(type);
    constexpr index_int smem_elements =
        halo_elements > partial_elements ? halo_elements : partial_elements;
    __shared__ uninitialized_buffer<type, smem_elements, 16> smem;
    // A lane's weight operands load as one vector, which can be wider than 16 bytes
    constexpr index_int w_vec_bytes = KVec * dot_size * sizeof(type);
    constexpr index_int w_align =
        w_vec_bytes > 16 and is_power_of_2(w_vec_bytes) ? w_vec_bytes : 16;
    static_assert(not ScalarWeights or (DirectInput and KTile == KVec and dot_size == 1 and
                                        not tiler_type::partial_channel_tile()),
                  "Scalar weights need whole blocks of one channel vector and no staging");
    static_assert(not Raster or DirectInput, "Raster blocks have no halo to stage");
    static_assert(not SplitStore or (CSplit > 1 and lanes % MIGRAPHX_WAVEFRONTSIZE == 0),
                  "A split store needs lane copies of whole waves");
    // Whether some of a lane's outputs can lie outside the block's region
    constexpr bool checked         = Raster or tiler_type::needs_bounds_check();
    constexpr index_int w_elements = ScalarWeights ? 1 : w_lds_shape.element_space();
    __shared__ uninitialized_buffer<type, w_elements, w_align> wmem;
    auto w_ch = make_tensor_view(wmem.data(), w_lds_shape);

    array<float, naccs> acc{};
    // The lane's first input position: its spatial origin stepped by the stride
    auto lane_in = tiler.lane * stride;
    // First staged channel group of this lane's copy
    index_int split_c = 0;
    if constexpr(DirectInput)
    {
        static_assert(lanes % MIGRAPHX_WAVEFRONTSIZE == 0, "A wave must hold one lane copy");
        // A wave's lanes accumulate the same channels, so their offset stays a scalar
        if constexpr(CSplit > 1)
            split_c = __builtin_amdgcn_readfirstlane(idx.local / lanes) * (CTile / dot_size);
        auto window = make_direct_conv_window<NTiles, NRows, dot_size, TileLens{}.back()>(
            tiler, x, w, dilation);
        for(index_int c0 = 0; c0 < channels; c0 += stage_c)
        {
            auto w_stage = direct_conv_stage_weights<ScalarWeights, dot_size>(tiler, w, w_ch, c0);
            auto x_ch    = window;
            x_ch.stage += c0 * window.channel_bytes();
            for(index_int c = 0; c < CTile / dot_size; c++)
            {
                auto in_multi = lane_in;
                in_multi[1]   = split_c + c;
                acc = direct_conv_accumulate<NTiles, NRows, KVec, TileLens{}.back(), dot_size>(
                    acc, x_ch, w_stage, in_multi, tiler.lane[1], stride, dilation);
            }
            // The next stage overwrites the staged weights
            if constexpr(not ScalarWeights and stage_c < channels)
                __syncthreads();
        }
    }
    else
    {
        if constexpr(CSplit > 1)
            split_c = (idx.local / lanes) * (CTile / dot_size);
        for(index_int c0 = 0; c0 < channels; c0 += stage_c)
        {
            auto x_ch = tiler.template copy_channels<stage_c, halo_vec>(x, smem, c0, halo_shape);
            direct_conv_copy_weights<dot_size>(tiler, w, w_ch, c0);
            __syncthreads();
            for(index_int c = 0; c < CTile / dot_size; c++)
            {
                auto in_multi = lane_in;
                in_multi[1]   = split_c + c;
                acc = direct_conv_accumulate<NTiles, NRows, KVec, TileLens{}.back(), dot_size>(
                    acc, x_ch, w_ch, in_multi, tiler.lane[1], stride, dilation);
            }
            __syncthreads();
        }
    }
    if constexpr(SplitStore)
    {
        direct_conv_split_store<CSplit, NTiles, NRows, KVec, checked, type>(
            tiler,
            TileLens{},
            f,
            tiler.slice(output),
            pack(tiler.slice(inputs)...),
            acc,
            reinterpret_cast<float*>(smem.storage));
        return;
    }
    if constexpr(CSplit > 1)
    {
        acc =
            direct_conv_sum_splits<CSplit, lanes>(idx, acc, reinterpret_cast<float*>(smem.storage));
        if(idx.local >= lanes)
            return;
    }

    auto out_ch              = tiler.slice(output);
    auto xs_pack             = pack(tiler.slice(inputs)...);
    constexpr auto acc_shape = make_shape(index_ints<NTiles, NRows * KVec>{});
    tiler.for_each_run([&](auto out_pos, auto, auto t) {
        array<float, NRows * KVec> tile_acc;
        repeat(_c<NRows * KVec>,
               [&](auto i) { tile_acc[i] = acc[acc_shape.index(array<index_int, 2>{t, i})]; });
        repeat(_c<NRows>, [&](auto r) {
            auto pos = out_pos;
            pos[2] += r;
            if constexpr(checked)
            {
                if(not tiler.contains(pos))
                    return;
            }
            direct_conv_store<KVec, type>(tiler, f, out_ch, xs_pack, pos, tile_acc, r);
        });
    });
}

} // namespace migraphx
#endif // MIGRAPHX_GUARD_KERNELS_DIRECT_CONV_HPP
