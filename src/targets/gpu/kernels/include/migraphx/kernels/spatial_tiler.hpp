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
#ifndef MIGRAPHX_GUARD_KERNELS_SPATIAL_TILER_HPP
#define MIGRAPHX_GUARD_KERNELS_SPATIAL_TILER_HPP

#include <migraphx/kernels/index.hpp>
#include <migraphx/kernels/algorithm.hpp>
#include <migraphx/kernels/slice.hpp>
#include <migraphx/kernels/copy.hpp>
#include <migraphx/kernels/permutation.hpp>
#include <migraphx/kernels/uninitialized_buffer.hpp>
#include <migraphx/kernels/vec.hpp>
#include <migraphx/kernels/bit.hpp>

namespace migraphx {

template <index_int... Ps>
constexpr bool has_nonzero(index_ints<Ps...>)
{
    return ((Ps != 0) or ...);
}

// Per-dim steps (1, 1, spatial...) of a spatial-only parameter such as a conv stride; the
// unit default index_ints<1> means one step on every spatial dim
template <index_int NDim, class Spatial>
constexpr auto spatial_steps(Spatial)
{
    constexpr auto s = Spatial{};
    static_assert(s.size() == NDim - 2 or (s.size() == 1 and s[0] == 1),
                  "Spatial parameter needs one value per spatial dim");
    return generate_const_array<index_int>(_c<NDim>, [&](auto i) {
        if constexpr(i < 2 or s.size() < NDim - 2)
            return index_c<1>;
        else
            return index_c<s[i - 2]>;
    });
}

// Whether V consecutive channels form one naturally aligned vector: the channel dim is
// contiguous and every other stride keeps vector alignment. Only power-of-two widths have
// a vector type as wide as its alignment.
template <index_int V, class Shape>
constexpr bool channel_vector_aligned(Shape s)
{
    if constexpr(V == 1 or not is_power_of_2(V))
        return false;
    else
    {
        if(s.strides[1] != 1 or s.lens[1] % V != 0)
            return false;
        for(index_int d = 0; d < s.strides.size(); d++)
        {
            if(d != 1 and s.strides[d] % V != 0)
                return false;
        }
        return true;
    }
}

// Element types the channel fast path can move as one native vector; bools qualify
// because they are re-typed to uint8, since vec<bool, V> is bit-packed
template <class T>
constexpr bool channel_vectorizable()
{
    return array_detail::is_vectorizable<T>() or is_same<T, bool>{};
}

// Load V consecutive channels starting at pos, as one vector when they are contiguous
template <index_int V, class View, class Pos>
__device__ auto load_channels(View view, Pos pos)
{
    using type = typename View::type;
    array<type, V> result;
    if constexpr(channel_vector_aligned<V>(get_shape_c<View>{}) and channel_vectorizable<type>())
    {
        *as_vec<V>(remove_bool(result.begin())) =
            *as_vec<V>(remove_bool(view.data() + get_shape_c<View>{}.index(pos)));
    }
    else
    {
        repeat(_c<V>, [&](auto v) {
            auto p = pos;
            p[1] += v;
            result[v] = view[p];
        });
    }
    return result;
}

template <index_int V, class View, class Pos, class T>
__device__ void store_channels(View view, Pos pos, const array<T, V>& values)
{
    if constexpr(channel_vector_aligned<V>(get_shape_c<View>{}) and
                 channel_vectorizable<typename View::type>())
    {
        *as_vec<V>(remove_bool(view.data() + get_shape_c<View>{}.index(pos))) =
            *as_vec<V>(remove_bool(values.begin()));
    }
    else
    {
        repeat(_c<V>, [&](auto v) {
            auto p = pos;
            p[1] += v;
            view[p] = values[v];
        });
    }
}

// Tiles the spatial dims of an (N, C, spatial...) output across workgroups. Each block
// covers ChannelTile channels of one batch; lanes and the shared-memory halo follow the
// memory order of the tensors, so channels-last layouts get contiguous accesses. A lane
// owns ChannelVec consecutive channels, NRows consecutive rows (first spatial dim) and
// NTiles strided columns (last dim). Consecutive outputs are Stride apart in the input and
// each output reads Reach input elements along every spatial dim.
template <index_int NTiles,
          class TileLens,
          class OutputShape,
          class Padding         = index_ints<0>,
          index_int ChannelTile = 1,
          index_int NRows       = 1,
          index_int ChannelVec  = 1,
          class Stride          = index_ints<1>,
          class Reach           = index_ints<1>>
struct spatial_tiler
{
    static_assert(ChannelTile % ChannelVec == 0, "Channel vector must divide the channel tile");
    static_assert(NRows == 1 or TileLens{}.size() > 1,
                  "Row runs need a spatial dim before the column dim");

    static constexpr auto keep_spatial()
    {
        return [](auto, auto i, auto) { return i >= 2; };
    }

    // Lanes of a block: (1, ChannelTile / ChannelVec, tile spatial...)
    static constexpr auto lane_lens()
    {
        return join(index_ints<1, ChannelTile / ChannelVec>{}, TileLens{});
    }

    // Output region per block: lane tile with the first spatial dim scaled by NRows and
    // the last one by NTiles
    static constexpr auto output_lens()
    {
        return return_array_c([] {
            auto result       = lane_lens();
            constexpr auto nd = result.size();
            result[1] *= ChannelVec;
            result[2] *= NRows;
            result[nd - 1] *= NTiles;
            return result;
        });
    }

    static constexpr auto out_spatial_lens()
    {
        return make_slice(OutputShape{}, keep_spatial()).lens;
    }

    // Extent of the block's channel group over the whole output: (1, ChannelTile, spatial...)
    static constexpr auto region_lens()
    {
        return return_array_c([] {
            auto result = out_spatial_lens();
            result[1]   = ChannelTile;
            return result;
        });
    }

    static constexpr auto tiles_per_dim()
    {
        return transform(
            out_spatial_lens(), output_lens(), [](auto o, auto t) { return (o + t - 1) / t; });
    }

    static constexpr index_int tiles_total() { return tiles_per_dim().product(); }
    // Blocks along the channels; the last one is partial when ChannelTile does not divide
    // the channels, and kernels must skip its missing channels
    static constexpr index_int channel_tiles()
    {
        return (OutputShape{}.lens[1] + ChannelTile - 1) / ChannelTile;
    }
    static constexpr bool partial_channel_tile()
    {
        return OutputShape{}.lens[1] % ChannelTile != 0;
    }
    static constexpr auto ndim() { return out_spatial_lens().size(); }

    // Memory order of the output; lanes are assigned in this order
    static constexpr auto permutation() { return find_permutation(OutputShape{}); }

    static constexpr auto get_padding()
    {
        if constexpr(Padding{}.size() < 2)
        {
            auto pre = transform(TileLens{}, [](auto) { return index_c<0>; });
            return join(pre, pre);
        }
        else
        {
            return Padding{};
        }
    }

    // Left (begin) padding per dim: (0, 0, left_h, left_w)
    static constexpr auto left_padding()
    {
        constexpr auto p  = get_padding();
        constexpr auto ns = p.size() / 2;
        return generate_const_array<index_int>(_c<ns + 2>, [&](auto i) {
            if constexpr(i < 2)
                return index_c<0>;
            else
                return index_c<p[i - 2]>;
        });
    }

    // Total (left+right) padding per dim: (0, 0, left_h+right_h, left_w+right_w)
    static constexpr auto total_padding()
    {
        constexpr auto p  = get_padding();
        constexpr auto ns = p.size() / 2;
        return generate_const_array<index_int>(_c<ns + 2>, [&](auto i) {
            if constexpr(i < 2)
                return index_c<0>;
            else
                return index_c<p[i - 2] + p[i - 2 + ns]>;
        });
    }

    static constexpr bool is_padded()
    {
        return (region_lens() != (tiles_per_dim() * output_lens() + total_padding()));
    }

    // Input step between consecutive outputs per dim: (1, 1, stride...)
    static constexpr auto get_stride() { return spatial_steps<ndim()>(Stride{}); }

    // Input extent one output reads per dim: (1, 1, reach...)
    static constexpr auto get_reach() { return spatial_steps<ndim()>(Reach{}); }

    // Output channels per input channel (channel multiplier)
    template <class InputShape>
    static constexpr index_int channel_multiplier()
    {
        return OutputShape{}.lens[1] / InputShape{}.lens[1];
    }

    // Input channels covered by the halo: the whole tile, or a single input channel
    // shared by every output channel of the tile.
    template <class InputShape>
    static constexpr index_int input_channel_tile()
    {
        constexpr auto multiplier = channel_multiplier<InputShape>();
        static_assert(multiplier == 1 or multiplier % ChannelTile == 0,
                      "Channel tile must stay within one input channel");
        return multiplier == 1 ? ChannelTile : 1;
    }

    // Halo lens for a given input shape: the output tile stepped by the stride plus the
    // reach of its last output, over Channels input channels
    template <class InputShape, index_int Channels = input_channel_tile<InputShape>()>
    static constexpr auto halo_lens_for()
    {
        return return_array_c([] {
            auto result = (output_lens() - 1) * get_stride() + get_reach();
            result[1]   = Channels;
            return result;
        });
    }

    // Shared-memory halo layout: packed in the input's memory order
    template <class InputShape, index_int Channels = input_channel_tile<InputShape>()>
    static constexpr auto halo_shape_for()
    {
        return make_shape_from_permutation(halo_lens_for<InputShape, Channels>(),
                                           find_permutation(InputShape{}));
    }

    // Halo as seen by the output channels of the tile; a shared input channel is broadcast
    template <class InputShape>
    static constexpr auto halo_view_shape_for()
    {
        constexpr auto lens    = return_array_c([] {
            auto result = halo_lens_for<InputShape>();
            result[1]   = ChannelTile;
            return result;
        });
        constexpr auto strides = return_array_c([] {
            auto result = halo_shape_for<InputShape>().strides;
            if(halo_lens_for<InputShape>()[1] != ChannelTile)
                result[1] = 0;
            return result;
        });
        return make_shape(lens, strides);
    }

    // A halo dim is fully covered when every block reads its whole input extent
    template <class InputShape, index_int Channels = input_channel_tile<InputShape>()>
    static constexpr auto halo_covered_for()
    {
        return generate_const_array<index_int>(ndim(), [](auto d) {
            constexpr auto hl        = halo_lens_for<InputShape, Channels>();
            constexpr bool whole     = hl[d] == InputShape{}.lens[d];
            constexpr bool spatial   = d >= 2;
            constexpr bool untiled   = tiles_per_dim()[d] == 1 and total_padding()[d] == 0;
            constexpr index_int flag = (whole and (not spatial or untiled)) ? 1 : 0;
            return index_c<flag>;
        });
    }

    // Contiguous input elements per halo row: the fastest memory-order dims merge while
    // dense in the input and fully covered, plus the first partially covered one.
    template <class InputShape, index_int Channels = input_channel_tile<InputShape>()>
    static constexpr index_int halo_span_for()
    {
        constexpr auto perm    = find_permutation(InputShape{});
        constexpr auto lens    = reorder_dims(halo_lens_for<InputShape, Channels>(), perm);
        constexpr auto strides = reorder_dims(InputShape{}.strides, perm);
        constexpr auto covered = reorder_dims(halo_covered_for<InputShape, Channels>(), perm);
        index_int span         = 1;
        index_int expected     = 1;
        for(diff_int d = lens.size() - 1; d >= 0; d--)
        {
            if(strides[d] != expected)
                break;
            span *= lens[d];
            expected = strides[d] * lens[d];
            if(covered[d] == 0)
                break;
        }
        return span;
    }

    // Halo lens outside the contiguous span (span dims are 1)
    template <class InputShape, index_int Channels = input_channel_tile<InputShape>()>
    static constexpr auto halo_row_lens_for()
    {
        return return_array_c([] {
            constexpr auto perm = find_permutation(InputShape{});
            auto lens           = reorder_dims(halo_lens_for<InputShape, Channels>(), perm).base();
            index_int span      = halo_span_for<InputShape, Channels>();
            for(diff_int d = lens.size() - 1; d >= 0 and span > 1; d--)
            {
                span /= lens[d];
                lens[d] = 1;
            }
            return reorder_dims(lens, invert_permutation(perm));
        });
    }

    // Logical dim that bounds the span: the only span dim that can be out of bounds
    template <class InputShape, index_int Channels = input_channel_tile<InputShape>()>
    static constexpr index_int halo_span_dim_for()
    {
        constexpr auto perm     = find_permutation(InputShape{});
        constexpr auto lens     = reorder_dims(halo_lens_for<InputShape, Channels>(), perm);
        constexpr auto row_lens = reorder_dims(halo_row_lens_for<InputShape, Channels>(), perm);
        // The span consumes a suffix of the memory-order dims, but a singleton inside it
        // keeps row_lens == lens, so take the outermost dim the span reduced
        for(index_int d = 0; d < lens.size(); d++)
        {
            if(row_lens[d] != lens[d])
                return perm[d];
        }
        return perm[lens.size() - 1];
    }

    // Members are whole arrays so vectorized array ops never straddle two members,
    // which would keep the struct in memory instead of registers.
    index idx;
    array<index_int, ndim()> origin;      // (batch, first channel, 0...) of the block's slice
    array<index_int, ndim()> tile_origin; // (0, 0, spatial origin...) of the block's tile
    array<index_int, ndim()> lane;        // this lane's position within the tile

    // Type for shared memory allocation
    template <class Input, index_int Channels = input_channel_tile<get_shape_c<Input>>()>
    __device__ auto shared_allocate() const
    {
        using type        = typename Input::type;
        constexpr auto hl = halo_lens_for<get_shape_c<Input>, Channels>();
        return uninitialized_buffer<type, hl.product(), 16>{};
    }

    // View of an (N, C, spatial...) tensor over one batch and TC channels from start
    template <index_int TC, class Tensor, class Start>
    static __device__ auto channel_view(Tensor t, Start start)
    {
        constexpr auto s    = get_shape_c<Tensor>{};
        constexpr auto lens = return_array_c([] {
            auto result = get_shape_c<Tensor>{}.lens;
            result[0]   = 1;
            result[1]   = TC;
            return result;
        });
        return make_tensor_view(t.data() + s.index(start), make_shape(lens, s.strides));
    }

    // View of an (N, C, spatial...) tensor over this block's batch and channel group
    template <index_int TC, class Tensor>
    __device__ auto slice_channels(Tensor t) const
    {
        // Channel origin scaled for tensors with fewer channels (channel multiplier)
        constexpr auto scale = return_array_c([] {
            auto result = transform(get_shape_c<Tensor>{}.lens, [](auto) { return index_c<1>; });
            result[1]   = channel_multiplier<get_shape_c<Tensor>>();
            return result;
        });
        return channel_view<TC>(t, origin / scale);
    }

    // View of an output-shaped tensor over this block: (1, ChannelTile, spatial...)
    template <class Tensor>
    __device__ auto slice(Tensor t) const
    {
        return slice_channels<ChannelTile>(t);
    }

    // View of the (C, 1, k...) weights for this lane's channels: (ChannelVec, 1, k...)
    template <class Tensor>
    __device__ auto slice_weights(Tensor w) const
    {
        static_assert(not partial_channel_tile(), "Weights of a partial channel tile");
        constexpr auto s    = get_shape_c<Tensor>{};
        constexpr auto lens = return_array_c([] {
            auto result = make_slice(get_shape_c<Tensor>{}, keep_spatial()).lens;
            result[0]   = ChannelVec;
            return result;
        });
        auto w_origin       = generate_array<index_int>(ndim(), [&](auto d) -> index_int {
            if constexpr(d == 0)
                return origin[1] + lane[1];
            else
                return 0;
        });
        return make_tensor_view(w.data() + s.index(w_origin), make_shape(lens, s.strides));
    }

    // Elements moved per copy step: whole channel vectors when the halo covers all the
    // input channels and they are contiguous, otherwise single elements
    template <class InputShape>
    static constexpr index_int halo_vector_for()
    {
        constexpr auto hl = halo_lens_for<InputShape>();
        if constexpr(channel_vector_aligned<ChannelVec>(InputShape{}) and
                     hl[1] == InputShape{}.lens[1] and halo_span_dim_for<InputShape>() != 1)
            return ChannelVec;
        else
            return 1;
    }

    // Widest vector of at most MaxVec channels a halo copy of Channels input channels can
    // move: the channels are contiguous and the vectors tile the contiguous span
    template <class InputShape, index_int Channels, index_int MaxVec>
    static constexpr index_int halo_channel_vector()
    {
        if constexpr(MaxVec < 2)
            return 1;
        else if constexpr(channel_vector_aligned<MaxVec>(InputShape{}) and
                          halo_span_for<InputShape, Channels>() % MaxVec == 0)
            return MaxVec;
        else
            return halo_channel_vector<InputShape, Channels, MaxVec / 2>();
    }

    // Copy input halo tile into shared memory, return tensor_view over smem
    template <class Input, class Smem>
    __device__ auto copy(Input input, Smem& smem) const
    {
        static_assert(not partial_channel_tile(), "Halo of a partial channel tile");
        using input_shape            = get_shape_c<Input>;
        constexpr index_int channels = input_channel_tile<input_shape>();
        copy_halo<input_shape, channels, halo_vector_for<input_shape>()>(
            slice_channels<channels>(input), smem);
        return make_tensor_view(smem.data(), halo_view_shape_for<input_shape>());
    }

    // Copy the halo of input channels [channel, channel + Channels) of the block's batch into
    // shared memory as HaloShape (the input's memory order by default), Vec channels per
    // load, and return the halo view, whose elements are vectors when HaloShape packs channels.
    template <index_int Channels,
              index_int Vec = 1,
              class Input,
              class Smem,
              class HaloShape = decltype(halo_shape_for<get_shape_c<Input>, Channels>())>
    __device__ auto copy_channels(Input input, Smem& smem, index_int channel, HaloShape = {}) const
    {
        using input_shape        = get_shape_c<Input>;
        constexpr index_int pack = Channels / HaloShape{}.lens[1];
        static_assert(HaloShape{}.element_space() * pack * sizeof(typename Input::type) <=
                          sizeof(Smem),
                      "Halo layout must fit in shared memory");
        MIGRAPHX_ASSERT(channel % Vec == 0 and channel + Channels <= input_shape{}.lens[1]);
        auto start = origin;
        start[1]   = channel;
        copy_halo<input_shape, Channels, Vec>(
            channel_view<Channels>(input, start), smem, HaloShape{});
        return make_tensor_view(as_vec<pack>(smem.data()), HaloShape{});
    }

    // Shared-memory offset of a halo element in a HaloShape whose elements each hold Pack
    // consecutive channels
    template <index_int Pack, class HaloShape, class Multi>
    static constexpr index_int packed_halo_index(HaloShape, Multi multi)
    {
        constexpr auto group_shape = make_shape(index_ints<HaloShape{}.lens[1], Pack>{});
        auto group                 = group_shape.multi(multi[1]);
        multi[1]                   = group[0];
        return HaloShape{}.index(multi) * Pack + group[1];
    }

    // Copy the halo of a view over this block's batch and Channels input channels into
    // shared memory laid out as HaloShape, moving Step elements at a time. A HaloShape over
    // fewer channels packs each group of consecutive channels into one element.
    template <class InputShape,
              index_int Channels,
              index_int Step,
              class View,
              class Smem,
              class HaloShape = decltype(halo_shape_for<InputShape, Channels>())>
    __device__ void copy_halo(View in_ch, Smem& smem, HaloShape = {}) const
    {
        using type                = typename View::type;
        constexpr auto hl         = halo_lens_for<InputShape, Channels>();
        constexpr auto perm       = find_permutation(InputShape{});
        constexpr index_int span  = halo_span_for<InputShape, Channels>();
        constexpr index_int step  = Step;
        constexpr auto row_lens   = halo_row_lens_for<InputShape, Channels>();
        constexpr auto row_shape  = make_shape(index_ints<hl.product() / span, span / step>{});
        constexpr index_int outer = halo_span_dim_for<InputShape, Channels>();
        constexpr index_int inner = span / hl[outer];
        constexpr auto row_mask   = transform(row_lens, hl, [](auto r, auto h) { return r == h; });
        // Lens of the dims the span runs over, decomposed in the input's memory order
        constexpr auto span_lens =
            transform(row_lens, hl, [](auto r, auto h) { return r == h ? 1 : h; });
        constexpr bool input_order = HaloShape{} == halo_shape_for<InputShape, Channels>();
        static_assert(Channels % HaloShape{}.lens[1] == 0, "Channels must pack evenly");
        constexpr index_int pack = Channels / HaloShape{}.lens[1];
        static_assert(span % step == 0, "Copy vectors must tile the contiguous span");
        static_assert(HaloShape{}.lens == halo_lens_for<InputShape, Channels / pack>(),
                      "Shared-memory layout must cover the halo");

        // The tile's origin in the padded input: spatial dims step by the stride
        auto in_origin   = tile_origin * get_stride();
        auto halo_origin = in_origin - left_padding();
        // Only the outer span dim can leave the input; clamp it to a column range. When
        // nothing is spanned, every dim is a row dim and the per-dim check covers it all.
        index_int pad       = left_padding()[outer];
        index_int col_begin = pad > in_origin[outer] ? (pad - in_origin[outer]) * inner : 0;
        index_int limit     = in_ch.get_shape().lens[outer] + pad;
        index_int col_end   = 0;
        if(in_origin[outer] < limit)
        {
            index_int avail = limit - in_origin[outer];
            col_end         = (avail < hl[outer] ? avail : hl[outer]) * inner;
        }

        // In the input's order the linear index is already the shared-memory offset;
        // another layout places each element by its halo position. Column bounds are
        // multiples of the vector size, so a whole vector is either inside or outside the
        // input.
        idx.local_stride(_c<hl.product() / step>, [&](auto i) {
            auto rc        = row_shape.multi(i);
            auto col       = rc[1] * step;
            auto row_multi = multi_from_permutation(row_lens, perm, rc[0]);
            auto pos       = halo_origin + row_multi;
            auto offset    = in_ch.get_shape().index(pos) + col;
            bool valid     = true;
            if constexpr(is_padded())
            {
                valid = in_bounds(pos * row_mask, in_ch.get_shape().lens);
                if constexpr(row_mask[outer] == 0)
                    valid = valid and col >= col_begin and col < col_end;
            }
            if constexpr(not input_order)
            {
                array<type, step> values{};
                if constexpr(step > 1)
                {
                    if(valid)
                        *as_vec<step>(values.begin()) = *as_vec<step>(in_ch.data() + offset);
                }
                else if(valid)
                {
                    values[0] = in_ch.data()[offset];
                }
                repeat(_c<step>, [&](auto v) {
                    auto multi = row_multi + multi_from_permutation(span_lens, perm, col + v);
                    smem[packed_halo_index<pack>(HaloShape{}, multi)] = values[v];
                });
            }
            else if constexpr(step > 1)
            {
                vec<type, step> value{};
                if(valid)
                    value = *as_vec<step>(in_ch.data() + offset);
                *as_vec<step>(smem.data() + i * step) = value;
            }
            else
            {
                smem[i] = valid ? type{in_ch.data()[offset]} : type{0};
            }
        });
    }

    // Whether an output position lies inside the block's region (partial tiles) and, for a
    // partial channel tile, inside the output channels
    __device__ bool contains(const array<index_int, ndim()>& pos) const
    {
        if constexpr(partial_channel_tile())
        {
            if(origin[1] + pos[1] >= OutputShape{}.lens[1])
                return false;
        }
        return in_bounds(pos, region_lens());
    }

    // Whether some output positions of a lane fall outside contains()
    static constexpr bool needs_bounds_check() { return is_padded() or partial_channel_tile(); }

    // Iterate over the first row of each run of NRows consecutive rows this lane owns, with
    // the index of its column tile. Runs step by a constant along the last spatial dim so
    // offsets fold into immediates.
    template <class F>
    __device__ void for_each_run(F f) const
    {
        repeat(_c<NTiles>, [&](auto k) {
            auto out_multi = lane;
            out_multi[ndim() - 1] += k * TileLens{}.back();
            f(tile_origin + out_multi, out_multi, k);
        });
    }

    // Iterate over every output position of this lane with bounds checking
    template <class F>
    __device__ void for_each(F f) const
    {
        for_each_run([&](auto out_pos, auto out_multi, auto) {
            repeat(_c<NRows * ChannelVec>, [&](auto k) {
                auto rv    = make_shape(index_ints<NRows, ChannelVec>{}).multi(k);
                auto pos   = out_pos;
                auto multi = out_multi;
                pos[1] += rv[1];
                multi[1] += rv[1];
                pos[2] += rv[0];
                multi[2] += rv[0];
                if constexpr(needs_bounds_check())
                {
                    if(not contains(pos))
                        return;
                }
                f(pos, multi);
            });
        });
    }
};

// A block holds LaneCopies copies of the tile's lanes, each copy at the same positions.
// Blocks are numbered (N, C / ChannelTile, tiles...), or with ChannelsFastest
// (N, tiles..., C / ChannelTile) so the blocks that read the same input positions are
// dispatched together. With Raster a block's lanes are not a tile: they are consecutive
// row runs in row order across the whole output, which leaves lanes outside the output
// only in the last block of a channel tile. Such a tiler has no halo, and kernels must
// check its positions with contains().
template <index_int NTiles,
          index_int ChannelTile = 1,
          index_int NRows       = 1,
          index_int ChannelVec  = 1,
          index_int LaneCopies  = 1,
          bool ChannelsFastest  = false,
          bool Raster           = false,
          class TileLens,
          class OutputShape,
          class Padding = index_ints<0>,
          class Stride  = index_ints<1>,
          class Reach   = index_ints<1>>
__device__ auto
make_spatial_tiler(index idx, TileLens, OutputShape, Padding = {}, Stride = {}, Reach = {})
{
    using tiler_type = spatial_tiler<NTiles,
                                     TileLens,
                                     OutputShape,
                                     Padding,
                                     ChannelTile,
                                     NRows,
                                     ChannelVec,
                                     Stride,
                                     Reach>;

    static_assert(not Raster or (NTiles == 1 and ChannelTile == ChannelVec),
                  "Raster blocks are one channel vector of single columns");
    // Row runs of the output: (1, 1, rows / NRows, spatial...)
    constexpr auto runs = make_shape(return_array_c([] {
        auto result = tiler_type::out_spatial_lens();
        result[2]   = (result[2] + NRows - 1) / NRows;
        return result;
    }));
    // Blocks in the order they are numbered. Raster blocks are the runs of a block's lanes
    // over the row runs, counted along the last dim.
    constexpr auto block_shape = make_shape(return_array_c([] {
        auto result = tiler_type::tiles_per_dim().base();
        auto olens  = OutputShape{}.lens;
        if(Raster)
        {
            constexpr index_int block_lanes = tiler_type::lane_lens().product();
            fill(result.begin(), result.end(), 1);
            result.back() = (decltype(runs){}.elements() + block_lanes - 1) / block_lanes;
        }
        result[0] = olens[0];
        result[1] = tiler_type::channel_tiles();
        if(ChannelsFastest)
            rotate(result.begin() + 1, result.begin() + 2, result.end());
        return result;
    }));
    auto numbered              = block_shape.multi(idx.group);
    // As (N, C / ChannelTile, tiles...). Each element is picked on its own so the block's
    // position stays in scalar registers.
    auto block_multi = generate_array<index_int>(tiler_type::ndim(), [&](auto d) -> index_int {
        if constexpr(not ChannelsFastest or d == 0)
            return numbered[d];
        else if constexpr(d == 1)
            return numbered.back();
        else
            return numbered[d - 1];
    });
    auto origin      = generate_array<index_int>(tiler_type::ndim(), [&](auto d) -> index_int {
        if constexpr(d == 0)
            return block_multi[0];
        else if constexpr(d == 1)
            return block_multi[1] * ChannelTile;
        else
            return 0;
    });
    auto tile_origin = generate_array<index_int>(tiler_type::ndim(), [&](auto d) -> index_int {
        if constexpr(d < 2 or Raster)
            return 0;
        else
            return block_multi[d] * tiler_type::output_lens()[d];
    });
    constexpr index_int lanes  = tiler_type::lane_lens().product();
    MIGRAPHX_ASSERT(idx.nlocal() == lanes * LaneCopies);
    auto lane_index = idx.local;
    if constexpr(LaneCopies > 1)
        lane_index = idx.local % lanes;
    if constexpr(Raster)
    {
        auto lane = runs.multi(block_multi.back() * lanes + lane_index);
        // A lane past the last row run overflows into dim 0: move it to the rows so it
        // lies outside the output
        lane[2] += lane[0] * runs.lens[2];
        lane[0] = 0;
        lane[2] *= NRows;
        return tiler_type{idx, origin, tile_origin, lane};
    }
    // Lanes are assigned in the output's memory order so a wave stays contiguous; each
    // lane starts its channel vector and its row run at its own multiples
    auto lane =
        multi_from_permutation(tiler_type::lane_lens(), tiler_type::permutation(), lane_index);
    lane[1] *= ChannelVec;
    lane[2] *= NRows;

    return tiler_type{idx, origin, tile_origin, lane};
}

} // namespace migraphx
#endif // MIGRAPHX_GUARD_KERNELS_SPATIAL_TILER_HPP
