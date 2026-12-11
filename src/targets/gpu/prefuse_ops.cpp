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
#include <algorithm>
#include <array>
#include <limits>
#include <tuple>
#include <migraphx/dfor.hpp>
#include <migraphx/matcher.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/shape_transform_descriptor.hpp>
#include <migraphx/gpu/prefuse_ops.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/gpu/gemm_softmax_gemm.hpp>
#include <migraphx/register_op.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/eliminate_common_subexpression.hpp>
#ifdef MIGRAPHX_USE_COMPOSABLEKERNEL
#include <migraphx/gpu/ck.hpp>
#endif
#include <migraphx/gpu/fuse_mlir.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_DISABLE_MLIR);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_ENABLE_WINOGRAD);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_WINOGRAD_FP32_SSTORE);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_DISABLE_WINOGRAD);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_WINOGRAD_FULL_TRANSFORM);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_DISABLE_CONV3X3S2);

namespace {

struct pre_gemm_softmax_gemm : gemm_softmax_gemm
{
    std::string name() const { return "gpu::pre_gemm_softmax_gemm"; }
};
MIGRAPHX_REGISTER_OP(pre_gemm_softmax_gemm);

auto is_ck_gemm()
{
    return match::make_basic_pred_matcher([=](instruction_ref ins) {
#ifdef MIGRAPHX_USE_COMPOSABLEKERNEL
        if(not enabled(MIGRAPHX_ENABLE_CK{}))
            return false;
        if(ins->name() != "dot")
            return false;
        if(not pre_gemm_softmax_gemm::is_ck_supported_type(ins->get_shape().type()))
            return false;
        return true;
#else
        (void)ins;
        return false;
#endif
    });
}

auto is_test_gemm(bool enable_attention)
{
    return match::make_basic_pred_matcher([=](instruction_ref ins) {
        if(ins->name() != "dot")
            return false;
        return enable_attention;
    });
}

auto is_bias_supported()
{
    return match::make_basic_pred_matcher([=](instruction_ref) {
#ifdef MIGRAPHX_USE_COMPOSABLEKERNEL
        return not enabled(MIGRAPHX_ENABLE_CK{});
#else
        return true;
#endif
    });
}

struct find_gemm_softmax_gemm
{
    bool enable_attention = false;

    // gemm1 and mul are each matched several times, so erase each level with opaque to
    // keep the nested matcher type from growing exponentially (gcc/msvc OOM)
    auto matcher() const
    {
        auto gemm1 = match::opaque(match::skip(match::name("contiguous"))(match::name("dot")(
            match::any_of(is_ck_gemm(), is_test_gemm(enable_attention)).bind("gemm1"))));
        auto mul   = match::opaque(match::name("mul")(
            match::nargs(2), match::either_arg(0, 1)(match::is_constant().bind("scale"), gemm1)));
        auto where = match::opaque(
            match::name("where")(match::arg(2)(match::is_constant().bind("select_const")),
                                 match::arg(1)(mul),
                                 match::arg(0)(match::any().bind("select_cond"))));
        auto add = match::opaque(
            match::name("add")(is_bias_supported(),
                               match::nargs(2),
                               match::either_arg(0, 1)(match::none_of(mul).bind("bias"), mul)));
        auto softmax = match::opaque(
            match::name("softmax")(match::arg(0)(match::any_of(mul, add, gemm1, where)))
                .bind("softmax"));

        return match::name("dot")(
            match::any_of(is_ck_gemm(), is_test_gemm(enable_attention)).bind("gemm2"))(
            match::arg(0)(softmax));
    }

    void apply(module_pass_manager& mpm, const match::matcher_result& r) const
    {
        auto ins       = r.result;
        auto gemm2_ins = r.instructions["gemm2"];
        auto gemm1_ins = r.instructions["gemm1"];

        float scale = 1.0;
        if(contains(r.instructions, "scale"))
        {
            auto scale_lit = r.instructions["scale"];
            // CK only supports single-valued scale
            scale_lit->eval().visit([&](const auto s) {
                // CK only supports single-valued scale
                if(not std::all_of(
                       s.begin() + 1, s.end(), [&](auto v) { return float_equal(v, s.front()); }))
                    return;
                scale = s.front();
            });
        }

        auto inputs = gemm1_ins->inputs(); // A, B
        if(contains(r.instructions, "select_cond"))
        {
            inputs.push_back(r.instructions["select_cond"]);
            inputs.push_back(r.instructions["select_const"]);
        }
        if(contains(r.instructions, "bias"))
        {
            inputs.push_back(r.instructions["bias"]);
        }

        inputs.push_back(gemm2_ins->inputs().back()); // B1

        mpm.get_module().replace_instruction(
            ins, pre_gemm_softmax_gemm{gemm2_ins->get_operator(), scale}, inputs);
    }
};

struct channelwise_conv
{
    std::vector<std::size_t> padding  = {0, 0};
    std::vector<std::size_t> stride   = {1, 1};
    std::vector<std::size_t> dilation = {1, 1};

    std::string name() const { return "gpu::channelwise_conv"; }

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(
            f(self.padding, "padding"), f(self.stride, "stride"), f(self.dilation, "dilation"));
    }

    // The depthwise convolution this op replaces computes the output shape
    shape compute_shape(std::vector<shape> inputs) const
    {
        check_shapes{inputs, *this}.has(2);
        return make_op("convolution",
                       {{"padding", padding},
                        {"stride", stride},
                        {"dilation", dilation},
                        {"group", inputs.front().lens()[1]}})
            .compute_shape(inputs);
    }
};
MIGRAPHX_REGISTER_OP(channelwise_conv);

MIGRAPHX_PRED_MATCHER(conv_channelwise, instruction_ref ins)
{
    if(ins->name() != "convolution")
        return false;
    auto v      = ins->get_operator().to_value();
    auto w_lens = ins->inputs().back()->get_shape().lens();
    if(w_lens[1] != 1)
        return false;
    auto x_lens = ins->inputs().front()->get_shape().lens();
    auto c_in   = x_lens[1];
    auto group  = v.at("group").to<std::size_t>();
    return group == 1 or group == c_in;
}

// Shared memory a tiled conv kernel stages for one input channel of an output tile spanning
// `rows` outputs along the first spatial dim and `cols` along the last: per dim, the tile
// stepped by the stride plus the dilated filter
std::size_t conv_halo_bytes(instruction_ref conv, std::size_t rows, std::size_t cols)
{
    auto v             = conv->get_operator().to_value();
    auto stride        = v.at("stride").to_vector<std::size_t>();
    auto dilation      = v.at("dilation").to_vector<std::size_t>();
    const auto& w_lens = conv->inputs().back()->get_shape().lens();
    std::vector<std::size_t> tile(stride.size(), 1);
    tile.front() = rows;
    tile.back()  = cols;
    auto dims    = range(tile.size());
    return transform_accumulate(
        dims.begin(),
        dims.end(),
        conv->inputs().front()->get_shape().type_size(),
        std::multiplies<>{},
        [&](auto i) { return (tile[i] - 1) * stride[i] + (w_lens[i + 2] - 1) * dilation[i] + 1; });
}

struct find_channelwise_convolution
{
    // Minimum C*H*W for half_type to use channelwise kernel instead of MLIR
    std::size_t channelwise_half_min_chw = 48 * 1024;
    // Shared memory one thread block may use
    std::size_t max_lds_bytes = 0;

    auto matcher() const { return conv_channelwise(); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins     = r.result;
        auto input   = ins->inputs().front();
        auto weights = ins->inputs().back();

        const auto type = input->get_shape().type();
        if(type != shape::float_type and type != shape::half_type)
            return;

        if(type == shape::half_type)
        {
            const auto& lens = input->get_shape().lens();
            const auto chw =
                std::accumulate(lens.begin() + 1, lens.end(), std::size_t{1}, std::multiplies<>{});
            if(chw < channelwise_half_min_chw)
                return;
        }

        // Strides, dilations and large filters grow the halo a block stages in shared
        // memory. Conservatively require one channel of an 8x128 output tile to fit: the
        // kernel's smaller tiles then fit too, and bigger halos lose to MLIR anyway.
        if(conv_halo_bytes(ins, 8, 128) > max_lds_bytes)
            return;

        auto v = ins->get_operator().to_value();
        m.replace_instruction(ins,
                              channelwise_conv{v.at("padding").to_vector<std::size_t>(),
                                               v.at("stride").to_vector<std::size_t>(),
                                               v.at("dilation").to_vector<std::size_t>()},
                              input,
                              weights);
    }
};

struct direct_conv
{
    std::vector<std::size_t> padding  = {0, 0};
    std::vector<std::size_t> stride   = {1, 1};
    std::vector<std::size_t> dilation = {1, 1};

    std::string name() const { return "gpu::direct_conv"; }

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(
            f(self.padding, "padding"), f(self.stride, "stride"), f(self.dilation, "dilation"));
    }

    // The dense convolution this op replaces computes the output shape
    shape compute_shape(const std::vector<shape>& inputs) const
    {
        check_shapes{inputs, *this}.has(2);
        return make_op("convolution",
                       {{"padding", padding}, {"stride", stride}, {"dilation", dilation}})
            .compute_shape(inputs);
    }
};
MIGRAPHX_REGISTER_OP(direct_conv);

// Filter taps per input channel of (K, C, k...) convolution weights
std::size_t filter_taps(const shape& w)
{
    const auto& lens = w.lens();
    return std::accumulate(lens.begin() + 2, lens.end(), std::size_t{1}, std::multiplies<>{});
}

// Dense 1-D and 2-D float or half convolutions with static shapes and explicit padding.
// Filters past 256 taps per channel, or 32 rows (the halo rows a lane keeps in registers),
// are left to the GEMM-based kernels.
MIGRAPHX_PRED_MATCHER(conv_direct, instruction_ref ins)
{
    if(ins->name() != "convolution")
        return false;
    const auto& x_shape = ins->inputs().front()->get_shape();
    const auto& w_shape = ins->inputs().back()->get_shape();
    if(x_shape.dynamic() or w_shape.dynamic())
        return false;
    if(not contains({shape::float_type, shape::half_type}, x_shape.type()))
        return false;
    if(x_shape.ndim() != 3 and x_shape.ndim() != 4)
        return false;
    if(x_shape.ndim() == 4 and w_shape.lens()[2] > 32)
        return false;
    if(filter_taps(w_shape) > 256)
        return false;
    auto v = ins->get_operator().to_value();
    // Padding modes other than the default compute the padding at runtime
    return v.at("group").to<std::size_t>() == 1 and v.at("padding_mode").to<int>() == 0;
}

// What the GEMM-based kernels multiply a float or half convolution with
enum class conv_matrix_instruction
{
    none,
    wmma,
    mfma
};

// WMMA has no float variant
conv_matrix_instruction get_conv_matrix_instruction(const std::string& gfx_name, shape::type_t type)
{
    if(starts_with(gfx_name, "gfx11") or starts_with(gfx_name, "gfx12"))
        return contains({shape::half_type, shape::bf16_type}, type) ? conv_matrix_instruction::wmma
                                                                    : conv_matrix_instruction::none;
    if(starts_with(gfx_name, "gfx9"))
        return conv_matrix_instruction::mfma;
    return conv_matrix_instruction::wmma;
}

struct direct_conv_traits
{
    std::size_t out_channels = 0;
    std::size_t in_channels  = 0;
    std::size_t taps         = 0;
    // Output positions per compute unit
    std::size_t positions_per_cu = 0;
    // Output elements per compute unit
    std::size_t outputs_per_cu = 0;
    std::size_t input_bytes    = 0;
    bool nhwc                  = false;
    bool half                  = false;
    bool unit_stride           = false;
    bool dilated               = false;
    // Copies of a block's lanes the kernel can split the input channels across
    std::size_t lane_copies = 1;
    // Whether the lanes read the input from global memory instead of a staged halo
    bool direct_input = false;
    // Whether the weights are stored with the output channels of each tap adjacent
    bool channel_runs = false;
};

// The kernel reads a standard-layout input from global memory on devices whose buffer loads
// return zero out of range in the format it builds, which gfx12 has, when its 32-bit padding
// offsets cover the input. Standard fp32 weights are then read from global memory too.
bool direct_conv_reads_input(const std::string& gfx_name,
                             const shape& x_shape,
                             const shape& w_shape)
{
    return starts_with(gfx_name, "gfx12") and x_shape.standard() and w_shape.standard() and
           x_shape.bytes() <= (std::size_t{1} << 30);
}

// Where the kernel reads constant fp32 3x3 weights from global memory, its lanes compute 16
// output channels each when the channels of a tap are adjacent there, which standard weights
// do not allow (gfx1201 alone, tuned: stride 2 1.01-1.18x up to 16MB inputs and 1.5-3.7x
// above; stride 1 1.03-1.19x on maps from 64x64 and 0.98-1.01x below). Other filters and
// output channel counts keep standard weights, which lanes of 4 channels need (64->16 5x5
// 0.87x).
bool direct_conv_wants_channel_runs(const std::string& gfx_name,
                                    instruction_ref input,
                                    instruction_ref weights)
{
    const auto& x_shape = input->get_shape();
    const auto& w_shape = weights->get_shape();
    const std::vector<std::size_t> filter(w_shape.lens().begin() + 2, w_shape.lens().end());
    return weights->can_eval() and direct_conv_reads_input(gfx_name, x_shape, w_shape) and
           x_shape.type() == shape::float_type and filter == std::vector<std::size_t>{3, 3} and
           w_shape.lens().front() % 16 == 0;
}

// Constant (K, C, k...) weights stored as (C, k..., K)
literal make_channel_run_weights(instruction_ref weights)
{
    const auto& s = weights->get_shape();
    std::vector<int64_t> perm(s.ndim(), 0);
    std::iota(perm.begin(), perm.end() - 1, 1);
    auto arg = weights->eval();
    return literal::from_standard_buffer(
        shape::from_permutation(s.type(), s.lens(), perm), arg.data(), s.bytes());
}

// The kernel splits the input channels across 8, 4 or 2 copies of a block's lanes when they
// divide evenly
std::size_t direct_conv_lane_copies(std::size_t in_channels)
{
    const std::vector<std::size_t> copies = {8, 4, 2};
    auto it =
        std::find_if(copies.begin(), copies.end(), [&](auto n) { return in_channels % n == 0; });
    return it == copies.end() ? 1 : *it;
}

// Output positions per compute unit the kernel needs to fill the device: 1000 on its own,
// or split_positions shared among its lane copies. Measured on gfx1201 as whole programs of
// the conv with a bias + relu between two depthwise convs; dilated filters are not measured
// with copies.
std::size_t direct_conv_min_positions(const direct_conv_traits& p, std::size_t split_positions)
{
    if(p.lane_copies == 1 or p.dilated)
        return 1000;
    return std::min<std::size_t>(1000, split_positions / p.lane_copies);
}

// Without matrix instructions (fp32 on gfx11 and gfx12) the GEMM-based kernels multiply with
// FMAs like the direct kernel, so it wins up to 16 output channels (gfx1201 channels-last
// 48->3 5x5 3.0x, 48->12 3x3 1.8x, 64->3 7x7 2.3x, 64->16 3x3 1.5x; gfx1151 64->16 3x3 1.6x):
//   - Outputs need at least 64 multiply-adds, or the conv is bound by memory and the kernels
//     tie (16->1 1x1 0.9x).
//   - Channels-last strides win from 4x4 filters (24->8 4x4 stride 2 1.7x, 48->3 5x5 stride 2
//     1.07x), while 3x3 strides lose (64->3 0.48x alone).
//   - Channels-first 3x3 and 4x4 filters and strides lose to the winograd kernel and MLIR's
//     channels-first path (48->3 3x3 0.5x, 16->4 3x3 stride 2 0.4x), while large filters
//     still win there (64->3 7x7 2.4x).
//   - With lane copies those filters of at least 16 taps (25 channels-first) win from 512
//     positions per compute unit over the copies: 8 copies at 64x64 48->3 5x5 1.4-2.1x,
//     64->3 7x7 1.6-2.9x, 64->16 5x5 1.1-1.3x, 512->8 5x5 2.3-2.5x, 24->8 4x4 stride 2
//     1.13x; 4 copies at 96x96 12->3 5x5 1.2-1.4x; 2 copies at 128x128 10->3 5x5 1.4-1.5x.
//     Without copies 47->3 5x5 loses at 64x64 (0.86-0.95x). 3x3 filters only tie there
//     (48->12 1.05-1.12x, 48->3 0.97-1.07x against the winograd kernel).
bool direct_conv_beats_fma(const direct_conv_traits& p)
{
    if(p.out_channels > 16 or p.in_channels * p.taps < 64)
        return false;
    const bool large_filter = p.taps >= (p.nhwc ? 16 : 25);
    if(p.positions_per_cu < (large_filter ? direct_conv_min_positions(p, 512) : 1000))
        return false;
    if(p.nhwc)
        return p.unit_stride or large_filter;
    return p.unit_stride and large_filter;
}

// Reading the input and standard weights from global memory, the kernel stages nothing and
// its blocks are one lane vector of output channels, so any number of them fills the device.
// It then beats MLIR and the fp32 winograd kernel for filters of at least 9 taps at any
// stride and dilation. Whole programs on gfx1201 with the layout forced channels-first, the
// conv with a bias + relu between two depthwise convs: 3x3 1.05-2.6x up to 512->512 at
// 128x128, 3x3 stride 2 1.04-1.9x, 5x5 1.2-6.4x, 7x7 1.9-2.5x, 4x4 stride 2 1.1-1.6x,
// dilation 2 1.1-2.8x, 5x5 stride 2 1.1-2.5x. The exceptions:
//   - 3 input channels tie (3->16 3x3 1.02-1.06x, 3->64 7x7 stride 2 0.98x), and outputs
//     need at least 64 multiply-adds (4->16 3x3 1.08x).
//   - More than 8 output channels of a filter past 37 taps, whose weights the kernel still
//     stages, lose over few input channels (8->64 7x7 0.86x, 4->64 0.94x).
//   - Large inputs: strided filters lose from 33MB (128->128 3x3 stride 2 at 256x256 0.80x,
//     64->64 at 512x512 0.70x, 64->128 at 800x800 0.47x) and win to 16MB (64->64 at 256x256
//     1.19x, 256->256 at 128x128 1.04x). Unit strides win to 32MB (128->128 3x3 at 256x256
//     1.08x, 32->32 at 512x512 1.33x) and tie past it (64->64 at 512x512 1.04x). With
//     lanes of 16 output channels (direct_conv_wants_channel_runs) and blocks ordered by
//     tile, both win against the kernels alone at every size measured, to 201MB: stride 2
//     128->128 at 256x256 1.31x, 64->64 at 512x512 1.30x, 128->256 at 400x400 1.26x, 64->128
//     at 800x800 1.22x, 8->16 at 1024x1024 1.19x, 16->32 at 1024x1024 1.02x; stride 1 64->64
//     at 512x512 1.35x, 256->256 at 256x256 1.28x, 48->48 at 1024x1024 1.38x, 32->32 at
//     1024x1024 1.9x. Those take inputs up to 256MB.
//   - Unit-stride undilated 3x3 filters, most of which the winograd kernel takes, tie or lose
//     under 128 outputs per compute unit (512->3 at 16x16 0.78x, 256->3 0.89x, 16->16 1.00x,
//     48->3 at 32x32 1.07x). Other filters win below that (512->3 3x3 stride 2 at 32x32
//     1.95x, 64->3 5x5 at 8x8 2.4x).
bool direct_input_beats_fma(const direct_conv_traits& p)
{
    if(p.taps < 9 or p.in_channels < 4 or p.in_channels * p.taps < 64)
        return false;
    if(p.out_channels > 8 and p.taps > 37)
        return false;
    const std::size_t max_shift       = p.channel_runs ? 28 : (p.unit_stride ? 25 : 24);
    const std::size_t max_input_bytes = std::size_t{1} << max_shift;
    if(p.input_bytes > max_input_bytes)
        return false;
    const bool small_filter = p.taps < 16 and p.unit_stride and not p.dilated;
    return not small_filter or p.outputs_per_cu >= 128;
}

// Against WMMA the kernel still stages its weights, and reading the input from global
// memory wins for undilated filters of at least 25 taps with up to 8 output channels from
// 512 positions per compute unit over the lane copies (gfx1201 whole programs, forced
// channels-first, 8 copies at 64x64: 48->3 5x5 1.5x, 64->3 7x7 1.5x, 48->8 5x5 1.3x, 64->6
// 7x7 1.6x, 16->3 5x5 1.1x; 48->8 5x5 at 512x512 1.5x). 16 output channels win only on
// small maps (48->16 5x5 at 64x64 1.2x, at 256x256 0.89x) and 32 tie (48->32 5x5 0.99x), as
// do fewer than 16 input channels (8->3 5x5 0.98x). Fewer positions tie or lose (48->3 5x5
// at 32x32 1.2x, 47->3 5x5 at 64x64 0.95x), and 3x3 filters lose (48->12 0.88x, 64->64
// 0.86x). Strides win with up to 4 output channels (48->3 5x5 stride 2 1.3x, 64->4 1.3x)
// and lose with 8 (64->8 7x7 stride 2 0.85x).
bool direct_input_beats_wmma(const direct_conv_traits& p)
{
    if(p.taps < 25 or p.dilated or p.in_channels < 16)
        return false;
    if(p.positions_per_cu < direct_conv_min_positions(p, 512))
        return false;
    return p.out_channels <= (p.unit_stride ? 8 : 4);
}

// Against WMMA only filters of at least 25 taps with at most 4 output channels win, or 6
// with 49 taps (gfx1201 64->3 7x7 1.8x, 48->3 5x5 1.7x, 64->6 7x7 1.1x, 48->3 5x5 dilation 2
// 1.2-1.5x; gfx1151 64->3 7x7 1.7x, 64->6 7x7 1.4x). 8 output channels are mixed (48->8 5x5
// 1.0-1.5x), and 3x3 filters (64->3 0.7x) and strides (48->3 5x5 stride 2 0.6x) lose.
// With lane copies channels-first filters with up to 4 output channels win from 2048
// positions per compute unit over the copies (8 copies at 128x128 48->3 5x5 1.34x, 64->3
// 7x7 1.74x, 48->4 5x5 1.28x; 4 copies at 192x192 12->3 5x5 1.24x). Channels-last gains
// little there (1.04-1.18x) and 64->6 7x7 loses (0.91x), so they keep 1000.
bool direct_conv_beats_wmma(const direct_conv_traits& p)
{
    if(not p.unit_stride or p.taps < 25)
        return false;
    if(p.out_channels <= 4 and not p.nhwc)
        return p.positions_per_cu >= direct_conv_min_positions(p, 2048);
    return p.positions_per_cu >= 1000 and p.out_channels <= (p.taps >= 49 ? 6 : 4);
}

// MFMA leaves fewer wins, and needs fewer output positions per compute unit where the win
// is large:
//   - fp32 wins up to 3 output channels (gfx942 channels-last 16->1 7x7 1.4x, 256->3 3x3
//     1.3x, 64->3 5x5 1.3x; gfx950 64->3 3x3 1.2x). Filters of at least 25 taps tie or win
//     from 200 positions per compute unit (64->3 5x5 at 256x256 0.95-1.1x, 16->1 7x7
//     1.2-1.5x), others from 400.
//   - fp32 filters of 49 taps win up to 6 output channels from 800 positions per compute
//     unit (64->6 7x7 at 640x640 1.2x on both, 16->6 at 512x512 1.2x, at 384x384 0.95x),
//     while smaller filters lose there (64->6 5x5 0.98x, 3x3 0.87x).
//   - Channels-last fp16 needs 800 positions per compute unit (16->3 7x7 at 384x384 0.91x)
//     and few input channels, or a large filter over few input channels (16->1 3x3 1.2x,
//     64->1 7x7 1.5-1.6x on both; 48->3 5x5 0.87x on gfx950, 64->3 5x5 0.8-0.9x).
//   - Channels-first large filters are slow in MLIR, and channels-first dilated filters go to
//     MIOpen with the epilogue in a separate kernel, so there the kernel wins with up to 8
//     output channels (fp16 64->1 7x7 4.7x, 64->8 7x7 1.7x, 16->3 3x3 dilation 2 2.3x; fp32
//     64->8 3x3 dilation 2 1.7x). Channels-first fp16 3x3 filters lose (64->3 0.56x alone)
//     and channels-last fp32 dilation is mixed (64->3 3x3 0.92x, 64->8 0.8x).
//   - Strides lose (fp32 48->3 5x5 stride 2 0.6-0.8x).
bool direct_conv_beats_mfma(const direct_conv_traits& p)
{
    if(not p.unit_stride or p.out_channels > 8 or p.positions_per_cu < 200)
        return false;
    if(p.half)
    {
        if(not p.nhwc)
            return p.positions_per_cu >= 400 and (p.taps >= 25 or p.dilated);
        return p.positions_per_cu >= 800 and p.out_channels <= 3 and
               (p.in_channels <= 16 or (p.taps >= 25 and p.out_channels * p.in_channels <= 64));
    }
    if(p.dilated)
        return not p.nhwc;
    if(p.positions_per_cu >= 800 and p.taps >= 49 and p.out_channels <= 6)
        return true;
    return p.out_channels <= 3 and (p.positions_per_cu >= 400 or p.taps >= 25);
}

// View ops applied to the output of ins along its chain of single-use pointwise ops
std::vector<operation> output_view_ops(instruction_ref ins)
{
    std::vector<operation> ops;
    while(ins->outputs().size() == 1)
    {
        ins = ins->outputs().front();
        if(contains({"reshape", "transpose", "squeeze", "unsqueeze", "flatten"}, ins->name()))
            ops.push_back(ins->get_operator());
        else if(not ins->get_operator().attributes().contains("pointwise"))
            break;
    }
    return ops;
}

// A pixel shuffle after the convolution merges channel and spatial axes. MLIR fuses it with
// the epilogue, while the direct kernel leaves a pointwise kernel that reads its output
// across channels (gfx1201 fp32 48->12 3x3 at 512x512 with the epilogue 0.68x).
bool output_collapses(instruction_ref ins)
{
    auto ops = output_view_ops(ins);
    if(ops.empty())
        return false;
    auto desc = shape_transform_descriptor::create(ins->get_shape().lens(), ops);
    return not desc.empty() and desc.is_collapsing();
}

// Heuristic for when the direct kernel beats the default lowering: MLIR, the winograd kernel
// for the convolutions it takes, or MIOpen for channels-first dilated filters. The direct
// kernel multiplies with FMAs (fp16 with dot2, two input channels per instruction), so it
// only wins where the GEMM-based kernels waste their tiles on few output channels, and how
// few depends on the matrix instructions they have for the type. It does not split the
// input channels across blocks, so it also needs enough output positions to fill the
// compute units: alone its speedup levels off around 500 to 1000 positions per compute unit
// on gfx1201, gfx950 and gfx942. Within a block it splits them across copies of the lanes,
// which lowers the positions it needs on gfx11 and gfx12; the MFMA devices are not measured
// with copies. Where it reads the input from global memory (direct_conv_reads_input) it
// stages less or nothing and has its own, wider rules.
// Derived from tools/bench_conv.py --direct compare on gfx1201 and gfx942 and checked for
// channels-last on gfx1151 and gfx950, which each follow the device with the same matrix
// instructions; the 160KB of shared memory on gfx950 changes nothing. Speedups are kernel
// times with the conv between a conv producer and a bias + relu epilogue unless marked
// alone, which can overstate the kernel (gfx942 fp16 16->1 3x3 2.2x alone, 1.2x in the
// pipeline).
// 1x1 and 1-D convolutions are mixed or lose, so they stay with the default lowering.
// With direct_input_only, only the convolutions that win by reading the input from global
// memory are profitable. Those also beat the winograd kernel, so they are picked ahead of it.
bool direct_conv_profitable(instruction_ref ins,
                            const value& v,
                            const std::string& gfx_name,
                            std::size_t compute_units,
                            bool direct_input_only)
{
    const auto& x_shape = ins->inputs().front()->get_shape();
    if(x_shape.ndim() != 4)
        return false;
    const auto& w_shape = ins->inputs().back()->get_shape();
    const auto is_one   = [](const value& x) { return x.to<std::size_t>() == 1; };
    direct_conv_traits p;
    p.out_channels     = w_shape.lens()[0];
    p.in_channels      = w_shape.lens()[1];
    p.taps             = filter_taps(w_shape);
    p.positions_per_cu = ins->get_shape().elements() / p.out_channels / compute_units;
    p.outputs_per_cu   = ins->get_shape().elements() / compute_units;
    p.input_bytes      = x_shape.bytes();
    p.nhwc             = x_shape.strides()[1] == 1;
    p.half             = x_shape.type() == shape::half_type;
    p.unit_stride      = all_of(v.at("stride"), is_one);
    p.dilated          = not all_of(v.at("dilation"), is_one);
    p.lane_copies      = direct_conv_lane_copies(p.in_channels);
    p.direct_input     = direct_conv_reads_input(gfx_name, x_shape, w_shape);
    p.channel_runs =
        direct_conv_wants_channel_runs(gfx_name, ins->inputs().front(), ins->inputs().back());
    if(p.taps == 1)
        return false;
    if(output_collapses(ins))
        return false;
    auto matrix_instruction = get_conv_matrix_instruction(gfx_name, x_shape.type());
    if(p.direct_input)
    {
        if(matrix_instruction == conv_matrix_instruction::none and direct_input_beats_fma(p))
            return true;
        if(matrix_instruction == conv_matrix_instruction::wmma and direct_input_beats_wmma(p))
            return true;
    }
    if(direct_input_only)
        return false;
    switch(matrix_instruction)
    {
    case conv_matrix_instruction::none: return direct_conv_beats_fma(p);
    case conv_matrix_instruction::wmma: return direct_conv_beats_wmma(p);
    case conv_matrix_instruction::mfma: return direct_conv_beats_mfma(p);
    }
    return false;
}

// Which convolutions find_direct_convolution offloads
enum class direct_conv_mode
{
    // Every convolution the kernel supports
    forced,
    // Those that win by reading the input from global memory
    direct_input,
    // Those the heuristic picks
    heuristic
};

struct find_direct_convolution
{
    // Shared memory one thread block may use
    std::size_t max_lds_bytes = 0;
    direct_conv_mode mode     = direct_conv_mode::heuristic;
    std::string gfx_name;
    // Compute units the kernel has to fill, at least 1
    std::size_t compute_units = 1;

    auto matcher() const { return conv_direct(); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins     = r.result;
        auto input   = ins->inputs().front();
        auto weights = ins->inputs().back();

        // One input channel of an 8x64 output tile and its filter is the kernel's fallback
        // solution; larger halos lose to the GEMM-based kernels anyway
        if(conv_halo_bytes(ins, 8, 64) +
               filter_taps(weights->get_shape()) * input->get_shape().type_size() >
           max_lds_bytes)
            return;
        auto v = ins->get_operator().to_value();
        if(mode != direct_conv_mode::forced and
           not direct_conv_profitable(
               ins, v, gfx_name, compute_units, mode == direct_conv_mode::direct_input))
            return;
        if(direct_conv_wants_channel_runs(gfx_name, input, weights))
            weights = m.add_literal(make_channel_run_weights(weights));
        m.replace_instruction(ins,
                              direct_conv{v.at("padding").to_vector<std::size_t>(),
                                          v.at("stride").to_vector<std::size_t>(),
                                          v.at("dilation").to_vector<std::size_t>()},
                              input,
                              weights);
    }
};

struct winograd_conv
{
    // When true the weight input is the raw filter g [3, 3, K, C] and the
    // kernel computes the full U = G g G^T transform at load time (9 halves
    // per (k,c), best for weight-bandwidth-bound large-channel convs). When
    // false the weight is the half-transformed T = G*g [4, 3, K, C] and the
    // kernel only applies G^T (12 halves, best when the kernel is VALU-bound).
    bool full_transform = false;
    // Output layout (permutation). Set to the layout layout_convolution chose
    // for the convolution this op replaces, so winograd is a drop-in: same
    // inputs, same output layout (e.g. NHWC in -> NHWC out). Defaults to NCHW.
    std::vector<int64_t> output_layout = {0, 1, 2, 3};

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.full_transform, "full_transform"),
                    f(self.output_layout, "output_layout"));
    }

    std::string name() const { return "gpu::winograd_conv"; }

    shape compute_shape(std::vector<shape> inputs) const
    {
        check_shapes{inputs, *this}.has(2);
        const auto& x_shape = inputs[0];
        const auto& u_shape = inputs[1];
        auto x_lens         = x_shape.lens();
        const auto& u_lens  = u_shape.lens();
        // The weight encodes the output channel count K; its axis depends on the
        // store layout: fp16 [4|3, 3, K, C] and fp32 full-U / S-store [4|3, 4, K, C]
        // put K at dim 2, while the fp32 v-innermost store [4, K, C, 4] (the NHWC
        // coalesced weight load) puts K at dim 1. v-inner is the fp32 layout whose
        // dim 1 is not the 4-wide v axis (matches the kernel's lens[1] != 4 test).
        const bool vinner                 = x_shape.type() == shape::float_type and u_lens[1] != 4;
        const auto out_c                  = vinner ? u_lens[1] : u_lens[2];
        std::vector<std::size_t> out_lens = {x_lens[0], out_c, x_lens[2], x_lens[3]};
        return shape::from_permutation(x_shape.type(), out_lens, output_layout);
    }
};
MIGRAPHX_REGISTER_OP(winograd_conv);

// Precompute the F(2x2, 3x3) Winograd filter weight for the kernel. Two modes:
//   full_transform=false: store the half-transformed T = G*g, shape [4, 3, K, C]
//     (12 halves per (k,c)). The kernel finishes the U = T*G^T column transform
//     at load time. Fewer in-kernel ops -- best when the kernel is VALU-bound.
//   full_transform=true: store the raw filter g, shape [3, 3, K, C] (9 halves).
//     The kernel computes the full U = G g G^T at load time. 25% less weight
//     memory -- best for weight-bandwidth-bound large-channel convs.
// The first dim differs (4 vs 3) but the byte-offset formula is identical
// (both have a size-3 second dim). Output has C innermost (coalesced loads).
literal compute_winograd_weights_f23(const argument& w_arg, bool full_transform)
{
    auto sh                 = w_arg.get_shape();
    auto out_c              = sh.lens()[0];
    auto in_c               = sh.lens()[1];
    auto out_type           = sh.type();
    const std::size_t nrows = full_transform ? 3 : 4;
    shape w_shape{out_type, {nrows, 3, out_c, in_c}};

    std::vector<float> data(nrows * 3 * out_c * in_c, 0.0f);

    w_arg.visit([&](auto w_view) {
        dfor(out_c, in_c)([&](auto k, auto c) {
            float g[3][3];
            dfor(std::size_t{3},
                 std::size_t{3})([&](auto i, auto j) { g[i][j] = w_view(k, c, i, j); });

            if(full_transform)
            {
                dfor(std::size_t{3}, std::size_t{3})(
                    [&](auto i, auto j) { data[w_shape.index({i, j, k, c})] = g[i][j]; });
            }
            else
            {
                // T = G * g (4x3). G rows: [1,0,0], [0.5,0.5,0.5],
                // [0.5,-0.5,0.5], [0,0,1].
                dfor(std::size_t{3})([&](auto j) {
                    data[w_shape.index({0, j, k, c})] = g[0][j];
                    data[w_shape.index({1, j, k, c})] = 0.5f * (g[0][j] + g[1][j] + g[2][j]);
                    data[w_shape.index({2, j, k, c})] = 0.5f * (g[0][j] - g[1][j] + g[2][j]);
                    data[w_shape.index({3, j, k, c})] = g[2][j];
                });
            }
        });
    });

    if(out_type == shape::half_type)
    {
        std::vector<half> hdata(data.size());
        std::transform(data.begin(), data.end(), hdata.begin(), [](float x) { return half(x); });
        return literal{w_shape, hdata};
    }
    return literal{w_shape, data};
}

// Winograd F(2,3) filter matrix G (4x3): rows [1,0,0], [.5,.5,.5], [.5,-.5,.5],
// [0,0,1]. Shared by the fp32 full-U and S-store weight transforms below.
constexpr std::array<std::array<float, 3>, 4> winograd_f23_gmat{
    {{1.0f, 0.0f, 0.0f}, {0.5f, 0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0.0f, 0.0f, 1.0f}}};

// Precompute the FULL Winograd filter transform U = G g G^T for the fp32 FMA/DPP
// kernel, stored as an [4, 4, K, C] literal (indices u, v, k, c; C innermost).
// The fp32 kernel does not transform the weight in-kernel (unlike the fp16
// path), so the whole 4x4 winograd weight is materialized here.
//
// The kernel realizes the input transform's v=3 column with a sign flip
// (d3-d1 instead of d1-d3) because that is the form a single quad DPP butterfly
// can produce; a matching negation of U[:,3,:,:] here makes the elementwise
// product U*V exact.
// vinner=true stores U packed as [u, k, c, v] (v physically INNERMOST) instead of
// the NCHW [u, v, k, c] (c innermost). In NHWC the fp32 kernel's 4 v_col lanes then
// read 4 *consecutive* floats -> the weight load coalesces (lane==v_col otherwise
// scatters the weight across v-slices K*C apart, thrashing the cache with the
// input). The kernel selects the v/k/c stride indices by layout (NHWC template).
literal compute_winograd_weights_f23_fp32(const argument& w_arg, bool vinner = false)
{
    const auto& sh = w_arg.get_shape();
    auto out_c     = sh.lens()[0];
    auto in_c      = sh.lens()[1];
    shape u_shape  = vinner ? shape{shape::float_type, {4, out_c, in_c, 4}}  // [u,k,c,v]
                            : shape{shape::float_type, {4, 4, out_c, in_c}}; // [u,v,k,c]
    auto widx      = [&](std::size_t u, std::size_t v, std::size_t k, std::size_t c) {
        return vinner ? u_shape.index({u, k, c, v}) : u_shape.index({u, v, k, c});
    };

    std::vector<float> data(u_shape.elements(), 0.0f);
    const auto& gmat = winograd_f23_gmat;
    w_arg.visit([&](auto w_view) {
        dfor(out_c, in_c)([&](auto k, auto c) {
            float g[3][3];
            dfor(std::size_t{3},
                 std::size_t{3})([&](auto i, auto j) { g[i][j] = w_view(k, c, i, j); });

            // Gg (4x3): (Gg)[u][j] = sum_i G[u][i] g[i][j].
            float gg[4][3];
            dfor(std::size_t{4}, std::size_t{3})([&](auto u, auto j) {
                gg[u][j] = gmat[u][0] * g[0][j] + gmat[u][1] * g[1][j] + gmat[u][2] * g[2][j];
            });
            // U[u][v] = sum_j (Gg)[u][j] G[v][j], with the v=3 column negated.
            dfor(std::size_t{4}, std::size_t{4})([&](auto u, auto v) {
                float uv = gg[u][0] * gmat[v][0] + gg[u][1] * gmat[v][1] + gg[u][2] * gmat[v][2];
                data[widx(u, v, k, c)] = (v == 3) ? -uv : uv;
            });
        });
    });
    return literal{u_shape, data};
}

// S-store: precompute the v-half-transformed winograd weight S = g G^T, stored as
// [3, 4, K, C] (i, v, k, c; C innermost). This is 12 values/(k,c) vs full U's 16
// (25% less weight DRAM), and each lane loads only its v_col's 3 values (vs 4 for
// U). The kernel finishes U = G S with a register-only u-transform (u lives in
// registers, so no cross-lane traffic -- unlike a u-half g-store, which would
// leave the kernel a cross-lane v-transform). The
// v=3 column is negated here to match the input butterfly's d3-d1 sign, exactly
// as the full-U store does.
literal compute_winograd_weights_f23_fp32_sstore(const argument& w_arg)
{
    const auto& sh = w_arg.get_shape();
    auto out_c     = sh.lens()[0];
    auto in_c      = sh.lens()[1];
    shape s_shape{shape::float_type, {3, 4, out_c, in_c}};

    std::vector<float> data(s_shape.elements(), 0.0f);
    const auto& gmat = winograd_f23_gmat;
    w_arg.visit([&](auto w_view) {
        dfor(out_c, in_c)([&](auto k, auto c) {
            float g[3][3];
            dfor(std::size_t{3},
                 std::size_t{3})([&](auto i, auto j) { g[i][j] = w_view(k, c, i, j); });
            // S[i][v] = sum_j g[i][j] G[v][j], with the v=3 column negated.
            dfor(std::size_t{3}, std::size_t{4})([&](auto i, auto v) {
                float sv = g[i][0] * gmat[v][0] + g[i][1] * gmat[v][1] + g[i][2] * gmat[v][2];
                data[s_shape.index({i, v, k, c})] = (v == 3) ? -sv : sv;
            });
        });
    });
    return literal{s_shape, data};
}

// Look up an exact (C, K, H, W) entry in a per-shape override table (each entry
// must expose in_ch/out_ch/height/width fields); returns the entry or nullptr.
// Shared by the fp16/fp32 profitability heuristics and the S-store table.
template <class Table>
const typename Table::value_type* find_shape_override(const Table& table,
                                                      std::size_t in_ch,
                                                      std::size_t out_ch,
                                                      std::size_t height,
                                                      std::size_t width)
{
    auto it = std::find_if(table.begin(), table.end(), [&](const auto& o) {
        return std::tie(o.in_ch, o.out_ch, o.height, o.width) ==
               std::tie(in_ch, out_ch, height, width);
    });
    return it == table.end() ? nullptr : &*it;
}

// Measured per-shape overrides: exact (C, K, H, W) convolutions where the
// analytic heuristic below mispredicts the winograd-vs-default winner by more
// than 10% (using the better of the two weight stores). These are
// micro-architectural non-monotonicities that no smooth function of the shape
// captures -- e.g. 768->383 at 32x32 lands on an awkward output-block count and
// loses where neighbouring channel counts win. The last group are very large
// (C*K >= 700k) convs that the bandwidth rule excludes but that the g weight
// store reclaims at the one spatial size where they cross 1.0. Each entry was
// verified on gfx1201 with `migraphx-driver time`.
struct winograd_f23_shape
{
    std::size_t in_ch;
    std::size_t out_ch;
    std::size_t height;
    std::size_t width;
    bool use_winograd;
};

constexpr std::array<winograd_f23_shape, 10> winograd_f23_overrides{{
    {195, 192, 128, 128, true}, // 1.12x: missed win (moderate ch, large spatial)
    {768, 383, 32, 32, false},  // 0.86x: wrong pick
    {768, 383, 48, 48, false},  // 0.90x
    {384, 383, 32, 32, false},  // 0.92x
    {384, 383, 48, 48, false},  // 0.91x
    {1024, 511, 24, 24, false}, // 0.86x
    {64, 112, 256, 256, false}, // 0.91x
    {1280, 1280, 30, 30, true}, // 1.04x: C*K>=700k reclaimed via g store
    {1920, 1280, 30, 30, true}, // 1.05x
    {640, 1280, 30, 30, true},  // 1.03x
}};

// Heuristic for when the F(2,3) winograd kernel beats the default (MLIR)
// lowering on gfx12 fp16. Derived from a sweep of 3x3/pad-1/stride-1 convs
// from real models (tools/bench_conv.py): winograd is count-weighted ~1.12x
// faster overall with the dual T/g weight store (see winograd_f23_full_transform),
// close to the per-shape oracle, but loses in several systematic regions, which
// this excludes:
//   - Tiny input channels: C<16 feeding K>16 has too little contraction to
//     amortize the input transform against an expensive output transform;
//     C<8 (e.g. RGB stems) is near-zero contraction outright. The C in
//     [8,16], K<=16 corner stays on -- both transforms are cheap and the many
//     tiles amortize them.
//   - Very large channel products (C*K >= 700k): these big GEMMs are exactly
//     what the MLIR/rocBLAS path is tuned for, and winograd's 16/9x weight
//     expansion becomes bandwidth-bound (e.g. 1280x1280 convs lose ~0.6x).
//   - Both channel counts large (min(C,K) >= 224): profit is U-shaped in
//     spatial. Small spatial is GEMM-bound and winograd's 2.25x fewer MACs
//     win; mid spatial is input/output-transform-bound and loses; large
//     spatial wins again only for a sweet-spot output-channel band where the
//     k-block count lines up with occupancy.
//   - Moderate square channels (min(C,K) >= 128) at very large spatial are
//     transform-bound and lose.
// A channel-collapsing conv (e.g. 512->8) keeps min(C,K) small, so it is not
// caught by the large-channel rules and still wins ~2x as it should.
bool winograd_f23_profitable(
    std::size_t in_ch, std::size_t out_ch, std::size_t height, std::size_t width, bool nhwc)
{
    const auto spatial = std::min(height, width);
    const auto min_ch  = std::min(in_ch, out_ch);
    const auto max_ch  = std::max(in_ch, out_ch);

    // NHWC layout gate. rocMLIR's channels-last convolution is heavily tuned
    // and becomes the GEMM-bound winner once both channel counts are large:
    // winograd's ~2.25x fewer MACs stop mattering (the kernel is not
    // compute-bound) and its transform overhead/weight expansion can only tie
    // or lose. Measured on gfx1201 fp16 (rigorous interleaved): 256ch@64 ~0.80x,
    // and the large-channel band that wins in NCHW (min_ch>=224 at small spatial
    // or out_ch in [288,384]) merely ties in NHWC. So gate the whole
    // large-channel regime for NHWC -- this is layout-specific; NCHW still wins
    // it and is unchanged. The override table below is NCHW-derived, so the NHWC
    // gate is applied first.
    if(nhwc and min_ch >= 224)
        return false;

    if(const auto* ovr = find_shape_override(winograd_f23_overrides, in_ch, out_ch, height, width))
        return ovr->use_winograd;

    if(in_ch < 16 and (max_ch > 16 or in_ch < 8))
        return false;
    if(in_ch * out_ch >= 700000)
        return false;
    if(min_ch >= 224)
    {
        if(spatial <= 32)
            return true;
        return spatial >= 48 and out_ch >= 288 and out_ch <= 384;
    }
    if(min_ch >= 128 and spatial >= 128)
        return false;
    return true;
}

// Whether to store the raw filter g (full in-kernel transform, 9 halves/KC)
// instead of the half-transformed T (12 halves/KC). Storing g saves 25% weight
// bandwidth -- a win for the bandwidth-bound large-channel convs -- but adds
// in-kernel transform VALU, which loses for VALU-bound large-spatial convs and
// for channel-collapsing convs (tiny K) whose weights aren't the bottleneck.
// Derived from the same gfx12 fp16 sweep as winograd_f23_profitable.
bool winograd_f23_full_transform(std::size_t in_ch,
                                 std::size_t out_ch,
                                 std::size_t height,
                                 std::size_t width)
{
    // Benchmarking override: force g storage on every winograd conv.
    if(enabled(MIGRAPHX_WINOGRAD_FULL_TRANSFORM{}))
        return true;
    const auto spatial = std::min(height, width);
    // g (full in-kernel transform) saves 25% weight bandwidth and wins on the
    // large majority of shapes. Fall back to the half-transformed T only where
    // the kernel is not bandwidth-bound and g's extra row-transform VALU costs
    // more than the bandwidth it saves:
    //   - Channel-collapsing convs (tiny output channel): weights are already
    //     small, so the saved bandwidth is negligible and the extra VALU loses.
    //   - VALU/transform-bound shapes: large min(C,K) * spatial, where the
    //     input/output transforms dominate -- EXCEPT very large channel
    //     products, which stay weight-bandwidth-bound and still prefer g.
    // Thresholds from the gfx12 fp16 sweep.
    if(out_ch <= 16)
        return false;
    if(in_ch * out_ch >= 700000)
        return true;
    if(std::min(in_ch, out_ch) * spatial >= 17000)
        return false;
    return true;
}

struct winograd_f23_sstore_shape
{
    std::size_t in_ch;
    std::size_t out_ch;
    std::size_t height;
    std::size_t width;
};

// Shapes in the spatial-16..64 high-channel band that prefer the S-store. In this
// band the S-vs-full-U preference is micro-architecturally non-monotonic --
// neighbouring channel counts flip it (512->512 vs 515->512 at 16x16, 192->191 vs
// 192->192 at 64x64, 768->383 vs 384->384 at 32x32) -- so a smooth rule cannot
// separate them without regressing the shapes that need the full U. Hence an
// explicit table, like the fp16 path.
constexpr std::array<winograd_f23_sstore_shape, 7> winograd_f23_sstore_overrides{{
    {512, 512, 16, 16},
    {512, 512, 24, 24},
    {195, 192, 64, 64},
    {768, 383, 32, 32},
    {384, 383, 32, 32},
    {384, 191, 64, 64},
    {192, 191, 64, 64},
}};

// Choose the fp32 winograd weight encoding: S-store (v-half-transformed g*G^T,
// [3,4,K,C]) vs the full U ([4,4,K,C]). S-store cuts weight loads AND bytes 25%
// and finishes U with a cheap register-only u-transform, so it suits the
// weight-load-dominated shapes: high channels with small spatial. Elsewhere its
// extra register FMA and k-outer's lower ILP cost more than the bandwidth saved.
//
// Two selection paths: (1) a smooth zone (very small spatial, high channels)
// where S-store is uniformly preferable; (2) the override table above for the
// non-monotonic spatial-16..64 band.
bool winograd_f23_use_sstore(std::size_t in_ch,
                             std::size_t out_ch,
                             std::size_t height,
                             std::size_t width)
{
    if(std::min(in_ch, out_ch) >= 256 and std::min(height, width) <= 12)
        return true;
    return find_shape_override(winograd_f23_sstore_overrides, in_ch, out_ch, height, width) !=
           nullptr;
}

// Per-shape overrides for the fp32 F(2,3) heuristic below: exact (C, K, H, W)
// convs where the smooth rule mispredicts winograd-vs-MLIR. Two groups need a
// table (like the fp16 path): high-channel square convs in the spatial-16..32
// band where the S-store flips some but not their neighbours, and awkward-out_ch
// convs at large spatial (see the per-entry notes below). Reuses
// winograd_f23_shape (same C/K/H/W + use_winograd fields as the fp16 table).
constexpr std::array<winograd_f23_shape, 4> winograd_f23_fp32_overrides{{
    // Exact-square high-channel convs at their native spatial: rocBLAS/MLIR is
    // tuned best exactly here, and the smooth min_ch>=224 rule (which holds for
    // the off-square and larger-channel neighbours) mispredicts these.
    {512, 512, 16, 16, false}, // square, the S-store cannot close the gap
    {256, 256, 32, 32, false}, // square
    // Awkward output-channel count (95, not a multiple of the KO tile) at large
    // spatial: the winograd kernel wastes a partial output-channel block that the
    // many tiles then pay for repeatedly, while MLIR does not. min(C,K)=95 < 128,
    // so the smooth rule would otherwise keep them (96->96 at the same spatial is
    // fine).
    {96, 95, 128, 128, false},
    {192, 95, 128, 128, false},
}};

// Heuristic for when the fp32 FMA/DPP F(2,3) winograd kernel beats the default
// (rocMLIR implicit-GEMM) lowering on gfx12, for 3x3/pad-1/stride-1 convs with
// the kernel's own weight-store selection (S-store / v-inner) active. Structure
// mirrors the fp16 winograd_f23_profitable, but the thresholds differ: the fp32
// kernel has 2.25x fewer MACs than MLIR yet a heavier input/weight scatter, so it
// wins the compute-bound low/mid-channel shapes and loses the memory-bandwidth-
// bound high-channel large-spatial ones.
//   - NHWC: rocMLIR's channels-last GEMM reads the input fully coalesced and wins
//     almost everywhere; the winograd kernel's C-strided input scatter only pays
//     off at tiny spatial + high channels (spatial<=16, min_ch>=256), so NHWC is
//     gated to that narrow zone.
//   - NCHW: winograd wins broadly. Excluded regions:
//       * C*K >= 700k: bandwidth-bound big GEMMs MLIR owns (1280-channel convs).
//       * min(C,K) >= 224: only small spatial (<=32) wins (2.25x fewer MACs);
//         mid/large spatial is input/output-transform + weight-expansion bound.
//       * min(C,K) >= 128 at spatial >= 128: transform-bound, loses.
//       * spatial >= 512 with out_ch > 32: the 4x input-tile re-read dominates
//         unless the output fits a single KO block.
// Output-collapse (out_ch <= 3) and tiny-input (in_ch < 16) shapes are handled
// layout-independently up front. MIGRAPHX_ENABLE/DISABLE_WINOGRAD override it.
bool winograd_f23_fp32_profitable(
    std::size_t in_ch, std::size_t out_ch, std::size_t height, std::size_t width, bool nhwc)
{
    const auto spatial = std::min(height, width);
    const auto min_ch  = std::min(in_ch, out_ch);
    const auto max_ch  = std::max(in_ch, out_ch);

    // The next three checks are layout-independent (they hold for both NCHW and
    // NHWC), so they run before the layout split.

    // Tiny input channels (RGB-style stems) have too little contraction to
    // amortize the winograd transforms, so they lose to a plain GEMM. (Mirrors
    // the fp16 rule.)
    if(in_ch < 16 and (max_ch > 16 or in_ch < 8))
        return false;

    // Output-collapse convs (out_ch <= 3, e.g. a segmentation/prediction head):
    // the winograd output transform is nearly free on so few output channels while
    // MLIR still runs a full small GEMM, so winograd wins in both layouts.
    if(out_ch <= 3)
        return true;

    // Per-shape overrides (each listed shape loses in both layouts).
    if(const auto* ovr =
           find_shape_override(winograd_f23_fp32_overrides, in_ch, out_ch, height, width))
        return ovr->use_winograd;

    // NHWC: rocMLIR's coalesced channels-last GEMM wins almost everywhere; the
    // winograd kernel's C-strided NHWC input scatter (no host layout freedom, so
    // it can't coalesce) only pays off at high channels with tiny spatial, where
    // the re-read footprint is small and cached.
    if(nhwc)
        return min_ch >= 256 and spatial <= 16;

    // NCHW: winograd wins broadly.
    if(in_ch * out_ch >= 700000)
        return false;
    if(min_ch >= 224)
        return spatial <= 32;
    if(min_ch >= 128 and spatial >= 128)
        return false;
    // Very large spatial (the 4x winograd input-tile re-read dominates): only a
    // single-KO-block output (out_ch <= 32) survives it. (Low/mid channel counts
    // still win up to 256x256; min(C,K)>=128 at large spatial is already excluded
    // above.)
    if(spatial >= 512 and out_ch > 32)
        return false;
    return true;
}

// winograd_f23_fp32_profitable for gfx1151, which wins on different shapes than gfx12.
bool winograd_f23_fp32_profitable_gfx1151(
    std::size_t in_ch, std::size_t out_ch, std::size_t height, std::size_t width, bool nhwc)
{
    const auto spatial = std::min(height, width);
    const auto area    = height * width;

    if(in_ch < 16)
        return false;
    if(nhwc)
    {
        // Few output channels win until the input gets large.
        if(out_ch <= 8)
            return in_ch * area <= 409600;
        // in_ch a multiple of 128 only wins for few output channels at small spatial.
        if(in_ch % 128 == 0)
            return out_ch * spatial <= 384 and spatial <= 20;
        if(in_ch < 80 or (out_ch > 96 and out_ch <= 128))
            return false;
        return out_ch * area <= 40000;
    }
    if(out_ch <= 4)
        return true;
    // in_ch a multiple of 128 only wins for few output channels at small spatial.
    if(in_ch % 128 == 0)
        return out_ch * spatial <= 640 and spatial <= 30;
    if(out_ch > 2 * in_ch or out_ch > 288 or (out_ch > 96 and out_ch <= 128))
        return false;
    // Few input channels need enough output channels and a large enough input.
    if(in_ch < 64 and (out_ch < 24 or in_ch * area < 28000))
        return false;
    return out_ch * area <= 160000;
}

// winograd_f23_use_sstore for gfx1151.
bool winograd_f23_use_sstore_gfx1151(std::size_t in_ch,
                                     std::size_t out_ch,
                                     std::size_t height,
                                     std::size_t width)
{
    const auto spatial = std::min(height, width);
    if(out_ch <= 4)
        return in_ch >= 64 or spatial >= 160;
    if(spatial <= 20)
        return out_ch <= 136 and in_ch >= 80;
    return in_ch % 128 == 0 and in_ch >= 256 and out_ch <= 32 and spatial <= 30;
}

auto conv_winograd_f23(const std::string& gfx_name)
{
    return match::make_basic_pred_matcher([=](instruction_ref ins) {
        if(ins->name() != "convolution")
            return false;
        auto v = ins->get_operator().to_value();
        if(v.at("group").to<std::size_t>() != 1)
            return false;
        if(not all_of(v.at("stride"), [](const value& x) { return x.to<std::size_t>() == 1; }))
            return false;
        if(not all_of(v.at("dilation"), [](const value& x) { return x.to<std::size_t>() == 1; }))
            return false;
        if(not all_of(v.at("padding"), [](const value& x) { return x.to<std::size_t>() == 1; }))
            return false;
        auto w_lens = ins->inputs().back()->get_shape().lens();
        if(w_lens.size() != 4)
            return false;
        if(w_lens[2] != 3 or w_lens[3] != 3)
            return false;
        auto x_lens = ins->inputs().front()->get_shape().lens();
        if(x_lens.size() != 4)
            return false;
        auto x_type = ins->inputs().front()->get_shape().type();
        // fp16 uses the WMMA kernel; fp32 uses the FMA/DPP kernel. Other types are
        // unsupported.
        if(x_type != shape::half_type and x_type != shape::float_type)
            return false;
        if(ins->inputs().front()->get_shape().dynamic() or
           ins->inputs().back()->get_shape().dynamic())
            return false;
        // Only support literal weights -- we precompute the Winograd filter
        // transform U at compile time.
        if(not ins->inputs().back()->can_eval())
            return false;
        // Use the perf heuristic to skip shapes where the default lowering is
        // faster. MIGRAPHX_ENABLE_WINOGRAD forces winograd on every eligible
        // shape (bypassing the heuristic); MIGRAPHX_DISABLE_WINOGRAD forces it
        // off everywhere. Both are for benchmarking/debugging.
        if(enabled(MIGRAPHX_DISABLE_WINOGRAD{}))
            return false;
        // Channels-last (NHWC) when the conv input's channel axis is innermost --
        // the same test the kernel uses to pick its NHWC path. layout_convolution
        // runs before this pass, so the strides already reflect the chosen layout.
        const bool nhwc = ins->inputs().front()->get_shape().strides()[1] == 1;
        // MIGRAPHX_ENABLE_WINOGRAD forces winograd on every eligible shape (bypassing
        // the heuristic); otherwise the per-shape, per-dtype perf heuristic decides.
        // fp16 uses the WMMA kernel's heuristic, fp32 the FMA/DPP kernel's.
        if(enabled(MIGRAPHX_ENABLE_WINOGRAD{}))
            return true;
        if(gfx_name == "gfx1151" and x_type == shape::float_type)
            return winograd_f23_fp32_profitable_gfx1151(
                w_lens[1], w_lens[0], x_lens[2], x_lens[3], nhwc);
        if(x_type == shape::float_type)
            return winograd_f23_fp32_profitable(w_lens[1], w_lens[0], x_lens[2], x_lens[3], nhwc);
        return winograd_f23_profitable(w_lens[1], w_lens[0], x_lens[2], x_lens[3], nhwc);
    });
}

struct find_winograd_f23
{
    std::string gfx_name;

    auto matcher() const { return conv_winograd_f23(gfx_name); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins     = r.result;
        auto input   = ins->inputs().front();
        auto weights = ins->inputs().back();

        auto w_arg = weights->eval();

        // Match the output layout layout_convolution chose for this conv, so
        // the op is a drop-in replacement (no surrounding transpose changes).
        auto out_layout = find_permutation(ins->get_shape());

        // fp32 uses the FMA/DPP kernel with the host-transformed weight (full U, or
        // the S-store half selected below); fp16 uses the WMMA kernel with the T or
        // g weight store. full_transform is unused for fp32 (precision is derived
        // from the input type); false is just the required ctor argument.
        if(input->get_shape().type() == shape::float_type)
        {
            // Pick the weight encoding: S-store (v-half g*G^T [3,4,K,C], 25% less
            // weight DRAM+loads) on the weight-load-significant shapes, else the
            // full U [4,4,K,C]. The JIT routes to the S path by the weight's first
            // dim (3 vs 4). MIGRAPHX_WINOGRAD_FP32_SSTORE forces S on.
            // NHWC uses the full U laid out v-innermost so the weight load coalesces
            // (S-store stays NCHW-only).
            const auto& x_lens = input->get_shape().lens();   // [N, C, H, W]
            const auto& w_lens = weights->get_shape().lens(); // [K, C, 3, 3]
            const bool nhwc    = input->get_shape().strides()[1] == 1;
            const bool sstore =
                gfx_name == "gfx1151"
                    ? winograd_f23_use_sstore_gfx1151(w_lens[1], w_lens[0], x_lens[2], x_lens[3])
                    : winograd_f23_use_sstore(w_lens[1], w_lens[0], x_lens[2], x_lens[3]);
            const bool use_s = not nhwc and (enabled(MIGRAPHX_WINOGRAD_FP32_SSTORE{}) or sstore);
            // v-innermost weight coalesces the NHWC weight load, relieving the
            // input/weight cache thrash -- but its strided (b32) channel load adds
            // issue overhead that regresses shapes where the weight is small and
            // cached (low out_c) or the input dominates (channel-reducing). Gate to
            // where the weight is substantial and not channel-reducing.
            const auto out_c  = w_lens[0];
            const auto in_c   = w_lens[1];
            const bool vinner = nhwc and out_c >= 128 and in_c <= out_c;
            auto u_lit        = use_s ? compute_winograd_weights_f23_fp32_sstore(w_arg)
                                      : compute_winograd_weights_f23_fp32(w_arg, vinner);
            m.replace_instruction(
                ins, winograd_conv{false, out_layout}, input, m.add_literal(u_lit));
            return;
        }

        auto w_lens   = weights->get_shape().lens(); // [K, C, 3, 3]
        auto x_lens   = input->get_shape().lens();   // [N, C, H, W]
        const bool ft = winograd_f23_full_transform(w_lens[1], w_lens[0], x_lens[2], x_lens[3]);
        auto u_lit    = compute_winograd_weights_f23(w_arg, ft);
        auto u_ins    = m.add_literal(u_lit);

        m.replace_instruction(ins, winograd_conv{ft, out_layout}, input, u_ins);
    }
};

void find_direct_convolutions(module_pass_manager& mpm, const context& ctx, direct_conv_mode mode)
{
    const auto& device = ctx.get_current_device();
    // Wave32 devices report workgroup processors, which are two compute units each
    const auto compute_units = device.get_cu_count() * 64 / device.get_wavefront_size();
    match::find_matches(
        mpm.get_module(),
        find_direct_convolution{.max_lds_bytes = device.get_max_shared_memory_per_block(),
                                .mode          = mode,
                                .gfx_name      = device.get_gfx_name(),
                                .compute_units = std::max<std::size_t>(compute_units, 1)});
}

// FP32 3x3 stride-2 padding-1 convolution as a direct convolution (kernels/conv3x3s2.hpp).
// Inputs are the NCHW activation and the transposed, zero-padded weight [C, 9, KPAD].
struct conv3x3s2
{
    std::size_t out_channels = 0;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.out_channels, "out_channels"));
    }

    std::string name() const { return "gpu::conv3x3s2"; }

    shape compute_shape(std::vector<shape> inputs) const
    {
        check_shapes{inputs, *this}.has(2);
        const auto& x_lens = inputs.front().lens();
        return {inputs.front().type(), {x_lens[0], out_channels, x_lens[2] / 2, x_lens[3] / 2}};
    }
};
MIGRAPHX_REGISTER_OP(conv3x3s2);

// [K, C, 3, 3] -> [C, 9, KPAD] with tap = r*3 + s: the kernel reads the TK weights of one
// (channel, tap) as one contiguous block, the same for every lane. KPAD rounds K up to 16 so
// every TK (8 or 16) divides it; the extra channels are 0 and are never stored.
literal compute_conv3x3s2_weights(const argument& w_arg)
{
    const auto& lens        = w_arg.get_shape().lens(); // [K, C, 3, 3]
    const std::size_t out_c = lens[0];
    const std::size_t in_c  = lens[1];
    const std::size_t kpad  = (out_c + 15) / 16 * 16;
    std::vector<float> wt(in_c * 9 * kpad, 0.0f);
    w_arg.visit([&](auto w) {
        for(std::size_t k = 0; k < out_c; ++k)
            for(std::size_t c = 0; c < in_c; ++c)
                for(std::size_t t = 0; t < 9; ++t)
                    wt[(c * 9 + t) * kpad + k] = static_cast<float>(w[(k * in_c + c) * 9 + t]);
    });
    return literal{shape{shape::float_type, {in_c, 9, kpad}}, wt};
}

// Measured on the YOLO26n stride-2 shapes (640x480 down to 40x30 input) against rocmlirTriton:
// 1.4-3.7x faster from 16 input channels up, slower with 3, so few-channel inputs stay on
// rocmlirTriton.
MIGRAPHX_PRED_MATCHER(conv_3x3s2_fp32, instruction_ref ins)
{
    if(ins->name() != "convolution")
        return false;
    auto v = ins->get_operator().to_value();
    // Other padding modes place the padding differently from the kernel's fixed leading 1
    if(v.at("group").to<std::size_t>() != 1 or v.at("padding_mode").to<int>() != 0)
        return false;
    auto all_equal = [&](const char* key, std::size_t x) {
        return all_of(v.at(key), [&](const value& e) { return e.to<std::size_t>() == x; });
    };
    if(not all_equal("stride", 2) or not all_equal("dilation", 1) or not all_equal("padding", 1))
        return false;
    const auto& x_s = ins->inputs().front()->get_shape();
    const auto& w_s = ins->inputs().back()->get_shape();
    if(x_s.dynamic() or w_s.dynamic() or x_s.type() != shape::float_type)
        return false;
    if(x_s.lens().size() != 4 or w_s.lens().size() != 4 or w_s.lens()[2] != 3 or w_s.lens()[3] != 3)
        return false;
    const auto& xl = x_s.lens();
    const auto& xs = x_s.strides();
    if(xl[1] < 8 or xl[2] % 2 != 0 or xl[3] % 2 != 0)
        return false;
    // The kernel addresses the input with 32-bit signed byte offsets
    if(x_s.bytes() > std::numeric_limits<int32_t>::max())
        return false;
    if(xs[3] != 1 or xs[2] != xl[3] or not ins->get_shape().standard())
        return false;
    if(not ins->inputs().back()->can_eval())
        return false;
    return not enabled(MIGRAPHX_DISABLE_CONV3X3S2{});
}

struct find_conv3x3s2
{
    auto matcher() const { return conv_3x3s2_fp32(); }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins     = r.result;
        auto weights = ins->inputs().back();
        auto wt      = m.add_literal(compute_conv3x3s2_weights(weights->eval()));
        m.replace_instruction(
            ins, conv3x3s2{weights->get_shape().lens()[0]}, ins->inputs().front(), wt);
    }
};

void inline_group_sub_module(module_pass_manager& mpm)
{
    auto& m = mpm.get_module();
    for(auto ins : iterator_for(m))
    {
        if(ins->name() != "group")
            continue;

        const auto& mod_inputs = ins->module_inputs();
        auto inline_mod        = m.insert_inline(ins, *mod_inputs.at(0), ins->inputs());
        m.replace_instruction(ins, inline_mod.at(0));
    }
}

} // namespace

void prefuse_ops::apply(module_pass_manager& mpm) const
{
    const auto& device_name = ctx == nullptr ? "" : ctx->get_current_device().get_gfx_name();
    const bool is_navi = starts_with(device_name, "gfx11") or starts_with(device_name, "gfx12");
    // The F(2,3) winograd kernel uses gfx12 wave32 WMMA + the gfx12 buffer SRD
    // format, so it is gfx12-only. On gfx12 it is enabled by default and the
    // matcher's perf heuristic decides per-shape; MIGRAPHX_ENABLE_WINOGRAD
    // forces it on for every eligible shape (heuristic bypass). Running here
    // (after layout_convolution) means winograd inherits the layout that pass
    // chose and replaces the convolution in place via its layout-matching
    // compute_shape.
    const bool supports_winograd = device_name == "gfx1151" or starts_with(device_name, "gfx12");
    match::find_matches(mpm, find_gemm_softmax_gemm{enable_attention});
    // On gfx9 the depthwise convolutions would otherwise run on MLIR, which is several times slower
    // for channels-last
    const bool supports_channelwise = is_navi or starts_with(device_name, "gfx9");
    if(supports_channelwise)
        match::find_matches(
            mpm.get_module(),
            find_channelwise_convolution{
                .max_lds_bytes = ctx->get_current_device().get_max_shared_memory_per_block()});
    // The direct kernel's heuristics are measured on gfx12 and gfx94x; other devices run it
    // only when forced on. A forced kernel takes every convolution it supports ahead of
    // winograd. Otherwise only the convolutions it reads from global memory go ahead of
    // winograd, which it beats there; winograd then keeps the 3x3 convolutions its heuristic
    // picks, which the staged kernel only ties.
    const bool direct_conv_enabled = ctx != nullptr and not disable_direct_conv and
                                     (enable_direct_conv or starts_with(device_name, "gfx12") or
                                      starts_with(device_name, "gfx94"));
    if(direct_conv_enabled)
        find_direct_convolutions(mpm,
                                 *ctx,
                                 enable_direct_conv ? direct_conv_mode::forced
                                                    : direct_conv_mode::direct_input);
    if(supports_winograd)
    {
        match::find_matches(mpm.get_module(), find_winograd_f23{.gfx_name = device_name});
        match::find_matches(mpm.get_module(), find_conv3x3s2{});
        mpm.run_pass(dead_code_elimination{});
    }
    if(direct_conv_enabled and not enable_direct_conv)
        find_direct_convolutions(mpm, *ctx, direct_conv_mode::heuristic);
    if(enabled(MIGRAPHX_DISABLE_MLIR{}))
    {
        inline_group_sub_module(mpm);
        mpm.run_pass(dead_code_elimination{});
    }
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
