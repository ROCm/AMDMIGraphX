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
#include <migraphx/adjust_allocation.hpp>
#include <migraphx/auto_contiguous.hpp>
#include <migraphx/check_context.hpp>
#include <migraphx/convert_to_json.hpp>
#include <migraphx/compile_modes.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/eliminate_allocation.hpp>
#include <migraphx/eliminate_concat.hpp>
#include <migraphx/eliminate_contiguous.hpp>
#include <migraphx/eliminate_identity.hpp>
#include <migraphx/eliminate_pad.hpp>
#include <migraphx/fp8_ocp_to_fnuz.hpp>
#include <migraphx/fp8_types.hpp>
#include <migraphx/fuse_attention.hpp>
#include <migraphx/fuse_concat.hpp>
#include <migraphx/fuse_horizontal.hpp>
#include <migraphx/fuse_pointwise_reduce.hpp>
#include <migraphx/fuse_topk.hpp>
#include <migraphx/inline_module.hpp>
#include <migraphx/insert_pad.hpp>
#include <migraphx/json.hpp>
#include <migraphx/layout_convolution.hpp>
#include <migraphx/memory_coloring.hpp>
#include <migraphx/normalize_ops.hpp>
#include <migraphx/optimize_module.hpp>
#include <migraphx/output_iterator.hpp>
#include <migraphx/preallocate_param.hpp>
#include <migraphx/promote_literals.hpp>
#include <migraphx/promote_storage_type.hpp>
#include <migraphx/propagate_precision.hpp>
#include <migraphx/reflect.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/replace_allocate.hpp>
#include <migraphx/rewrite_convolution.hpp>
#include <migraphx/rewrite_dot.hpp>
#include <migraphx/rewrite_gelu.hpp>
#include <migraphx/rewrite_low_precision.hpp>
#include <migraphx/rewrite_pooling.hpp>
#include <migraphx/rewrite_reduce.hpp>
#include <migraphx/rewrite_resize.hpp>
#include <migraphx/rewrite_quantization.hpp>
#include <migraphx/rewrite_topk.hpp>
#include <migraphx/schedule.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/simplify_dyn_ops.hpp>
#include <migraphx/simplify_qdq.hpp>
#include <migraphx/simplify_reshapes.hpp>
#include <migraphx/simplify_symbolic_dimensions.hpp>
#include <migraphx/split_reduce.hpp>
#include <migraphx/split_single_dyn_dim.hpp>
#include <migraphx/split_sym_dim.hpp>
#include <migraphx/gpu/allocation_model.hpp>
#include <migraphx/gpu/binary_cache.hpp>
#include <migraphx/gpu/compile_hipblaslt.hpp>
#include <migraphx/gpu/compile_miopen.hpp>
#include <migraphx/gpu/compile_ops.hpp>
#include <migraphx/gpu/concat_gpu_opt.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <migraphx/gpu/eliminate_data_type_for_gpu.hpp>
#include <migraphx/gpu/eliminate_device_copy.hpp>
#include <migraphx/gpu/fuse_ck.hpp>
#include <migraphx/gpu/fuse_concat_past_present.hpp>
#include <migraphx/gpu/fuse_mlir.hpp>
#include <migraphx/gpu/fuse_ops.hpp>
#include <migraphx/gpu/hipgraphify.hpp>
#include <migraphx/gpu/prefuse_ops.hpp>
#include <migraphx/gpu/check_external_libraries.hpp>
#include <migraphx/gpu/check_recompiled_memory.hpp>
#include <migraphx/gpu/eliminate_recompile_anchors.hpp>
#include <migraphx/gpu/restore_recipes.hpp>
#include <migraphx/gpu/record_compiled_for.hpp>
#include <migraphx/gpu/lower_device_ops.hpp>
#include <migraphx/gpu/lower_reshape.hpp>
#include <migraphx/gpu/lowering.hpp>
#include <migraphx/gpu/schedule_model.hpp>
#include <migraphx/gpu/sync_device.hpp>
#include <migraphx/gpu/hoist_load_scalar.hpp>
#include <migraphx/gpu/target.hpp>
#include <migraphx/gpu/write_literals.hpp>
#include <migraphx/gpu/fuse_mlss.hpp>
#include <migraphx/ranges.hpp>
#include <array>
#include <limits>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_DISABLE_SCHEDULE_PASS)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_DISABLE_KV_FLASH_DECODING)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_KV_FLASH_DECODING_MIN_PAST)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_KV_FLASH_DECODING_MIN_KV_WIDTH)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_GPU_OPTIONS)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_ENABLE_REWRITE_DOT)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_REWRITE_LRN)
#ifndef _WIN32
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_ENABLE_CK)
#endif
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_SET_GEMM_PROVIDER)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_ENABLE_FULL_DYNAMIC)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_GPU_DUMP_BENCHMARK_MXR)

namespace {
// Backend options recognized by the GPU target, supplied via
// compile_options::backend_options.
struct backend_options
{
    std::vector<std::string> mlss_use_specific_ops = {};
    /// Where compiled kernels are cached between runs. Defaults to ``MIGRAPHX_BINARY_CACHE``.
    std::string binary_cache = binary_cache_settings{}.path;
    /// A kernel cache searched after ``binary_cache`` and never written, such as one shipped
    /// with an application.
    std::string read_only_binary_cache = {};
    /// Compile even when a kernel could be reused, and fail if the two disagree.
    bool binary_cache_verify = false;
    // Enable the hipgraphify pass (wrap capturable runs in hip::graph ops).
    bool hip_graph = false;
    // List of ops to force onto MLIR, e.g. ["convolution", "dot", "!attention"]; a '!' or '~'
    // prefix forces the op off. Same format as MIGRAPHX_MLIR_USE_SPECIFIC_OPS, which takes
    // priority over this. Attention fusion is enabled by default on every device: an
    // "attention" entry additionally fuses every attention block, bypassing the attn_*
    // profitability gate below, and "!attention" disables the fusion.
    std::vector<std::string> mlir_use_specific_ops = {};
    // Widest attention head dim fuse_attention will fuse when the kv length is past
    // attn_wide_head_kv_len; wider attention blocks run as separate gemm and softmax
    // kernels. 0 picks the device default: 512 on wave64 devices, 256 on wave32.
    std::size_t attn_max_head_dim = 0;
    // Fewest total q rows (batch * heads * seq) fuse_attention will fuse; blocks with
    // less parallelism run as separate kernels, and the pass scales the requirement
    // down for head dims under 128. 0 picks the device default of 24 rows per CU.
    std::size_t attn_min_q_rows = 0;
    // Longest kv length where head dims past attn_max_head_dim still fuse. 0 picks the
    // device default: 1024 on wave64 devices, no exception on wave32.
    std::size_t attn_wide_head_kv_len = 0;
    // Let MLIR GEMMs and convolutions accumulate in 16 bits, trading accuracy for speed.
    // rocMLIR honours it only where the hardware supports it (currently gfx1250).
    bool mlir_float16_accumulation = false;
    // Problem caches that new tuning solutions are saved back to.
    std::vector<std::string> problem_cache_files = {};
    // System-level problem caches, searched after the writable ones and never written.
    std::vector<std::string> read_only_problem_cache_files = {};
    // Layout used for convolutions, by name: channels_first, channels_last, or channels_auto.
    layout_convolution::layout_order convolution_layout = layout_convolution::channels_auto;
    // Rewrite skinny dots (M <= 2) as mul + reduce_sum so they fuse with pointwise ops.
    bool enable_skinny_dot   = false;
    bool standardize_outputs = false;
    // Keep range-based dynamic shapes for runtime compilation instead of specializing ranges.
    bool disable_range_based_splitting = false;
    // When true, kernels compile in-process, not in migraphx-hiprtc-driver.
    // Not honoured by binary_cache's compiler-version probe, which still spawns the driver.
    bool hiprtc_disable_processes = false;
    // Fuse the concat_past_present kv-cache append into its producer kernel.
    bool eliminate_concat_past_present = true;
    // Use the direct convolution kernel for every convolution it supports on any device,
    // bypassing its profitability heuristic.
    bool enable_direct_conv = false;
    // Never use the direct convolution kernel.
    bool disable_direct_conv = false;
    // Size cap, as a percentage of the GPU memory shortfall, up to which literals are staged
    // through scratch largest-first (fewest copies) rather than smallest-first (lowest peak).
    std::size_t literal_staging_peak_percent = 5;
    // Percentage (0 to 100) of the combined L1/LDS storage to use as LDS on devices with a
    // configurable split, or -1 to keep the driver's default split (also the default when the
    // device has no such split). The kernel is compiled against the LDS budget at this carveout
    // and launched with the same value. Forwarded unconditionally; rocMLIR is responsible for
    // accepting, ignoring, or rejecting it based on actual device support.
    int lds_carveout = -1;
    // Cluster size requested from rocMLIR for MLIR kernels: 0 leaves the cluster sizes to
    // rocMLIR's tuning space, 1 (the default) asks for unclustered candidates only, and 2, 4, 8
    // or 16 asks it to also offer candidates with up to that many workgroups per cluster.
    // rocMLIR builds the candidates and caps the size by what the device supports.
    int mlir_num_ctas = 1;
    // Warp-specialization request for MLIR kernels: off (the default), tune (rocMLIR adds a
    // warp-specialized copy of each eligible candidate, so the benchmark decides) or force
    // (rocMLIR replaces each eligible candidate by its copy).
    gpu::warp_specialize_mode mlir_warp_specialize = gpu::warp_specialize_mode::off;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.mlss_use_specific_ops, "mlss_use_specific_ops"),
                    f(self.binary_cache, "binary_cache"),
                    f(self.read_only_binary_cache, "read_only_binary_cache"),
                    f(self.binary_cache_verify, "binary_cache_verify"),
                    f(self.mlir_use_specific_ops, "mlir_use_specific_ops"),
                    f(self.attn_max_head_dim, "attn_max_head_dim"),
                    f(self.attn_min_q_rows, "attn_min_q_rows"),
                    f(self.attn_wide_head_kv_len, "attn_wide_head_kv_len"),
                    f(self.mlir_float16_accumulation, "mlir_float16_accumulation"),
                    f(self.hip_graph, "hip_graph"),
                    f(self.convolution_layout, "convolution_layout"),
                    f(self.enable_skinny_dot, "enable_skinny_dot"),
                    f(self.standardize_outputs, "standardize_outputs"),
                    f(self.disable_range_based_splitting, "disable_range_based_splitting"),
                    f(self.hiprtc_disable_processes, "hiprtc_disable_processes"),
                    f(self.eliminate_concat_past_present, "eliminate_concat_past_present"),
                    f(self.enable_direct_conv, "enable_direct_conv"),
                    f(self.disable_direct_conv, "disable_direct_conv"),
                    f(self.literal_staging_peak_percent, "literal_staging_peak_percent"),
                    f(self.lds_carveout, "lds_carveout"),
                    f(self.mlir_num_ctas, "mlir_num_ctas"),
                    f(self.mlir_warp_specialize, "mlir_warp_specialize"),
                    f(self.problem_cache_files, "problem_cache_files"),
                    f(self.read_only_problem_cache_files, "read_only_problem_cache_files"));
    }
};

// The backend options passed to compile, with any key set by MIGRAPHX_GPU_OPTIONS (a json-like
// object such as "{convolution_layout:channels_last}") overriding it.
value backend_options_value(const compile_options& options)
{
    auto opts = options.backend_options;
    auto env  = string_value_of(MIGRAPHX_GPU_OPTIONS{});
    if(not env.empty())
    {
        auto v = from_json_string(convert_to_json(env));
        if(not v.is_object())
            MIGRAPHX_THROW("MIGRAPHX_GPU_OPTIONS must be a json object");
        for(const auto& opt : v)
            opts[opt.get_key()] = opt.without_key();
    }
    return opts;
}

// Wave64 devices (accvgprs double the per-lane register budget) fuse head dims up to 512
// unconditionally: measured on gfx942 they win 30-45% at kv lengths <= 1024 and lose at most
// ~1.5x at long kv, a bounded cost preferred over disabling a winning fusion. On wave32
// (gfx1201) head dims past 256 lose at every kv length.
std::size_t default_attn_max_head_dim(const context& ctx)
{
    return ctx.get_current_device().get_wavefront_size() == 64 ? 512 : 256;
}

// Head dims past attn_max_head_dim stay profitable while the kv loop is short: on gfx942
// the fused win at kv lengths <= 1024 (1.3-1.5x loss past 4096) held up to the widest
// measured d of 512, and is assumed to extend past the limit. No such window was measured
// on wave32 (gfx1201), where wide head dims lose at every kv length.
std::size_t default_attn_wide_head_kv_len(const context& ctx)
{
    return ctx.get_current_device().get_wavefront_size() == 64 ? 1024 : 0;
}

// A backend option set to 0 picks the device default
std::size_t option_or(std::size_t option, std::size_t device_default)
{
    return option == 0 ? device_default : option;
}

// merge the specific ops because rejection still wins over the requested ops
std::vector<std::string> force_mlir_ops_for_recompile(std::vector<std::string> use_specific_ops)
{
    static const std::vector<std::string> required = {
        "dot", "fused_dot", "convolution", "fused_convolution", "convolution_backwards", "fused"};
    use_specific_ops.insert(use_specific_ops.end(), required.begin(), required.end());
    return use_specific_ops;
}

// The fused kernel needs enough q rows to fill the device while the separate gemms also
// parallelize over the kv length: the measured crossover sits between 16 and 27 q rows per
// CU on both gfx942 and gfx1201. Wave32 devices report workgroup processors (two CUs each)
// rather than CUs, so normalize the count by the wavefront size.
std::size_t default_attn_min_q_rows(const context& ctx)
{
    const auto& device = ctx.get_current_device();
    return 24 * device.get_cu_count() * 64 / device.get_wavefront_size();
}

struct pipeline_factory
{
    migraphx::context* gctx_ptr = nullptr;
    compile_options options;
    backend_options backend_opts = {};
    /// The options to record with a recompilable program
    value recorded_options = {};

    migraphx::context* get_generic_context() const { return gctx_ptr; }

    // cppcheck-suppress CastIntegerToAddressAtReturn
    context* get_context() const { return any_cast<context>(gctx_ptr); }

    fuse_pointwise_reduce get_fuse_pointwise_reduce() const
    {
        const auto& device = get_context()->get_current_device();
        fuse_pointwise_reduce result;
        // A workgroup per reduction output fills the device once the batch
        // reaches the number of resident workgroups
        auto max_batch = device.get_max_workgroups();
        if(max_batch > 0)
            result.lower_max_batch = max_batch;
        // Fusing trailing operators into the small completion reduce of a
        // split needs enough outputs to stream the full-sized result: an
        // eighth of the resident workgroups, tuned on gfx1201
        result.min_fused_outputs = std::max<std::size_t>(result.lower_max_batch / 8, 1);
        // With a large batch the fused kernel re-reads each row from the
        // last-level cache, so a split is only needed once the resident
        // rows (sized for 2-byte types) no longer fit
        auto cache_elements = device.get_last_level_cache_size() / (2 * result.lower_max_batch);
        if(cache_elements > 0)
            result.upper_split_size = cache_elements;
        return result;
    }

    std::vector<pass> dynamic_shapes_pipeline() const
    {
        return {
            dead_code_elimination{},
            simplify_symbolic_dimensions{},
            dead_code_elimination{},
            split_sym_dim{},
            enable_pass(not backend_opts.disable_range_based_splitting and
                            disabled(MIGRAPHX_ENABLE_FULL_DYNAMIC{}),
                        split_single_dyn_dim{}),
            dead_code_elimination{},
            simplify_dyn_ops{},
            dead_code_elimination{},
        };
    }

    std::vector<pass> required_pipeline() const
    {
        return {
            normalize_ops{},
            dead_code_elimination{},
            eliminate_identity{},
            dead_code_elimination{},
            enable_pass(not gpu::gfx_has_fp8ocp_intrinsics(*get_context()) and
                            gpu::gfx_has_fp8fnuz_intrinsics(*get_context()),
                        fp8_ocp_to_fnuz{}),
            enable_pass(not gpu::gfx_has_fp8ocp_intrinsics(*get_context()) and
                            gpu::gfx_has_fp8fnuz_intrinsics(*get_context()),
                        dead_code_elimination{}),
            simplify_qdq{.use_mx_quant = gpu::gfx_has_mx_intrinsics(*get_context())},
            enable_pass(not mlir_enabled(), rewrite_quantization{}),
            dead_code_elimination{},
            eliminate_data_type_for_gpu{.disable_64bit = options.fast_math, .ctx = get_context()},
            rewrite_resize{.affine_only = true},
            dead_code_elimination{},
            simplify_reshapes{.enable_gather_rewrite = true},
            eliminate_identity{},
            eliminate_pad{},
            dead_code_elimination{},
            insert_pad{{"convolution"}},
            dead_code_elimination{},
            inline_module{},
            enable_pass(disabled(MIGRAPHX_ENABLE_FULL_DYNAMIC{}),
                        rewrite_pooling{.rewrite_lrn = (not MIGRAPHX_USE_MIOPEN or
                                                        enabled(MIGRAPHX_REWRITE_LRN{}) or
                                                        options.recompilable)}),
            dead_code_elimination{},
        };
    }

    std::vector<pass> optimize_rewrite_pipeline() const
    {
        auto gfx_name = get_context()->get_current_device().get_gfx_name();
        const bool missing_fp32_mma =
            starts_with(gfx_name, "gfx11") or starts_with(gfx_name, "gfx12");
        const bool bf16_missing_valu = not starts_with(gfx_name, "gfx125");
        // channels_auto weighs layout copies by bytes only where that rule was measured to
        // help (gfx1100/gfx1151, #5503). Elsewhere it counts copies: on gfx90a, weighing by
        // bytes picks NCHW for inception_v3 and loses 13-22% (ROCM-35992).
        const bool layout_copies_by_bytes =
            starts_with(gfx_name, "gfx11") or starts_with(gfx_name, "gfx12");
        return {
            rewrite_convolution{},
            dead_code_elimination{},
            rewrite_gelu{options.fast_math},
            optimize_module{},
            layout_convolution{.order                          = backend_opts.convolution_layout,
                               .output_channels_last_threshold = missing_fp32_mma ? 8u : 0u,
                               .output_channels_last_types     = {shape::float_type},
                               .weigh_copies_by_bytes          = layout_copies_by_bytes},
            dead_code_elimination{},
            enable_pass(disabled(MIGRAPHX_ENABLE_FULL_DYNAMIC{}), fuse_horizontal{}),
            dead_code_elimination{},
            prefuse_ops{.ctx                 = get_context(),
                        .enable_direct_conv  = backend_opts.enable_direct_conv,
                        .disable_direct_conv = backend_opts.disable_direct_conv},
            dead_code_elimination{},
            dead_code_elimination{},
            rewrite_reduce{.enable_skinny_dot = backend_opts.enable_skinny_dot,
                           .fast_math         = options.fast_math},
            rewrite_topk{},
            rewrite_low_precision{},
            enable_pass(enabled(MIGRAPHX_ENABLE_REWRITE_DOT{}), rewrite_dot{}),
            dead_code_elimination{},
            enable_pass(bf16_missing_valu, promote_storage_type{{shape::bf16_type}}),
            dead_code_elimination{},
            propagate_precision{},
            dead_code_elimination{},
            simplify_reshapes{.enable_op_shape_transform_op = true},
            dead_code_elimination{},
        };
    }

    // Past length from which kv-cache attention runs split (flash decoding), picked per
    // run by select_module_index. Caches no longer than this are never split. Measured on
    // Llama-2-7b (MI300X, caches 1024 to 32768, splits 4 to 32): split decoding was faster
    // at every cache and split from past length 1024 up (1.3% to 3.3% per token), and up
    // to 1.4% slower at past lengths of 256 and below.
    static constexpr std::size_t default_kv_flash_decoding_min_past = 1024;

    static std::size_t kv_flash_decoding_min_past()
    {
        if(enabled(MIGRAPHX_DISABLE_KV_FLASH_DECODING{}))
            return 0;
        return value_of(MIGRAPHX_KV_FLASH_DECODING_MIN_PAST{}, default_kv_flash_decoding_min_past);
    }

    // Smallest kv heads x head size that is split by default. Measured on MI300X with
    // the select at past length 1024: models at 1024 and above (Llama-2-7b at 4096;
    // Llama-3.1-8B, Qwen3-8B, Llama-3-8B at 1024) gained from past length 1024 and paid
    // at most 0.4 ms per step for the select. Llama-3.2-1B (512) and
    // DeepSeek-R1-Distill-Qwen-1.5B (256) lost 6-18% at past length 1024-3072 and, over
    // a whole generation, came out ahead only past about 5.5k tokens.
    static constexpr std::size_t default_kv_flash_decoding_min_kv_width = 1024;

    static std::size_t kv_flash_decoding_min_kv_width()
    {
        return value_of(MIGRAPHX_KV_FLASH_DECODING_MIN_KV_WIDTH{},
                        default_kv_flash_decoding_min_kv_width);
    }

    // Requesting "attention" (env var or mlir_use_specific_ops) fuses every attention block,
    // bypassing the profitability gate; otherwise the gate picks fused or separate per block.
    // fp8 dots are never fused into attention because rocMLIR does not support fp8 attention.
    fuse_attention make_fuse_attention() const
    {
        if(mlir_attention_requested(backend_opts.mlir_use_specific_ops))
            return {.attn_enabled               = true,
                    .attn_max_head_dim          = std::numeric_limits<std::size_t>::max(),
                    .attn_min_q_rows            = 1,
                    .unsupported_types          = fp8_types{}.get(),
                    .flash_decoding_enabled     = mlir_flash_decoding_enabled(),
                    .kv_flash_decoding_min_past     = kv_flash_decoding_min_past(),
                .kv_flash_decoding_min_kv_width = kv_flash_decoding_min_kv_width()};
        const auto& ctx = *get_context();
        return {.attn_enabled = mlir_attention_enabled(backend_opts.mlir_use_specific_ops),
                .attn_max_head_dim =
                    option_or(backend_opts.attn_max_head_dim, default_attn_max_head_dim(ctx)),
                .attn_min_q_rows =
                    option_or(backend_opts.attn_min_q_rows, default_attn_min_q_rows(ctx)),
                .attn_wide_head_kv_len      = option_or(backend_opts.attn_wide_head_kv_len,
                                                        default_attn_wide_head_kv_len(ctx)),
                .unsupported_types          = fp8_types{}.get(),
                .flash_decoding_enabled     = mlir_flash_decoding_enabled(),
                .kv_flash_decoding_min_past     = kv_flash_decoding_min_past(),
                .kv_flash_decoding_min_kv_width = kv_flash_decoding_min_kv_width()};
    }

    std::vector<pass> fusion_pipeline() const
    {
        return {
            enable_pass(options.compile_mode != compile_modes::eager and mlir_enabled(),
                        make_fuse_attention()),
            dead_code_elimination{},
            optimize_module{},
            fuse_mlss{.ctx = get_context(), .use_specific_ops = backend_opts.mlss_use_specific_ops},
            get_fuse_pointwise_reduce(),
            dead_code_elimination{},
#ifndef _WIN32
            enable_pass(enabled(MIGRAPHX_ENABLE_CK{}), fuse_ck{}),
#endif
            dead_code_elimination{},
            enable_pass(mlir_enabled(),
                        fuse_mlir{.ctx              = get_context(),
                                  .use_specific_ops = backend_opts.mlir_use_specific_ops}),
            dead_code_elimination{},
            fuse_topk{},
            dead_code_elimination{},
            fuse_concat{},
            dead_code_elimination{},
        };
    }

    std::vector<pass> backend_pipeline() const
    {
        std::size_t max_memory =
            get_context()->is_cross_compile() ? std::numeric_limits<std::size_t>::max() : 0;
        return {
            auto_contiguous{.standardize_outputs = backend_opts.standardize_outputs},
            dead_code_elimination{},
            lowering{get_context(), options.offload_copy},
            eliminate_device_copy{},
            eliminate_contiguous{"gpu::contiguous"},
            dead_code_elimination{},
            lower_reshape{},
            dead_code_elimination{},
            adjust_allocation{gpu_allocation_model{.use_hip_allocate = false}},
            dead_code_elimination{},
            eliminate_concat{concat_gpu_optimization{}},
            dead_code_elimination{},
#if MIGRAPHX_USE_MIOPEN
            compile_miopen{get_generic_context()},
            dead_code_elimination{},
#endif
            fuse_ops{get_context(), options.fast_math},
            dead_code_elimination{},
            enable_pass(backend_opts.eliminate_concat_past_present, fuse_concat_past_present{}),
            dead_code_elimination{},
#if MIGRAPHX_USE_HIPBLASLT
            compile_hipblaslt{get_generic_context()},
            dead_code_elimination{},
#endif
            replace_allocate{gpu_allocation_model{}, options.offload_copy},
            dead_code_elimination{},
            adjust_allocation{gpu_allocation_model{}},
            dead_code_elimination{},
            lower_device_ops{},
            enable_pass(options.recompilable, check_external_libraries{}),
            compile_ops{get_context(),
                        options.exhaustive_tune,
                        options.compile_mode == compile_modes::eager,
                        string_value_of(MIGRAPHX_GPU_DUMP_BENCHMARK_MXR{}),
                        options.recompilable},
            dead_code_elimination{},
            promote_literals{},
            dead_code_elimination{},
            write_literals{.max_memory           = max_memory,
                           .staging_peak_percent = backend_opts.literal_staging_peak_percent},
            enable_pass(backend_opts.hip_graph, hipgraphify{}),
            dead_code_elimination{},
            schedule{gpu::schedule_model{get_context()->get_current_device().nstreams()},
                     not enabled(MIGRAPHX_DISABLE_SCHEDULE_PASS{})},
            hoist_load_scalar{},
            memory_coloring{gpu_allocation_model{}},
            sync_device{},
            preallocate_param{"scratch", gpu_allocation_model{}},
            dead_code_elimination{},
            eliminate_allocation{"hip::allocate"},
            check_context<context>{},
            normalize_ops{},
            dead_code_elimination{},
            eliminate_identity{},
            enable_pass(options.recompilable, record_compiled_for{get_context(), recorded_options}),
        };
    }
};
} // namespace

static migraphx::context make_context(const target& t)
{
    if(t.is_cross_compile())
        return context(t.desc);
    return context(gpu::get_device_id());
}

// Configure the context for compiling with these options. The context predates the compile
// options, so the binary cache and problem caches they configure are installed here.
static void
setup_context(context& ctx, const compile_options& options, const backend_options& backend_opts)
{
    ctx.set_binary_cache(std::make_shared<binary_cache>(
        binary_cache_settings{.path           = backend_opts.binary_cache,
                              .verify         = backend_opts.binary_cache_verify,
                              .read_only_path = backend_opts.read_only_binary_cache}));
    ctx.set_exhaustive_tune_flag(options.exhaustive_tune);
    ctx.set_disable_processes(backend_opts.hiprtc_disable_processes);
    ctx.set_mlir_float16_accumulation(backend_opts.mlir_float16_accumulation);

    if(backend_opts.lds_carveout < -1 or backend_opts.lds_carveout > 100)
        MIGRAPHX_THROW("lds_carveout must be -1 (driver default) or a percentage between 0 and "
                       "100, got " +
                       std::to_string(backend_opts.lds_carveout));
    ctx.set_lds_carveout(backend_opts.lds_carveout);

    static const std::array<int, 6> valid_num_ctas = {0, 1, 2, 4, 8, 16};
    if(not contains(valid_num_ctas, backend_opts.mlir_num_ctas))
        MIGRAPHX_THROW("mlir_num_ctas must be 0, 1, 2, 4, 8, or 16, got " +
                       std::to_string(backend_opts.mlir_num_ctas));
    ctx.set_mlir_num_ctas(backend_opts.mlir_num_ctas);
    ctx.set_mlir_warp_specialize(backend_opts.mlir_warp_specialize);

    if(options.compile_mode == compile_modes::max)
        ctx.set_exhaustive_tune_flag(true);

    ctx.load_problem_caches(backend_opts.read_only_problem_cache_files,
                            backend_opts.problem_cache_files);
}

std::vector<pass> target::get_recompile_passes(migraphx::context& gctx,
                                               const compile_options& options) const
{
    auto& ctx = any_cast<context>(gctx);
    setup_context(ctx, options, from_value<backend_options>(backend_options_value(options)));
    // Dead code elimination is safe only while the anchors restore_recipes adds are in the
    // program: kernels that write into part of a buffer are not used by anything
    return {restore_recipes{&ctx, options.exhaustive_tune},
            dead_code_elimination{},
            compile_ops{.ctx             = &ctx,
                        .exhaustive_tune = options.exhaustive_tune,
                        .skip_benchmark  = options.compile_mode == compile_modes::eager,
                        .dump_mxr_dir    = string_value_of(MIGRAPHX_GPU_DUMP_BENCHMARK_MXR{}),
                        .recompilable    = true},
            dead_code_elimination{},
            eliminate_recompile_anchors{},
            check_recompiled_memory{},
            record_compiled_for{&ctx}};
}

std::vector<pass> target::get_passes(migraphx::context& gctx, const compile_options& options) const
{
    auto backend_v    = backend_options_value(options);
    auto backend_opts = from_value<backend_options>(backend_v);
    if(options.recompilable)
        backend_opts.mlir_use_specific_ops =
            force_mlir_ops_for_recompile(backend_opts.mlir_use_specific_ops);
    auto& ctx = any_cast<context>(gctx);
    setup_context(ctx, options, backend_opts);

    pipeline_factory p{&gctx, options, backend_opts};
    if(options.recompilable)
        p.recorded_options = compile_options_value(options, backend_v);

    std::vector<std::vector<pass>> pipelines;

    if(options.compile_mode == compile_modes::eager)
    {
        pipelines = {
            p.dynamic_shapes_pipeline(),
            p.required_pipeline(),
            {optimize_module{},
             dead_code_elimination{},
             rewrite_reduce{.enable_skinny_dot = backend_opts.enable_skinny_dot,
                            .fast_math         = options.fast_math},
             rewrite_topk{},
             dead_code_elimination{}},
            p.fusion_pipeline(),
            p.backend_pipeline(),
        };
    }
    else
    {
        pipelines = {
            p.dynamic_shapes_pipeline(),
            p.required_pipeline(),
            p.optimize_rewrite_pipeline(),
            p.fusion_pipeline(),
            p.backend_pipeline(),
        };
    }

    std::vector<pass> passes;
    std::copy(pipelines.begin(), pipelines.end(), join_back_inserter(passes));
    return passes;
}

std::string target::name() const { return "gpu"; }

migraphx::context target::get_context() const { return make_context(*this); }

argument target::copy_to(const argument& arg) const
{
    if(is_cross_compile())
        MIGRAPHX_THROW("Cannot copy data in cross-compilation mode");
    return gpu::to_gpu(arg);
}

argument target::copy_from(const argument& arg) const
{
    if(is_cross_compile())
        MIGRAPHX_THROW("Cannot copy data in cross-compilation mode");
    return gpu::from_gpu(arg);
}

argument target::allocate(const shape& s) const
{
    if(is_cross_compile())
        MIGRAPHX_THROW("Cannot allocate GPU memory in cross-compilation mode");
    return gpu::allocate_gpu(s);
}

MIGRAPHX_REGISTER_TARGET(target);

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
