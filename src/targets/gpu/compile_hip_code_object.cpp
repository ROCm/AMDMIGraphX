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
#include <migraphx/gpu/compile_hip_code_object.hpp>
#include <migraphx/gpu/compile_hip.hpp>
#include <migraphx/gpu/code_object_op.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <migraphx/bit.hpp>
#include <migraphx/context.hpp>
#include <migraphx/env.hpp>
#include <migraphx_kernels.hpp>
#include <migraphx/stringutils.hpp>
#include <algorithm>
#include <cassert>
#include <sstream>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_GPU_DISABLE_NONTEMPORAL_LOADS);

std::string generate_make_shape(const shape& s)
{
    return "make_shape(" + generate_index_ints(s.lens()) + ", " + generate_index_ints(s.strides()) +
           ")";
}

static const char* const make_tensor_template = R"__migraphx__(
template<>
struct make_tensor<${n}>
{
    static __device__ auto apply(void* __restrict__ p)
    {
        return make_tensor_view(reinterpret_cast<${type}* __restrict__>(p), make_shape(${lens}, ${strides}));
    }
};
)__migraphx__";

static std::string generate_make_tensor(std::size_t n, const shape& s, const std::string& type)
{
    return interpolate_string(make_tensor_template,
                              {{"n", std::to_string(n)},
                               {"type", type},
                               {"lens", generate_index_ints(s.lens())},
                               {"strides", generate_index_ints(s.strides())}});
}

static std::string generate_args_hpp(const std::vector<shape>& inputs,
                                     const std::map<std::size_t, std::string>& type_overrides)
{
    assert(std::all_of(type_overrides.begin(), type_overrides.end(), [&](const auto& p) {
        return p.first < inputs.size();
    }));
    std::string inner;
    for(std::size_t i = 0; i < inputs.size(); i++)
    {
        auto it   = type_overrides.find(i);
        auto type = it == type_overrides.end() ? shape::cpp_type(inputs[i].type()) : it->second;
        inner += generate_make_tensor(i, inputs[i], type);
    }
    const std::string args_hpp = R"__migraphx__(
#ifndef MIGRAPHX_GUARD_AUTO_ARGS_HPP
#define MIGRAPHX_GUARD_AUTO_ARGS_HPP

#include <migraphx/kernels/args.hpp>
#include <migraphx/kernels/tensor_view.hpp>
#include <migraphx/kernels/types.hpp>

namespace migraphx {

__content__

} // namespace migraphx
#endif
)__migraphx__";
    return replace_string(args_hpp, "__content__", inner);
}

static std::vector<std::string> get_compiler_warnings()
{
    std::vector<std::string> warnings = {
        "-Weverything",
        "-Wno-c++98-compat",
        "-Wno-c++98-compat-pedantic",
        "-Wno-conversion",
        "-Wno-double-promotion",
        "-Wno-exit-time-destructors",
        "-Wno-extra-semi",
        "-Wno-extra-semi-stmt",
        "-Wno-float-conversion",
        "-Wno-gnu-anonymous-struct",
        "-Wno-gnu-zero-variadic-macro-arguments",
        "-Wno-missing-prototypes",
        "-Wno-nested-anon-types",
        "-Wno-padded",
        "-Wno-shorten-64-to-32",
        "-Wno-sign-conversion",
        "-Wno-sign-compare",
        "-Wno-unused-command-line-argument",
        "-Wno-weak-vtables",
        "-Wno-c99-extensions",
    };

    if(hip_has_flags({"-Werror", "-Wlifetime-safety-intra-tu-suggestions"}))
        warnings.push_back("-Wno-lifetime-safety-intra-tu-suggestions");

    if(hip_has_flags({"-Werror", "-Wlifetime-safety-cross-tu-suggestions"}))
        warnings.push_back("-Wno-lifetime-safety-cross-tu-suggestions");

    if(hip_has_flags({"-Werror", "-Wlifetime-safety-experimental-field-origin-escape"}))
        warnings.push_back("-Wno-lifetime-safety-experimental-field-origin-escape");

    if(hip_has_flags({"-Werror", "-Wunsafe-buffer-usage"}))
        warnings.push_back("-Wno-unsafe-buffer-usage");

    if(hip_has_flags({"-Werror", "-Wnrvo"}))
        warnings.push_back("-Wno-nrvo");

    return warnings;
}

const static std::vector<std::string>& compiler_warnings()
{
    static std::vector<std::string> warnings = get_compiler_warnings();
    return warnings;
}

void hip_compile_options::set_launch_params(
    const value& v,
    const std::function<std::size_t(std::size_t local)>& compute_global,
    std::size_t default_local)
{
    local = v.get("local", default_local);
    if(v.contains("global"))
        global = v.at("global").to<std::size_t>();
    else
        global = compute_global(local);
}

static bool hip_accept_non_uniform_wg()
{
    static bool non_uniform_wg = hip_has_flags({"-fno-offload-uniform-block"});
    return non_uniform_wg;
}

static bool hip_workaround_broken_deduction_guide()
{
    static const char* const test = R"__migraphx__(
template<class T>
struct S
{
    T x;
};

template<class T>
S(T) -> S<T>;

__attribute__((device)) auto f()
{
    return S{1};
}


)__migraphx__";

    static bool can_compile = hip_can_compile(test, {"-std=c++17"});
    return not can_compile;
}

std::function<std::size_t(std::size_t local)>
compute_global_for(const context& ctx, std::size_t n, std::size_t over)
{
    assert(over > 0);
    std::size_t max_global = ctx.get_current_device().get_cu_count() *
                             ctx.get_current_device().get_max_workitems_per_cu();
    return [n, over, max_global](std::size_t local) {
        std::size_t num_elements = n;
        if(not hip_accept_non_uniform_wg())
        {
            num_elements = (1 + (n - 1) / local) * local;
        }
        std::size_t groups     = 1 + (num_elements - 1) / local;
        std::size_t max_blocks = max_global / local;
        std::size_t nglobal    = std::min(max_blocks * over, groups) * local;
        return std::min(nglobal, num_elements);
    };
}

// `n`: The amount of parallel work within a block.
// `max_block_size`: Upper limit on block size.
std::size_t compute_block_size(const context& ctx, std::size_t n, std::size_t max_block_size)
{
    const std::size_t min_block_size = ctx.get_current_device().get_wavefront_size();
    auto block_size                  = (((n - 1) / min_block_size + 1)) * min_block_size;
    return std::min(std::max(min_block_size, block_size), max_block_size);
}

// The pairs the topk kernel merges through lds
constexpr std::size_t topk_lds_pairs = 8192;

std::size_t compute_topk_block_size(const context& ctx, std::size_t k, std::size_t n)
{
    assert(k > 0);
    auto max_wavefronts = std::max<std::size_t>(1, topk_lds_pairs / k);
    auto max_block_size =
        std::min<std::size_t>(max_wavefronts * ctx.get_current_device().get_wavefront_size(), 1024);
    return compute_block_size(ctx, n, max_block_size);
}

bool topk_fits_kernel(const context& ctx, std::size_t k, std::size_t n)
{
    // The kernel selects as many elements as the output has, at most n
    if(bit_ceil(std::uint64_t{std::min(k, n)}) > topk_lds_pairs)
        return false;
    // Each lane reads fewer than 256 elements of a row (max_stride_iterations in index.hpp)
    auto block_size = compute_topk_block_size(ctx, k, n / 4);
    return (n + block_size - 1) / block_size < 256;
}

// Append the parameters derived from the options and the device rather than set by the caller.
// Shared with hip_compile_key so the key sees the same final parameter list clang does.
static void add_derived_params(const context& ctx, hip_compile_options& options)
{
    assert(options.global > 0);
    assert(options.local > 0);
    if(options.global % options.local != 0 and hip_accept_non_uniform_wg())
        options.emplace_param("-fno-offload-uniform-block");
    else
        assert(options.global % options.local == 0);
    if(hip_workaround_broken_deduction_guide())
        options.emplace_param("-DMIGRAPHX_WORKAROUND_BROKEN_DEDUCTION_GUIDE");
    if(enabled(MIGRAPHX_GPU_DISABLE_NONTEMPORAL_LOADS{}))
        options.emplace_param("-DMIGRAPHX_NONTEMPORAL_LOADS=0");

    options.emplace_param("-DMIGRAPHX_NGLOBAL=" + std::to_string(options.global));
    options.emplace_param("-DMIGRAPHX_NLOCAL=" + std::to_string(options.local));
    options.emplace_param("-DMIGRAPHX_WAVEFRONTSIZE=" +
                          std::to_string(ctx.get_current_device().get_wavefront_size()));
    const auto& warnings = compiler_warnings();
    options.params.insert(options.params.end(), warnings.begin(), warnings.end());
    options.emplace_param("-ftemplate-backtrace-limit=0");
    options.emplace_param("-Werror");
}

std::vector<char>
compile_hip_raw(context& ctx, const std::string& content, hip_compile_options options)
{
    assert(options.global > 0);
    assert(options.local > 0);
    std::vector<src_file> srcs = options.additional_src_files;
    static auto kernels{::migraphx_kernels()};
    std::transform(
        kernels.begin(),
        kernels.end(),
        std::back_inserter(srcs),
        [](const std::pair<std::string_view, std::string_view>& elem) { return src_file{elem}; });
    srcs.emplace_back(options.src_name, content);

    add_derived_params(ctx, options);
    auto cos = compile_hip_src(srcs,
                               options.params,
                               ctx.get_current_device().get_device_name(),
                               ctx.get_disable_processes());
    if(cos.size() != 1)
        MIGRAPHX_THROW("No code object");
    return cos.front();
}

/// Shared between the compile and hip_compile_key so the key cannot drift from what is compiled.
static std::string make_args_hpp(const hip_compile_options& options)
{
    assert(not options.inputs.empty());
    assert(options.inputs.size() == options.virtual_inputs.size() or
           options.virtual_inputs.empty());
    return generate_args_hpp(options.virtual_inputs.empty() ? options.inputs
                                                            : options.virtual_inputs,
                             options.type_overrides);
}

std::string hip_compile_key(const context& ctx, const hip_src& src)
{
    auto options = src.options;
    add_derived_params(ctx, options);
    options.params =
        compile_hip_options(options.params, ctx.get_current_device().get_device_name());

    std::stringstream ss;
    ss << "arch=" << ctx.get_current_device().get_device_name() << "\n";
    ss << "kernel=" << options.kernel_name << "\n";
    ss << "global=" << options.global << "\n";
    ss << "local=" << options.local << "\n";
    ss << "output_arg=" << options.output_arg << "\n";
    ss << "annotations=" << options.annotations << "\n";
    // One param per line so the key keeps the boundaries the compiler command line has.
    for(const auto& p : options.params)
        ss << "param=" << p << "\n";
    // The shapes are recorded because they become fields of the code object, not because they
    // are part of the source; the source sees them through the generated tensor views below.
    for(const auto& s : options.inputs)
        ss << "input=" << s << "\n";
    ss << "output=" << options.output << "\n";
    // The sources are length-prefixed so two compiles cannot serialize to the same key by their
    // contents running together.
    for(const auto& f : options.additional_src_files)
        ss << "src=" << f.path << ":" << f.content.size() << "\n" << f.content << "\n";
    auto args_hpp = make_args_hpp(options);
    ss << "args.hpp:" << args_hpp.size() << "\n" << args_hpp;
    ss << options.src_name << ":" << src.content.size() << "\n" << src.content;
    return ss.str();
}

operation
compile_hip_code_object(context& ctx, const std::string& content, hip_compile_options options)
{
    // src_file views the string, so args_hpp must outlive the compile below.
    auto args_hpp = make_args_hpp(options);
    options.additional_src_files.emplace_back("args.hpp", args_hpp);

    // Named-field construction, not positional aggregate-init: code_object_op has several fields
    // after output_arg (lds_carveout, cluster_size, ...) that this generic HIP
    // compile path does not set, and positional init is fragile against field reordering (it
    // previously relied on options.annotations landing exactly in code_object_op's own
    // now-reordered annotations slot).
    code_object_op op;
    op.code_object     = value::binary{compile_hip_raw(ctx, content, options)};
    op.symbol_name     = options.kernel_name;
    op.global          = options.global;
    op.local           = options.local;
    op.expected_inputs = options.inputs;
    op.output          = options.output;
    op.output_arg      = options.output_arg;
    op.annotations     = options.annotations;
    return op;
}

operation compile_hip_code_object(context& ctx, hip_src src)
{
    return compile_hip_code_object(ctx, src.content, std::move(src.options));
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
