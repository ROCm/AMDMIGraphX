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
#include <migraphx/gpu/code_object_op.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/pack_args.hpp>
#include <migraphx/register_op.hpp>
#include <migraphx/pmr/vector.hpp>
#include <algorithm>
#include <cstring>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_REGISTER_OP(code_object_op);

shape code_object_op::compute_shape(std::vector<shape> inputs) const
{
    std::transform(inputs.begin(), inputs.end(), inputs.begin(), [](const shape& s) {
        return s.normalize_standard();
    });
    auto einputs = expected_inputs;
    std::transform(einputs.begin(), einputs.end(), einputs.begin(), [](const shape& s) {
        return s.normalize_standard();
    });
    if(not migraphx::equal(
           flatten_tuple_shapes(einputs), flatten_tuple_shapes(inputs), &shape::is_compatible))
        MIGRAPHX_THROW("Input shapes have changed: [" + to_string_range(einputs) + "] -> [" +
                       to_string_range(inputs) + "]");
    auto output_buffer_shape = inputs.at(get_output_arg(inputs.size()));
    if(not shape::is_compatible(output_buffer_shape, output))
        MIGRAPHX_THROW("Output buffer [" + to_string(output_buffer_shape) +
                       "] doesn't match the expected output shape from the kernel [" +
                       to_string(output) + "]");
    return output;
}

static bool needs_flatten(const std::vector<argument>& args)
{
    return std::any_of(args.begin(), args.end(), [&](const argument& arg) {
        return arg.get_shape().type() == shape::tuple_type;
    });
}

template <class F>
static void visit_flatten_args(const std::vector<argument>& args, F f)
{
    if(needs_flatten(args))
        f(flatten(args));
    else
        f(args);
}

// Call f with the kernarg buffer and its size for a launch of op with args
template <class F>
static void visit_kernargs(const code_object_op& op, const std::vector<argument>& args, F f)
{
    if(not op.packed_kernargs.empty())
    {
        // Fast path: copy pre-packed buffer, patch pointer slots, launch.
        // Back the buffer with a monotonic_buffer_resource so it lives on the
        // stack when the payload fits, and falls back to heap allocation only
        // when it doesn't.
        auto sz = op.packed_kernargs.size();
#if MIGRAPHX_HAS_PMR
        alignas(8) std::array<char, 512> storage;
        std::pmr::monotonic_buffer_resource resource{storage.data(), storage.size()};
        pmr::vector<char> buf(sz, &resource);
#else
        pmr::vector<char> buf(sz);
#endif
        std::copy(op.packed_kernargs.begin(), op.packed_kernargs.end(), buf.begin());

        for(const auto& [arg_idx, byte_offset] : op.runtime_arg_offsets)
        {
            auto ptr           = reinterpret_cast<uint64_t>(args[arg_idx].data());
            const auto* p_byte = reinterpret_cast<const char*>(&ptr);
            std::copy(p_byte, p_byte + sizeof(uint64_t), buf.begin() + byte_offset);
        }

        f(buf.data(), sz);
    }
    else
    {
#if MIGRAPHX_HAS_PMR
        std::array<char, 256> storage;
        std::pmr::monotonic_buffer_resource resource{storage.data(), storage.size()};
        pmr::vector<void*> kargs(&resource);
#else
        pmr::vector<void*> kargs;
#endif
        visit_flatten_args(args, [&](const auto& fargs) {
            kargs.reserve(fargs.size());
            std::transform(fargs.begin(),
                           fargs.end(),
                           std::back_inserter(kargs),
                           [](const argument& a) { return a.data(); });
        });
        f(static_cast<void*>(kargs.data()), kargs.size() * sizeof(void*));
    }
}

argument
code_object_op::compute(context& ctx, const shape&, const std::vector<argument>& args) const
{
    auto events = ctx.get_perf_events();
    visit_kernargs(*this, args, [&](void* kernargs, std::size_t size) {
        k.launch(
            ctx.get_stream().get(), global, local, kernargs, size, events.first, events.second);
    });
    return args[get_output_arg(args.size())];
}

std::vector<char> code_object_op::pack_kernargs(const std::vector<argument>& args) const
{
    std::vector<char> result;
    visit_kernargs(*this, args, [&](void* kernargs, std::size_t size) {
        auto* first = static_cast<char*>(kernargs);
        result.assign(first, first + size);
    });
    return result;
}
void code_object_op::finalize(context& ctx, const shape&, const std::vector<shape>&)
{
    assert(not code_object.empty());
    k = ctx.load_kernel(module_id, code_object, symbol_name);
    // Only stored here; the HIP attribute is set before each launch. This must stay above the
    // early return below so that every kernel gets it.
    k.set_lds_carveout(lds_carveout);
    k.set_cluster_size(cluster_size);

    if(kernel_args.empty())
        return;

    // Represent each entry as a kernel_argument_value and let pack_args do
    // the padding/insertion. Pointer slots become 8 zero bytes with align=8;
    // their byte offsets are replayed below for compute()-time patching.
    std::vector<kernel_argument_value> flat;
    flat.reserve(kernel_args.size());

    for(const auto& [idx, v] : kernel_args)
    {
        if(v.data.empty())
        {
            kernel_argument_value slot;
            slot.align = 8;
            slot.data.assign(8, 0);
            flat.push_back(std::move(slot));
        }
        else
        {
            flat.push_back(v);
        }
    }

    packed_kernargs = pack_args(flat);

    // Recover the pointer-slot offsets in the packed buffer.
    runtime_arg_offsets.clear();
    std::size_t arg_counter = 0;
    for_each_kernarg_slot(kernel_args, [&](std::size_t pos, bool is_pointer) {
        if(is_pointer)
            runtime_arg_offsets.emplace_back(arg_counter++, pos);
    });
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
