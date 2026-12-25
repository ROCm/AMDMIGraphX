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
#include <migraphx/gpu/standardize_outputs.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/value.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

namespace {
// The strides of dims of length 1 count as well, since the caller has to bind a buffer with exactly
// the strides of the output
bool needs_standard(const shape& s)
{
    if(s.type() == shape::tuple_type or s.dynamic() or s.elements() <= 1)
        return false;
    return s != s.as_standard();
}

// The outputs of a select_module are the outputs of the selected submodule. The other operators
// with submodules bind their buffers with the layout of the submodule, so it can't change here
bool returns_program_outputs(module_ref root, module_ref m)
{
    if(m == root)
        return true;
    return any_of(iterator_for(*root), [&](instruction_ref ins) {
        return ins->name() == "select_module" and contains(ins->module_inputs(), m);
    });
}
} // namespace

void standardize_outputs::apply(module_pass_manager& mpm) const
{
    auto& m = mpm.get_module();
    if(not returns_program_outputs(mpm.get_root_module(), &m))
        return;
    auto last = std::prev(m.end());
    if(last->name() != "@return")
        return;
    for(auto output : m.get_returns())
    {
        // An output that is returned twice was already replaced
        if(not contains(last->inputs(), output) or not needs_standard(output->get_shape()))
            continue;
        // With offload_copy the output is a host copy with the layout of its input
        bool on_host = output->name() == "hip::copy_from_gpu";
        auto user    = on_host ? output : last;
        auto ins     = on_host ? output->inputs().front() : output;
        auto s       = ins->get_shape().as_standard();
        auto alloc   = m.insert_instruction(user, make_op("allocate", {{"shape", to_value(s)}}));
        auto copy    = m.insert_instruction(user, make_op("gpu::contiguous"), ins, alloc);
        instruction::replace_argument(user, ins, copy);
    }
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
