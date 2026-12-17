/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include <migraphx/gpu/batch_fixed_pad.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <algorithm>
#include <map>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

// A pad of a module parameter into its own allocation, which can move to the start of the module.
// A pad returned from the module is left alone: its buffer becomes an output parameter, which
// select_module has to trace back from the return through single aliases.
static bool is_parameter_pad(instruction_ref ins)
{
    if(ins->name() != "gpu::fixed_pad" or ins->inputs().size() != 2)
        return false;
    if(std::any_of(ins->outputs().begin(), ins->outputs().end(), [](instruction_ref output) {
           return output->name() == "@return";
       }))
        return false;
    auto input = ins->inputs().front();
    auto alloc = ins->inputs().back();
    return input->name() == "@param" and alloc->name() == "allocate" and alloc->inputs().empty() and
           alloc->outputs().size() == 1;
}

void batch_fixed_pad::apply(module& m) const
{
    std::map<float, std::vector<instruction_ref>> pads_by_value;
    for(auto ins : iterator_for(m))
    {
        if(is_parameter_pad(ins))
            pads_by_value[ins->get_operator().to_value()["value"].to<float>()].push_back(ins);
    }
    for(const auto& [value, pads] : pads_by_value)
    {
        if(pads.size() < 2)
            continue;
        auto first = pads.front();
        std::vector<instruction_ref> inputs;
        inputs.reserve(2 * pads.size());
        std::transform(pads.begin(), pads.end(), std::back_inserter(inputs), [](auto pad) {
            return pad->inputs().front();
        });
        std::transform(pads.begin(), pads.end(), std::back_inserter(inputs), [&](auto pad) {
            auto alloc = pad->inputs().back();
            m.move_instruction(alloc, first);
            return alloc;
        });
        auto batch = m.insert_instruction(
            first, make_op("gpu::fixed_pad_batch", {{"value", value}}), inputs);
        for(std::size_t i = 0; i < pads.size(); i++)
            m.replace_instruction(pads[i], make_op("get_tuple_elem", {{"index", i}}), batch);
    }
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
