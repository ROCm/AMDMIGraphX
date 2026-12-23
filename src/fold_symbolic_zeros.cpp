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
#include <migraphx/fold_symbolic_zeros.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/module.hpp>
#include <migraphx/ranges.hpp>
#include <algorithm>
#include <unordered_map>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct zero_info
{
    // Every element is zero
    bool zero = false;
    // The zero is computed from a value with a symbolic shape
    bool symbolic = false;
};

// Only the first input of a broadcast carries values; the others supply its output shape.
static zero_info find_zero(instruction_ref ins,
                           std::unordered_map<instruction_ref, zero_info>& cache)
{
    if(auto it = cache.find(ins); it != cache.end())
        return it->second;
    zero_info result;
    const auto& name = ins->name();
    if(name == "@literal")
    {
        // Exact zeros only, so a subnormal term is kept. The literal is read directly because a
        // submodule can use a literal of its parent module. fp4x2 and tuple literals cannot be
        // visited.
        const auto t = ins->get_shape().type();
        if(t != shape::fp4x2_type and t != shape::tuple_type)
            ins->get_literal().visit([&](auto v) {
                result.zero = std::all_of(
                    v.begin(), v.end(), [](auto x) { return static_cast<double>(x) == 0.0; });
            });
    }
    else if(contains({"broadcast",
                      "multibroadcast",
                      "contiguous",
                      "convert",
                      "flatten",
                      "gather",
                      "identity",
                      "squeeze",
                      "unsqueeze",
                      "reshape",
                      "reshape_lazy",
                      "transpose",
                      "slice",
                      "reduce_sum"},
                     name))
    {
        result = find_zero(ins->inputs().front(), cache);
    }
    else if(name == "mul")
    {
        // A product is zero when one of its factors is
        const auto& inputs = ins->inputs();
        auto factor        = std::find_if(
            inputs.begin(), inputs.end(), [&](auto input) { return find_zero(input, cache).zero; });
        if(factor != inputs.end())
            result = find_zero(*factor, cache);
    }
    else if(contains({"add", "sub"}, name))
    {
        result.zero = std::all_of(ins->inputs().begin(), ins->inputs().end(), [&](auto input) {
            auto info = find_zero(input, cache);
            result.symbolic |= info.symbolic;
            return info.zero;
        });
    }
    if(not result.zero)
        result = {};
    else
        result.symbolic |= ins->get_shape().symbolic();
    cache[ins] = result;
    return result;
}

void fold_symbolic_zeros::apply(module& m) const
{
    if(std::none_of(
           m.begin(), m.end(), [](const instruction& ins) { return ins.get_shape().symbolic(); }))
        return;
    std::unordered_map<instruction_ref, zero_info> cache;
    for(auto ins : iterator_for(m))
    {
        if(not contains({"add", "sub"}, ins->name()))
            continue;
        // A zero computed only from static values is left to simplify_algebra, which runs after
        // simplify_qdq. x replaces the result only with the same shape, so users keep their layout.
        auto folds_to = [&](instruction_ref zero_ins, instruction_ref x) {
            auto zero = find_zero(zero_ins, cache);
            return zero.zero and (zero.symbolic or ins->get_shape().symbolic()) and
                   x->get_shape() == ins->get_shape();
        };
        const auto& inputs = ins->inputs();
        if(folds_to(inputs.back(), inputs.front()))
            m.replace_instruction(ins, inputs.front());
        else if(ins->name() == "add" and folds_to(inputs.front(), inputs.back()))
            m.replace_instruction(ins, inputs.back());
    }
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
