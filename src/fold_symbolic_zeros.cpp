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
#include <migraphx/matcher.hpp>
#include <migraphx/module.hpp>
#include <migraphx/ranges.hpp>
#include <algorithm>
#include <optional>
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
static zero_info
find_zero(module& m, instruction_ref ins, std::unordered_map<instruction_ref, zero_info>& cache)
{
    if(auto it = cache.find(ins); it != cache.end())
        return it->second;
    zero_info result;
    const auto& name = ins->name();
    if(name == "@literal")
    {
        // fp4x2 and tuple literals cannot be visited
        const auto t = ins->get_shape().type();
        result.zero =
            t != shape::fp4x2_type and t != shape::tuple_type and
            match::instruction_matches(m, ins, match::has_value(0.0f, {.atol = 0, .rtol = 0}));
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
        result = find_zero(m, ins->inputs().front(), cache);
    }
    else if(name == "mul")
    {
        // A product is zero when one of its factors is
        const auto& inputs = ins->inputs();
        auto factor        = std::find_if(inputs.begin(), inputs.end(), [&](auto input) {
            return find_zero(m, input, cache).zero;
        });
        if(factor != inputs.end())
            result = find_zero(m, *factor, cache);
    }
    else if(contains({"add", "sub"}, name))
    {
        result.zero = std::all_of(ins->inputs().begin(), ins->inputs().end(), [&](auto input) {
            auto info = find_zero(m, input, cache);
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
        const auto& inputs = ins->inputs();
        std::optional<instruction_ref> x;
        auto zero = find_zero(m, inputs.back(), cache);
        if(zero.zero)
        {
            x = inputs.front();
        }
        else if(ins->name() == "add")
        {
            zero = find_zero(m, inputs.front(), cache);
            if(zero.zero)
                x = inputs.back();
        }
        // A zero computed only from static values is left to simplify_algebra, which runs after
        // simplify_qdq. x replaces the result only with the same shape, so users keep their layout.
        if(x.has_value() and (zero.symbolic or ins->get_shape().symbolic()) and
           (*x)->get_shape() == ins->get_shape())
            m.replace_instruction(ins, *x);
    }
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
