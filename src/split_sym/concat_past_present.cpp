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
#include <migraphx/split_sym/analyzer.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace split_sym {
namespace {

struct analyze_concat_past_present : analyzer<analyze_concat_past_present>
{
    bool matches(const operation& op) const { return op.name() == "concat_past_present"; }

    symbolic_op_info analyze(instruction_ref ins) const
    {
        if(ins->inputs().size() != 3)
            return symbolic_op_info{ins};
        const auto& present = ins->inputs().front()->get_shape();
        const auto& cache   = ins->inputs().back()->get_shape();
        // Prompt padding is masked by seqlens_k and overwritten before decode reads it. Requiring a
        // direct variable also gives sequence length 1 its own clone so it stays in decode mode.
        bool paddable = false;
        if(present.symbolic() and present.ndim() == 4 and not cache.dynamic())
        {
            const auto& sequence = present.dyn_dims().at(2);
            auto interval        = sequence.get_interval();
            paddable             = sequence.sym_expr.name() == "variable" and interval.min >= 1 and
                                   interval.max <= cache.lens().at(2);
        }
        return analyze_axes(ins, [paddable](std::size_t input, std::size_t axis) {
            if(input == 0 and axis == 2 and not paddable)
                return axis_desc{};
            return parallel_axis();
        });
    }
};

} // namespace
} // namespace split_sym
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
