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
#ifndef MIGRAPHX_GUARD_RTGLIB_SIMPLIFY_QDQ_HPP
#define MIGRAPHX_GUARD_RTGLIB_SIMPLIFY_QDQ_HPP

#include <string>
#include <migraphx/config.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct module;

/**
 * Inserts quantized operators in place of dq->quantizable_op->q
 * then removes remaining fake quantization (q->dq pairs)
 *
 * keep_qdq_pairs: keep the remaining q->dq pairs instead of removing them. A pair saturates to the
 * range of the quantized type and, for integer types, rounds to the quantization grid; removing
 * it drops both, which changes the results of models that rely on them (quantization-aware
 * training, calibrated ranges that saturate). For fp8 types only the saturation is kept, since
 * the fp8 lowering does not round. The quantized operators are still inserted, and MXFP4
 * fake-quantization chains (q -> pack_fp4 -> unpack_fp4 -> dq) are still removed.
 * match_qlinear_reused is skipped, because it adds a q->dq pair in front of a sibling consumer
 * of the quantized value, which changes that consumer's result. match_concat_qlinear is skipped
 * for performance: it does not change the result, but with the pairs kept it splits a pair
 * around a concat into one quantizelinear per input, which was measured slower.
 * Ignored when remove_qdq_only is set: that mode always removes the pairs.
 */
struct MIGRAPHX_EXPORT simplify_qdq
{
    bool remove_qdq_only = false;
    bool use_mx_quant    = false;
    bool keep_qdq_pairs  = false;
    std::string name() const { return "simplify_qdq"; }
    void apply(module& m) const;
};

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
