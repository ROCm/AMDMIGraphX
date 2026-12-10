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
#include <migraphx/layout_convolution.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/module.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/functional.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/eliminate_contiguous.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/reshape_dims.hpp>
#include <migraphx/sat_ops.hpp>
#include <migraphx/stringutils.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

namespace {
std::vector<int64_t> get_permutation(instruction_ref ins,
                                     const layout_convolution::layout_order& order)
{
    std::vector<int64_t> perm(ins->get_shape().ndim());
    if(order == layout_convolution::channels_last)
    {
        std::iota(perm.begin() + 1, perm.end() - 1, 2);
        perm.back() = 1;
    }
    else
    {
        std::iota(perm.begin(), perm.end(), 0);
    }
    return perm;
}

// Weights [K, C, spatial...] stored spatial-major with the output channel dim
// K innermost (yxck for 2-D convolutions)
std::vector<int64_t> get_weight_permutation(instruction_ref ins)
{
    auto perm = get_permutation(ins, layout_convolution::channels_last);
    std::rotate(perm.begin(), std::next(perm.begin()), perm.end());
    return perm;
}

bool skip_layout(const shape& s)
{
    return s.ndim() == 1 or s.dynamic() or s.type() == shape::tuple_type;
}

void preserve_output_layout(module& m)
{
    auto last = std::prev(m.end());
    if(last->name() == "@return")
    {
        std::vector<instruction_ref> outputs;
        std::transform(last->inputs().begin(),
                       last->inputs().end(),
                       std::back_inserter(outputs),
                       [&](instruction_ref ins) {
                           if(skip_layout(ins->get_shape()))
                               return ins;
                           auto permutation = find_permutation(ins->get_shape());
                           return m.insert_instruction(
                               last, make_op("layout", {{"permutation", permutation}}), ins);
                       });
        m.replace_return(outputs);
    }
    else if(not skip_layout(last->get_shape()))
    {
        auto permutation = find_permutation(last->get_shape());
        m.add_instruction(make_op("layout", {{"permutation", permutation}}), last);
    }
}

void transform_convolutions(module& m, const layout_convolution& options, bool scoring)
{
    const bool weights_channels_last = options.output_channels_last_threshold > 0 and
                                       options.order == layout_convolution::channels_last;
    for(auto ins : iterator_for(m))
    {
        if(not contains({"convolution", "quant_convolution"}, ins->name()))
            continue;
        if(ins->get_shape().dynamic())
            continue;
        if(ins->get_shape().lens().size() != 4)
            continue;
        auto v             = ins->get_operator().to_value();
        bool is_group_conv = v.at("group").to<int>() > 1;
        assert(ins->inputs().size() == 2);
        const auto& wshape = ins->inputs().back()->get_shape();
        const bool channels_last_type = options.output_channels_last_types.empty() or
                                        contains(options.output_channels_last_types, wshape.type());
        // Grouped convolutions follow the chosen layout, but when scoring on targets that
        // prefer channels_last only for some types they count as channels_first for the other
        // types. Otherwise a few depthwise convolutions tip fp16 models to channels_last.
        const bool group_conv_first = scoring and is_group_conv and
                                      options.output_channels_last_threshold > 0 and
                                      not channels_last_type;

        auto perm = get_permutation(
            ins, group_conv_first ? layout_convolution::channels_first : options.order);
        auto wperm = perm;
        // Store channels_last weights K-innermost (yxck) when enabled for this
        // weight type and K is large enough to vectorize; below the threshold
        // kyxc's dense C loads win.
        if(weights_channels_last and not is_group_conv and not wshape.dynamic() and
           channels_last_type and wshape.lens().front() >= options.output_channels_last_threshold)
        {
            wperm = get_weight_permutation(ins);
            assert(wperm.size() == wshape.ndim());
        }
        auto args = ins->inputs();
        args.front() =
            m.insert_instruction(ins, make_op("layout", {{"permutation", perm}}), args.front());
        args.back() =
            m.insert_instruction(ins, make_op("layout", {{"permutation", wperm}}), args.back());
        auto conv = m.insert_instruction(ins, ins->get_operator(), args);
        auto c    = m.insert_instruction(ins, make_op("contiguous"), conv);
        m.replace_instruction(ins, c);
    }
}

void remove_layout(module& m)
{
    for(auto ins : iterator_for(m))
    {
        if(ins->name() != "layout")
            continue;
        auto perm  = ins->get_operator().to_value()["permutation"].to_vector<std::int64_t>();
        auto iperm = find_permutation(ins->inputs().front()->get_shape());
        if(perm != iperm)
            continue;
        m.replace_instruction(ins, ins->inputs().front());
    }
}

bool is_copy(const instruction& ins)
{
    // Checked before can_eval, which walks all inputs of every instruction it is called on.
    if(not contains({"layout", "contiguous", "reshape"}, ins.name()))
        return false;
    if(ins.can_eval())
        return false;
    // Collapsed dims that are not contiguous cannot be reshape_lazy, so the reshape copies.
    if(ins.name() == "reshape")
    {
        const auto& input_shape = ins.inputs().front()->get_shape();
        if(input_shape.dynamic())
            return false;
        return not reshape_dims(input_shape, ins.get_shape().lens(), {.lazy = true}).has_value();
    }
    return true;
}

// Weigh each copy by the bytes it moves. Dynamic shapes score 0 (their byte count is only
// an upper bound). Sums saturate so huge shapes cannot wrap around and flip the choice.
std::size_t score(const module& m)
{
    return transform_accumulate(
        m.begin(), m.end(), std::size_t{0}, MIGRAPHX_LIFT(add_sat), [](const instruction& ins) {
            const auto& s = ins.get_shape();
            // Checked before is_copy: a dynamic reshape's lens() throw would abort the pass.
            if(s.dynamic() or not is_copy(ins))
                return std::size_t{0};
            return s.bytes();
        });
}

void apply_layout_to(module& m, const layout_convolution& options, bool scoring)
{
    assert(options.order != layout_convolution::channels_auto);
    preserve_output_layout(m);
    transform_convolutions(m, options, scoring);
    run_passes(
        m, {dead_code_elimination{}, eliminate_contiguous{"contiguous"}, dead_code_elimination{}});
    remove_layout(m);
    run_passes(m, {dead_code_elimination{}});
}
} // namespace

void layout_convolution::apply_layout(module& m) const { apply_layout_to(m, *this, false); }

void layout_convolution::apply(module_pass_manager& mpm) const
{
    if(order == layout_order::channels_auto)
    {
        // Score each candidate layout on a copy, then transform the live module in
        // place with the cheaper one. A copy is not swapped in because its parameters
        // have fresh identities, which would orphan submodules capturing the originals.
        layout_convolution first = *this;
        first.order              = channels_first;
        module m_first           = mpm.get_module();
        apply_layout_to(m_first, first, true);
        layout_convolution last = *this;
        last.order              = channels_last;
        module m_last           = mpm.get_module();
        apply_layout_to(m_last, last, true);
        // channels_last converts each parameter to NHWC and back, so allow up to two extra
        // copies of each parameter before preferring channels_first. Those copies are packed,
        // so padding or broadcasting in the parameter's strides does not count.
        auto params      = mpm.get_module().get_parameters();
        auto param_bytes = transform_accumulate(
            params.begin(),
            params.end(),
            std::size_t{0},
            MIGRAPHX_LIFT(add_sat),
            [](instruction_ref p) {
                const auto& s = p->get_shape();
                return skip_layout(s) ? std::size_t{0} : mul_sat(s.elements(), s.type_size());
            });
        auto allowance     = mul_sat(std::size_t{2}, param_bytes);
        const auto& chosen = (add_sat(score(m_first), allowance) < score(m_last)) ? first : last;
        chosen.apply_layout(mpm.get_module());
    }
    else
    {
        apply_layout(mpm.get_module());
    }
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
