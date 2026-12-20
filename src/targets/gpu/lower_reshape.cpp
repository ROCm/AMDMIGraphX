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
#include <migraphx/gpu/lower_reshape.hpp>
#include <migraphx/dim_like.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/matcher.hpp>
#include <migraphx/module.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/reshape_dims.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/value.hpp>
#include <algorithm>
#include <iterator>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

namespace {
instruction_ref
insert_precompile_op(module& m, instruction_ref pos, instruction_ref input, const operation& op)
{
    auto output_shape = op.compute_shape({input->get_shape()});
    auto alloc =
        m.insert_instruction(pos, make_op("allocate", {{"shape", to_value(output_shape)}}));
    return m.insert_instruction(
        pos, make_op("gpu::precompile_op", {{"op", to_value(op)}}), input, alloc);
}

instruction_ref insert_contiguous(module& m, instruction_ref pos, instruction_ref input)
{
    const auto& s      = input->get_shape();
    shape output_shape = s.dynamic() ? shape{s.type(), s.dyn_dims()} : shape{s.type(), s.lens()};
    auto alloc =
        m.insert_instruction(pos, make_op("allocate", {{"shape", to_value(output_shape)}}));
    return m.insert_instruction(pos, make_op("gpu::contiguous"), input, alloc);
}

// Copy the data of a two-input reshape into its output buffer with hip::copy
void copy_into_output_buffer(module& m, instruction_ref ins, bool input_is_viewable)
{
    auto input      = ins->inputs().front();
    auto buffer     = ins->inputs().back();
    const auto& s   = input->get_shape();
    const auto& out = ins->get_shape();
    instruction_ref src;
    if(not s.dynamic() and not out.dynamic())
    {
        // View the input with the buffer's lens so the copy writes at the buffer's strides
        std::vector<dim_like> dims;
        std::transform(out.lens().begin(),
                       out.lens().end(),
                       std::back_inserter(dims),
                       [](auto len) { return dim_like{len}; });
        auto data = input_is_viewable ? input : insert_contiguous(m, ins, input);
        src = m.insert_instruction(ins, make_op("reshape_lazy", {{"dims", to_value(dims)}}), data);
    }
    else
    {
        // The dims are only known at run time; hip::copy views a standard input with them
        src = insert_contiguous(m, ins, input);
    }
    m.replace_instruction(ins, make_op("hip::copy"), src, buffer);
}

// True if the buffer of `ins` is a program output: it is one of the module returns, or it is
// passed on unchanged to one, through an alias such as squeeze or through the copy to host
// inserted for offload_copy, which keeps the strides of its input.
bool reaches_return(const std::vector<instruction_ref>& returns, instruction_ref ins)
{
    if(contains(returns, ins))
        return true;
    return std::any_of(ins->outputs().begin(), ins->outputs().end(), [&](instruction_ref out) {
        const bool forwards = contains(instruction::get_output_alias(out, true), ins) or
                              (out->name() == "hip::copy_from_gpu" and out->inputs().size() == 1);
        return forwards and reaches_return(returns, out);
    });
}

struct find_reshape : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        return match::name("reshape")(match::any_of(match::nargs(1), match::nargs(2)));
    }

    void apply(module& m, const match::matcher_result& r) const
    {
        auto ins                 = r.result;
        const bool output_buffer = ins->inputs().size() == 2;
        auto reshape_op =
            output_buffer
                ? make_op("reshape_lazy")
                : make_op("reshape_lazy", {{"dims", {ins->get_operator().to_value().at("dims")}}});
        auto input    = ins->inputs().front();
        const auto& s = input->get_shape();

        if(not s.dynamic() or s.symbolic())
        {
            auto expected    = ins->get_shape().to_symbolic();
            auto output_dims = ins->get_shape().sym_dims();
            auto reshaped    = reshape_dims(s.to_symbolic(), output_dims, {.lazy = true});
            // eliminate_contiguous already kept the copies that make program outputs standard;
            // only alias here if that does not change the layout of a program output.
            if(reshaped and sym::same_symbol(reshaped->sym_elements(), expected.sym_elements()) and
               (output_buffer ? *reshaped == expected
                              : (reshaped->standard() or *reshaped == expected or
                                 not reaches_return(m.get_returns(), ins))))
            {
                m.replace_instruction(ins,
                                      reshape_op,
                                      output_buffer ? ins->inputs()
                                                    : std::vector<instruction_ref>{input});
                return;
            }

            if(output_buffer)
            {
                copy_into_output_buffer(m, ins, reshaped.has_value());
                return;
            }

            auto relayout =
                reshape_dims(ins->get_shape().to_symbolic(), s.sym_dims(), {.lazy = true});
            if(relayout)
            {
                auto perm = find_permutation(*relayout);
                // An identity permutation means the input only needs standardizing, which is
                // what gpu::contiguous already does. Prefer it: lower_device_ops turns it into
                // a prebuilt code object, whereas a layout under gpu::precompile_op would pay
                // for a jit compile to produce the same copy.
                if(not std::is_sorted(perm.begin(), perm.end()))
                {
                    auto layout = insert_precompile_op(
                        m, ins, input, make_op("layout", {{"permutation", perm}}));
                    m.replace_instruction(ins, reshape_op, {layout});
                    return;
                }
            }
        }

        if(output_buffer)
        {
            copy_into_output_buffer(m, ins, false);
            return;
        }

        auto contiguous = insert_contiguous(m, ins, input);
        m.replace_instruction(ins, reshape_op, {contiguous});
    }
};
} // namespace

void lower_reshape::apply(module& m) const
{
    match::find_matches(m, find_reshape{});
    // Left in a GPU program, a two-input reshape copies on the host over device memory
    for(auto ins : iterator_for(m))
    {
        if(ins->name() == "reshape" and ins->inputs().size() == 2)
            MIGRAPHX_THROW("lower_reshape: reshape into " + to_string(ins->get_shape()) +
                           " was not lowered to a device copy");
    }
}

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
