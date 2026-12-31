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
#ifndef MIGRAPHX_GUARD_OPERATORS_PAD_HPP
#define MIGRAPHX_GUARD_OPERATORS_PAD_HPP

#include <migraphx/check_shapes.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/streamutils.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/shape_for_each.hpp>
#include <migraphx/config.hpp>
#include <migraphx/dyn_output.hpp>
#include <migraphx/clamp.hpp>
#include <migraphx/par_for.hpp>
#include <migraphx/int_like.hpp>
#include <cmath>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace op {

/// Pad operator.
///
/// The pads may be symbolic expressions. Those describe the pads at compile time, and the pads
/// are then also supplied as an input that holds their value at run time, as dyn_slice does for
/// its bounds.
///
/// Attributes:
/// pads: the begin pads of every axis followed by the end pads
/// value: the fill value of constant mode
/// mode: constant, reflect or edge
///
/// Parameters:
/// data: the input tensor to pad
/// pads_input: optional, the pads at run time (static shape, 1D); required for symbolic pads
struct pad
{
    std::vector<int_like> pads;
    float value = 0.0f;
    enum pad_op_mode_t
    {
        constant_pad,
        reflect_pad,
        edge_pad
    };
    pad_op_mode_t mode = constant_pad;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.mode, "mode"), f(self.pads, "pads"), f(self.value, "value"));
    }

    std::string name() const { return "pad"; }

    migraphx::value attributes() const { return {{"moves_data", true}}; }
    shape compute_shape(std::vector<shape> inputs) const
    {
        check_shapes{inputs, *this, true}.has(1, 2);
        const auto& s0 = inputs.front();
        if(pads.size() != 2 * s0.ndim())
            MIGRAPHX_THROW("PAD: pads must have two entries per axis of the input");
        if(inputs.size() == 2)
        {
            check_shapes{inputs.begin() + 1, inputs.end(), std::string("PAD: pads input"), false}
                .only_dims(1)
                .nelements(pads.size());
        }
        if(not all_ints(pads))
            return symbolic_compute_shape(inputs);
        auto int_pads = to_ints(pads);
        if(s0.dynamic())
        {
            auto out_dyn_dims = s0.dyn_dims();
            for(std::size_t i = 0; i < s0.ndim(); ++i)
            {
                out_dyn_dims[i] += int_pads[i] + int_pads[i + s0.ndim()];
            }
            return {s0.type(), out_dyn_dims};
        }
        else
        {
            auto&& idims = s0.lens();
            std::vector<std::size_t> rdims(idims.begin(), idims.end());
            std::size_t num_dims = rdims.size();
            for(std::size_t i = 0; i < num_dims; i++)
            {
                rdims[i] += int_pads[i] + int_pads[i + num_dims];
            }
            return s0.with_lens(rdims);
        }
    }

    shape symbolic_compute_shape(const std::vector<shape>& inputs) const
    {
        const auto& s0 = inputs.front();
        if(inputs.size() != 2)
            MIGRAPHX_THROW("PAD: symbolic pads need the pads input");
        if(s0.dynamic() and not s0.symbolic())
            MIGRAPHX_THROW("PAD: range-based input only supports integer pads");
        auto dds = s0.to_symbolic().dyn_dims();
        for(std::size_t i = 0; i < dds.size(); ++i)
        {
            dds[i] = shape::dynamic_dimension{dds[i].sym_expr + to_expr(pads[i]) +
                                              to_expr(pads[i + dds.size()])};
        }
        shape result{s0.type(), std::move(dds)};
        // The pads resolved over a static input, so don't hand back a dynamic shape.
        if(not s0.symbolic() and result.is_fixed())
            return result.to_static();
        return result;
    }

    std::size_t pad_ndims() const
    {
        assert(pads.size() % 2 == 0);
        return pads.size() / 2;
    }

    bool symmetric() const
    {
        std::size_t num_dims = pads.size() / 2;
        return std::equal(
            pads.begin(), pads.begin() + num_dims, pads.begin() + num_dims, pads.end());
    }

    std::function<std::int64_t(std::int64_t idx, std::int64_t size)> get_pad_func() const
    {
        switch(mode)
        {
        case op::pad::constant_pad: return [](std::int64_t idx, std::int64_t) { return idx; };
        case op::pad::reflect_pad:
            return [](std::int64_t idx, std::int64_t size) -> std::int64_t {
                if(size <= 1)
                    return 0;
                auto period  = size - 1;
                auto mod_val = std::abs(idx) % (2 * period);
                return (mod_val <= period) ? mod_val : (2 * period - mod_val);
            };
        case op::pad::edge_pad:
            return [](std::int64_t idx, std::int64_t size) {
                return std::min(std::max(idx, std::int64_t{0}), size - 1);
            };
        }
        MIGRAPHX_THROW("Invalid pad mode");
    }

    // NOLINTNEXTLINE
    argument compute(const dyn_output& dyn_out, std::vector<argument> args) const
    {
        auto input_shape = args[0].get_shape();
        auto input_lens  = input_shape.lens();
        auto ndim        = input_lens.size();
        // The pads input holds the pads at run time, which the attribute may only describe.
        auto run_pads     = args.size() == 2 ? args[1].to_vector<int64_t>() : to_ints(pads);
        auto output_shape = dyn_out.computed_shape;
        if(args.size() == 2)
        {
            if(run_pads.size() != 2 * ndim)
                MIGRAPHX_THROW("PAD: pads input must have two entries per axis of the input");
            std::vector<std::size_t> lens(ndim);
            for(std::size_t i = 0; i < ndim; ++i)
            {
                auto len = static_cast<int64_t>(input_lens[i]) + run_pads[i] + run_pads[i + ndim];
                if(len < 0)
                    MIGRAPHX_THROW("PAD: pads input makes axis " + std::to_string(i) + " negative");
                lens[i] = len;
            }
            output_shape = shape{input_shape.type(), lens};
        }
        assert(output_shape.standard());
        argument result{output_shape};

        auto pad_func = get_pad_func();

        visit_all(result, args[0])([&](auto output, auto input) {
            using type = typename decltype(output)::value_type;
            par_for(output_shape.elements(), [&](std::int64_t i) {
                auto out_idx = output_shape.multi(i);
                std::vector<std::int64_t> in_idx(ndim);
                transform(out_idx, run_pads, in_idx.begin(), std::minus<std::int64_t>{});
                transform(in_idx, input_lens, in_idx.begin(), pad_func);
                if(migraphx::equal(in_idx, input_lens, std::less<std::size_t>{}))
                    output(out_idx.begin(), out_idx.end()) = input(in_idx.begin(), in_idx.end());
                else
                    output(out_idx.begin(), out_idx.end()) = pad_clamp<type>(value);
            });
        });
        return result;
    }
};

} // namespace op
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
