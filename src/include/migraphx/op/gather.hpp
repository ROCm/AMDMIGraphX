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
#ifndef MIGRAPHX_GUARD_OPERATORS_GATHER_HPP
#define MIGRAPHX_GUARD_OPERATORS_GATHER_HPP

#include <algorithm>
#include <array>
#include <migraphx/check_shapes.hpp>
#include <migraphx/dyn_output.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/streamutils.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/shape_for_each.hpp>
#include <migraphx/config.hpp>
#include <migraphx/value.hpp>
#include <migraphx/op/normalize_attribute.hpp>
#include <migraphx/sym_argument.hpp>
#include <cmath>
#include <utility>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace op {

struct gather
{
    int64_t axis = 0;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.axis, "axis"));
    }

    value attributes() const
    {
        value normalize;
        normalize["axis"] = value::array{normalize_attribute::include_min};
        return {{"normalize_axes", normalize}, {"moves_data", true}};
    }

    std::string name() const { return "gather"; }

    shape normalize_compute_shape(std::vector<shape> inputs) const
    {
        check_shapes{inputs, *this, true}.has(2);
        const auto& indices = inputs[1];
        auto type           = inputs[0].type();
        const bool scalar_indices =
            indices.ndim() == 1 and indices.scalar() and indices.elements() == 1;

        auto unified = shape::to_dynamic(inputs);
        auto dims    = unified[0].dyn_dims();
        dims.erase(dims.begin() + axis);
        if(not scalar_indices)
        {
            auto idx_dims = unified[1].dyn_dims();
            dims.insert(dims.begin() + axis, idx_dims.begin(), idx_dims.end());
        }

        if(dims.empty())
            return {type};
        shape result{type, dims};
        if(result.is_fixed())
            return result.to_static();
        return result;
    }

    sym_argument symbolic_compute(const shape& output_shape,
                                  const std::vector<sym_argument>& args) const
    {
        if(args.size() != 2 or args[0].get_shape().ndim() != 1 or axis != 0 or args[0].empty())
            return {};
        const auto data         = args[0].get();
        const int64_t data_size = data.size();
        auto indices = args[1].empty() ? std::nullopt : sym::fixed_values<int64_t>(args[1].get());
        // An index known to be out of range has no value, as compute rejects it
        if(indices.has_value())
        {
            for(auto& index : *indices)
            {
                if(index < 0)
                    index += data_size;
                if(index < 0 or index >= data_size)
                    return {};
            }
        }

        sym_argument result{output_shape};
        auto output = result.get();
        // Every element of the data is the same, so every valid index reads that value.
        // Indices that are not known are assumed to be valid
        if(data_size > 0 and
           std::all_of(data.begin(), data.end(), [&](const auto& e) { return e == data[0]; }))
        {
            std::fill(output.begin(), output.end(), data[0]);
            return result;
        }
        if(not indices.has_value() or indices->size() != output_shape.elements())
            return {};
        std::transform(indices->begin(), indices->end(), output.begin(), [&](auto index) {
            return data[index];
        });
        return result;
    }

    argument compute(const dyn_output& dyn_out, std::vector<argument> args) const
    {
        argument result{dyn_out.computed_shape};
        // negative axis means counting dimensions from back
        auto lens                 = args[0].get_shape().lens();
        std::size_t axis_dim_size = lens[axis];
        // max dimension in axis

        auto check_index_range = [](auto in_index, auto axis_dim_size) {
            if(in_index < 0 or in_index >= axis_dim_size)
            {
                MIGRAPHX_THROW("Gather: Out of bounds index detected: index " +
                               to_string(in_index) + " not in range [0, " +
                               to_string(axis_dim_size) + ")");
            }
        };

        visit_all(result, args[0])([&](auto output, auto data) {
            args[1].visit([&](auto indices) {
                if(dyn_out.computed_shape.scalar())
                {
                    auto in_index = indices.front();
                    in_index      = (in_index < 0) ? in_index + axis_dim_size : in_index;
                    check_index_range(in_index, axis_dim_size);
                    output[0] = data[in_index];
                }
                else
                {
                    auto out_lens  = data.get_shape().lens();
                    out_lens[axis] = indices.get_shape().elements();
                    migraphx::shape out_comp_shape{data.get_shape().type(), out_lens};
                    shape_for_each(out_comp_shape, [&](const auto& out_idx_v, size_t out_idx) {
                        auto data_idx = out_idx_v;
                        auto in_index = indices[data_idx[axis]];
                        in_index      = (in_index < 0) ? in_index + axis_dim_size : in_index;
                        // don't go out of bounds: https://github.com/ROCm/AMDMIGraphX/issues/2838
                        assert(in_index >= 0 and in_index < axis_dim_size);
                        data_idx[axis] = in_index;
                        check_index_range(data_idx[axis], axis_dim_size);
                        output[out_idx] = data(data_idx.begin(), data_idx.end());
                    });
                }
            });
        });

        return result;
    }
};

} // namespace op
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
