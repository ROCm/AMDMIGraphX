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
#ifndef MIGRAPHX_GUARD_OPERATORS_CONVERT_HPP
#define MIGRAPHX_GUARD_OPERATORS_CONVERT_HPP

#include <migraphx/config.hpp>
#include <migraphx/op/unary.hpp>
#include <migraphx/sym_argument.hpp>
#include <migraphx/ranges.hpp>
#include <cmath>
#include <limits>
#include <variant>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace op {

struct convert : unary<convert>
{
    static constexpr bool enable_symbolic_compute = true;

    shape::type_t target_type = shape::half_type;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.target_type, "target_type"));
    }

    shape compute_shape(std::vector<shape> inputs) const
    {
        check_shapes{inputs, *this, true}.has(1);
        const auto& input = inputs.at(0);
        if(input.symbolic())
        {
            return {target_type, input.dyn_dims(), input.dyn_strides()};
        }
        else if(input.dynamic())
        {
            return {target_type, input.dyn_dims()};
        }
        else
        {
            return {target_type, input.lens(), input.strides()};
        }
    }

    static bool has_symbolic_values(shape::type_t t)
    {
        return contains({shape::int64_type,
                         shape::int32_type,
                         shape::bool_type,
                         shape::float_type,
                         shape::double_type},
                        t);
    }

    bool supports_symbolic_compute(const shape& output_shape,
                                   const std::vector<sym_argument>& args) const
    {
        return args.size() == 1 and has_symbolic_values(args[0].get_shape().type()) and
               output_shape.type() == target_type and has_symbolic_values(target_type);
    }

    auto apply() const
    {
        return [target = target_type](const sym::expr& x) {
            if(target == shape::float_type or target == shape::double_type)
                return sym::is_integral(x) ? x : sym::expr{};
            if(target == shape::bool_type and not sym::is_integral(x))
                return sym::expr{};
            auto whole = sym::trunc(x);
            if(whole.empty())
                return whole;
            const auto bounds = whole.eval_interval_default();
            if(not bounds.valid())
                return sym::expr{};
            if(target == shape::int64_type)
            {
                const auto ints = trunc(bounds);
                if(std::holds_alternative<int64_t>(ints.min) and
                   std::holds_alternative<int64_t>(ints.max))
                    return whole;
                return sym::expr{};
            }
            const auto range = target == shape::bool_type
                                   ? sym::interval{0, 1}
                                   : sym::interval{std::numeric_limits<int32_t>::lowest(),
                                                   std::numeric_limits<int32_t>::max()};
            if(range.contains(bounds.min) and range.contains(bounds.max))
                return whole;
            return sym::expr{};
        };
    }

    std::string point_op() const
    {
        return "${function:convert}<" + shape::cpp_type(target_type) + ">(${0})";
    }

    argument compute(const dyn_output& dyn_out, std::vector<argument> args) const
    {
        argument result{dyn_out.computed_shape};
        result.visit([&](auto output) {
            args[0].visit([&](auto input) {
                using output_type = typename decltype(output)::value_type;
                // bool is visited as int8_t, so a bool result is not a narrowing of the value
                const bool to_bool = target_type == shape::bool_type;
                par_transform(
                    input.begin(), input.end(), output.begin(), [&](auto x) -> output_type {
                        double dx = x;
                        if(to_bool)
                            return output_type(std::fpclassify(dx) == FP_ZERO ? 0.0 : 1.0);
                        if(std::isnan(dx))
                            return std::numeric_limits<output_type>::quiet_NaN();
                        if(not std::is_integral<output_type>{} and std::isinf(dx))
                            return output_type(x);
                        if(dx >= std::numeric_limits<output_type>::max())
                            return std::numeric_limits<output_type>::max();
                        if(dx <= std::numeric_limits<output_type>::lowest())
                            return std::numeric_limits<output_type>::lowest();
                        return output_type(dx);
                    });
            });
        });
        return result;
    }

    convert(shape::type_t t) : target_type{t} {}
    convert() {}
};

} // namespace op
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
