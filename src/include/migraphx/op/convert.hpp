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
#include <migraphx/float_equal.hpp>
#include <migraphx/functional.hpp>
#include <migraphx/ranges.hpp>
#include <cmath>
#include <limits>
#include <unordered_map>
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

    // A floating-point literal is replaced by an integer only when it is a whole number that an
    // integer and a double both hold exactly
    static bool is_exact_integer(double d)
    {
        // Above 2^53 a double no longer holds every integer
        const double largest_exact = std::ldexp(1.0, std::numeric_limits<double>::digits);
        return std::isfinite(d) and float_equal(std::trunc(d), d) and std::abs(d) <= largest_exact;
    }

    // A floating-point value converted to an integer keeps its expression only when it is a
    // whole number: its literals, the only part that can hold a fraction, have to be whole
    static sym::expr to_integer(const sym::expr& x)
    {
        std::unordered_map<sym::expr, sym::expr> whole;
        bool inexact = false;
        fix([&](auto self, const sym::expr& e) -> void {
            // A comparison is a whole number whatever its operands are, and it keeps their
            // literals: S / 2.0 > 1.0 is not S / 2 > 1
            if(e.name() == "less_than" or e.name() == "equal_to")
            {
                whole.emplace(e, e);
                return;
            }
            if(e.name() == "literal")
            {
                const auto value = *sym::fixed_value(e);
                if(std::holds_alternative<int64_t>(value))
                    return;
                const auto d = sym::to<double>(value);
                if(is_exact_integer(d))
                    whole.emplace(e, sym::lit(static_cast<int64_t>(d)));
                else
                    inexact = true;
                return;
            }
            for(const auto& child : e.children())
                self(child);
        })(x);
        if(inexact)
            return {};
        return whole.empty() ? x : x.subs(whole);
    }

    auto apply() const
    {
        return [target = target_type](const sym::expr& x) {
            // The literals have to be whole, since a fraction of a double can change when rounded
            // to float, and is truncated when converted to an integer
            auto whole = to_integer(x);
            if(whole.empty())
                return whole;
            if(target == shape::int32_type)
            {
                const auto interval = whole.eval_interval_default();
                const sym::interval target_interval{std::numeric_limits<int32_t>::lowest(),
                                                    std::numeric_limits<int32_t>::max()};
                if(interval.valid() and target_interval.contains(interval.min) and
                   target_interval.contains(interval.max))
                    return whole;
                return sym::expr{};
            }
            if(target != shape::bool_type)
                return whole;
            // A whole number from 0 to 1, as a comparison gives, is the same as a bool
            const auto bounds = whole.eval_interval_default();
            const sym::interval zero_to_one{0, 1};
            if(bounds.valid() and zero_to_one.contains(bounds.min) and
               zero_to_one.contains(bounds.max))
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
                par_transform(
                    input.begin(), input.end(), output.begin(), [](auto x) -> output_type {
                        double dx = x;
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
