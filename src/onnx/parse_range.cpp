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
#include <migraphx/onnx/op_parser.hpp>
#include <migraphx/onnx/checks.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <limits>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace onnx {

struct parse_range : op_parser<parse_range>
{
    std::vector<op_desc> operators() const { return {{"Range"}}; }

    instruction_ref parse(const op_desc& /*opd*/,
                          onnx_parser& parser,
                          onnx_parser::node_info info,
                          std::vector<instruction_ref> args) const
    {
        auto start_arg = args[0]->eval();
        auto limit_arg = args[1]->eval();
        auto delta_arg = args[2]->eval();

        if(start_arg.empty() or limit_arg.empty() or delta_arg.empty())
        {
            const auto start = args[0]->sym_eval();
            const auto limit = args[1]->sym_eval();
            const auto delta = args[2]->sym_eval();
            if(not start.empty() and not limit.empty() and not delta.empty())
            {
                const auto start_values = start.get();
                const auto limit_values = limit.get();
                const auto delta_values = delta.get();
                const auto delta_value  = delta_values.size() == 1
                                              ? sym::fixed_value(delta_values.front())
                                              : std::nullopt;
                if(start_values.size() == 1 and limit_values.size() == 1 and
                   delta_value.has_value() and sym::to<int64_t>(*delta_value) == 1)
                {
                    const auto output_length = limit_values.front() - start_values.front();
                    const auto output_bounds = output_length.eval_interval();
                    if(sym::to<int64_t>(output_bounds.min) >= 0)
                    {
                        const shape::dynamic_dimension output_dim{output_length};
                        return info.add_instruction(
                            make_op("dynamic_range", {{"output_dim", to_value(output_dim)}}), args);
                    }
                }
            }
            // A length only known at run time is a symbol up to max int, the default
            // max_output; simplify_symbolic_dimensions narrows it when it can bound the limit
            if(parser.use_symbolic_shapes)
            {
                const shape::dynamic_dimension output_dim{
                    sym::var(parser.symbol_names.allocate(info.name),
                             {0, int64_t{std::numeric_limits<int>::max()}})};
                return info.add_instruction(
                    make_op("dynamic_range", {{"output_dim", to_value(output_dim)}}), args);
            }
            return info.add_instruction(make_op("dynamic_range"), args);
        }

        assert(args[0]->get_shape().elements() == 1 and args[1]->get_shape().elements() == 1 and
               args[2]->get_shape().elements() == 1);

        instruction_ref l0;

        visit_all(start_arg, limit_arg, delta_arg)([&](auto start, auto limit, auto delta) {
            auto start_val = start.front();
            auto limit_val = limit.front();
            auto delta_val = delta.front();

            if(not(delta_val > 0 or delta_val < 0))
                MIGRAPHX_THROW("PARSE_RANGE: delta must be non-zero");

            double start_d        = start_val;
            double limit_d        = limit_val;
            double delta_d        = delta_val;
            double num_elements_d = ceil((limit_d - start_d) / delta_d);
            size_t num_elements   = std::max(0.0, num_elements_d);

            using type = decltype(start_val);

            std::vector<type> range_vals(num_elements);

            std::generate(range_vals.begin(), range_vals.end(), [&]() {
                auto result = start_val;
                start_val += delta_val;
                return result;
            });

            l0 = info.add_literal({shape{args[0]->get_shape().type(), {num_elements}}, range_vals});
        });
        return l0;
    }
};

} // namespace onnx
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
