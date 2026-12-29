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
#include <migraphx/onnx/onnx_parser.hpp>
#include <migraphx/onnx/checks.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/logger.hpp>
#include <migraphx/iterator_for.hpp>
#include <algorithm>
#include <exception>
#include <optional>
#include <unordered_set>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace onnx {

struct parse_loop : op_parser<parse_loop>
{
    std::vector<op_desc> operators() const { return {{"Loop"}}; }

    // The most iterations that are unrolled. Every iteration adds a copy of the body to the module,
    // so the size of the program grows with it. A loop that runs longer keeps the loop operator.
    static constexpr std::size_t max_unrolled_iterations = 16;

    // The body of an unrolled loop, parsed into the parent module once per iteration. Returns
    // nullopt when the loop cannot be unrolled; the caller then removes what was added.
    static std::optional<std::vector<instruction_ref>>
    unroll_body(onnx_parser& parser,
                module* mod,
                const std::vector<instruction_ref>& args,
                const onnx::GraphProto& body,
                std::size_t max_iterations)
    {
        const std::size_t num_carried = args.size() - 2;
        if(static_cast<std::size_t>(body.input_size()) != num_carried + 2 or
           static_cast<std::size_t>(body.output_size()) < num_carried + 1)
            return std::nullopt;
        const std::size_t num_scan = body.output_size() - num_carried - 1;

        const auto saved_names = parser.instructions;
        std::vector<instruction_ref> carried(args.begin() + 2, args.end());
        std::vector<std::vector<instruction_ref>> scans(num_scan);
        bool cond = args.at(1)->eval().at<bool>();
        for(std::size_t i = 0; cond; ++i)
        {
            if(i == max_iterations)
                return std::nullopt;
            // The names of the previous iteration are not visible in this one
            parser.instructions = saved_names;
            parser.instructions[body.input(0).name()] =
                mod->add_literal(literal{shape{shape::int64_type}, {static_cast<int64_t>(i)}});
            parser.instructions[body.input(1).name()] =
                mod->add_literal(literal{shape{shape::bool_type}, {true}});
            for(std::size_t k = 0; k < num_carried; ++k)
                parser.instructions[body.input(k + 2).name()] = carried[k];

            auto outputs = parser.parse_graph(mod, body, true);
            if(outputs.size() != static_cast<std::size_t>(body.output_size()) or
               not outputs.front()->can_eval())
                return std::nullopt;
            cond = outputs.front()->eval().at<bool>();
            carried.assign(outputs.begin() + 1, outputs.begin() + 1 + num_carried);
            for(std::size_t k = 0; k < num_scan; ++k)
                scans[k].push_back(outputs[num_carried + 1 + k]);
        }
        parser.instructions = saved_names;

        // A scan output stacks the value of every iteration along a new first axis. Without an
        // iteration there is nothing to stack and the shape of the scan output is unknown.
        auto results = carried;
        for(const auto& scan : scans)
        {
            if(scan.empty() or std::any_of(scan.begin(), scan.end(), [&](auto ins) {
                   return ins->get_shape() != scan.front()->get_shape();
               }))
                return std::nullopt;
            std::vector<instruction_ref> rows;
            std::transform(scan.begin(), scan.end(), std::back_inserter(rows), [&](auto ins) {
                return mod->add_instruction(make_op("unsqueeze", {{"axes", {0}}}), ins);
            });
            results.push_back(rows.size() == 1
                                  ? rows.front()
                                  : mod->add_instruction(make_op("concat", {{"axis", 0}}), rows));
        }
        return results;
    }

    // A loop that only ends on its condition has no usable trip count, such as the tf2onnx export
    // of a while loop over the images of a batch. When the condition can be evaluated for every
    // iteration, the body is parsed into the parent module once per iteration instead of being
    // turned into a loop with the largest allowed trip count. The values that depend on the
    // iteration number are then known when the body is parsed. When it cannot be unrolled the
    // module and the parser are left as they were.
    static std::optional<std::vector<instruction_ref>>
    unroll(onnx_parser& parser,
           const onnx_parser::node_info& info,
           const std::vector<instruction_ref>& args,
           const onnx::GraphProto& body)
    {
        if(not args.at(1)->can_eval())
            return std::nullopt;
        // A loop that runs longer than the limit is cut short by it, as in the loop operator
        const auto limit =
            static_cast<std::size_t>(std::max<int64_t>(0, parser.limit_max_iterations));
        const auto max_iterations = std::min(max_unrolled_iterations, limit);

        auto* mod = info.mod;
        std::unordered_set<instruction_ref> existing;
        for(auto ins : iterator_for(*mod))
            existing.insert(ins);
        const auto saved_names         = parser.instructions;
        const auto saved_parent_inputs = parser.parent_input_nodes;

        std::optional<std::vector<instruction_ref>> result;
        try
        {
            result = unroll_body(parser, mod, args, body, max_iterations);
        }
        catch(const std::exception&)
        {
            // The loop operator parses the same body and reports an error that belongs to it
            result = std::nullopt;
        }
        if(result)
            return result;

        parser.instructions       = saved_names;
        parser.parent_input_nodes = saved_parent_inputs;
        std::vector<instruction_ref> added;
        for(auto ins : iterator_for(*mod))
        {
            if(not contains(existing, ins))
                added.push_back(ins);
        }
        // Instructions use the ones before them, so the last ones are removed first
        for(auto ins : reverse(added))
            mod->remove_instruction(ins);
        return std::nullopt;
    }

    std::vector<instruction_ref> parse(const op_desc& /*opd*/,
                                       onnx_parser& parser,
                                       const onnx_parser::node_info& info,
                                       std::vector<instruction_ref> args) const
    {
        // default value of the max_iter_num
        int64_t max_iterations = parser.max_loop_iterations;
        // iteration input is empty
        if(args.at(0)->name() == "undefined")
        {
            shape iter_s{shape::int64_type};
            args[0] = info.add_literal(literal(iter_s, {max_iterations}));
        }
        else
        {
            auto arg_iters = args.at(0)->eval();
            if(not arg_iters.empty())
            {
                max_iterations = arg_iters.at<int64_t>();
            }
        }

        const bool unbounded = max_iterations > parser.limit_max_iterations;

        // condition input is empty
        if(args.at(1)->name() == "undefined")
        {
            shape cond_s{shape::bool_type};
            args[1] = info.add_literal(literal(cond_s, {true}));
        }

        // retrieve the subgraph
        const auto& sub_graph = info.attributes.at("body").g();
        if(unbounded)
        {
            if(auto unrolled = unroll(parser, info, args, sub_graph))
                return *unrolled;
            // cap max_iter because loop uses static shapes with max_iter size and huge numbers
            // here can cause overflow
            log::warn() << "PARSE_LOOP max_iterations exceeds the maximum loop "
                           "iterations limit, it will be changed from "
                        << max_iterations << " to " << parser.limit_max_iterations << ".";
            max_iterations = parser.limit_max_iterations;
        }
        std::string mod_name  = info.name + "_loop";
        module_ref sub_mod    = parser.prog.create_module(mod_name);

        // parse the sub_graph
        (void)parser.parse_graph(sub_mod, sub_graph);

        auto ret = info.add_instruction(
            make_op("loop", {{"max_iterations", max_iterations}}), args, {sub_mod});
        auto out_s = ret->get_shape();
        assert(out_s.type() == shape::tuple_type);

        const auto& vec_shapes = out_s.sub_shapes();
        std::vector<instruction_ref> out_inss;
        for(std::size_t i = 0; i < vec_shapes.size(); ++i)
        {
            auto r = info.add_instruction(make_op("get_tuple_elem", {{"index", i}}), ret);
            out_inss.push_back(r);
        }

        return out_inss;
    }
};

} // namespace onnx
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
