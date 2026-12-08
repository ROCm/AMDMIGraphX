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
#include <migraphx/inline_module.hpp>
#include <migraphx/program.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/builtin.hpp>
#include <migraphx/context.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/iterator_for.hpp>
#include <unordered_map>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

// A module can be evaluated at compile time when its instructions only depend on its
// parameters and on constants
static bool can_eval_module(const module& m)
{
    return all_of(iterator_for(m), [&](instruction_ref ins) {
        if(ins->name() == "@param")
            return ins->get_shape() != shape{};
        if(not ins->module_inputs().empty())
            return false;
        if(not contains({"@literal", "@return"}, ins->name()))
        {
            const auto& op = ins->get_operator();
            if(not is_context_free(op) or has_finalize(op))
                return false;
        }
        return all_of(ins->inputs(), [&](instruction_ref input) {
            return m.has_instruction(input) or input->can_eval();
        });
    });
}

static std::vector<argument> eval_module(const module& m,
                                         const std::unordered_map<std::string, argument>& params)
{
    std::unordered_map<instruction_ref, argument> results;
    for(auto ins : iterator_for(m))
    {
        if(ins->name() == "@param")
        {
            results[ins] = params.at(any_cast<builtin::param>(ins->get_operator()).parameter);
            continue;
        }
        if(ins->name() == "@literal")
        {
            results[ins] = ins->get_literal().get_argument();
            continue;
        }
        std::vector<argument> args;
        std::transform(ins->inputs().begin(),
                       ins->inputs().end(),
                       std::back_inserter(args),
                       [&](instruction_ref input) {
                           auto it = results.find(input);
                           // An input from outside of the module is a constant
                           return it == results.end() ? input->eval() : it->second;
                       });
        if(ins->name() == "@return")
            return args;
        results[ins] = ins->normalized_operator().compute(ins->get_shape(), args);
    }
    return {results.at(std::prev(m.end()))};
}

// Replace a loop that only depends on constants with the literals that it computes
static void eval_loop(module& m, instruction_ref ins)
{
    auto ins_outputs = ins->outputs();
    if(not all_of(ins_outputs, [](instruction_ref out) { return out->name() == "get_tuple_elem"; }))
        return;
    if(not can_eval_module(*ins->module_inputs().front()))
        return;

    std::vector<argument> args;
    std::transform(ins->inputs().begin(),
                   ins->inputs().end(),
                   std::back_inserter(args),
                   [](instruction_ref input) { return input->eval(); });
    if(any_of(args, [](const argument& arg) { return arg.empty(); }))
        return;

    // The scan outputs only have room for max_iterations iterations
    auto max_iterations = ins->get_operator().to_value().at("max_iterations").to<int64_t>();
    if(args.front().at<int64_t>() > max_iterations)
        return;

    context ctx{};
    auto run = [](module_ref& mod, const std::unordered_map<std::string, argument>& params) {
        return eval_module(*mod, params);
    };
    auto results = ins->get_operator()
                       .compute(ctx, ins->get_shape(), args, ins->module_inputs(), run)
                       .get_sub_objects();
    for(const auto& out : ins_outputs)
    {
        auto index         = out->get_operator().to_value().at("index").to<std::size_t>();
        const auto& result = results.at(index);
        m.replace_instruction(
            out, m.add_literal(literal::from_raw_buffer(result.get_shape(), result.data())));
    }
}

static void inline_submodule(module& m, instruction_ref ins, bool cond)
{
    const auto& mod_inputs = ins->module_inputs();
    const_module_ref smod  = cond ? mod_inputs.at(0) : mod_inputs.at(1);
    auto mod_outputs       = m.insert_instructions(ins, smod);

    auto ins_outputs = ins->outputs();
    assert(mod_outputs.size() >= ins_outputs.size());
    for(const auto& out : ins_outputs)
    {
        auto val = out->get_operator().to_value();
        assert(val.contains("index"));
        auto index = val.at("index").to<std::size_t>();
        m.replace_instruction(out, mod_outputs.at(index));
    }
}

void inline_module::apply(module& m) const
{
    for(auto ins : iterator_for(m))
    {
        if(ins->name() == "loop")
        {
            eval_loop(m, ins);
            continue;
        }
        if(ins->name() != "if")
            continue;

        auto arg_cond = ins->inputs().front()->eval();
        if(not arg_cond.empty())
        {
            bool cond = arg_cond.at<bool>();
            inline_submodule(m, ins, cond);
        }
    }
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
