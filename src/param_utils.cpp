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
 *
 */
#include <migraphx/param_utils.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/builtin.hpp>
#include <migraphx/module.hpp>
#include <migraphx/op/if_op.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/ranges.hpp>
#include <algorithm>
#include <iterator>
#include <utility>
#include <map>
#include <cmath>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

std::string param_name(std::size_t i, const std::string& prefix)
{
    if(i < 10)
        return prefix + std::to_string(i);
    const std::size_t max_digits = 5;
    if(i >= std::pow(10, max_digits))
        MIGRAPHX_THROW("Too many parameters.");
    std::size_t n = log10(i) + 1;
    return prefix + ":" + std::string(max_digits - n, '0') + std::to_string(i);
}

void sort_params(std::vector<instruction_ref>& params)
{
    std::sort(params.begin(), params.end(), by(std::less<>{}, [](instruction_ref ins) {
                  const auto& param = any_cast<const builtin::param&>(ins->get_operator());
                  return param.parameter;
              }));
}

std::vector<if_call> get_if_calls(module_pass_manager& mpm)
{
    std::vector<if_call> calls;
    auto* branch = &mpm.get_module();
    for(auto* parent : mpm.get_parent_modules())
    {
        for(auto ins : iterator_for(*parent))
        {
            if(not contains(ins->module_inputs(), branch) or ins->name() != "if")
                continue;
            auto names       = op::if_op::get_parameter_names(ins->module_inputs());
            const auto& args = ins->inputs();
            if(names.size() + 1 != args.size())
                MIGRAPHX_THROW("IF: parameter count does not match arguments");
            auto& call = calls.emplace_back(if_call{parent, ins, {}});
            std::transform(names.begin(),
                           names.end(),
                           std::next(args.begin()),
                           std::inserter(call.args, call.args.end()),
                           [](const auto& name, auto arg) { return std::make_pair(name, arg); });
        }
    }
    return calls;
}

void if_call::update() const
{
    if(args.size() + 1 == ins->inputs().size())
        return;
    std::vector<instruction_ref> inputs{ins->inputs().front()};
    std::transform(args.begin(), args.end(), std::back_inserter(inputs), [](const auto& entry) {
        return entry.second;
    });
    parent->replace_instruction(ins, ins->get_operator(), inputs, ins->module_inputs());
}

template <class F>
static std::vector<instruction_ref>
find_inputs_impl(const std::unordered_map<instruction_ref, instruction_ref>& map_ins,
                 const_module_ref sub,
                 F parent_has)
{
    std::vector<instruction_ref> result;
    std::map<std::string, instruction_ref> names;
    for(auto&& [input, param] : map_ins)
    {
        if(sub != nullptr and not sub->has_instruction(param))
            continue;
        if(param->name() != "@param")
            continue;
        if(not parent_has(input))
            continue;
        auto v      = param->get_operator().to_value();
        auto name   = v.at("parameter").template to<std::string>();
        names[name] = input;
    }
    std::transform(names.begin(), names.end(), std::back_inserter(result), [](const auto& p) {
        return p.second;
    });
    assert(not sub or result.size() == sub->get_parameter_shapes().size());
    return result;
}

std::vector<instruction_ref>
find_inputs(const std::unordered_map<instruction_ref, instruction_ref>& map_ins,
            const_module_ref parent,
            const_module_ref sub)
{
    return find_inputs_impl(map_ins, sub, [&](instruction_ref ins) {
        if(parent == nullptr)
            return false;
        return parent->has_instruction(ins);
    });
}

std::vector<instruction_ref>
find_inputs(const std::unordered_map<instruction_ref, instruction_ref>& map_ins,
            const std::unordered_set<instruction_ref>& parent_instructions,
            const_module_ref sub)
{
    return find_inputs_impl(
        map_ins, sub, [&](instruction_ref ins) { return contains(parent_instructions, ins); });
}

std::vector<instruction_ref>
find_inputs(const std::unordered_map<instruction_ref, instruction_ref>& map_ins,
            const std::vector<const_module_ref>& scope,
            const_module_ref sub)
{
    return find_inputs_impl(map_ins, sub, [&](instruction_ref ins) {
        return std::any_of(scope.begin(), scope.end(), [&](const_module_ref m) {
            return m->has_instruction(ins);
        });
    });
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
