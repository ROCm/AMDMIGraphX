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
#include <migraphx/pass_manager.hpp>
#include <migraphx/replace_allocate.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/program.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/param_utils.hpp>
#include <migraphx/output_iterator.hpp>
#include <migraphx/op/allocate.hpp>
#include <migraphx/logger.hpp>
#include <migraphx/optional.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/instruction_traversal.hpp>
#include <migraphx/shape_transform_descriptor.hpp>
#include <algorithm>
#include <map>
#include <numeric>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

namespace {

// A loop binds one output buffer to each value its body returns. A return that can alias several
// inputs, such as gpu::fixed_pad, which returns its input when there is nothing to pad, writes to
// its last one otherwise, so in a loop body only that one is the output buffer. The loop copies
// the result into it when the body returns another buffer.
std::vector<instruction_ref> get_alloc_aliases(const module& mod, bool one_buffer_per_return)
{
    auto returns = mod.get_returns();
    // Collect all allocation aliases from each return value
    std::vector<instruction_ref> alloc_aliases;
    // Use a join but perhaps a tuple output parameter might be better?
    std::transform(
        returns.begin(), returns.end(), join_back_inserter(alloc_aliases), [&](const auto& i) {
            auto aliases = instruction::get_output_alias(i, true);
            if(one_buffer_per_return and aliases.size() > 1)
                return resolve_output_aliases(aliases.back());
            return resolve_output_aliases(i);
        });
    return alloc_aliases;
}

// Create output parameter names
std::unordered_map<instruction_ref, std::string> create_output_names(const module& mod,
                                                                     bool one_buffer_per_return)
{
    std::unordered_map<instruction_ref, std::string> mod_output_names;
    auto alloc_aliases = get_alloc_aliases(mod, one_buffer_per_return);

    std::size_t index = 0;
    if(mod.name().empty())
    {
        // Single return with empty module name: all aliases get "output" or "output_N"
        if(alloc_aliases.size() == 1)
        {
            mod_output_names[alloc_aliases.front()] = "output";
        }
        else
        {
            for(auto ins : alloc_aliases)
            {
                mod_output_names[ins] = "output_" + std::to_string(index++);
            }
        }
    }
    // Preserve main module output buffer naming across migraphx versions
    else if(mod.name() == "main")
    {
        for(auto ins : alloc_aliases)
        {
            mod_output_names[ins] = mod.name() + ":#output_" + std::to_string(index++);
        }
    }
    else
    {
        for(auto ins : alloc_aliases)
        {
            mod_output_names[ins] = param_name(index++, mod.name() + ":#output_");
        }
    }

    return mod_output_names;
}

// Get debug symbols for output parameters from the `return` instruction
std::unordered_map<instruction_ref, std::set<std::string>>
get_output_debug_symbols(const module& mod, bool one_buffer_per_return)
{
    std::unordered_map<instruction_ref, std::set<std::string>> mod_output_debug_symbols;
    auto last_ins = std::prev(mod.end());
    if(mod.has_debug_symbols() and last_ins->name() == "@return" and
       not last_ins->get_debug_symbols().empty())
    {
        auto alloc_aliases = get_alloc_aliases(mod, one_buffer_per_return);

        std::size_t index          = 0;
        const auto& output_symbols = last_ins->get_debug_symbols();
        if(alloc_aliases.size() != output_symbols.size())
        {
            migraphx::log::warn()
                << "Size mismatch between output debug symbols and return allocation aliases.";
            return mod_output_debug_symbols;
        }
        for(const auto& os : range(output_symbols.begin(), output_symbols.end()))
        {
            mod_output_debug_symbols[alloc_aliases.at(index)].insert(os);
            ++index;
        }
        return mod_output_debug_symbols;
    }
    return mod_output_debug_symbols;
}

// Collect the shape transformations that are applied to the allocation at the end of `path` to
// produce the instruction at the start of it. An instruction that aliases its input without
// changing the shape is the identity transformation, which is recorded as a `contiguous` since the
// descriptor ignores it. This includes the operator writing into the allocation.
std::vector<operation> get_alias_transforms(const std::vector<instruction_ref>& path)
{
    std::vector<operation> ops;
    adjacent_transform(path.begin(),
                       path.end(),
                       std::back_inserter(ops),
                       [](instruction_ref ins, instruction_ref input) {
                           if(ins->get_shape() == input->get_shape())
                               return make_op("contiguous");
                           auto op = ins->normalized_operator();
                           // The descriptor records reshapes with the non-lazy operator
                           if(op.name() == "reshape_lazy")
                               return make_op("reshape", {{"dims", ins->get_shape().lens()}});
                           return op;
                       });
    std::reverse(ops.begin(), ops.end());
    return ops;
}

// Compute the shape that results from applying `ops` to `s`. Every operator must be an alias of
// its input, since a copy is what is being avoided, and it must preserve the number of elements so
// that every element of the buffer is written to exactly once.
optional<shape> compute_alias_view(const std::vector<operation>& ops, const shape& s)
{
    shape result = s;
    for(const auto& op : ops)
    {
        std::vector<shape> inputs = {result};
        if(op.output_alias(inputs).empty())
            return nullopt;
        try
        {
            result = op.compute_shape(inputs);
        }
        catch(const migraphx::exception&)
        {
            return nullopt;
        }
        if(result.elements() != s.elements())
            return nullopt;
    }
    return result;
}

// Compute the transformations that produce `alloc_shape` from `out_shape`, which is the inverse of
// `ops`.
optional<std::vector<operation>> invert_alias_transforms(const shape& alloc_shape,
                                                         const shape& out_shape,
                                                         const std::vector<operation>& ops)
{
    auto inverse = shape_transform_descriptor::create(alloc_shape.lens(), ops).invert();
    if(inverse.empty())
        return nullopt;
    auto result = inverse.generate();
    // Reshapes need to be lazy so the output buffer is aliased instead of copied
    std::transform(result.begin(), result.end(), result.begin(), [](const operation& op) {
        if(op.name() != "reshape")
            return op;
        return make_op("reshape_lazy", op.to_value());
    });
    // The transformations are only the inverse when they produce the same shape the operator
    // writes to, otherwise the buffer would be written to in a different order
    if(compute_alias_view(result, out_shape) != alloc_shape)
        return nullopt;
    return result;
}

// Rather than copying the result into the output buffer, transform the output buffer into the
// shape of the allocation and then write into it directly.
bool replace_alias_allocation(module& m, instruction_ref ins)
{
    auto path = get_alias_path(ins);
    std::vector<instruction_ref> aliases(path.begin(), path.end());
    auto alloc = aliases.back();
    if(alloc->name() != "allocate" or alloc->get_shape().any_of_dynamic())
        return false;
    // Each return value needs its own output parameter, so an allocation that is shared with
    // another return value still needs to be copied
    auto returns = m.get_returns();
    if(std::count_if(returns.begin(), returns.end(), [&](instruction_ref r) {
           return contains(instruction::get_output_alias(r), alloc);
       }) > 1)
        return false;
    auto inverse = invert_alias_transforms(
        alloc->get_shape(), ins->get_shape(), get_alias_transforms(aliases));
    if(not inverse.has_value())
        return false;
    auto out = m.insert_instruction(
        alloc, make_op("allocate", migraphx::value{{"shape", to_value(ins->get_shape())}}));
    out = std::accumulate(
        inverse->begin(), inverse->end(), out, [&](instruction_ref input, const operation& op) {
            return m.insert_instruction(alloc, op, input);
        });
    m.replace_instruction(alloc, out);
    return true;
}

// The caller of these modules binds every output to its own buffer (such as a loop body writing
// its scan outputs), so a returned parameter, literal or outer value, or a value returned twice,
// needs its own copy
bool is_output_bound_module_input(module_ref root, module_ref submodule)
{
    auto modules = root->get_sub_modules();
    modules.push_back(root);
    return any_of(modules, [&](module_ref mod) {
        return any_of(iterator_for(*mod), [&](instruction_ref ins) {
            return contains({"select_module", "gpu::loop"}, ins->name()) and
                   contains(ins->module_inputs(), submodule);
        });
    });
}

bool is_loop_body(module_ref root, module_ref submodule)
{
    auto modules = root->get_sub_modules();
    modules.push_back(root);
    return any_of(modules, [&](module_ref mod) {
        return any_of(iterator_for(*mod), [&](instruction_ref ins) {
            return ins->name() == "gpu::loop" and contains(ins->module_inputs(), submodule);
        });
    });
}

instruction_ref insert_output_copy(module& m,
                                   const allocation_model& model,
                                   instruction_ref pos,
                                   instruction_ref input)
{
    auto input_shape = input->get_shape();
    auto alloc_shape =
        input_shape.dynamic() ? shape{input_shape.type(), input_shape.max_lens()} : input_shape;
    auto output = m.insert_instruction(
        pos, make_op("allocate", migraphx::value{{"shape", to_value(alloc_shape)}}));
    if(input_shape.dynamic())
    {
        std::vector<int64_t> axes(input_shape.ndim());
        std::iota(axes.begin(), axes.end(), 0);
        auto dims = m.insert_instruction(
            pos, make_op("dimensions_of", {{"end", input_shape.ndim()}}), input);
        output = m.insert_instruction(
            pos,
            make_op("slice", {{"axes", axes}, {"starts", std::vector<int64_t>(axes.size(), 0)}}),
            output,
            dims);
    }
    return m.insert_instruction(pos, make_op(model.copy()), input, output);
}

void insert_copy(module& m,
                 const allocation_model& model,
                 bool copy_aliased_returns,
                 bool copy_constant_returns)
{
    // Rewriting a return can change the aliases of the other returns, so visit them in order
    std::unordered_set<instruction_ref> visited;
    for(auto ins : m.get_returns())
    {
        if(not visited.insert(ins).second)
            continue;
        if(ins->get_shape().any_of_dynamic())
            continue;
        if(ins->get_shape().type() != shape::tuple_type and ins->get_shape().elements() == 0)
        {
            auto alloc = m.insert_instruction(
                std::next(ins),
                make_op("allocate", migraphx::value{{"shape", to_value(ins->get_shape())}}));
            m.replace_instruction(ins, alloc);
            continue;
        }
        auto aliases = instruction::get_output_alias(ins);
        if(std::any_of(aliases.begin(), aliases.end(), [&](instruction_ref alias) {
               return alias->get_shape() == ins->get_shape();
           }))
            continue;
        if(replace_alias_allocation(m, ins))
            continue;
        auto insert_ins = std::next(ins);
        auto copy       = insert_output_copy(m, model, insert_ins, ins);
        m.replace_instruction(ins, copy);
    }

    if(not copy_aliased_returns)
        return;

    auto returns    = m.get_returns();
    auto return_ins = m.insert_end();
    std::unordered_set<instruction_ref> returned;
    bool changed = false;
    std::transform(returns.begin(), returns.end(), returns.begin(), [&](instruction_ref ins) {
        if(ins->get_shape().any_of_dynamic() and not ins->get_shape().dynamic())
            return ins;
        // A parameter is not written to an output buffer of this module. Nor is a literal or a
        // value of another module, which matters when the caller binds the outputs, as a loop
        // body; the root module returns those directly.
        bool constant = ins->name() == "@literal" or not m.has_instruction(ins);
        if(returned.insert(ins).second and ins->name() != "@param" and
           not(copy_constant_returns and constant))
            return ins;
        changed = true;
        return insert_output_copy(m, model, return_ins, ins);
    });
    if(changed)
        m.replace_return(returns);
}

void insert_submod_allocations(instruction_ref ins, module& mod, const allocation_model& model)
{
    std::vector<instruction_ref> inputs = ins->inputs();
    std::vector<module_ref> mod_args    = ins->module_inputs();

    std::map<std::string, shape> name_shapes;
    for(const auto& smod : mod_args)
    {
        auto ps = smod->get_parameter_shapes();
        name_shapes.insert(ps.begin(), ps.end());
    }

    for(const auto& pn : name_shapes)
    {
        const auto& s = pn.second;
        instruction_ref output{};
        output = mod.insert_instruction(ins, model.allocate(s));
        inputs.push_back(output);
    }

    mod.replace_instruction(ins, ins->get_operator(), inputs, mod_args);
}
} // namespace

void replace_allocate::apply(module_pass_manager& mpm) const
{
    module& m              = mpm.get_module();
    module_ref root_module = mpm.get_root_module();
    bool is_root           = *root_module == m;
    bool root_offload_copy = is_root ? this->offload_copy : false;
    // Adjust allocations before replacing
    for(auto ins : iterator_for(m))
    {
        // check if allocations from submodules need to be inserted
        // for now, only the "if" operator is affected
        if(ins->name() != "if")
            continue;
        insert_submod_allocations(ins, m, model);
    }
    if(not root_offload_copy and model.needs_out_params())
    {
        bool output_bound = is_output_bound_module_input(root_module, &m);
        insert_copy(m, model, is_root or output_bound, not is_root and output_bound);
    }
    bool loop_body                = not is_root and is_loop_body(root_module, &m);
    auto mod_output_names         = create_output_names(m, loop_body);
    auto mod_output_debug_symbols = get_output_debug_symbols(m, loop_body);
    for(auto ins : iterator_for(m))
    {
        if(ins->name() != "allocate")
            continue;

        auto s = ins->get_shape();
        if(not root_offload_copy and model.needs_out_params() and contains(mod_output_names, ins))
        {
            auto out_param = m.add_parameter(mod_output_names[ins], s);
            if(contains(mod_output_debug_symbols, ins))
            {
                m.add_debug_symbols(out_param, mod_output_debug_symbols[ins]);
            }
            m.replace_instruction(ins, out_param);
        }
        else
        {
            m.replace_instruction(ins,
                                  make_op(model.name(), migraphx::value{{"shape", to_value(s)}}));
        }
    }
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
