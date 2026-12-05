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
#include <migraphx/onnx/onnx_parser.hpp>
#include <migraphx/onnx/op_parser.hpp>
#include <migraphx/fallthrough.hpp>
#include <migraphx/op/builder/op_builder.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/scope_guard.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/common.hpp>
#include <migraphx/type_traits.hpp>
#include <migraphx/float_equal.hpp>
#include <migraphx/file_buffer.hpp>
#include <migraphx/filesystem.hpp>
#include <migraphx/checked_ops.hpp>
#include <migraphx/op/unknown.hpp>
#include <migraphx/float8.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/env.hpp>
#include <migraphx/logger.hpp>
#include <onnx.pb.h>
#include <algorithm>
#include <cctype>
#include <iomanip>
#include <iterator>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace onnx {

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_TRACE_ONNX_PARSER)

static shape shape_from_dyn_dims(shape::type_t shape_type,
                                 const std::vector<shape::dynamic_dimension>& dyn_dims)
{
    if(std::all_of(dyn_dims.begin(), dyn_dims.end(), [](const auto& dd) { return dd.is_fixed(); }))
    {
        std::vector<std::size_t> dims;
        std::transform(dyn_dims.cbegin(),
                       dyn_dims.cend(),
                       std::back_inserter(dims),
                       [](const auto& d) { return d.get_interval().max; });
        return {shape_type, dims};
    }
    return {shape_type, dyn_dims};
}

static std::set<sym::scalar> sym_optimals(const shape::dynamic_dimension& dd)
{
    if(dd.optimals.has_value())
        return {dd.optimals->begin(), dd.optimals->end()};
    return {};
}

static onnx_parser::attribute_map get_attributes(const onnx::NodeProto& node)
{
    std::unordered_map<std::string, onnx::AttributeProto> result;
    for(auto&& attr : node.attribute())
    {
        result[attr.name()] = attr;
    }
    return result;
}

static literal create_literal(shape::type_t shape_type,
                              const std::vector<size_t>& dims,
                              const char* data,
                              std::size_t size)
{
    // empty input
    auto elem_num = std::accumulate(
        dims.begin(), dims.end(), std::size_t{1}, [](auto a, auto b) { return checked_mul(a, b); });
    if(elem_num == 0)
    {
        return literal{shape_type};
    }

    // in case of scalar constants in onnx file, use dims=1 to fill initializer data
    if(dims.empty())
        return literal::from_standard_buffer({shape_type}, data, size);
    return literal::from_standard_buffer({shape_type, dims}, data, size);
}

template <class T, MIGRAPHX_REQUIRES(not std::is_pointer<T>{})>
static literal create_literal(shape::type_t shape_type, const std::vector<size_t>& dims, T data)
{
    // empty input
    auto elem_num = std::accumulate(
        dims.begin(), dims.end(), std::size_t{1}, [](auto a, auto b) { return checked_mul(a, b); });
    if(elem_num == 0)
    {
        return literal{shape_type};
    }

    if(data.size() != elem_num)
        MIGRAPHX_THROW("PARSE_TENSOR: number of values " + std::to_string(data.size()) +
                       " does not match tensor elements " + std::to_string(elem_num));

    // scalar input
    if(dims.empty())
        return literal{{shape_type}, data.begin(), data.end()};
    return literal{{shape_type, dims}, data.begin(), data.end()};
}

template <class T>
static literal from_repeated(shape::type_t t, const T& r)
{
    std::size_t size = r.size();
    return literal{{t, {size}}, r.begin(), r.end()};
}

instruction_ref onnx_parser::node_info::make_contiguous(instruction_ref ins) const
{
    auto attr       = ins->get_operator().to_value();
    std::string key = "require_std_shape";
    if((attr.get(key, false)) or (not ins->get_shape().standard()))
    {
        return add_instruction(make_op("contiguous"), ins);
    }

    return ins;
}

instruction_ref onnx_parser::node_info::add_bias(const std::vector<instruction_ref>& args,
                                                 instruction_ref curr_ins,
                                                 uint64_t axis) const
{
    if(args.size() == 3)
    {
        instruction_ref bias_bcast;
        const auto& s = curr_ins->get_shape();
        if(s.symbolic())
        {
            bias_bcast = add_instruction(
                make_op("broadcast", {{"axis", axis}, {"out_dyn_dims", to_value(s.dyn_dims())}}),
                args[2],
                curr_ins);
        }
        else if(s.dynamic())
        {
            bias_bcast = add_instruction(make_op("broadcast", {{"axis", axis}}), args[2], curr_ins);
        }
        else
        {
            bias_bcast = add_instruction(
                make_op("broadcast", {{"axis", axis}, {"out_lens", s.lens()}}), args[2]);
        }
        return add_instruction(make_op("add"), curr_ins, bias_bcast);
    }
    return curr_ins;
}

instruction_ref onnx_parser::node_info::add_broadcastable_binary_op(const std::string& op_name,
                                                                    instruction_ref arg0,
                                                                    instruction_ref arg1) const
{
    return this->add_common_op(op_name, arg0, arg1);
}

/**
 * @brief A wrapper for insert_common_args(), which constructs an argument list
 * and inserts multibroadcast and convert ops to match inputs to a common shape and type
 * as required.  The requested operation is placed after the added multibroadcast and convert ops,
 * if any, so that their results are transparent to the programmer.
 *
 * Use add_common_op() to match input sizes when inputs may be
 *  either static or dynamic.
 *
 * @param op_name               string; Name of operation (op) to add; valid names are the same as
 * for make_op()
 *
 * @param inputs                vector of instruction_ref.  List of instructions for the new
 * operator.  Multibroadcast and convert operations, if needed, are deduced from these too.
 *
 * @return instruction_ref      Returns an instruction_ref which is the result of the requested
 * operation.
 *
 */
instruction_ref onnx_parser::node_info::add_common_op(const std::string& op_name,
                                                      std::vector<instruction_ref> inputs) const
{
    return migraphx::add_common_op(*mod, make_op(op_name), std::move(inputs));
}

instruction_ref
onnx_parser::node_info::add_instruction(const operation& op,
                                        const std::vector<instruction_ref>& args) const
{
    return mod->add_instruction(op, args);
}

instruction_ref onnx_parser::node_info::add_instruction(const operation& op,
                                                        const std::vector<instruction_ref>& args,
                                                        const std::vector<module_ref>& mods) const
{
    return mod->add_instruction(op, args, mods);
}

instruction_ref onnx_parser::node_info::add_literal(literal l) const
{
    return mod->add_literal(std::move(l));
}

onnx_parser::onnx_parser()
{
    // Add all registered op parsers
    for(auto&& name : get_op_parsers())
        ops.emplace(name, get_op_parser(name));
}

value onnx_parser::load_to_value(const std::string& name,
                                 const node_info& info,
                                 bool use_operation /*= true*/) const
{
    value v{};
    if(use_operation)
    {
        v = make_op(name).to_value();
    }
    else
    {
        v = op::builder::get_op_builder_value(name);
    }

    for(auto&& x : v)
    {
        if(info.attributes.count(x.get_key()) == 0)
            continue;
        literal s = parse_value(info.attributes.at(x.get_key()));
        if(x.is_array())
        {
            std::vector<value> values;
            s.visit([&](auto y) {
                std::transform(y.begin(), y.end(), std::back_inserter(values), [](auto z) {
                    return value(z);
                });
            });
            x = values;
        }
        else
        {
            s.visit([&](auto y) { x = y.front(); });
        }
    }
    return v;
}

operation onnx_parser::load(const std::string& name, const node_info& info) const
{
    auto op = make_op(name);
    op.from_value(load_to_value(name, info));
    return op;
}

void onnx_parser::parse_undefined(module* mod, const std::string& name)
{
    if(not contains(instructions, name))
    {
        auto ins           = mod->add_instruction(make_op("undefined"));
        instructions[name] = ins;
    }
}

static void warn_unresolved_dim_params(const onnx_parser& parser, const onnx::GraphProto& graph)
{
    if(parser.default_set)
        return;
    std::set<std::string> unresolved;
    for(const auto& input : graph.input())
    {
        if(contains(parser.map_input_dims, input.name()) or
           contains(parser.map_dyn_input_dims, input.name()))
            continue;
        for(const auto& d : input.type().tensor_type().shape().dim())
        {
            if(d.has_dim_param() and not contains(parser.dim_params, d.dim_param()))
                unresolved.insert(d.dim_param());
        }
    }
    if(unresolved.empty())
        return;
    log::warn() << "Model has unbound symbolic dimension(s): "
                << join_strings(std::move(unresolved), ", ") << ". These default to "
                << parser.default_dyn_dim_value << " and may cause unexpected behavior. "
                << "Try setting `--dim-param @<name> <value>` or `--input-dim @<input> <dims>` "
                   "if program compilation fails.";
}

void onnx_parser::parse_from(std::istream& is, std::string name)
{
    auto* mm         = prog.get_main_module();
    this->filename   = std::move(name);
    auto parent_path = fs::path(this->filename).parent_path();
    if(not parent_path.empty())
        this->path = parent_path.string();

    onnx::ModelProto model;
    if(model.ParseFromIstream(&is))
    {
        auto version  = get_opset_version(model);
        opset_version = (version == -1) ? opset_version : version;

        if(model.has_graph())
        {
            warn_unresolved_dim_params(*this, model.graph());
            (void)this->parse_graph(mm, model.graph());
        }
    }
    else
    {
        MIGRAPHX_THROW("PARSE_FROM: Failed reading onnx file: " + this->filename);
    }
}

void onnx_parser::parse_from(const void* data, std::size_t size)
{
    auto* mm = prog.get_main_module();
    onnx::ModelProto model;
    if(model.ParseFromArray(data, size))
    {
        auto version  = get_opset_version(model);
        opset_version = (version == -1) ? opset_version : version;

        if(model.has_graph())
        {
            warn_unresolved_dim_params(*this, model.graph());
            (void)this->parse_graph(mm, model.graph());
        }
    }
    else
    {
        MIGRAPHX_THROW("Failed reading onnx file.");
    }
}

int64_t onnx_parser::get_opset_version(const onnx::ModelProto& model)
{
    const auto& opset_import = model.opset_import();
    int64_t version          = -1;
    for(const auto& opset : opset_import)
    {
        if(opset.has_version())
        {
            version = std::max(version, opset.version());
        }
    }

    return version;
}

static bool is_type_packed_int4(const onnx::TensorProto& t)
{
    return t.data_type() == onnx::TensorProto::INT4 or t.data_type() == onnx::TensorProto::UINT4;
}

static std::unordered_map<std::string, instruction_ref>
parse_initializer(const onnx_parser& parser, module* mod, const onnx::GraphProto& graph)
{
    std::unordered_map<std::string, instruction_ref> mod_insts;
    for(auto&& f : graph.initializer())
    {
        if(enabled(MIGRAPHX_TRACE_ONNX_PARSER{}))
            std::cout << "initializer: " << f.name() << std::endl;
        // backup instructions in parent mod
        auto pt  = parser.parse_tensor(f);
        auto lit = mod->add_literal(pt);
        if(parser.use_debug_symbols)
            mod->add_debug_symbols(lit, {f.name()});

        if(is_type_packed_int4(f))
            lit = mod->add_instruction(migraphx::make_op("unpack_int4"), lit);

        mod_insts[f.name()] = lit;
        if(enabled(MIGRAPHX_TRACE_ONNX_PARSER{}))
            mod->debug_print(mod_insts[f.name()]);
    }
    return mod_insts;
}

static shape::dynamic_dimension dim_param_bounds(const onnx_parser& parser,
                                                 const std::string& dim_param,
                                                 const shape::dynamic_dimension* override_dim)
{
    if(override_dim != nullptr)
        return *override_dim;
    if(contains(parser.dim_params, dim_param))
        return parser.dim_params.at(dim_param);
    return parser.default_dyn_dim_value;
}

// Every occurrence of a repeated dim_param represents the same runtime extent. The first explicit
// constraint is inherited by unspecified occurrences; any other explicit constraint must match it
// exactly. If none is supplied, all occurrences use the default.
static std::unordered_map<std::string, shape::dynamic_dimension>
resolve_repeated_dim_params(const onnx_parser& parser,
                            const onnx::GraphProto& graph,
                            const std::unordered_map<std::string, instruction_ref>& initializers)
{
    std::unordered_map<std::string, std::size_t> occurrences;
    std::unordered_map<std::string, shape::dynamic_dimension> constraints;
    for(const auto& input : graph.input())
    {
        if(contains(initializers, input.name()))
            continue;
        const auto& model_dims = input.type().tensor_type().shape().dim();
        for(std::size_t axis = 0; axis < model_dims.size(); ++axis)
        {
            const auto& model_dim = model_dims.Get(axis);
            if(not model_dim.has_dim_param())
                continue;
            const auto& name = model_dim.dim_param();
            ++occurrences[name];

            std::optional<shape::dynamic_dimension> constraint;
            if(auto static_it = parser.map_input_dims.find(input.name());
               static_it != parser.map_input_dims.end() and axis < static_it->second.size())
            {
                const auto value = static_it->second.at(axis);
                constraint       = shape::dynamic_dimension{value, value};
            }
            else if(auto dynamic_it = parser.map_dyn_input_dims.find(input.name());
                    dynamic_it != parser.map_dyn_input_dims.end() and
                    axis < dynamic_it->second.size())
            {
                constraint = dynamic_it->second.at(axis);
            }
            else if(contains(parser.dim_params, name))
            {
                constraint = parser.dim_params.at(name);
            }
            if(not constraint.has_value())
                continue;

            auto [it, inserted] = constraints.emplace(name, *constraint);
            if(not inserted and it->second != *constraint)
            {
                MIGRAPHX_THROW("PARSE_GRAPH: Contradictory constraints for named dimension '" +
                               name + "': " + migraphx::to_string(it->second) + " and " +
                               migraphx::to_string(*constraint));
            }
        }
    }

    std::unordered_map<std::string, shape::dynamic_dimension> result;
    for(const auto& [name, count] : occurrences)
    {
        if(count < 2)
            continue;
        result.emplace(name,
                       contains(constraints, name) ? constraints.at(name)
                                                   : parser.default_dyn_dim_value);
    }
    return result;
}

static std::unordered_map<std::string, instruction_ref>
parse_inputs(onnx_parser& parser,
             module* mod,
             const onnx::GraphProto& graph,
             std::unordered_map<std::string, instruction_ref> mod_insts)
{
    const auto resolved_dim_params =
        parser.use_symbolic_shapes ? resolve_repeated_dim_params(parser, graph, mod_insts)
                                   : std::unordered_map<std::string, shape::dynamic_dimension>{};
    for(auto&& input : graph.input())
    {
        const std::string& name = input.name();
        // An input with an initializer has a default value, which a given value replaces
        bool has_default = contains(mod_insts, name);
        if(has_default and not contains(parser.map_input_values, name))
            continue;
        shape s;
        if(has_default)
        {
            s = mod_insts.at(name)->get_shape();
        }
        else
        {
            if(contains(parser.instructions, name))
            {
                MIGRAPHX_THROW("module \"" + mod->name() + "\" has parameter name \"" + name +
                               "\" existing in parent graph!");
            }

            if(parser.map_input_dims.count(name) > 0)
            {
                std::vector<std::size_t> dims = parser.map_input_dims.at(name);
                s                             = parser.parse_param_shape(input.type(), dims);
            }
            else if(parser.map_dyn_input_dims.count(name) > 0)
            {
                const auto& override_dims = parser.map_dyn_input_dims.at(name);
                if(parser.use_symbolic_shapes)
                {
                    // Name each overridden axis from the model's dim_param so it
                    // becomes a symbol; bounds/optimals come from the override.
                    s = parser.parse_param_shape(
                        input.type(), name, override_dims, resolved_dim_params);
                }
                else
                {
                    shape::type_t shape_type = get_type(input.type().tensor_type().elem_type());
                    s                        = shape_from_dyn_dims(shape_type, override_dims);
                }
            }
            else
            {
                s = parser.parse_param_shape(input.type(), name, {}, resolved_dim_params);
            }
        }
        if(contains(parser.map_input_values, name))
        {
            const auto& values = parser.map_input_values.at(name);
            if(s.dynamic())
                MIGRAPHX_THROW("PARSE_INPUTS: input \"" + name +
                               "\" with given values must have a static shape");
            if(values.size() != s.elements())
                MIGRAPHX_THROW("PARSE_INPUTS: input \"" + name + "\" has " +
                               std::to_string(s.elements()) + " elements, but " +
                               std::to_string(values.size()) + " values are given");
            mod_insts[name] = mod->add_literal(literal{s, values});
            continue;
        }
        mod_insts[name] = mod->add_parameter(name, s);
    }
    return mod_insts;
}

// Collect the names that nodes of a subgraph (or of its own subgraphs) read from an enclosing
// scope, which are not passed to the node as inputs
static void collect_outer_scope_inputs(const onnx::GraphProto& graph,
                                       std::unordered_set<std::string>& result)
{
    std::unordered_set<std::string> defined;
    auto name = [](const auto& x) { return x.name(); };
    std::transform(
        graph.input().begin(), graph.input().end(), std::inserter(defined, defined.end()), name);
    std::transform(graph.initializer().begin(),
                   graph.initializer().end(),
                   std::inserter(defined, defined.end()),
                   name);
    for(auto&& node : graph.node())
        defined.insert(node.output().begin(), node.output().end());

    std::unordered_set<std::string> used;
    for(auto&& node : graph.node())
    {
        used.insert(node.input().begin(), node.input().end());
        for(auto&& attr : node.attribute())
        {
            if(attr.has_g())
                collect_outer_scope_inputs(attr.g(), used);
        }
    }
    std::copy_if(used.begin(),
                 used.end(),
                 std::inserter(result, result.end()),
                 [&](const std::string& n) { return not n.empty() and not contains(defined, n); });
}

// The values a node reads through its subgraphs, so it has to be parsed after their producers
static std::unordered_set<std::string> get_implicit_inputs(const onnx::NodeProto& node)
{
    std::unordered_set<std::string> result;
    for(auto&& attr : node.attribute())
    {
        if(attr.has_g())
            collect_outer_scope_inputs(attr.g(), result);
    }
    return result;
}

struct node_maps
{
    std::unordered_map<std::string, std::vector<size_t>> input_to_node_map;
    std::unordered_map<size_t, std::vector<std::string>> node_to_output_map;
};

static node_maps create_node_maps(const onnx::GraphProto& graph)
{
    node_maps maps{};

    for(size_t node_index = 0; node_index < graph.node_size(); node_index++)
    {
        const onnx::NodeProto& node = graph.node(node_index);

        // To track actual node outputs, a future node will mention the current node's output
        // in its list of inputs. For example:
        // node A: outputs ["a_out"]
        // node B: inputs ["a_out"]
        // Here the output of node A is node B because "a_out" is the output of node A and
        // input of node B.
        // There can be multiple outputs, so if each new node sees an input already
        // in the map, then append to it.
        // In the prior example, if we add the following:
        // node C: inputs ["a_out"]
        // then we will have something like {"a_out": [node B, node C]} in our map.
        for(auto&& input : node.input())
        {
            if(input.empty())
                continue;
            maps.input_to_node_map[input].push_back(node_index);
        }
        // A subgraph reading a value from this graph depends on its producer as well
        for(auto&& input : get_implicit_inputs(node))
            maps.input_to_node_map[input].push_back(node_index);

        std::vector<std::string> node_outputs;
        std::transform(node.output().begin(),
                       node.output().end(),
                       std::back_inserter(node_outputs),
                       [](const auto& output) { return output; });

        // Use this second map to keep track of all references of the output names to be used
        // as inputs to future nodes.
        maps.node_to_output_map.emplace(node_index, std::move(node_outputs));
    }
    return maps;
}

static void traverse(std::vector<size_t>& sorted_nodes,
                     std::unordered_set<size_t>& visited_nodes,
                     const std::unordered_map<std::string, std::vector<size_t>>& input_to_node_map,
                     const std::unordered_map<size_t, std::vector<std::string>>& node_to_output_map,
                     size_t curr_node)
{
    if(contains(visited_nodes, curr_node))
        return;

    visited_nodes.insert(curr_node);

    for(const auto& out_node_name : node_to_output_map.at(curr_node))
    {
        // check if node output is used in graph
        if(not out_node_name.empty() and contains(input_to_node_map, out_node_name))
        {
            for(const auto& in_node_name : input_to_node_map.at(out_node_name))
                traverse(sorted_nodes,
                         visited_nodes,
                         input_to_node_map,
                         node_to_output_map,
                         in_node_name);
        }
    }
    sorted_nodes.insert(sorted_nodes.begin(), curr_node);
}

static std::vector<size_t> toposort(const onnx::GraphProto& graph)
{
    node_maps maps = create_node_maps(graph);

    std::vector<size_t> sorted_nodes;
    std::unordered_set<size_t> visited_nodes;

    for(size_t node_index = 0; node_index < graph.node_size(); node_index++)
    {
        traverse(sorted_nodes,
                 visited_nodes,
                 maps.input_to_node_map,
                 maps.node_to_output_map,
                 node_index);
    }

    return sorted_nodes;
}

static bool check_sorted(const onnx::GraphProto& graph,
                         std::unordered_set<std::string>& parent_input_nodes)
{
    std::unordered_set<std::string> visited_nodes;

    // first visit all graph inputs and initializers,
    // keep track globally since subgraph nodes may depend on parent inputs
    for(auto&& input : graph.input())
    {
        const std::string& input_name = input.name();

        // ONNX specification does not specify how to deal with the
        // scenario that a nested subgraph contains a parameter with the
        // same name in its parent graph.
        // In the current implementation, MIGraphX throws an exception for that.
        if(contains(parent_input_nodes, input_name))
            MIGRAPHX_THROW("subgraph \"" + graph.name() + "\" has parameter name \"" + input_name +
                           "\" existing in parent graph!");
        parent_input_nodes.insert(input_name);
    }

    for(auto&& initializer : graph.initializer())
    {
        parent_input_nodes.insert(initializer.name());
    }

    // propagate parent graph input nodes into visited nodes
    visited_nodes.insert(parent_input_nodes.begin(), parent_input_nodes.end());

    std::unordered_set<std::string> node_outputs;
    for(auto&& node : graph.node())
        node_outputs.insert(node.output().begin(), node.output().end());

    for(auto&& node : graph.node())
    {
        for(auto&& input : node.input())
        {
            // operators like resize can use empty strings to skip unused inputs
            if(not input.empty() and not contains(visited_nodes, input))
                return false;
        }
        // Values read by a subgraph must be produced before the node when they come from this graph
        auto implicit_inputs = get_implicit_inputs(node);
        if(std::any_of(implicit_inputs.begin(), implicit_inputs.end(), [&](const auto& input) {
               return contains(node_outputs, input) and not contains(visited_nodes, input);
           }))
            return false;
        // node outputs struct is used to keep track of currently visited nodes
        visited_nodes.insert(node.output().begin(), node.output().end());
    }
    return true;
}

static void set_return_ins_debug_symbols(module* mod,
                                         const std::vector<std::string>& prog_output_names,
                                         instruction_ref ret_ins)
{
    int num_width = std::to_string(prog_output_names.size() - 1).size();
    std::set<std::string> output_symbols;
    for(auto i : range(prog_output_names.size()))
    {
        std::ostringstream oss;
        oss << "@output_";
        oss << std::setw(num_width) << std::setfill('0') << i;
        oss << ":" << prog_output_names[i];
        output_symbols.insert(oss.str());
    }
    mod->add_debug_symbols(ret_ins, output_symbols);
}

static std::string make_node_debug_symbol(bool use_debug_symbols,
                                          const onnx::NodeProto& node,
                                          const std::string& node_name)
{
    if(not use_debug_symbols)
        return {};
    return node.name().empty() ? "migx_uid:" + node_name : node.name();
}

static void log_node_parse_exception(const onnx::NodeProto& node,
                                     const std::string& debug_symbol) noexcept
{
    try
    {
        if(debug_symbol.empty())
            return;
        log::debug() << "Exception thrown while parsing node '" << node.op_type()
                     << "' with debug symbols: " << debug_symbol;
    }
    // cppcheck-suppress migraphx-EmptyCatchStatement
    catch(...) // logging must not replace the original exception
    {
    }
}

std::vector<instruction_ref>
onnx_parser::parse_graph(module* mod, const onnx::GraphProto& graph, bool inlining)
{
    std::vector<size_t> node_indices(graph.node_size());

    if(check_sorted(graph, parent_input_nodes))
    {
        std::iota(node_indices.begin(), node_indices.end(), 0);
    }
    else
    {
        std::cerr << "Warning: onnx model is not topologically sorted. Attempting to sort..."
                  << std::endl;
        node_indices = toposort(graph);
    }

    std::unordered_map<std::string, instruction_ref> mod_insts =
        parse_initializer(*this, mod, graph);

    mod_insts = parse_inputs(*this, mod, graph, mod_insts);

    std::copy(mod_insts.begin(), mod_insts.end(), std::inserter(instructions, instructions.end()));

    for(auto& node_index : node_indices)
    {
        const onnx::NodeProto& node = graph.node(node_index);
        if(enabled(MIGRAPHX_TRACE_ONNX_PARSER{}))
        {
            std::cout << "operator: " << node.op_type() << '\t' << node.name() << std::endl;
            for(auto&& attr : node.attribute())
            {
                std::cout << "    " << attr.name() << " = " << to_string(attr) << std::endl;
            }
        }

        std::vector<instruction_ref> args;
        for(auto&& input : node.input())
        {
            if(input.empty())
            {
                this->parse_undefined(mod, input);
            }
            if(instructions.count(input) == 0)
            {
                MIGRAPHX_THROW("PARSE_GRAPH: invalid onnx file. Input \"" + input +
                               "\" is unavailable due to unordered nodes!");
            }
            args.push_back(instructions.at(input));
        }

        std::vector<instruction_ref> result;
        std::size_t output_num = node.output().size();
        std::string node_name =
            mod->name() + "_" + node.op_type() + "_" + std::to_string(mod->size());
        std::string debug_symbol = make_node_debug_symbol(this->use_debug_symbols, node, node_name);
        auto guard =
            on_scope_fail([&]() noexcept { log_node_parse_exception(node, debug_symbol); });
        if(ops.count(node.op_type()) == 0)
        {
            if(skip_unknown_operators)
                result.push_back(mod->add_instruction(op::unknown{node.op_type()}, args));
            else
                MIGRAPHX_THROW("Unknown operator: " + node.op_type());
        }
        else
        {
            result = ops[node.op_type()](
                *this,
                {get_attributes(node), output_num, node_name, mod, std::string{node.domain()}},
                args);
        }
        output_num = std::min<std::size_t>(output_num, result.size());
        std::transform(node.output().begin(),
                       node.output().begin() + output_num,
                       result.begin(),
                       std::inserter(instructions, instructions.end()),
                       [](auto&& x, auto&& y) { return std::make_pair(x, y); });
        std::vector<instruction_ref> added_instructions;
        if(this->use_debug_symbols or enabled(MIGRAPHX_TRACE_ONNX_PARSER{}))
        {
            added_instructions = get_added_instructions(args, result);
        }
        if(this->use_debug_symbols)
        {
            for(auto ins : added_instructions)
            {
                mod->add_debug_symbols(ins, {debug_symbol});
            }
        }
        if(enabled(MIGRAPHX_TRACE_ONNX_PARSER{}))
        {
            mod->debug_print(added_instructions);
        }
    }

    // Find instructions corresponding to the output
    auto prog_output = graph.output();
    std::vector<std::string> all_output_names;
    std::vector<std::string> prog_output_names;
    std::transform(prog_output.begin(),
                   prog_output.end(),
                   std::back_inserter(all_output_names),
                   [](auto& node) { return node.name(); });
    std::copy_if(
        all_output_names.begin(),
        all_output_names.end(),
        std::back_inserter(prog_output_names),
        [&](const auto& name) { return not(name.empty() or instructions.count(name) == 0); });

    std::vector<instruction_ref> output_ins;
    std::transform(prog_output_names.begin(),
                   prog_output_names.end(),
                   std::back_inserter(output_ins),
                   [&](const auto& name) { return instructions[name]; });

    if(not inlining)
    {
        // add the return instuction
        auto ret_ins = mod->add_return(output_ins);
        if(use_debug_symbols)
        {
            set_return_ins_debug_symbols(mod, prog_output_names, ret_ins);
        }
        // Remove instructions added in module (this is turned off for subgraph inlining)
        erase_if(instructions, [&](auto&& p) { return mod->has_instruction(p.second); });
    }

    return output_ins;
}

literal onnx_parser::parse_value(const onnx::AttributeProto& attr) const
{
    switch(attr.type())
    {
    case onnx::AttributeProto::FLOAT: return literal{attr.f()};
    case onnx::AttributeProto::INT: return literal{attr.i()};
    case onnx::AttributeProto::TENSOR: return parse_tensor(attr.t());
    case onnx::AttributeProto::FLOATS: return from_repeated(shape::float_type, attr.floats());
    case onnx::AttributeProto::INTS: return from_repeated(shape::int64_type, attr.ints());
    case onnx::AttributeProto::UNDEFINED:
    case onnx::AttributeProto::GRAPH:
    case onnx::AttributeProto::STRING:
    case onnx::AttributeProto::STRINGS:
    case onnx::AttributeProto::TENSORS:
    case onnx::AttributeProto::SPARSE_TENSOR:
    case onnx::AttributeProto::SPARSE_TENSORS:
    case onnx::AttributeProto::TYPE_PROTOS:
    case onnx::AttributeProto::TYPE_PROTO:
    case onnx::AttributeProto::GRAPHS: return {};
    }
    MIGRAPHX_THROW("PARSE_VALUE: Invalid attribute type " + std::to_string(attr.type()));
}

std::string onnx_parser::to_string(const onnx::AttributeProto& attr) const
{
    switch(attr.type())
    {
    case onnx::AttributeProto::FLOAT:
    case onnx::AttributeProto::INT:
    case onnx::AttributeProto::TENSOR:
    case onnx::AttributeProto::FLOATS:
    case onnx::AttributeProto::INTS: return migraphx::to_string(parse_value(attr));
    case onnx::AttributeProto::STRING: return attr.s();
    case onnx::AttributeProto::STRINGS: return to_string_range(attr.strings());
    case onnx::AttributeProto::UNDEFINED: return "UNDEFINED";
    case onnx::AttributeProto::GRAPH: return "GRAPH";
    case onnx::AttributeProto::TENSORS: return "TENSORS";
    case onnx::AttributeProto::SPARSE_TENSOR: return "SPARSE_TENSOR";
    case onnx::AttributeProto::SPARSE_TENSORS: return "SPARSE_TENSORS";
    case onnx::AttributeProto::TYPE_PROTOS: return "TYPE_PROTOS";
    case onnx::AttributeProto::TYPE_PROTO: return "TYPE_PROTO";
    case onnx::AttributeProto::GRAPHS: return "GRAPHS";
    }
    MIGRAPHX_THROW("TO_STRING: Invalid attribute type " + std::to_string(attr.type()));
}

static shape parse_tensor_shape(const onnx::TensorProto& t)
{
    std::vector<std::size_t> dims(t.dims().begin(), t.dims().end());
    if(is_type_packed_int4(t))
    {
        auto dim_n = dims.back();
        if(dim_n > 0 and (dim_n % 2 == 0))
            dims.back() = dim_n / 2; // int4-packed dimension converted to int8-sized units
        else
            MIGRAPHX_THROW("Int4: currently supports only even-sized packed tensors");
    }
    return shape{get_type(t.data_type()), dims};
}

static std::size_t parse_external_size(const std::string& value, const char* field)
{
    if(value.empty() or
       not std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isdigit(c); }))
        MIGRAPHX_THROW(std::string("Invalid ONNX external data ") + field + ": " + value);
    try
    {
        std::size_t pos    = 0;
        std::size_t parsed = std::stoull(value, &pos);
        if(pos != value.size())
            MIGRAPHX_THROW(std::string("Invalid ONNX external data ") + field + ": " + value);
        return parsed;
    }
    catch(const std::exception&)
    {
        MIGRAPHX_THROW(std::string("Invalid ONNX external data ") + field + ": " + value);
    }
}

// Lexically resolve '.' and '..' without touching the filesystem. The
// Filesystem TS (std::experimental::filesystem, used on some older toolchains)
// lacks weakly_canonical and path::lexically_relative, so normalize by hand.
static fs::path lexically_normalize(const fs::path& p)
{
    auto parts = std::accumulate(
        p.begin(), p.end(), std::vector<fs::path>{}, [](auto acc, const fs::path& part) {
            if(part == ".")
                return acc;
            if(part == ".." and not acc.empty() and acc.back() != "..")
                acc.pop_back();
            else
                acc.push_back(part);
            return acc;
        });
    return std::accumulate(parts.begin(),
                           parts.end(),
                           fs::path{},
                           [](fs::path acc, const auto& part) { return acc /= part; });
}

static fs::path resolve_external_data_path(const fs::path& base_dir, const fs::path& relative)
{
    const fs::path base     = lexically_normalize(base_dir);
    const fs::path resolved = lexically_normalize(base_dir / relative);
    // resolved must stay within base: base's components must be a strict prefix
    // of resolved's. A '..' that climbs out of base breaks the prefix match.
    const auto m = std::mismatch(base.begin(), base.end(), resolved.begin(), resolved.end());
    if(m.first != base.end() or m.second == resolved.end())
        MIGRAPHX_THROW("ONNX external data path escapes model directory: " + relative.string());
    return resolved;
}

literal onnx_parser::parse_tensor(const onnx::TensorProto& t) const
{
    auto tensor_shape         = parse_tensor_shape(t);
    const auto& dims          = tensor_shape.lens();
    auto type                 = tensor_shape.type();
    const auto& external_data = t.external_data();

    auto initializer = external_initializers.find(t.name());
    if(initializer != external_initializers.end())
    {
        const auto& [data, nbytes] = initializer->second;
        // onnx scalars have no dims, but create_literal stores them as one element
        auto expected_shape = dims.empty() ? shape{type} : tensor_shape;
        if(nbytes != expected_shape.bytes())
            MIGRAPHX_THROW("PARSE_TENSOR: external initializer \"" + t.name() + "\" has " +
                           std::to_string(nbytes) + " bytes, expected " +
                           std::to_string(expected_shape.bytes()) + " bytes for shape " +
                           migraphx::to_string(expected_shape));
        if(data == nullptr and nbytes != 0)
            MIGRAPHX_THROW("PARSE_TENSOR: external initializer \"" + t.name() + "\" has no data");
        return create_literal(type, dims, data, nbytes);
    }

    if(not external_data.empty())
    {
        if(tensor_shape.elements() == 0)
            return literal{type};

        const std::string& data_file = external_data.at(0).value();
        size_t num_data_fields       = external_data.size();
        size_t offset                = 0;
        size_t nbytes                = tensor_shape.bytes();

        if(num_data_fields > 1) // if offset field is present
        {
            offset = parse_external_size(t.external_data().at(1).value(), "offset");
        }
        if(num_data_fields > 2) // if nbytes field is present
        {
            nbytes = parse_external_size(t.external_data().at(2).value(), "length");
            // A length of 0 means the whole file, not a literal read of zero bytes.
            // ONNX Runtime stores a missing length as 0 (ExternalDataInfo::length_),
            // and the plugin EP copies that 0 into the proto. The tensor's own size
            // is the number of bytes to read.
            if(nbytes == 0)
                nbytes = tensor_shape.bytes();
        }
        if(nbytes != tensor_shape.bytes())
            MIGRAPHX_THROW("PARSE_TENSOR: external data length " + std::to_string(nbytes) + " of " +
                           t.name() + " does not match tensor bytes " +
                           std::to_string(tensor_shape.bytes()));

        const fs::path base_dir  = external_data_path.empty() ? path : fs::path{external_data_path};
        const fs::path data_path = resolve_external_data_path(base_dir, data_file);
        std::vector<char> raw_buffer = read_buffer(data_path, offset, nbytes);
        return create_literal(type, dims, raw_buffer.data(), raw_buffer.size());
    }

    if(t.has_raw_data())
    {
        const std::string& s = t.raw_data();
        return create_literal(type, dims, s.data(), s.size());
    }

    switch(t.data_type())
    {
    case onnx::TensorProto::BOOL:
        return create_literal(shape::bool_type, dims, t.int32_data());

        // INT4 or UINT4 operate as 8-bit buffers:
    case onnx::TensorProto::INT4: return create_literal(shape::int8_type, dims, t.int32_data());
    case onnx::TensorProto::UINT4: return create_literal(shape::uint8_type, dims, t.int32_data());

    case onnx::TensorProto::INT8: return create_literal(shape::int8_type, dims, t.int32_data());
    case onnx::TensorProto::UINT8: return create_literal(shape::uint8_type, dims, t.int32_data());

    case onnx::TensorProto::INT16: return create_literal(shape::int16_type, dims, t.int32_data());
    case onnx::TensorProto::UINT16: return create_literal(shape::uint16_type, dims, t.int32_data());

    case onnx::TensorProto::INT32: return create_literal(shape::int32_type, dims, t.int32_data());
    case onnx::TensorProto::UINT32:
        return create_literal(shape::uint32_type, dims, t.uint64_data());

    case onnx::TensorProto::INT64: return create_literal(shape::int64_type, dims, t.int64_data());
    case onnx::TensorProto::UINT64:
        return create_literal(shape::uint64_type, dims, t.uint64_data());

    case onnx::TensorProto::FLOAT16: {
        std::vector<uint16_t> data_uint16(t.int32_data().begin(), t.int32_data().end());
        std::vector<half> data_half;
        std::transform(data_uint16.begin(),
                       data_uint16.end(),
                       std::back_inserter(data_half),
                       [](uint16_t raw_val) { return *reinterpret_cast<half*>(&raw_val); });
        return create_literal(shape::half_type, dims, data_half);
    }

    case onnx::TensorProto::DOUBLE:
        return create_literal(shape::double_type, dims, t.double_data());

    case onnx::TensorProto::FLOAT: return create_literal(shape::float_type, dims, t.float_data());

    case onnx::TensorProto::FLOAT8E4M3FNUZ: {
        std::vector<int32_t> data_int32(t.int32_data().begin(), t.int32_data().end());
        std::vector<migraphx::fp8::fp8e4m3fnuz> data_fp8;
        std::transform(data_int32.begin(),
                       data_int32.end(),
                       std::back_inserter(data_fp8),
                       [](float raw_val) { return migraphx::fp8::fp8e4m3fnuz{raw_val}; });
        return create_literal(shape::fp8e4m3fnuz_type, dims, data_fp8);
    }

    case onnx::TensorProto::FLOAT8E5M2FNUZ:
    case onnx::TensorProto::FLOAT8E5M2:
    case onnx::TensorProto::FLOAT8E4M3FN:
    case onnx::TensorProto::UNDEFINED:
    case onnx::TensorProto::STRING:
    case onnx::TensorProto::COMPLEX64:
    case onnx::TensorProto::COMPLEX128: throw std::runtime_error("");
    }
    MIGRAPHX_THROW("PARSE_TENSOR: Invalid tensor type");
}

static shape::dynamic_dimension make_symbol(onnx_parser& parser,
                                            const std::string& sym_name,
                                            const shape::dynamic_dimension& bounds)
{
    if(bounds.is_fixed())
        return shape::dynamic_dimension{sym::lit(bounds.get_interval().min)};
    auto iv = bounds.get_interval();
    return shape::dynamic_dimension{
        sym::var(parser.symbol_names.resolve(sym_name), {iv.min, iv.max}, sym_optimals(bounds))};
}

static shape::dynamic_dimension resolve_dim(onnx_parser& parser,
                                            const shape::dynamic_dimension& bounds,
                                            const std::string& name,
                                            int axis)
{
    if(not parser.use_symbolic_shapes)
        return bounds;
    // A fixed bound is a constant, so emit it as a literal.
    if(bounds.is_fixed())
        return shape::dynamic_dimension{sym::lit(bounds.get_interval().min)};
    // A ranged bound becomes a per-axis symbol "<input>_d<axis>" (onnxruntime's scheme
    // for unnamed dims).
    return make_symbol(parser, name + "_d" + std::to_string(axis), bounds);
}

static shape::dynamic_dimension
resolve_default_dim(onnx_parser& parser, const std::string& name, int axis)
{
    return resolve_dim(parser, parser.default_dyn_dim_value, name, axis);
}

static shape::dynamic_dimension
map_dyn_dim(onnx_parser& parser,
            const onnx::TensorShapeProto::Dimension* model_dim,
            const shape::dynamic_dimension* override_dim,
            const std::string& name,
            int axis,
            const std::unordered_map<std::string, shape::dynamic_dimension>& resolved_dim_params)
{
    // An already-symbolic override carries its own expression; keep it verbatim.
    if(override_dim != nullptr and override_dim->is_symbolic())
        return *override_dim;
    if(model_dim != nullptr and model_dim->has_dim_param() and parser.use_symbolic_shapes and
       contains(resolved_dim_params, model_dim->dim_param()))
    {
        const auto& resolved = resolved_dim_params.at(model_dim->dim_param());
        if(resolved.is_symbolic())
            return resolved;
        return make_symbol(parser, model_dim->dim_param(), resolved);
    }
    if(model_dim != nullptr and model_dim->has_dim_param())
    {
        const auto& dim_param = model_dim->dim_param();
        if(parser.use_symbolic_shapes)
            return make_symbol(
                parser, dim_param, dim_param_bounds(parser, dim_param, override_dim));
        if(override_dim != nullptr)
            return *override_dim;
        if(contains(parser.dim_params, dim_param))
            return parser.dim_params.at(dim_param);
    }
    // An override replaces a model dim_value entirely.
    if(override_dim != nullptr)
        return resolve_dim(parser, *override_dim, name, axis);
    if(model_dim != nullptr and model_dim->has_dim_value())
    {
        // A non-positive dim_value is unspecified, so fall back to the default.
        if(model_dim->dim_value() <= 0)
            return resolve_default_dim(parser, name, axis);
        if(parser.use_symbolic_shapes)
            return shape::dynamic_dimension{sym::lit(model_dim->dim_value())};
        std::size_t tmp = model_dim->dim_value();
        return {tmp, tmp};
    }
    return resolve_default_dim(parser, name, axis);
}

// Resolve an input's dims; a map_dyn_input_dims override (if any) supplies bounds while
// the model supplies the symbol name.
shape onnx_parser::parse_param_shape(
    const onnx::TypeProto& t,
    const std::string& name,
    const std::vector<shape::dynamic_dimension>& override_dims,
    const std::unordered_map<std::string, shape::dynamic_dimension>& resolved_dim_params)
{
    shape::type_t shape_type = get_type(t.tensor_type().elem_type());
    auto&& tensor_dims       = t.tensor_type().shape().dim();
    // An override drives the rank (it may describe a model with no declared shape).
    std::size_t num_dims = override_dims.empty() ? tensor_dims.size() : override_dims.size();

    std::vector<shape::dynamic_dimension> dynamic_dims;
    transform(range(num_dims),
              std::back_inserter(dynamic_dims),
              [&](std::size_t axis) -> shape::dynamic_dimension {
                  const shape::dynamic_dimension* od =
                      axis < override_dims.size() ? &override_dims[axis] : nullptr;
                  const auto* d = axis < tensor_dims.size() ? &tensor_dims[axis] : nullptr;
                  return map_dyn_dim(*this, d, od, name, axis, resolved_dim_params);
              });

    if(dynamic_dims.empty())
        return {shape_type};
    return shape_from_dyn_dims(shape_type, dynamic_dims);
}

shape onnx_parser::parse_param_shape(const onnx::TypeProto& t,
                                     const std::vector<std::size_t>& input_dims) const
{
    shape::type_t shape_type = get_type(t.tensor_type().elem_type());
    if(input_dims.empty())
        return {shape_type};
    return {shape_type, input_dims};
}

shape::type_t get_type(int dtype)
{
    switch(dtype)
    {
    case 1: return shape::float_type;
    case 2: return shape::uint8_type;
    case 3: return shape::int8_type;
    case 4: return shape::uint16_type;
    case 5: return shape::int16_type;
    case 6: return shape::int32_type;
    case 7: return shape::int64_type;
    case 9: return shape::bool_type;
    case 10: return shape::half_type;
    case 11: return shape::double_type;
    case 12: return shape::uint32_type;
    case 13: return shape::uint64_type;
    case 18: return shape::fp8e4m3fnuz_type;
    case 21: return shape::uint8_type;
    case 22: return shape::int8_type;
    case 23: return shape::fp4x2_type;
    case 14:
    case 15:
    case 16: return shape::bf16_type;
    case 17:
    case 19:
    case 20:
    default: {
        MIGRAPHX_THROW("Prototensor data type " + std::to_string(dtype) + " not supported");
    }
    }
}

bool is_type_float(shape::type_t dtype)
{
    bool r = false;
    if(dtype == shape::float_type or dtype == shape::double_type or dtype == shape::half_type or
       dtype == shape::bf16_type)
    {
        r = true;
    }
    return r;
}

} // namespace onnx
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
