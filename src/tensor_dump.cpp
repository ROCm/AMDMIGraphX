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
#include <migraphx/tensor_dump.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/json.hpp>
#include <migraphx/logger.hpp>
#include <migraphx/module.hpp>
#include <migraphx/program.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/value.hpp>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <iterator>
#include <optional>
#include <regex>
#include <unordered_map>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

namespace {

constexpr const char* manifest_name = "tensors.tsv";

// The first eleven columns are the ones of the HIP-EP post-fusion dump, in the same order.
constexpr const char* manifest_header =
    "sequence\tkernel_kind\tkernel_id\tstage\tindex\tdtype\tdims\tbytes\tfile\tonnx_name\t"
    "provenance\tbackend\texecution_id\tinvocation_id\tmodule\tinstruction_id\tkernel_name\t"
    "strides\tlayout\tgraph_scope\tonnx_node_origins\tonnx_output_index\tonnx_values\tinput_source";

struct instruction_location
{
    std::string module_name;
    std::size_t index = 0;
};

struct kernel_info
{
    bool dumpable = false;
    bool selected = false;
    // A constant of the program (`@literal`).
    bool constant = false;
    // The result holds nothing before the instruction that fills it has run: an allocation, a
    // scratch `load`, or an output parameter of the program.
    bool uninitialized = false;
    // Index of the argument that a code object writes its result to, if it says so.
    std::optional<std::size_t> output_arg;
    std::string kind;
    std::string name;
    std::string id;
    std::string module_name;
    std::string instruction_id;
};

// Anything outside [A-Za-z0-9_-] becomes '_', so a name cannot leave the directory.
std::string sanitize(const std::string& text, std::size_t max_len)
{
    std::string result;
    result.reserve(std::min(text.size(), max_len));
    std::transform(text.begin(),
                   text.begin() + std::min(text.size(), max_len),
                   std::back_inserter(result),
                   [](char c) {
                       const bool ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or
                                       (c >= '0' and c <= '9') or c == '_' or c == '-';
                       return ok ? c : '_';
                   });
    return result;
}

// A free text field of the manifest: it must not break the tab separated rows.
std::string manifest_field(std::string text)
{
    std::replace_if(
        text.begin(), text.end(), [](char c) { return c == '\t' or c == '\n' or c == '\r'; }, ' ');
    return text;
}

// The reference target wraps every operator in `ref::op`; look through it, so the dump names the
// operator that runs.
struct effective_operator
{
    std::string name;
    value attributes;
};

effective_operator effective_op(instruction_ref ins)
{
    auto v = ins->get_operator().to_value();
    if(ins->name() == "ref::op" and v.contains("name") and v.contains("operator"))
        return {v.at("name").to<std::string>(), v.at("operator")};
    return {ins->name(), v};
}

std::string code_object_symbol(const effective_operator& op)
{
    if(op.attributes.contains("symbol_name") and op.attributes.at("symbol_name").is_string())
        return op.attributes.at("symbol_name").to<std::string>();
    return {};
}

// The exact source values of one component of the result of an instruction. A tuple is split by
// its `get_tuple_elem` users: such a user has the value of the component, so the names it carries
// are the names of the component. A tuple with nested tuples is not resolved.
std::vector<value_origin>
origins_of_component(instruction_ref ins, std::size_t component, bool is_tuple, bool nested_tuple)
{
    if(not is_tuple)
        return ins->get_value_origins();
    std::vector<value_origin> result;
    if(nested_tuple)
        return result;
    for(auto user : ins->outputs())
    {
        const auto op = effective_op(user);
        if(op.name != "get_tuple_elem" or not op.attributes.contains("index") or
           op.attributes.at("index").to<std::size_t>() != component)
            continue;
        for(const auto& origin : user->get_value_origins())
        {
            auto it = std::find_if(result.begin(), result.end(), [&](const value_origin& known) {
                return known.same_value(origin);
            });
            if(it == result.end())
                result.push_back(origin);
            else if(origin.status < it->status)
                *it = origin;
        }
    }
    return result;
}

std::string origins_json(const std::vector<value_origin>& origins)
{
    std::vector<value> items;
    std::transform(origins.begin(), origins.end(), std::back_inserter(items), [](const auto& o) {
        value v;
        v["scope"]        = o.scope;
        v["name"]         = o.name;
        v["output_index"] = o.output_index;
        v["producer"]     = o.producer;
        v["status"]       = to_string(o.status);
        return v;
    });
    value array = items;
    return to_json_string(array);
}

// The kind comes from what the instruction is, never from a name that a pass could have copied:
//   RMT      a code object whose symbol was made by rocMLIR (`mlir_` prefix)
//   CUSTOM   any other code object (a kernel compiled from the MIGraphX HIP sources)
//   LIBRARY  any other `gpu::` or `hip::` instruction (a vendor library or a runtime call)
//   OTHER    an instruction of another target, for example the reference target
std::string classify_kernel(const std::string& op_name, const std::string& symbol)
{
    if(op_name == "gpu::code_object")
        return starts_with(symbol, "mlir_") ? "RMT" : "CUSTOM";
    if(starts_with(op_name, "gpu::") or starts_with(op_name, "hip::"))
        return "LIBRARY";
    return "OTHER";
}

bool never_dumped(const std::string& op_name)
{
    // Builtins are not results of a kernel, and an allocation (allocate, hip::allocate,
    // hip::hip_allocate_memory, ...) holds undefined values.
    return op_name.empty() or op_name.front() == '@' or contains(op_name, "allocate");
}

std::string join_sizes(const std::vector<std::size_t>& v)
{
    std::vector<std::string> parts;
    std::transform(v.begin(), v.end(), std::back_inserter(parts), [](std::size_t x) {
        return std::to_string(x);
    });
    return join_strings(parts, ",");
}

void flatten_tuple(const argument& a, std::vector<argument>& out)
{
    if(a.get_shape().type() != shape::tuple_type)
    {
        out.push_back(a);
        return;
    }
    for(const auto& sub : a.get_sub_objects())
        flatten_tuple(sub, out);
}

} // namespace

std::string tensor_dump_dtype_name(shape::type_t t)
{
    switch(t)
    {
    case shape::bool_type: return "bool";
    case shape::half_type: return "f16";
    case shape::float_type: return "f32";
    case shape::double_type: return "f64";
    case shape::uint8_type: return "u8";
    case shape::int8_type: return "i8";
    case shape::uint16_type: return "u16";
    case shape::int16_type: return "i16";
    case shape::int32_type: return "i32";
    case shape::int64_type: return "i64";
    case shape::uint32_type: return "u32";
    case shape::uint64_type: return "u64";
    case shape::fp8e4m3fnuz_type: return "f8e4m3fnuz";
    case shape::fp8e4m3fn_type: return "f8e4m3fn";
    case shape::fp8e5m2_type: return "f8e5m2";
    case shape::bf16_type: return "bf16";
    case shape::fp8e5m2fnuz_type: return "f8e5m2fnuz";
    case shape::tuple_type: break;
    }
    MIGRAPHX_THROW("TENSOR_DUMP: a tuple has no element type");
}

std::vector<char> gather_logical_row_major(const argument& a)
{
    const auto& s = a.get_shape();
    if(s.dynamic())
        MIGRAPHX_THROW("TENSOR_DUMP: cannot dump a tensor of dynamic shape " + to_string(s));
    if(s.type() == shape::tuple_type)
        MIGRAPHX_THROW("TENSOR_DUMP: cannot gather a tuple");

    const std::size_t esize = s.type_size();
    const auto& lens        = s.lens();
    const auto& strides     = s.strides();
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();

    // Checked arithmetic: a corrupt shape must not turn into an out-of-bounds read.
    std::size_t nelements = 1;
    for(auto len : lens)
    {
        if(len != 0 and nelements > max_size / len)
            MIGRAPHX_THROW("TENSOR_DUMP: element count overflows for shape " + to_string(s));
        nelements *= len;
    }
    if(nelements == 0)
        return {};
    if(esize == 0 or nelements > max_size / esize)
        MIGRAPHX_THROW("TENSOR_DUMP: byte size overflows for shape " + to_string(s));
    // An argument can be non-empty and still point at nothing, for example an outline.
    if(a.empty() or a.data() == nullptr)
        MIGRAPHX_THROW("TENSOR_DUMP: tensor of shape " + to_string(s) + " has no data");

    // Largest element offset that the shape can reach.
    std::size_t last = 0;
    for(std::size_t d = 0; d < lens.size(); d++)
    {
        const std::size_t extent = lens[d] - 1;
        if(strides[d] != 0 and extent > max_size / strides[d])
            MIGRAPHX_THROW("TENSOR_DUMP: strides overflow for shape " + to_string(s));
        const std::size_t step = extent * strides[d];
        if(last > max_size - step)
            MIGRAPHX_THROW("TENSOR_DUMP: strides overflow for shape " + to_string(s));
        last += step;
    }
    if(last >= max_size / esize or (last + 1) * esize > s.bytes())
        MIGRAPHX_THROW("TENSOR_DUMP: shape " + to_string(s) + " reaches outside of its buffer");

    std::vector<char> result(nelements * esize);
    const char* src = a.data();
    if(s.standard())
    {
        std::memcpy(result.data(), src, result.size());
        return result;
    }

    // Walk the elements in row-major order, keeping the source offset up to date.
    std::vector<std::size_t> index(lens.size(), 0);
    std::size_t offset = 0;
    char* dst          = result.data();
    for(std::size_t i = 0; i < nelements; i++)
    {
        std::memcpy(dst, src + offset * esize, esize);
        dst += esize;
        for(std::size_t d = lens.size(); d > 0; d--)
        {
            const std::size_t k = d - 1;
            index[k]++;
            offset += strides[k];
            if(index[k] < lens[k])
                break;
            offset -= strides[k] * lens[k];
            index[k] = 0;
        }
    }
    return result;
}

struct tensor_dump_sink::impl
{
    tensor_dump_options options;
    std::optional<std::regex> include;
    std::optional<std::regex> exclude;
    std::unordered_map<instruction_ref, instruction_location> locations;
    std::unordered_map<instruction_ref, kernel_info> infos;
    std::unordered_map<instruction_ref, std::size_t> invocations;
    std::ofstream manifest;
    std::mutex mutex;
    std::size_t sequence     = 0;
    std::size_t execution_id = 0;
    bool execution_started   = false;
    std::size_t tensors      = 0;
    std::size_t bytes        = 0;

    static std::optional<std::regex> make_regex(const std::string& pattern, const char* what)
    {
        if(pattern.empty())
            return std::nullopt;
        try
        {
            return std::regex(pattern, std::regex::ECMAScript);
        }
        catch(const std::regex_error& e)
        {
            MIGRAPHX_THROW("TENSOR_DUMP: invalid " + std::string{what} + " pattern '" + pattern +
                           "': " + e.what());
        }
    }

    impl(const program& p, tensor_dump_options opts) : options(std::move(opts))
    {
        if(options.directory.empty())
            MIGRAPHX_THROW("TENSOR_DUMP: no dump directory given");
        include = make_regex(options.include, "include");
        exclude = make_regex(options.exclude, "exclude");

        for(const auto* mod : p.get_modules())
        {
            std::size_t index = 0;
            for(auto ins : iterator_for(*mod))
                locations[ins] = {mod->name(), index++};
        }

        std::error_code ec;
        fs::create_directories(options.directory, ec);
        if(ec)
            MIGRAPHX_THROW("TENSOR_DUMP: cannot create directory " + options.directory.string() +
                           ": " + ec.message());
        const auto manifest_path = options.directory / manifest_name;
        if(fs::exists(manifest_path))
            MIGRAPHX_THROW("TENSOR_DUMP: " + manifest_path.string() +
                           " already exists; use an empty directory so runs are not mixed");
        manifest.open(manifest_path, std::ios::binary | std::ios::trunc);
        if(not manifest)
            MIGRAPHX_THROW("TENSOR_DUMP: cannot open " + manifest_path.string());
        manifest << manifest_header << '\n';
        manifest.flush();
    }

    kernel_info describe(instruction_ref ins) const
    {
        kernel_info info;
        const auto op       = effective_op(ins);
        const auto& op_name = op.name;
        const auto symbol   = op_name == "gpu::code_object" ? code_object_symbol(op) : "";
        info.dumpable       = not never_dumped(op_name);
        info.constant       = op_name == "@literal";
        info.uninitialized =
            contains(op_name, "allocate") or op_name == "load" or op_name == "@outline" or
            op_name == "@comment" or
            (op_name == "@param" and op.attributes.contains("parameter") and
             starts_with(op.attributes.at("parameter").to<std::string>(), "main:#output_"));
        if(op_name == "gpu::code_object" and op.attributes.contains("output_arg") and
           op.attributes.at("output_arg").to<std::int64_t>() >= 0)
            info.output_arg = op.attributes.at("output_arg").to<std::size_t>();
        info.kind = classify_kernel(op_name, symbol);
        info.name = symbol.empty() ? op_name : symbol;
        auto it   = locations.find(ins);
        if(it == locations.end())
        {
            info.module_name    = "unknown";
            info.instruction_id = "unknown";
        }
        else
        {
            info.module_name    = it->second.module_name;
            info.instruction_id = std::to_string(it->second.index);
        }
        info.id       = info.module_name + "_" + info.instruction_id + "_" + info.name;
        info.selected = info.dumpable and selected(op_name, info);
        return info;
    }

    bool selected(const std::string& op_name, const kernel_info& info) const
    {
        if(options.code_objects_only and op_name != "gpu::code_object")
            return false;
        if(include and not std::regex_search(info.id, *include))
            return false;
        if(exclude and std::regex_search(info.id, *exclude))
            return false;
        return true;
    }

    [[noreturn]] static void fail(const std::string& what, const std::string& reason)
    {
        MIGRAPHX_THROW("TENSOR_DUMP: " + what + ": " + reason);
    }

    const kernel_info& info_of(instruction_ref ins)
    {
        auto cached = infos.find(ins);
        if(cached == infos.end())
            cached = infos.emplace(ins, describe(ins)).first;
        return cached->second;
    }

    // Writes one tensor of an instruction. `source` is the instruction whose names and debug
    // symbols describe the tensor: the instruction itself for an output, the producer for an input.
    // The caller holds the mutex.
    void write_tensor(instruction_ref source,
                      const kernel_info& info,
                      const argument& tensor,
                      const std::string& stage,
                      std::size_t tensor_index,
                      const std::vector<value_origin>& value_origins,
                      std::size_t invocation,
                      const std::string& input_source)
    {
        const auto& s = tensor.get_shape();
        const std::string what =
            info.id + " " + stage + " " + std::to_string(tensor_index) + " " + to_string(s);
        if(s.dynamic())
            fail(what, "dynamic shapes cannot be dumped");
        const std::size_t nbytes = s.elements() * s.type_size();
        if(nbytes > options.max_tensor_bytes)
            fail(what,
                 std::to_string(nbytes) + " bytes exceed the limit of " +
                     std::to_string(options.max_tensor_bytes) + " bytes per tensor");
        if(nbytes > options.max_total_bytes or bytes > options.max_total_bytes - nbytes)
            fail(what,
                 "the dump would exceed the limit of " + std::to_string(options.max_total_bytes) +
                     " bytes in total");

        const auto data         = gather_logical_row_major(tensor);
        const std::size_t seq   = sequence++;
        const std::string dtype = tensor_dump_dtype_name(s.type());
        const std::string file  = [&] {
            std::string seq_text = std::to_string(seq);
            seq_text.insert(0, seq_text.size() < 10 ? 10 - seq_text.size() : 0, '0');
            return seq_text + "_" + sanitize(info.kind, 16) + "_" + sanitize(info.id, 96) + "_" +
                   stage + "_" + std::to_string(tensor_index) + ".bin";
        }();
        const auto path = options.directory / file;
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            if(out)
                out.write(data.data(), static_cast<std::streamsize>(data.size()));
            out.flush();
            if(not out)
            {
                std::error_code ec;
                fs::remove(path, ec);
                fail(what, "cannot write " + path.string());
            }
        }

        const auto& symbols       = source->get_debug_symbols();
        const std::string origins = manifest_field(join_strings(symbols, ","));
        // The strongest exact name is the one to compare by; the others are aliases of it.
        auto primary =
            std::min_element(value_origins.begin(),
                             value_origins.end(),
                             [](const auto& x, const auto& y) { return x.status < y.status; });
        std::string provenance = symbols.empty() ? "unresolved" : "node_origin_only";
        if(primary != value_origins.end())
            provenance = to_string(primary->status);

        std::vector<std::string> row;
        row.push_back(std::to_string(seq));
        row.push_back(info.kind);
        row.push_back(manifest_field(info.id));
        row.push_back(stage);
        row.push_back(std::to_string(tensor_index));
        row.push_back(dtype);
        row.push_back(join_sizes(s.lens()));
        row.push_back(std::to_string(data.size()));
        row.push_back(file);
        row.push_back(primary == value_origins.end() ? "" : manifest_field(primary->name));
        row.push_back(provenance);
        row.push_back("migraphx");
        row.push_back(std::to_string(execution_id));
        row.push_back(std::to_string(invocation));
        row.push_back(manifest_field(info.module_name));
        row.push_back(info.instruction_id);
        row.push_back(manifest_field(info.name));
        row.push_back(join_sizes(s.strides()));
        row.push_back("logical_row_major");
        row.push_back(primary == value_origins.end() ? "" : manifest_field(primary->scope));
        row.push_back(origins);
        row.push_back(primary == value_origins.end() ? "" : std::to_string(primary->output_index));
        row.push_back(value_origins.empty() ? "" : manifest_field(origins_json(value_origins)));
        row.push_back(input_source);
        manifest << join_strings(row, "\t") << '\n';
        manifest.flush();
        if(not manifest)
            fail(what, "cannot append to " + (options.directory / manifest_name).string());

        tensors++;
        bytes += data.size();
    }

    void dump(instruction_ref ins, const argument& output)
    {
        if(output.empty())
            return;

        std::lock_guard<std::mutex> lock(mutex);
        const auto& info = info_of(ins);
        if(not info.selected)
            return;

        std::vector<argument> parts;
        flatten_tuple(output, parts);
        const bool is_tuple    = output.get_shape().type() == shape::tuple_type;
        const auto& sub_shapes = output.get_shape().sub_shapes();
        const bool nested = std::any_of(sub_shapes.begin(), sub_shapes.end(), [](const shape& sub) {
            return sub.type() == shape::tuple_type;
        });

        const std::size_t invocation = invocations[ins]++;
        for(std::size_t i = 0; i < parts.size(); i++)
        {
            guarded([&] {
                write_tensor(ins,
                             info,
                             parts[i],
                             "output",
                             i,
                             origins_of_component(ins, i, is_tuple, nested),
                             invocation,
                             "");
            });
        }
    }

    // Runs one write under the error policy.
    template <class F>
    void guarded(F f) const
    {
        try
        {
            f();
        }
        catch(const std::exception& e)
        {
            if(options.on_error == tensor_dump_error_policy::fail)
                throw;
            log::warn() << e.what();
        }
    }

    bool wants_inputs(instruction_ref ins)
    {
        std::lock_guard<std::mutex> lock(mutex);
        return options.dump_inputs and info_of(ins).selected;
    }

    // Writes the inputs of an instruction that is about to run, as they are before it touches
    // them. Inputs that hold nothing yet (allocations, scratch memory, output parameters, the
    // argument a code object writes to), constants (unless asked for), and tuples are skipped.
    void dump_inputs(instruction_ref ins, const std::vector<argument>& inputs)
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto& info = info_of(ins);
        if(not options.dump_inputs or not info.selected)
            return;
        const auto& producers        = ins->inputs();
        const std::size_t invocation = invocations[ins]; // the run that is about to start
        for(std::size_t k = 0; k < inputs.size() and k < producers.size(); k++)
        {
            const auto& arg = inputs[k];
            if(arg.empty() or arg.get_shape().type() == shape::tuple_type or arg.data() == nullptr)
                continue;
            const auto& producer = info_of(producers[k]);
            if(producer.uninitialized or
               (producer.constant and not options.include_constant_inputs))
                continue;
            if(info.output_arg and *info.output_arg == k)
                continue;
            guarded([&] {
                write_tensor(producers[k],
                             info,
                             arg,
                             "input",
                             k,
                             producers[k]->get_value_origins(),
                             invocation,
                             "snapshot");
            });
        }
    }
};

tensor_dump_sink::tensor_dump_sink(const program& p, tensor_dump_options options)
    : state(std::make_shared<impl>(p, std::move(options)))
{
}

void tensor_dump_sink::begin_execution()
{
    std::lock_guard<std::mutex> lock(state->mutex);
    if(state->execution_started)
        state->execution_id++;
    state->execution_started = true;
    state->invocations.clear();
}

void tensor_dump_sink::operator()(instruction_ref ins, const argument& output) const
{
    state->dump(ins, output);
}

void tensor_dump_sink::attach(execution_environment& env) const
{
    env.trace = trace_callback();
    if(not state->options.dump_inputs)
        return;
    env.select_inputs = [s = state](instruction_ref ins) { return s->wants_inputs(ins); };
    env.trace_inputs  = [s = state](instruction_ref ins, const std::vector<argument>& inputs) {
        s->dump_inputs(ins, inputs);
    };
}

std::function<void(instruction_ref, const argument&)> tensor_dump_sink::trace_callback() const
{
    return [s = state](instruction_ref ins, const argument& output) { s->dump(ins, output); };
}

std::size_t tensor_dump_sink::tensors_written() const
{
    std::lock_guard<std::mutex> lock(state->mutex);
    return state->tensors;
}

std::size_t tensor_dump_sink::bytes_written() const
{
    std::lock_guard<std::mutex> lock(state->mutex);
    return state->bytes;
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
