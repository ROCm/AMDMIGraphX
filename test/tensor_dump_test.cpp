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
#include <migraphx/argument.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/load_save.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/shape.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/tensor_dump.hpp>
#include <migraphx/tmp_dir.hpp>
#include <migraphx/value_origin.hpp>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "test.hpp"

namespace {

using row = std::map<std::string, std::string>;

std::vector<char> read_file(const migraphx::fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<row> read_manifest(const migraphx::fs::path& dir)
{
    std::ifstream in(dir / "tensors.tsv");
    std::string line;
    std::getline(in, line);
    if(not line.empty() and line.back() == '\r')
        line.pop_back();
    auto header = migraphx::split_string(line, '\t');
    std::vector<row> rows;
    while(std::getline(in, line))
    {
        if(not line.empty() and line.back() == '\r')
            line.pop_back();
        auto fields = migraphx::split_string(line, '\t');
        // split_string drops a trailing empty field
        fields.resize(header.size());
        row r;
        for(std::size_t i = 0; i < header.size(); i++)
            r[header[i]] = fields[i];
        rows.push_back(r);
    }
    return rows;
}

template <class T>
std::vector<T> read_values(const migraphx::fs::path& dir, const row& r)
{
    auto bytes = read_file(dir / r.at("file"));
    EXPECT(bytes.size() % sizeof(T) == 0);
    std::vector<T> result(bytes.size() / sizeof(T));
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
}

// y = relu(x + w), with x and w parameters, compiled for the reference target
migraphx::program make_add_relu(const std::set<std::string>& relu_symbols = {})
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto x    = mm->add_parameter("x", s);
    auto w    = mm->add_parameter("w", s);
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, w);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), add);
    if(not relu_symbols.empty())
        mm->add_debug_symbols(relu, relu_symbols);
    mm->add_return({relu});
    p.compile(migraphx::make_target("ref"));
    return p;
}

migraphx::parameter_map make_params(const migraphx::program& p)
{
    // arguments made from a raw pointer do not own it, so the buffers outlive the call
    static std::vector<float> x = {-4, -3, -2, 1, 2, 3};
    static std::vector<float> w = {1, 1, 1, 1, 1, 1};
    migraphx::parameter_map m;
    m["x"] = migraphx::argument(p.get_parameter_shape("x"), x.data());
    m["w"] = migraphx::argument(p.get_parameter_shape("w"), w.data());
    return m;
}

void run_with_sink(const migraphx::program& p, migraphx::tensor_dump_sink& sink)
{
    migraphx::execution_environment env;
    env.trace = sink.trace_callback();
    sink.begin_execution();
    p.eval(make_params(p), env);
}

} // namespace

TEST_CASE(gather_standard)
{
    std::vector<float> data = {0, 1, 2, 3, 4, 5};
    migraphx::argument a{migraphx::shape{migraphx::shape::float_type, {2, 3}}, data.data()};
    auto bytes = migraphx::gather_logical_row_major(a);
    EXPECT(bytes.size() == data.size() * sizeof(float));
    std::vector<float> result(data.size());
    std::memcpy(result.data(), bytes.data(), bytes.size());
    EXPECT(result == data);
}

TEST_CASE(gather_transposed)
{
    // memory holds 0..5; the view reads it with strides {1, 2}
    std::vector<float> data = {0, 1, 2, 3, 4, 5};
    migraphx::argument a{migraphx::shape{migraphx::shape::float_type, {2, 3}, {1, 2}}, data.data()};
    auto bytes = migraphx::gather_logical_row_major(a);
    std::vector<float> result(6);
    std::memcpy(result.data(), bytes.data(), bytes.size());
    EXPECT(result == std::vector<float>{0, 2, 4, 1, 3, 5});
}

TEST_CASE(gather_broadcast)
{
    std::vector<int64_t> data = {7, 8, 9};
    migraphx::argument a{migraphx::shape{migraphx::shape::int64_type, {2, 3}, {0, 1}}, data.data()};
    auto bytes = migraphx::gather_logical_row_major(a);
    std::vector<int64_t> result(6);
    std::memcpy(result.data(), bytes.data(), bytes.size());
    EXPECT(result == std::vector<int64_t>{7, 8, 9, 7, 8, 9});
}

TEST_CASE(gather_offset_view)
{
    // a slice: the data pointer starts inside the parent buffer and the rows are strided
    std::vector<int32_t> data = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    migraphx::argument a{migraphx::shape{migraphx::shape::int32_type, {2, 2}, {3, 1}},
                         data.data() + 4};
    auto bytes = migraphx::gather_logical_row_major(a);
    std::vector<int32_t> result(4);
    std::memcpy(result.data(), bytes.data(), bytes.size());
    EXPECT(result == std::vector<int32_t>{4, 5, 7, 8});
}

TEST_CASE(gather_empty_tensor)
{
    migraphx::argument a{migraphx::shape{migraphx::shape::float_type, {0, 3}}, nullptr};
    EXPECT(migraphx::gather_logical_row_major(a).empty());
}

TEST_CASE(gather_rejects_missing_data)
{
    migraphx::argument a{migraphx::shape{migraphx::shape::float_type, {2, 3}}, nullptr};
    EXPECT(test::throws([&] { migraphx::gather_logical_row_major(a); }));
}

TEST_CASE(gather_rejects_dynamic_shape)
{
    std::vector<float> data(6);
    migraphx::shape ds{migraphx::shape::float_type, {{1, 4}, {3, 3}}};
    migraphx::argument a{ds, data.data()};
    EXPECT(test::throws([&] { migraphx::gather_logical_row_major(a); }));
}

TEST_CASE(dtype_names)
{
    EXPECT(migraphx::tensor_dump_dtype_name(migraphx::shape::float_type) == "f32");
    EXPECT(migraphx::tensor_dump_dtype_name(migraphx::shape::half_type) == "f16");
    EXPECT(migraphx::tensor_dump_dtype_name(migraphx::shape::bf16_type) == "bf16");
    EXPECT(migraphx::tensor_dump_dtype_name(migraphx::shape::double_type) == "f64");
    EXPECT(migraphx::tensor_dump_dtype_name(migraphx::shape::int64_type) == "i64");
    EXPECT(migraphx::tensor_dump_dtype_name(migraphx::shape::uint8_type) == "u8");
    EXPECT(migraphx::tensor_dump_dtype_name(migraphx::shape::bool_type) == "bool");
    EXPECT(test::throws([] { migraphx::tensor_dump_dtype_name(migraphx::shape::tuple_type); }));
}

TEST_CASE(dump_outputs)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    migraphx::tensor_dump_sink sink{p, options};
    run_with_sink(p, sink);

    auto rows = read_manifest(options.directory);
    // add and relu; parameters and the return are not results of a kernel
    EXPECT(rows.size() == 2);
    EXPECT(sink.tensors_written() == 2);
    EXPECT(sink.bytes_written() == 2 * 6 * sizeof(float));

    for(std::size_t i = 0; i < rows.size(); i++)
    {
        EXPECT(rows[i].at("sequence") == std::to_string(i));
        EXPECT(rows[i].at("stage") == "output");
        EXPECT(rows[i].at("index") == "0");
        EXPECT(rows[i].at("dtype") == "f32");
        EXPECT(rows[i].at("dims") == "2,3");
        EXPECT(rows[i].at("bytes") == "24");
        EXPECT(rows[i].at("layout") == "logical_row_major");
        EXPECT(rows[i].at("execution_id") == "0");
        EXPECT(rows[i].at("invocation_id") == "0");
        EXPECT(rows[i].at("module") == "main");
        EXPECT(rows[i].at("kernel_kind") == "OTHER");
        // nothing is known about an exact value name yet
        EXPECT(rows[i].at("onnx_name").empty());
        EXPECT(rows[i].at("provenance") == "unresolved");
        EXPECT(migraphx::fs::exists(options.directory / rows[i].at("file")));
    }
    EXPECT(read_values<float>(options.directory, rows[0]) ==
           std::vector<float>{-3, -2, -1, 2, 3, 4});
    EXPECT(read_values<float>(options.directory, rows[1]) == std::vector<float>{0, 0, 0, 2, 3, 4});
}

TEST_CASE(dump_header_matches_hip_ep_columns)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    migraphx::tensor_dump_sink sink{p, options};

    std::ifstream in(options.directory / "tensors.tsv");
    std::string header;
    std::getline(in, header);
    if(not header.empty() and header.back() == '\r')
        header.pop_back();
    auto columns = migraphx::split_string(header, '\t');
    std::vector<std::string> first(columns.begin(), columns.begin() + 11);
    EXPECT(first == std::vector<std::string>{"sequence",
                                             "kernel_kind",
                                             "kernel_id",
                                             "stage",
                                             "index",
                                             "dtype",
                                             "dims",
                                             "bytes",
                                             "file",
                                             "onnx_name",
                                             "provenance"});
}

TEST_CASE(dump_node_origin_hint)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu({"Relu_node", "Add_node"});
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    migraphx::tensor_dump_sink sink{p, options};
    run_with_sink(p, sink);

    auto rows = read_manifest(options.directory);
    auto it   = std::find_if(rows.begin(), rows.end(), [](const row& r) {
        return migraphx::contains(r.at("onnx_node_origins"), "Relu_node");
    });
    EXPECT(it != rows.end());
    // a node name is only a hint: it must not be reported as the name of a value
    EXPECT(it->at("provenance") == "node_origin_only");
    EXPECT(it->at("onnx_name").empty());
    EXPECT(migraphx::contains(it->at("onnx_node_origins"), "Add_node"));
}

TEST_CASE(dump_tuple_result)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 4}};
    auto x = mm->add_parameter("x", s);
    auto topk =
        mm->add_instruction(migraphx::make_op("topk", {{"k", 2}, {"axis", 1}, {"largest", 1}}), x);
    auto values  = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), topk);
    auto indices = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), topk);
    mm->add_return({values, indices});
    p.compile(migraphx::make_target("ref"));

    migraphx::tmp_dir td{"tensor-dump"};
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    options.include   = "^main_1_"; // the reference target names every operator ref::op
    migraphx::tensor_dump_sink sink{p, options};

    std::vector<float> input = {1, 4, 3, 2, 8, 5, 7, 6};
    migraphx::parameter_map params;
    params["x"] = migraphx::argument(s, input.data());
    migraphx::execution_environment env;
    env.trace = sink.trace_callback();
    sink.begin_execution();
    p.eval(params, env);

    auto rows = read_manifest(options.directory);
    EXPECT(rows.size() == 2);
    EXPECT(rows[0].at("index") == "0");
    EXPECT(rows[0].at("dtype") == "f32");
    EXPECT(rows[0].at("dims") == "2,2");
    EXPECT(read_values<float>(options.directory, rows[0]) == std::vector<float>{4, 3, 8, 7});
    EXPECT(rows[1].at("index") == "1");
    EXPECT(rows[1].at("dtype") == "i64");
    EXPECT(read_values<int64_t>(options.directory, rows[1]) == std::vector<int64_t>{1, 2, 0, 2});
    EXPECT(rows[0].at("kernel_id") == rows[1].at("kernel_id"));
}

TEST_CASE(dump_execution_counter)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    migraphx::tensor_dump_sink sink{p, options};
    run_with_sink(p, sink);
    run_with_sink(p, sink);

    auto rows = read_manifest(options.directory);
    EXPECT(rows.size() == 4);
    EXPECT(rows[0].at("execution_id") == "0");
    EXPECT(rows[2].at("execution_id") == "1");
    // every row has its own sequence number and file
    EXPECT(rows[3].at("sequence") == "3");
    EXPECT(rows[0].at("file") != rows[2].at("file"));
}

TEST_CASE(dump_include_exclude)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    {
        migraphx::tensor_dump_options options;
        options.directory = td.path / "include";
        options.include   = "^main_3_"; // relu; the reference target names every operator ref::op
        migraphx::tensor_dump_sink sink{p, options};
        run_with_sink(p, sink);
        auto rows = read_manifest(options.directory);
        EXPECT(rows.size() == 1);
        EXPECT(rows.front().at("instruction_id") == "3");
    }
    {
        migraphx::tensor_dump_options options;
        options.directory = td.path / "exclude";
        options.exclude   = "^main_3_";
        migraphx::tensor_dump_sink sink{p, options};
        run_with_sink(p, sink);
        auto rows = read_manifest(options.directory);
        EXPECT(rows.size() == 1);
        EXPECT(rows.front().at("instruction_id") == "2");
    }
}

TEST_CASE(dump_code_objects_only)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    migraphx::tensor_dump_options options;
    options.directory         = td.path / "dump";
    options.code_objects_only = true;
    migraphx::tensor_dump_sink sink{p, options};
    run_with_sink(p, sink);
    // the reference target has no code objects
    EXPECT(read_manifest(options.directory).empty());
}

TEST_CASE(dump_invalid_regex)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    options.include   = "(unclosed";
    EXPECT(test::throws([&] { migraphx::tensor_dump_sink sink{p, options}; }));
}

TEST_CASE(dump_requires_a_directory)
{
    auto p = make_add_relu();
    EXPECT(test::throws([&] {
        migraphx::tensor_dump_sink sink{p, migraphx::tensor_dump_options{}};
    }));
}

TEST_CASE(dump_refuses_existing_manifest)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    {
        migraphx::tensor_dump_sink sink{p, options};
    }
    EXPECT(test::throws([&] { migraphx::tensor_dump_sink sink{p, options}; }));
}

TEST_CASE(dump_tensor_limit_fails)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    migraphx::tensor_dump_options options;
    options.directory        = td.path / "dump";
    options.max_tensor_bytes = 8;
    migraphx::tensor_dump_sink sink{p, options};
    EXPECT(test::throws([&] { run_with_sink(p, sink); }));
    EXPECT(sink.tensors_written() == 0);
}

TEST_CASE(dump_tensor_limit_warns)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    migraphx::tensor_dump_options options;
    options.directory        = td.path / "dump";
    options.max_tensor_bytes = 8;
    options.on_error         = migraphx::tensor_dump_error_policy::warn_and_continue;
    migraphx::tensor_dump_sink sink{p, options};
    run_with_sink(p, sink);
    EXPECT(sink.tensors_written() == 0);
    EXPECT(read_manifest(options.directory).empty());
}

TEST_CASE(dump_total_limit)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    migraphx::tensor_dump_options options;
    options.directory       = td.path / "dump";
    options.max_total_bytes = 30; // room for one 24 byte tensor only
    options.on_error        = migraphx::tensor_dump_error_policy::warn_and_continue;
    migraphx::tensor_dump_sink sink{p, options};
    run_with_sink(p, sink);
    EXPECT(sink.tensors_written() == 1);
    EXPECT(sink.bytes_written() == 24);
    EXPECT(read_manifest(options.directory).size() == 1);
}

namespace {

migraphx::value_origin
make_origin(const std::string& name,
            std::size_t index                    = 0,
            migraphx::value_origin_status status = migraphx::value_origin_status::verified_value)
{
    return {"main", name, index, "node_" + name, status};
}

// y = relu(x + w) with the exact names "sum" and "out" on the two results
migraphx::program make_named_add_relu(
    migraphx::value_origin_status out_status = migraphx::value_origin_status::verified_value)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto x    = mm->add_parameter("x", s);
    auto w    = mm->add_parameter("w", s);
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, w);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), add);
    add->add_value_origin(make_origin("sum"));
    relu->add_value_origin(make_origin("out", 0, out_status));
    mm->add_return({relu});
    p.compile(migraphx::make_target("ref"));
    return p;
}

std::vector<row> dump_rows(const migraphx::program& p, const migraphx::fs::path& dir)
{
    migraphx::tensor_dump_options options;
    options.directory = dir;
    migraphx::tensor_dump_sink sink{p, options};
    run_with_sink(p, sink);
    return read_manifest(dir);
}

const row& find_row(const std::vector<row>& rows, const std::string& onnx_name)
{
    auto it = std::find_if(
        rows.begin(), rows.end(), [&](const row& r) { return r.at("onnx_name") == onnx_name; });
    EXPECT(it != rows.end());
    return *it;
}

} // namespace

TEST_CASE(value_origin_identity_after_replace)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto x    = mm->add_parameter("x", s);
    auto y    = mm->add_parameter("y", s);
    auto sum  = mm->add_instruction(migraphx::make_op("add"), x, y);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), sum);
    mm->add_return({relu});
    sum->add_value_origin(make_origin("sum"));

    auto better = mm->insert_instruction(sum, migraphx::make_op("add"), y, x);
    mm->replace_instruction(sum, better);

    EXPECT(better->get_value_origins().size() == 1);
    const auto& origin = better->get_value_origins().front();
    EXPECT(origin.name == "sum");
    EXPECT(origin.scope == "main");
    EXPECT(origin.status == migraphx::value_origin_status::identity_propagated);
}

TEST_CASE(value_origin_transformed_after_type_change)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto x    = mm->add_parameter("x", s);
    auto y    = mm->add_parameter("y", s);
    auto sum  = mm->add_instruction(migraphx::make_op("add"), x, y);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), sum);
    mm->add_return({relu});
    sum->add_value_origin(make_origin("sum"));

    auto z    = mm->insert_instruction(sum, migraphx::make_op("add"), y, x);
    auto half = mm->insert_instruction(
        sum,
        migraphx::make_op("convert",
                          {{"target_type", migraphx::to_value(migraphx::shape::half_type)}}),
        z);
    mm->replace_instruction(sum, half);

    EXPECT(half->get_value_origins().size() == 1);
    EXPECT(half->get_value_origins().front().name == "sum");
    EXPECT(half->get_value_origins().front().status == migraphx::value_origin_status::transformed);
    // the other instruction took no part in the replacement
    EXPECT(z->get_value_origins().empty());
}

TEST_CASE(value_origin_in_place_replace_keeps_the_name)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto x   = mm->add_parameter("x", s);
    auto y   = mm->add_parameter("y", s);
    auto sum = mm->add_instruction(migraphx::make_op("add"), x, y);
    mm->add_return({sum});
    sum->add_value_origin(make_origin("sum"));

    mm->replace_instruction(sum, migraphx::make_op("add"), y, x);

    EXPECT(sum->get_value_origins().size() == 1);
    EXPECT(sum->get_value_origins().front().status ==
           migraphx::value_origin_status::verified_value);
}

TEST_CASE(value_origin_aliases_collect_on_the_replacement)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto x = mm->add_parameter("x", s);
    auto a = mm->add_instruction(migraphx::make_op("relu"), x);
    auto b = mm->add_instruction(migraphx::make_op("relu"), a);
    auto c = mm->add_instruction(migraphx::make_op("relu"), b);
    mm->add_return({c});
    a->add_value_origin(make_origin("a"));
    b->add_value_origin(make_origin("b"));

    // b has the value of a, so a is also named b
    mm->replace_instruction(b, a);

    EXPECT(a->get_value_origins().size() == 2);
    EXPECT(a->get_value_origins()[0].name == "a");
    EXPECT(a->get_value_origins()[0].status == migraphx::value_origin_status::verified_value);
    EXPECT(a->get_value_origins()[1].name == "b");
    EXPECT(a->get_value_origins()[1].status == migraphx::value_origin_status::identity_propagated);
}

TEST_CASE(value_origin_keeps_the_stronger_status)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {2}});
    x->add_value_origin(make_origin("v", 0, migraphx::value_origin_status::transformed));
    x->add_value_origin(make_origin("v", 0, migraphx::value_origin_status::verified_value));
    x->add_value_origin(make_origin("v", 0, migraphx::value_origin_status::identity_propagated));
    // another output index of the same node is another value
    x->add_value_origin(make_origin("v", 1));
    EXPECT(x->get_value_origins().size() == 2);
    EXPECT(x->get_value_origins()[0].status == migraphx::value_origin_status::verified_value);
}

TEST_CASE(value_origin_survives_save_and_load)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto x    = mm->add_parameter("x", s);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), x);
    mm->add_return({relu});
    relu->add_value_origin(
        make_origin("out", 2, migraphx::value_origin_status::identity_propagated));

    auto loaded = migraphx::load_buffer(migraphx::save_buffer(p));
    std::vector<migraphx::value_origin> found;
    for(auto ins : migraphx::iterator_for(*loaded.get_main_module()))
        found.insert(found.end(), ins->get_value_origins().begin(), ins->get_value_origins().end());
    EXPECT(found.size() == 1);
    EXPECT(found.front().scope == "main");
    EXPECT(found.front().name == "out");
    EXPECT(found.front().output_index == 2);
    EXPECT(found.front().producer == "node_out");
    EXPECT(found.front().status == migraphx::value_origin_status::identity_propagated);
}

TEST_CASE(value_origin_status_names)
{
    for(auto s : {migraphx::value_origin_status::verified_value,
                  migraphx::value_origin_status::identity_propagated,
                  migraphx::value_origin_status::transformed})
        EXPECT(migraphx::value_origin_status_from_string(migraphx::to_string(s)) == s);
    EXPECT(test::throws([] { migraphx::value_origin_status_from_string("exact"); }));
}

TEST_CASE(dump_names_exact_values)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p    = make_named_add_relu();
    auto rows = dump_rows(p, td.path / "dump");
    EXPECT(rows.size() == 2);
    for(const auto* name : {"sum", "out"})
    {
        const auto& r = find_row(rows, name);
        EXPECT(r.at("graph_scope") == "main");
        EXPECT(r.at("onnx_output_index") == "0");
        EXPECT(r.at("provenance") == "verified_value");
        EXPECT(migraphx::contains(r.at("onnx_values"), name));
    }
    // the kernel names are those of the operators, not of the reference wrapper
    EXPECT(find_row(rows, "out").at("kernel_name") == "relu");
    EXPECT(find_row(rows, "sum").at("kernel_name") == "add");
}

TEST_CASE(dump_does_not_claim_a_transformed_value_as_exact)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p    = make_named_add_relu(migraphx::value_origin_status::transformed);
    auto rows = dump_rows(p, td.path / "dump");
    EXPECT(find_row(rows, "out").at("provenance") == "transformed");
    EXPECT(find_row(rows, "sum").at("provenance") == "verified_value");
}

TEST_CASE(dump_prefers_the_strongest_name_and_lists_the_aliases)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto x    = mm->add_parameter("x", s);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), x);
    mm->add_return({relu});
    relu->add_value_origin(
        make_origin("alias", 0, migraphx::value_origin_status::identity_propagated));
    relu->add_value_origin(make_origin("first", 1));
    p.compile(migraphx::make_target("ref"));

    migraphx::tmp_dir td{"tensor-dump"};
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    migraphx::tensor_dump_sink sink{p, options};
    migraphx::execution_environment env;
    env.trace = sink.trace_callback();
    migraphx::parameter_map params;
    std::vector<float> input(6, 1.0f);
    params["x"] = migraphx::argument(s, input.data());
    p.eval(params, env);

    auto rows = read_manifest(options.directory);
    EXPECT(rows.size() == 1);
    EXPECT(rows[0].at("onnx_name") == "first");
    EXPECT(rows[0].at("onnx_output_index") == "1");
    EXPECT(rows[0].at("provenance") == "verified_value");
    EXPECT(migraphx::contains(rows[0].at("onnx_values"), "alias"));
    EXPECT(migraphx::contains(rows[0].at("onnx_values"), "first"));
}

TEST_CASE(dump_names_the_components_of_a_tuple_by_their_users)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 4}};
    auto x = mm->add_parameter("x", s);
    auto topk =
        mm->add_instruction(migraphx::make_op("topk", {{"k", 2}, {"axis", 1}, {"largest", 1}}), x);
    auto values  = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), topk);
    auto indices = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), topk);
    mm->add_return({values, indices});
    values->add_value_origin(make_origin("val", 0));
    indices->add_value_origin(make_origin("ind", 1));
    p.compile(migraphx::make_target("ref"));

    migraphx::tmp_dir td{"tensor-dump"};
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    options.include   = "^main_1_";
    migraphx::tensor_dump_sink sink{p, options};
    migraphx::execution_environment env;
    env.trace = sink.trace_callback();
    migraphx::parameter_map params;
    std::vector<float> input = {1, 4, 3, 2, 8, 5, 7, 6};
    params["x"]              = migraphx::argument(s, input.data());
    p.eval(params, env);

    auto rows = read_manifest(options.directory);
    EXPECT(rows.size() == 2);
    EXPECT(rows[0].at("onnx_name") == "val");
    EXPECT(rows[0].at("onnx_output_index") == "0");
    EXPECT(rows[1].at("onnx_name") == "ind");
    EXPECT(rows[1].at("onnx_output_index") == "1");
    EXPECT(rows[1].at("provenance") != "unresolved");
}

TEST_CASE(dump_unnamed_tuple_component_stays_unnamed)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 4}};
    auto x = mm->add_parameter("x", s);
    auto topk =
        mm->add_instruction(migraphx::make_op("topk", {{"k", 2}, {"axis", 1}, {"largest", 1}}), x);
    auto values = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), topk);
    mm->add_return({values});
    values->add_value_origin(make_origin("val", 0));
    p.compile(migraphx::make_target("ref"));

    migraphx::tmp_dir td{"tensor-dump"};
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    options.include   = "^main_1_";
    migraphx::tensor_dump_sink sink{p, options};
    migraphx::execution_environment env;
    env.trace = sink.trace_callback();
    migraphx::parameter_map params;
    std::vector<float> input = {1, 4, 3, 2, 8, 5, 7, 6};
    params["x"]              = migraphx::argument(s, input.data());
    p.eval(params, env);

    auto rows = read_manifest(options.directory);
    EXPECT(rows.size() == 2);
    EXPECT(rows[0].at("onnx_name") == "val");
    // nothing consumes the indices, so nothing says what they are
    EXPECT(rows[1].at("onnx_name").empty());
    EXPECT(rows[1].at("provenance") == "unresolved");
}

namespace {

// out = relu(x + w); x, w, the sum and out are named
migraphx::program make_named_chain()
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto x    = mm->add_parameter("x", s);
    auto w    = mm->add_parameter("w", s);
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, w);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), add);
    x->add_value_origin(make_origin("x"));
    w->add_value_origin(make_origin("w"));
    add->add_value_origin(make_origin("sum"));
    relu->add_value_origin(make_origin("out"));
    mm->add_return({relu});
    p.compile(migraphx::make_target("ref"));
    return p;
}

} // namespace

TEST_CASE(dump_inputs_before_outputs)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_named_chain();
    migraphx::tensor_dump_options options;
    options.directory   = td.path / "dump";
    options.dump_inputs = true;
    migraphx::tensor_dump_sink sink{p, options};
    migraphx::execution_environment env;
    sink.attach(env);
    sink.begin_execution();
    p.eval(make_params(p), env);

    auto rows = read_manifest(options.directory);
    // add: x, w, result; relu: sum, result
    EXPECT(rows.size() == 5);
    const std::vector<std::string> stages = {"input", "input", "output", "input", "output"};
    const std::vector<std::string> names  = {"x", "w", "sum", "sum", "out"};
    const std::vector<std::string> index  = {"0", "1", "0", "0", "0"};
    for(std::size_t i = 0; i < rows.size(); i++)
    {
        EXPECT(rows[i].at("sequence") == std::to_string(i));
        EXPECT(rows[i].at("stage") == stages[i]);
        EXPECT(rows[i].at("onnx_name") == names[i]);
        EXPECT(rows[i].at("index") == index[i]);
        EXPECT(rows[i].at("provenance") == "verified_value");
        EXPECT(rows[i].at("input_source") == (stages[i] == "input" ? "snapshot" : ""));
    }
    EXPECT(rows[0].at("kernel_id") == rows[2].at("kernel_id"));
    EXPECT(rows[3].at("kernel_id") == rows[4].at("kernel_id"));
    EXPECT(read_values<float>(options.directory, rows[0]) ==
           std::vector<float>{-4, -3, -2, 1, 2, 3});
    EXPECT(read_values<float>(options.directory, rows[1]) == std::vector<float>(6, 1.0f));
    // the input of relu is the output of add
    EXPECT(read_values<float>(options.directory, rows[3]) ==
           read_values<float>(options.directory, rows[2]));
}

TEST_CASE(dump_inputs_off_by_default)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_named_chain();
    migraphx::tensor_dump_options options;
    options.directory = td.path / "dump";
    migraphx::tensor_dump_sink sink{p, options};
    migraphx::execution_environment env;
    sink.attach(env);
    EXPECT(env.trace != nullptr);
    EXPECT(env.trace_inputs == nullptr);
    EXPECT(env.select_inputs == nullptr);
    sink.begin_execution();
    p.eval(make_params(p), env);
    auto rows = read_manifest(options.directory);
    EXPECT(rows.size() == 2);
    EXPECT(std::all_of(
        rows.begin(), rows.end(), [](const row& r) { return r.at("stage") == "output"; }));
}

TEST_CASE(dump_inputs_skips_constants_unless_asked)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", s);
    auto c   = mm->add_literal(migraphx::literal{s, {1, 2, 3, 4, 5, 6}});
    auto add = mm->add_instruction(migraphx::make_op("add"), x, c);
    mm->add_return({add});
    p.compile(migraphx::make_target("ref"));

    for(bool constants : {false, true})
    {
        migraphx::tmp_dir td{"tensor-dump"};
        migraphx::tensor_dump_options options;
        options.directory               = td.path / "dump";
        options.dump_inputs             = true;
        options.include_constant_inputs = constants;
        migraphx::tensor_dump_sink sink{p, options};
        migraphx::execution_environment env;
        sink.attach(env);
        sink.begin_execution();
        p.eval(make_params(p), env);
        auto rows = read_manifest(options.directory);
        // x and the result, and the constant only when asked for
        EXPECT(rows.size() == (constants ? 3 : 2));
        if(constants)
        {
            EXPECT(rows[1].at("index") == "1");
            EXPECT(rows[1].at("stage") == "input");
            EXPECT(read_values<float>(options.directory, rows[1]) ==
                   std::vector<float>{1, 2, 3, 4, 5, 6});
        }
    }
}

TEST_CASE(dump_inputs_skips_tuples)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 4}};
    auto x = mm->add_parameter("x", s);
    auto topk =
        mm->add_instruction(migraphx::make_op("topk", {{"k", 2}, {"axis", 1}, {"largest", 1}}), x);
    auto values = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), topk);
    mm->add_return({values});
    p.compile(migraphx::make_target("ref"));

    migraphx::tmp_dir td{"tensor-dump"};
    migraphx::tensor_dump_options options;
    options.directory   = td.path / "dump";
    options.dump_inputs = true;
    options.include     = "^main_2_"; // get_tuple_elem, whose input is a tuple
    migraphx::tensor_dump_sink sink{p, options};
    migraphx::execution_environment env;
    sink.attach(env);
    migraphx::parameter_map params;
    std::vector<float> input = {1, 4, 3, 2, 8, 5, 7, 6};
    params["x"]              = migraphx::argument(s, input.data());
    sink.begin_execution();
    p.eval(params, env);

    auto rows = read_manifest(options.directory);
    EXPECT(rows.size() == 1);
    EXPECT(rows[0].at("stage") == "output");
}

TEST_CASE(trace_inputs_runs_right_before_the_instruction)
{
    auto p = make_named_chain();
    std::vector<std::string> events;
    migraphx::execution_environment env;
    env.trace_inputs = [&](migraphx::instruction_ref, const std::vector<migraphx::argument>& in) {
        events.push_back("in:" + std::to_string(in.size()));
    };
    env.trace = [&](migraphx::instruction_ref, const migraphx::argument&) {
        events.push_back("out");
    };
    p.eval(make_params(p), env);
    // two parameters, then add (2 inputs), then relu (1 input); each result follows its inputs
    EXPECT(events == std::vector<std::string>{"out", "out", "in:2", "out", "in:1", "out"});
}

TEST_CASE(trace_inputs_only_for_selected_instructions)
{
    auto p                     = make_named_chain();
    std::size_t selected_calls = 0;
    std::size_t input_calls    = 0;
    std::size_t last_inputs    = 0;
    migraphx::execution_environment env;
    // select the instruction with one input: relu
    env.select_inputs = [&](migraphx::instruction_ref ins) {
        selected_calls++;
        return ins->inputs().size() == 1;
    };
    env.trace_inputs = [&](migraphx::instruction_ref, const std::vector<migraphx::argument>& in) {
        input_calls++;
        last_inputs = in.size();
    };
    p.eval(make_params(p), env);
    EXPECT(selected_calls == 2); // add and relu; parameters have no inputs to ask about
    EXPECT(input_calls == 1);
    EXPECT(last_inputs == 1);
}

TEST_CASE(disabled_dump_writes_nothing)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    p.eval(make_params(p));
    EXPECT(migraphx::fs::is_empty(td.path));
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
