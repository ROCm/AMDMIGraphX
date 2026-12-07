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
#include <migraphx/literal.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/shape.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/tensor_dump.hpp>
#include <migraphx/tmp_dir.hpp>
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

TEST_CASE(disabled_dump_writes_nothing)
{
    migraphx::tmp_dir td{"tensor-dump"};
    auto p = make_add_relu();
    p.eval(make_params(p));
    EXPECT(migraphx::fs::is_empty(td.path));
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
