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
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/load_save.hpp>
#include "test.hpp"
#include <migraphx/make_op.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>

#include <cstdio>

static migraphx::program create_program()
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto x   = mm->add_parameter("x", {migraphx::shape::int32_type});
    auto two = mm->add_literal(2);
    auto add = mm->add_instruction(migraphx::make_op("add"), x, two);
    mm->add_return({add});
    return p;
}

TEST_CASE(as_value)
{
    migraphx::program p1 = create_program();
    migraphx::program p2;
    p2.from_value(p1.to_value());
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(as_msgpack)
{
    migraphx::file_options options;
    options.format           = "msgpack";
    migraphx::program p1     = create_program();
    std::vector<char> buffer = migraphx::save_buffer(p1, options);
    migraphx::program p2     = migraphx::load_buffer(buffer, options);
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(as_json)
{
    migraphx::file_options options;
    options.format           = "json";
    migraphx::program p1     = create_program();
    std::vector<char> buffer = migraphx::save_buffer(p1, options);
    migraphx::program p2     = migraphx::load_buffer(buffer, options);
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(as_file)
{
    std::string filename = "migraphx_program.mxr";
    migraphx::program p1 = create_program();
    migraphx::save(p1, filename);
    migraphx::program p2 = migraphx::load(filename);
    std::remove(filename.c_str());
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(compiled)
{
    migraphx::program p1 = create_program();
    p1.compile(migraphx::make_target("ref"));
    std::vector<char> buffer = migraphx::save_buffer(p1);
    migraphx::program p2     = migraphx::load_buffer(buffer);
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(unknown_format)
{
    migraphx::file_options options;
    options.format = "???";

    EXPECT(test::throws([&] { migraphx::save_buffer(create_program(), options); }));
    EXPECT(test::throws([&] { migraphx::load_buffer(std::vector<char>{}, options); }));
}

TEST_CASE(program_with_module)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape sd{migraphx::shape::float_type, {2, 3}};
    auto x = mm->add_parameter("x", sd);

    std::vector<float> one(sd.elements(), 1);
    std::vector<float> two(sd.elements(), 2);

    auto* then_smod = p.create_module("then_smod");
    auto l1         = then_smod->add_literal(migraphx::literal{sd, one});
    auto r1         = then_smod->add_instruction(migraphx::make_op("add"), x, l1);
    then_smod->add_return({r1});

    auto* else_smod = p.create_module("else_smod");
    auto l2         = else_smod->add_literal(migraphx::literal{sd, two});
    auto r2         = else_smod->add_instruction(migraphx::make_op("mul"), x, l2);
    else_smod->add_return({r2});

    migraphx::shape s_cond{migraphx::shape::bool_type, {1}};
    auto cond = mm->add_parameter("cond", s_cond);
    auto ret  = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_smod, else_smod});
    mm->add_return({ret});

    migraphx::program p1 = p;
    auto v               = p.to_value();
    auto v1              = p1.to_value();
    EXPECT(v == v1);

    std::stringstream ss;
    p.print_cpp(ss);
    std::stringstream ss1;
    p1.print_cpp(ss1);
    EXPECT(ss.str() == ss1.str());

    migraphx::program p2;
    p2.from_value(v);
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(program_with_shared_module)
{
    migraphx::program p1;
    auto* mm = p1.get_main_module();
    migraphx::shape sd{migraphx::shape::float_type, {2, 3}};
    auto x = mm->add_parameter("x", sd);

    auto* then_smod = p1.create_module("then_smod");
    auto l1 = then_smod->add_literal(migraphx::literal{sd, std::vector<float>(sd.elements(), 1)});
    auto r1 = then_smod->add_instruction(migraphx::make_op("add"), x, l1);
    then_smod->add_return({r1});

    auto* else_smod = p1.create_module("else_smod");
    auto l2 = else_smod->add_literal(migraphx::literal{sd, std::vector<float>(sd.elements(), 2)});
    auto r2 = else_smod->add_instruction(migraphx::make_op("mul"), x, l2);
    else_smod->add_return({r2});

    migraphx::shape s_cond{migraphx::shape::bool_type, {1}};
    auto cond1 = mm->add_parameter("cond1", s_cond);
    auto cond2 = mm->add_parameter("cond2", s_cond);
    auto ret1  = mm->add_instruction(migraphx::make_op("if"), {cond1}, {then_smod, else_smod});
    auto ret2  = mm->add_instruction(migraphx::make_op("if"), {cond2}, {then_smod, else_smod});
    mm->add_return({ret1, ret2});

    migraphx::program p2;
    p2.from_value(p1.to_value());
    EXPECT(p2.get_module("then_smod")->size() == then_smod->size());
    EXPECT(p2.get_module("else_smod")->size() == else_smod->size());
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(parameter_order_roundtrip)
{
    migraphx::program p1;
    auto* mm = p1.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2}};
    auto x   = mm->add_parameter("x", s);
    auto y   = mm->add_parameter("y", s);
    auto z   = mm->add_parameter("z", s);
    auto add = mm->add_instruction(migraphx::make_op("add"), x, y);
    auto sub = mm->add_instruction(migraphx::make_op("sub"), add, z);
    mm->add_return({sub});

    migraphx::file_options options;
    options.format           = "msgpack";
    std::vector<char> buffer = migraphx::save_buffer(p1, options);
    migraphx::program p2     = migraphx::load_buffer(buffer, options);
    EXPECT(p2.get_parameter_names() == p1.get_parameter_names());
}

TEST_CASE(parameter_added_after_load)
{
    migraphx::program p1;
    auto* mm1 = p1.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2}};
    auto x = mm1->add_parameter("x", s);
    auto y = mm1->add_parameter("y", s);
    mm1->add_return({mm1->add_instruction(migraphx::make_op("add"), x, y)});

    migraphx::program p2;
    p2.from_value(p1.to_value());
    p2.get_main_module()->add_parameter("w", s);
    EXPECT(p2.get_parameter_names() == std::vector<std::string>{"x", "y", "w"});
}

// Drops the "order" of every @param operator, as in a file saved before it was reflected.
// With to_node it stays on the node, as #5643-era builds saved it.
static migraphx::value strip_param_order(const migraphx::value& v, bool to_node = false)
{
    if(v.is_object())
    {
        migraphx::value r = migraphx::value::object{};
        for(const auto& e : v)
        {
            if(e.get_key() == "order" and v.contains("parameter"))
                continue;
            r[e.get_key()] = strip_param_order(e, to_node);
        }
        if(to_node and v.contains("operator") and v.at("operator").contains("order"))
            r["order"] = v.at("operator").at("order");
        return r;
    }
    if(v.is_array())
    {
        std::vector<migraphx::value> a;
        std::transform(v.begin(), v.end(), std::back_inserter(a), [&](const auto& e) {
            return strip_param_order(e, to_node);
        });
        return migraphx::value(a);
    }
    return v;
}

TEST_CASE(parameter_without_order_keeps_file_position)
{
    migraphx::program p1;
    auto* mm1 = p1.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2}};
    auto x = mm1->add_parameter("x", s);
    auto y = mm1->add_parameter("y", s);
    mm1->add_return({mm1->add_instruction(migraphx::make_op("add"), x, y)});

    migraphx::program p2;
    p2.from_value(strip_param_order(p1.to_value()));
    auto names = p2.get_parameter_names();
    EXPECT(names == std::vector<std::string>{"y", "x"});
    p2.sort();
    EXPECT(p2.get_parameter_names() == names);
}

TEST_CASE(parameter_order_on_node_loads)
{
    migraphx::program p1;
    auto* mm1 = p1.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2}};
    auto x   = mm1->add_parameter("x", s);
    auto y   = mm1->add_parameter("y", s);
    auto z   = mm1->add_parameter("z", s);
    auto add = mm1->add_instruction(migraphx::make_op("add"), x, y);
    mm1->add_return({mm1->add_instruction(migraphx::make_op("sub"), add, z)});

    migraphx::program p2;
    p2.from_value(strip_param_order(p1.to_value(), true));
    EXPECT(p2.get_parameter_names() == std::vector<std::string>{"x", "y", "z"});
}

TEST_CASE(symbolic_shape_msgpack_roundtrip)
{
    using migraphx::shape;
    using dd = shape::dynamic_dimension;
    using migraphx::sym::lit;
    auto n = migraphx::sym::var("n", {1, 8});

    migraphx::program p;
    auto* mm = p.get_main_module();
    shape s{shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}};
    auto x = mm->add_parameter("x", s);
    auto r = mm->add_instruction(migraphx::make_op("relu"), x);
    mm->add_return({r});

    migraphx::file_options options;
    options.format           = "msgpack";
    std::vector<char> buffer = migraphx::save_buffer(p, options);
    migraphx::program p2     = migraphx::load_buffer(buffer, options);
    EXPECT(p.sort() == p2.sort());
}

static migraphx::program create_program_with_debug_symbols()
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {2, 3}});
    auto y   = mm->add_parameter("y", {migraphx::shape::float_type, {2, 3}});
    auto add = mm->add_instruction(migraphx::make_op("add"), x, y);
    mm->add_debug_symbols(add, {"onnx:Add_0", "onnx:Add_1"});
    auto relu = mm->add_instruction(migraphx::make_op("relu"), add);
    mm->add_debug_symbols(relu, {"onnx:Relu_0"});
    mm->add_return({relu});
    return p;
}

using symbol_map = std::map<std::string, std::set<std::string>>;

static symbol_map collect_debug_symbols(const migraphx::module& m)
{
    symbol_map result;
    for(auto ins : migraphx::iterator_for(m))
    {
        auto syms = ins->get_debug_symbols();
        if(not syms.empty())
            result[ins->name()] = std::move(syms);
    }
    return result;
}

TEST_CASE(debug_symbols_as_value)
{
    migraphx::program p1 = create_program_with_debug_symbols();
    migraphx::program p2;
    p2.from_value(p1.to_value());
    EXPECT(p1.sort() == p2.sort());

    auto syms1 = collect_debug_symbols(*p1.get_main_module());
    auto syms2 = collect_debug_symbols(*p2.get_main_module());
    EXPECT(syms1 == syms2);
}

TEST_CASE(debug_symbols_as_msgpack)
{
    migraphx::file_options options;
    options.format       = "msgpack";
    migraphx::program p1 = create_program_with_debug_symbols();
    auto buffer          = migraphx::save_buffer(p1, options);
    migraphx::program p2 = migraphx::load_buffer(buffer, options);
    EXPECT(p1.sort() == p2.sort());

    auto syms1 = collect_debug_symbols(*p1.get_main_module());
    auto syms2 = collect_debug_symbols(*p2.get_main_module());
    EXPECT(syms1 == syms2);
}

TEST_CASE(debug_symbols_as_json)
{
    migraphx::file_options options;
    options.format       = "json";
    migraphx::program p1 = create_program_with_debug_symbols();
    auto buffer          = migraphx::save_buffer(p1, options);
    migraphx::program p2 = migraphx::load_buffer(buffer, options);
    EXPECT(p1.sort() == p2.sort());

    auto syms1 = collect_debug_symbols(*p1.get_main_module());
    auto syms2 = collect_debug_symbols(*p2.get_main_module());
    EXPECT(syms1 == syms2);
}

TEST_CASE(debug_symbols_as_file)
{
    std::string filename = "migraphx_program_debug_symbols.mxr";
    migraphx::program p1 = create_program_with_debug_symbols();
    migraphx::save(p1, filename);
    migraphx::program p2 = migraphx::load(filename);
    std::remove(filename.c_str());
    EXPECT(p1.sort() == p2.sort());

    auto syms1 = collect_debug_symbols(*p1.get_main_module());
    auto syms2 = collect_debug_symbols(*p2.get_main_module());
    EXPECT(syms1 == syms2);
}

TEST_CASE(debug_symbols_compiled)
{
    migraphx::program p1 = create_program_with_debug_symbols();
    p1.compile(migraphx::make_target("ref"));
    auto buffer          = migraphx::save_buffer(p1);
    migraphx::program p2 = migraphx::load_buffer(buffer);
    EXPECT(p1.sort() == p2.sort());

    auto syms1 = collect_debug_symbols(*p1.get_main_module());
    auto syms2 = collect_debug_symbols(*p2.get_main_module());
    EXPECT(syms1 == syms2);
}

TEST_CASE(no_debug_symbols_roundtrip)
{
    migraphx::program p1 = create_program();
    migraphx::program p2;
    p2.from_value(p1.to_value());
    EXPECT(p1.sort() == p2.sort());

    auto syms2 = collect_debug_symbols(*p2.get_main_module());
    EXPECT(syms2.empty());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
