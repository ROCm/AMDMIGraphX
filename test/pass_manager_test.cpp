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
#include <migraphx/program.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <test.hpp>
#include <algorithm>
#include <iterator>
#include <map>
#include <memory>

// Transposes what a submodule returns, which changes the shape of its outputs
struct transpose_submodule_outputs
{
    std::string name() const { return "transpose_submodule_outputs"; }
    void apply(migraphx::module& m) const
    {
        if(m.name() == "main")
            return;
        auto ret = std::prev(m.end());
        std::vector<migraphx::instruction_ref> outputs;
        std::transform(
            ret->inputs().begin(),
            ret->inputs().end(),
            std::back_inserter(outputs),
            [&](auto output) {
                return m.insert_instruction(
                    ret, migraphx::make_op("transpose", {{"permutation", {1, 0}}}), output);
            });
        m.replace_return(outputs);
    }
};

TEST_CASE(if_shape_follows_branch_outputs)
{
    // A pass that changes the outputs of the branches of an if also changes the shape of the if
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto cond   = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type});
    auto x      = mm->add_parameter("x", s);
    auto branch = [&](const std::string& name, const std::string& op) {
        auto* bm = p.create_module(name);
        bm->add_return({bm->add_instruction(migraphx::make_op(op), x)});
        return bm;
    };
    auto* then_mod = branch("If_0_if", "relu");
    auto* else_mod = branch("If_0_else", "neg");
    auto ret       = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});
    auto out       = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), ret);
    mm->add_return({out});

    migraphx::run_passes(p, {transpose_submodule_outputs{}});
    EXPECT(mm->validate() == mm->end());
    EXPECT(ret->get_shape().sub_shapes().front().lens() == std::vector<std::size_t>{3, 2});
    EXPECT(out->get_shape().lens() == std::vector<std::size_t>{3, 2});
}

// Records the names of the parent modules of each module it runs on
struct record_parent_modules
{
    std::shared_ptr<std::map<std::string, std::vector<std::string>>> parents =
        std::make_shared<std::map<std::string, std::vector<std::string>>>();
    std::string name() const { return "record_parent_modules"; }
    void apply(migraphx::module_pass_manager& mpm) const
    {
        auto modules = mpm.get_parent_modules();
        auto& names  = (*parents)[mpm.get_module().name()];
        std::transform(modules.begin(),
                       modules.end(),
                       std::back_inserter(names),
                       [](const migraphx::module* m) { return m->name(); });
    }
};

TEST_CASE(parent_modules_of_nested_if)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto cond   = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type});
    auto x      = mm->add_parameter("x", s);
    auto branch = [&](const std::string& name) {
        auto* bm = p.create_module(name);
        bm->add_return({bm->add_instruction(migraphx::make_op("relu"), x)});
        return bm;
    };
    auto* inner_then = branch("inner_then");
    auto* inner_else = branch("inner_else");
    auto* outer_then = p.create_module("outer_then");
    auto inner =
        outer_then->add_instruction(migraphx::make_op("if"), {cond}, {inner_then, inner_else});
    outer_then->add_return(
        {outer_then->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), inner)});
    auto* outer_else = branch("outer_else");
    auto outer = mm->add_instruction(migraphx::make_op("if"), {cond}, {outer_then, outer_else});
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), outer)});

    record_parent_modules r;
    migraphx::run_passes(p, {r});
    using names = std::vector<std::string>;
    EXPECT(r.parents->at("main").empty());
    EXPECT(r.parents->at("outer_then") == names{"main"});
    EXPECT(r.parents->at("outer_else") == names{"main"});
    EXPECT(r.parents->at("inner_then") == names{"outer_then", "main"});
    EXPECT(r.parents->at("inner_else") == names{"outer_then", "main"});
}

TEST_CASE(parent_modules_of_shared_module)
{
    // A module used by the ifs of two branches has both branches as parents, and the main
    // module once
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto cond   = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type});
    auto x      = mm->add_parameter("x", s);
    auto* inner = p.create_module("inner");
    inner->add_return({inner->add_instruction(migraphx::make_op("relu"), x)});
    auto branch = [&](const std::string& name) {
        auto* bm = p.create_module(name);
        auto ins = bm->add_instruction(migraphx::make_op("if"), {cond}, {inner, inner});
        bm->add_return(
            {bm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), ins)});
        return bm;
    };
    auto* then_mod = branch("then");
    auto* else_mod = branch("else");
    auto ret       = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});
    mm->add_return({mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), ret)});

    record_parent_modules r;
    migraphx::run_passes(p, {r});
    auto parents = r.parents->at("inner");
    std::sort(parents.begin(), parents.end());
    EXPECT(parents == std::vector<std::string>{"else", "main", "then"});
}

TEST_CASE(parent_modules_without_program)
{
    migraphx::module m;
    m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {2}});
    record_parent_modules r;
    migraphx::run_passes(m, {r});
    EXPECT(r.parents->at(m.name()).empty());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
