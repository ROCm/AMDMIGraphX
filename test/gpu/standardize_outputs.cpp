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
#include <migraphx/gpu/standardize_outputs.hpp>
#include <migraphx/compile_options.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <test.hpp>

static void run_pass(migraphx::program& p)
{
    migraphx::run_passes(p, {migraphx::gpu::standardize_outputs{}});
}

TEST_CASE(nonstandard_output)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 4, 4}};
    migraphx::shape nhwc{migraphx::shape::float_type, {1, 3, 4, 4}, {48, 1, 12, 3}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto y   = mm->add_parameter("y", nhwc);
        mm->add_return({x, y});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto y   = mm->add_parameter("y", nhwc);
        auto alloc =
            mm->add_instruction(migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}));
        auto cont = mm->add_instruction(migraphx::make_op("gpu::contiguous"), y, alloc);
        mm->add_return({x, cont});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(nonstandard_strides_of_unit_dims)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 1, 4, 4}};
    migraphx::shape nhwc{migraphx::shape::float_type, {1, 1, 4, 4}, {16, 1, 4, 1}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        mm->add_return({mm->add_parameter("x", nhwc)});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", nhwc);
        auto alloc =
            mm->add_instruction(migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}));
        mm->add_return({mm->add_instruction(migraphx::make_op("gpu::contiguous"), x, alloc)});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(output_returned_twice)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 4, 4}};
    migraphx::shape nhwc{migraphx::shape::float_type, {1, 3, 4, 4}, {48, 1, 12, 3}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto x   = mm->add_parameter("x", nhwc);
        mm->add_return({x, x});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", nhwc);
        auto alloc =
            mm->add_instruction(migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}));
        auto cont = mm->add_instruction(migraphx::make_op("gpu::contiguous"), x, alloc);
        mm->add_return({cont, cont});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(host_output)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 4, 4}};
    migraphx::shape nhwc{migraphx::shape::float_type, {1, 3, 4, 4}, {48, 1, 12, 3}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto x   = mm->add_parameter("x", nhwc);
        mm->add_return({mm->add_instruction(migraphx::make_op("hip::copy_from_gpu"), x)});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", nhwc);
        auto alloc =
            mm->add_instruction(migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}));
        auto cont = mm->add_instruction(migraphx::make_op("gpu::contiguous"), x, alloc);
        mm->add_return({mm->add_instruction(migraphx::make_op("hip::copy_from_gpu"), cont)});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(select_module_submodule)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 4, 4}};
    migraphx::shape nhwc{migraphx::shape::float_type, {1, 3, 4, 4}, {48, 1, 12, 3}};
    migraphx::shape out_s{std::vector<migraphx::shape>{s}};
    auto select_op =
        migraphx::make_op("select_module", {{"output_dyn_shapes", migraphx::to_value(out_s)}});
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto* sub = p1.create_module("sub");
        sub->add_return({sub->add_parameter("data", nhwc)});

        auto x      = mm->add_parameter("x", nhwc);
        auto select = mm->add_instruction(select_op, {x}, {sub});
        mm->add_return(
            {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto* sub = p2.create_module("sub");
        auto data = sub->add_parameter("data", nhwc);
        auto alloc =
            sub->add_instruction(migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}));
        sub->add_return({sub->add_instruction(migraphx::make_op("gpu::contiguous"), data, alloc)});

        auto x      = mm->add_parameter("x", nhwc);
        auto select = mm->add_instruction(select_op, {x}, {sub});
        mm->add_return(
            {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(if_output)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 4, 4}};
    migraphx::shape nhwc{migraphx::shape::float_type, {1, 3, 4, 4}, {48, 1, 12, 3}};
    migraphx::program p1;
    {
        auto* mm       = p1.get_main_module();
        auto cond      = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type});
        auto x         = mm->add_parameter("x", nhwc);
        auto y         = mm->add_parameter("y", nhwc);
        auto* then_mod = p1.create_module("then");
        auto* else_mod = p1.create_module("else");
        then_mod->add_return({x});
        else_mod->add_return({y});
        auto r = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});
        mm->add_return(
            {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), r)});
    }
    run_pass(p1);

    migraphx::program p2;
    {
        auto* mm       = p2.get_main_module();
        auto cond      = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type});
        auto x         = mm->add_parameter("x", nhwc);
        auto y         = mm->add_parameter("y", nhwc);
        auto* then_mod = p2.create_module("then");
        auto* else_mod = p2.create_module("else");
        then_mod->add_return({x});
        else_mod->add_return({y});
        auto r    = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});
        auto elem = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), r);
        auto alloc =
            mm->add_instruction(migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}));
        mm->add_return({mm->add_instruction(migraphx::make_op("gpu::contiguous"), elem, alloc)});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(dynamic_output)
{
    migraphx::program p1;
    auto* mm = p1.get_main_module();
    mm->add_return(
        {mm->add_parameter("x", {migraphx::shape::float_type, {{1, 4}, {3, 3}, {4, 4}, {4, 4}}})});
    migraphx::program p2 = p1;
    run_pass(p1);
    EXPECT(p1 == p2);
}

TEST_CASE(single_element_output)
{
    migraphx::program p1;
    auto* mm = p1.get_main_module();
    mm->add_return({mm->add_parameter("x", {migraphx::shape::float_type, {1, 1}, {4, 2}})});
    migraphx::program p2 = p1;
    run_pass(p1);
    EXPECT(p1 == p2);
}

TEST_CASE(module_without_return)
{
    migraphx::program p1;
    auto* mm = p1.get_main_module();
    mm->add_parameter("x", {migraphx::shape::float_type, {1, 3, 4, 4}, {48, 1, 12, 3}});
    migraphx::program p2 = p1;
    run_pass(p1);
    EXPECT(p1 == p2);
}

TEST_CASE(compile_single_channel_convolution)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 16, 16}};
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {1, 16, 16, 8}});
    auto w0 =
        mm->add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 8, 3, 3}}, 0));
    auto w1 =
        mm->add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 8, 1, 1}}, 1));
    auto w2 =
        mm->add_literal(migraphx::generate_literal({migraphx::shape::float_type, {3, 1, 3, 3}}, 2));
    auto t =
        mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), x);
    auto c0 = mm->add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), t, w0);
    auto r0 = mm->add_instruction(migraphx::make_op("relu"), c0);
    auto c1 = mm->add_instruction(migraphx::make_op("convolution"), r0, w1);
    auto r1 = mm->add_instruction(migraphx::make_op("relu"), c1);
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), r1, w2)});

    migraphx::compile_options options;
    options.backend_options["standardize_outputs"] = true;
    p.compile(migraphx::make_target("gpu"), options);
    EXPECT(p.get_output_shapes() == std::vector<migraphx::shape>{s});
}
int main(int argc, const char* argv[]) { test::run(argc, argv); }
