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
#include <migraphx/fuse_pointwise.hpp>
#include <migraphx/simplify_algebra.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/eliminate_contiguous.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <basic_ops.hpp>
#include <migraphx/make_op.hpp>

#include <test.hpp>
#include <pointwise.hpp>

static void run_pass(migraphx::program& p, migraphx::fuse_pointwise pass = {})
{
    migraphx::run_passes(p, {pass, migraphx::dead_code_elimination{}});
}

TEST_CASE(single)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), pass, z);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = add_pointwise(p2, "main:pointwise1", {pass, z}, single_pointwise("add"));
        mm->add_return({add2});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(single_dyn)
{
    migraphx::shape s{migraphx::shape::float_type, {{1, 3}, {4, 8}}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), pass, z);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = add_pointwise(p2, "main:pointwise1", {pass, z}, single_pointwise("add"));
        mm->add_return({add2});
    }
    EXPECT(p1 == p2);
}

// A scalar literal broadcast to a dynamic shape must become a pointwise-module
// parameter instead of being folded into a literal inside the submodule.
TEST_CASE(scalar_broadcast_dyn)
{
    migraphx::shape s{migraphx::shape::float_type, {{2, 4}, {3, 3}}};
    migraphx::shape lit_shape{migraphx::shape::float_type, {1, 1}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto one  = mm->add_literal(migraphx::literal{lit_shape, {1.0f}});
        auto mb   = mm->add_instruction(migraphx::make_op("multibroadcast"), one, x);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, mb);
        mm->add_return({add1});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto one  = mm->add_literal(migraphx::literal{lit_shape, {1.0f}});
        auto mb   = mm->add_instruction(migraphx::make_op("multibroadcast"), one, x);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, mb}, single_pointwise("add"));
        mm->add_return({add1});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(scalar_add_one_element_literal)
{
    // The literal is fused, so the pointwise result is a scalar; it is reshaped back to the rank
    // the unsqueeze reads
    migraphx::shape s{migraphx::shape::int32_type, {1}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto sq   = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), x);
        auto zero = mm->add_literal(migraphx::literal{s, {0}});
        auto add  = mm->add_instruction(migraphx::make_op("add"), sq, zero);
        auto unsq = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), add);
        mm->add_return({unsq});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto add = add_pointwise(p2, "main:pointwise0", {x}, [](auto* pm, const auto& inputs) {
            auto zero = pm->add_literal(
                migraphx::literal{migraphx::shape{migraphx::shape::int32_type}, {0}});
            return pm->add_instruction(migraphx::make_op("add"), inputs[0], zero);
        });
        auto rsp = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1}}}), add);
        mm->add_return({rsp});
    }
    EXPECT(p1.get_output_shapes().front() == migraphx::shape{migraphx::shape::int32_type, {1, 1}});
    EXPECT(p1 == p2);
}

TEST_CASE(double_add)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), add1, z);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto y   = mm->add_parameter("y", s);
        auto z   = mm->add_parameter("z", s);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {x, y, z}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(double_add_crossmodule)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto* sm  = p1.create_module("sub");
        auto add2 = sm->add_instruction(migraphx::make_op("add"), add1, z);
        sm->add_return({add2});
        auto r = mm->add_instruction(mod_pass_op{}, {}, {sm});
        mm->add_return({r});
    }
    run_pass(p1);
    // TODO: Handle crossmodule fusion
    // migraphx::program p2;
    // {
    //     auto* mm = p2.get_main_module();
    //     auto x   = mm->add_parameter("x", s);
    //     auto y   = mm->add_parameter("y", s);
    //     auto z   = mm->add_parameter("z", s);
    //     auto* sm = p2.create_module("sub");
    //     auto fadd =
    //         add_pointwise(p2, sm, "sub:pointwise0", {x, y, z}, [=](auto* pm, const auto& inputs)
    //         {
    //             auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
    //             return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
    //         });
    //     sm->add_return({fadd});
    //     auto r = mm->add_instruction(mod_pass_op{}, {}, {sm});
    //     mm->add_return({r});
    // }
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = add_pointwise(p2, mm, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto* sm  = p2.create_module("sub");
        auto add2 = add_pointwise(p2, sm, "sub:pointwise0", {add1, z}, single_pointwise("add"));
        // auto add2 = sm->add_instruction(migraphx::make_op("add"), add1, z);
        sm->add_return({add2});
        auto r = mm->add_instruction(mod_pass_op{}, {}, {sm});
        mm->add_return({r});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(double_add_without_return)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        mm->add_instruction(migraphx::make_op("add"), add1, z);
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto y   = mm->add_parameter("y", s);
        auto z   = mm->add_parameter("z", s);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {x, y, z}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        mm->add_instruction(migraphx::make_op("identity"), fadd);
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(convert_add_convert)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 3}};
    migraphx::shape s2{migraphx::shape::half_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s2);
        auto convert1 =
            mm->add_instruction(migraphx::make_op("convert", {{"target_type", s2.type()}}), x);
        auto add = mm->add_instruction(migraphx::make_op("add"), convert1, y);
        auto convert2 =
            mm->add_instruction(migraphx::make_op("convert", {{"target_type", s1.type()}}), add);
        mm->add_return({convert2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s1);
        auto y    = mm->add_parameter("y", s2);
        auto fadd = add_pointwise(p2, "main:pointwise0", {x, y}, [=](auto* pm, const auto& inputs) {
            auto convert1 = pm->add_instruction(
                migraphx::make_op("convert", {{"target_type", s2.type()}}), inputs[0]);
            auto add = pm->add_instruction(migraphx::make_op("add"), convert1, inputs[1]);
            return pm->add_instruction(migraphx::make_op("convert", {{"target_type", s1.type()}}),
                                       add);
        });
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(used_twice_not_fused)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), add1, y);
        auto add3 = mm->add_instruction(migraphx::make_op("add"), pass, add2);
        mm->add_return({add3});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto fadd = add_pointwise(
            p2, "main:pointwise1", {add1, y, pass}, [=](auto* pm, const auto& inputs) {
                auto add2 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), inputs[2], add2);
            });
        mm->add_return({fadd});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(used_twice_fused)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), add1, x);
        auto add3 = mm->add_instruction(migraphx::make_op("add"), add1, y);
        auto add4 = mm->add_instruction(migraphx::make_op("add"), add2, add3);
        mm->add_return({add4});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto fadd = add_pointwise(p2, "main:pointwise0", {x, y}, [=](auto* pm, const auto& inputs) {
            auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
            auto add2 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[0]);
            auto add3 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[1]);
            return pm->add_instruction(migraphx::make_op("add"), add2, add3);
        });
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(used_twice_mutli_out_fused)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), add1, x);
        mm->add_return({add1, add2});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto fadd = add_pointwise(
            p2,
            "main:pointwise0",
            {x, y},
            [=](auto* pm, const auto& inputs) -> std::vector<migraphx::instruction_ref> {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto add2 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[0]);
                return {add2, add1};
            });
        auto add1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fadd);
        auto add2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fadd);
        mm->add_return({add1, add2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(used_twice_mutli_out_fused_reorder)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), add1, y);
        auto add3 = mm->add_instruction(migraphx::make_op("add"), pass, add2);
        mm->add_return({add3});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto fadd = add_pointwise(
            p2,
            "main:pointwise0",
            {x, y},
            [=](auto* pm, const auto& inputs) -> std::vector<migraphx::instruction_ref> {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto add2 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[1]);
                return {add2, add1};
            });
        auto add1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fadd);
        auto add2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fadd);
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add3 = add_pointwise(p2, "main:pointwise2", {pass, add2}, single_pointwise("add"));
        mm->add_return({add3});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(used_twice_mutli_out_not_fused)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), add1, pass);
        mm->add_return({add2});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = add_pointwise(p2, "main:pointwise1", {add1, pass}, single_pointwise("add"));
        mm->add_return({add2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(horizontal_mutli_out_fused1)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), x, z);
        mm->add_return({add1, add2});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto fadd = add_pointwise(
            p2,
            "main:pointwise0",
            {x, y, z},
            [=](auto* pm, const auto& inputs) -> std::vector<migraphx::instruction_ref> {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto add2 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[2]);
                return {add2, add1};
            });
        auto add1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fadd);
        auto add2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fadd);
        mm->add_return({add1, add2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(horizontal_mutli_out_fused2)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y1   = mm->add_parameter("y1", s);
        auto y2   = mm->add_parameter("y2", s);
        auto y3   = mm->add_parameter("y3", s);
        auto y4   = mm->add_parameter("y4", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), x, y2);
        auto add3 = mm->add_instruction(migraphx::make_op("add"), x, y3);
        auto add4 = mm->add_instruction(migraphx::make_op("add"), x, y4);
        mm->add_return({add1, add2, add3, add4});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y1   = mm->add_parameter("y1", s);
        auto y2   = mm->add_parameter("y2", s);
        auto y3   = mm->add_parameter("y3", s);
        auto y4   = mm->add_parameter("y4", s);
        auto fadd = add_pointwise(
            p2,
            "main:pointwise0",
            {x, y1, y2, y3, y4},
            [=](auto* pm, const auto& inputs) -> std::vector<migraphx::instruction_ref> {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto add2 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[2]);
                auto add3 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[3]);
                auto add4 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[4]);
                return {add4, add3, add2, add1};
            });
        auto add1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 3}}), fadd);
        auto add2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 2}}), fadd);
        auto add3 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fadd);
        auto add4 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fadd);
        mm->add_return({add1, add2, add3, add4});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(horizontal_mutli_out_same_layout_fused)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 3, 4, 4}, {48, 1, 12, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto mul2 = mm->add_instruction(migraphx::make_op("mul"), x, z);
        mm->add_return({add1, mul2});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto fadd = add_pointwise(
            p2,
            "main:pointwise0",
            {x, y, z},
            [=](auto* pm, const auto& inputs) -> std::vector<migraphx::instruction_ref> {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto mul2 = pm->add_instruction(migraphx::make_op("mul"), inputs[0], inputs[2]);
                return {mul2, add1};
            });
        auto add1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fadd);
        auto mul2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fadd);
        mm->add_return({add1, mul2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(horizontal_mutli_out_layout_mismatch)
{
    migraphx::shape s_nhwc{migraphx::shape::float_type, {1, 3, 4, 4}, {48, 1, 12, 3}};
    migraphx::shape s_nchw{migraphx::shape::float_type, {1, 3, 4, 4}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s_nhwc);
        auto y    = mm->add_parameter("y", s_nhwc);
        auto z    = mm->add_parameter("z", s_nchw);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto mul2 = mm->add_instruction(migraphx::make_op("mul"), x, z);
        mm->add_return({add1, mul2});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s_nhwc);
        auto y    = mm->add_parameter("y", s_nhwc);
        auto z    = mm->add_parameter("z", s_nchw);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto mul2 = add_pointwise(p2, "main:pointwise1", {x, z}, single_pointwise("mul"));
        mm->add_return({add1, mul2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(horizontal_mutli_out_fused3)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto a    = mm->add_parameter("a", s);
        auto b    = mm->add_parameter("b", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), add1, a);
        auto add3 = mm->add_instruction(migraphx::make_op("add"), add1, b);
        mm->add_return({add2, add3});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto a    = mm->add_parameter("a", s);
        auto b    = mm->add_parameter("b", s);
        auto fadd = add_pointwise(
            p2,
            "main:pointwise0",
            {x, y, a, b},
            [=](auto* pm, const auto& inputs) -> std::vector<migraphx::instruction_ref> {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto add2 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
                auto add3 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[3]);
                return {add3, add2};
            });
        auto add2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fadd);
        auto add3 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fadd);
        mm->add_return({add2, add3});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(horizontal_mutli_out_shared_literal_not_fused)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto lit  = mm->add_literal(migraphx::literal{s, {1, 2, 3, 4, 5, 6}});
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, lit);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), y, lit);
        mm->add_return({add1, add2});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto lit  = mm->add_literal(migraphx::literal{s, {1, 2, 3, 4, 5, 6}});
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, lit}, single_pointwise("add"));
        auto add2 = add_pointwise(p2, "main:pointwise1", {y, lit}, single_pointwise("add"));
        mm->add_return({add1, add2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(horizontal_mutli_out_fused_submodule)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto input = mm->add_parameter("input", s);
        auto y     = mm->add_parameter("y", s);
        auto z     = mm->add_parameter("z", s);
        auto* sm   = p1.create_module("sub");
        auto x     = sm->add_parameter("x", s);
        auto add1  = sm->add_instruction(migraphx::make_op("add"), x, y);
        auto add2  = sm->add_instruction(migraphx::make_op("add"), x, z);
        sm->add_return({add1, add2});
        auto r     = mm->add_instruction(mod_pass_op{}, {input}, {sm});
        auto elem1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), r);
        auto elem2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), r);
        mm->add_return({elem1, elem2});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto input = mm->add_parameter("input", s);
        auto y     = mm->add_parameter("y", s);
        auto z     = mm->add_parameter("z", s);
        auto* sm   = p2.create_module("sub");
        auto x     = sm->add_parameter("x", s);
        auto fadd  = add_pointwise(
            p2,
            sm,
            "sub:pointwise0",
            {x, y, z},
            [=](auto* pm, const auto& inputs) -> std::vector<migraphx::instruction_ref> {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto add2 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[2]);
                return {add2, add1};
            });
        auto add1 = sm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fadd);
        auto add2 = sm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fadd);
        sm->add_return({add1, add2});
        auto r     = mm->add_instruction(mod_pass_op{}, {input}, {sm});
        auto elem1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), r);
        auto elem2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), r);
        mm->add_return({elem1, elem2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(horizontal_mutli_out_fused_crossmodule)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto* sm  = p1.create_module("sub");
        auto add1 = sm->add_instruction(migraphx::make_op("add"), x, y);
        auto add2 = sm->add_instruction(migraphx::make_op("add"), x, z);
        sm->add_return({add1, add2});
        auto r     = mm->add_instruction(mod_pass_op{}, {}, {sm});
        auto elem1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), r);
        auto elem2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), r);
        mm->add_return({elem1, elem2});
    }
    run_pass(p1, {.enable_multi_output = true});
    // TODO: Handle cross module fusions
    // migraphx::program p2;
    // {
    //     auto* mm  = p2.get_main_module();
    //     auto x    = mm->add_parameter("x", s);
    //     auto y    = mm->add_parameter("y", s);
    //     auto z    = mm->add_parameter("z", s);
    //     auto* sm = p2.create_module("sub");
    //     auto fadd = add_pointwise(
    //         p2,
    //         sm,
    //         "sub:pointwise0",
    //         {x, y, z},
    //         [=](auto* pm, const auto& inputs) -> std::vector<migraphx::instruction_ref> {
    //             auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
    //             auto add2 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[2]);
    //             return {add2, add1};
    //         });
    //     auto add1 = sm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}),
    //     fadd); auto add2 = sm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index",
    //     0}}), fadd); sm->add_return({add1, add2}); auto r = mm->add_instruction(mod_pass_op{},
    //     {}, {sm}); auto elem1 = mm->add_instruction(migraphx::make_op("get_tuple_elem",
    //     {{"index", 0}}), r); auto elem2 = mm->add_instruction(migraphx::make_op("get_tuple_elem",
    //     {{"index", 1}}), r); mm->add_return({elem1, elem2});
    // }
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto z    = mm->add_parameter("z", s);
        auto* sm  = p2.create_module("sub");
        auto add1 = add_pointwise(p2, sm, "sub:pointwise0", {x, y}, single_pointwise("add"));
        auto add2 = add_pointwise(p2, sm, "sub:pointwise1", {x, z}, single_pointwise("add"));
        sm->add_return({add1, add2});
        auto r     = mm->add_instruction(mod_pass_op{}, {}, {sm});
        auto elem1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), r);
        auto elem2 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), r);
        mm->add_return({elem1, elem2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(duplicate_inputs)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, x);
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), pass, y);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x}, [=](auto* pm, const auto& inputs) {
            return pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[0]);
        });
        auto pass = mm->add_instruction(pass_op{}, add1);
        auto add2 = add_pointwise(p2, "main:pointwise1", {pass, y}, single_pointwise("add"));
        mm->add_return({add2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(scalar_input)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto one = mm->add_literal(1.0f);
        auto y =
            mm->add_instruction(migraphx::make_op("scalar", {{"scalar_bcst_dims", s.lens()}}), one);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        mm->add_return({add1});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x}, [=](auto* pm, const auto& inputs) {
            auto y = pm->add_literal(1.0f);
            return pm->add_instruction(migraphx::make_op("add"), inputs[0], y);
        });
        mm->add_return({add1});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(scalar_like_input)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 1}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto one = mm->add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}});
        auto y =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), one);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        mm->add_return({add1});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x}, [=](auto* pm, const auto& inputs) {
            auto y = pm->add_literal(1.0f);
            return pm->add_instruction(migraphx::make_op("add"), inputs[0], y);
        });
        mm->add_return({add1});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(contiguous_input)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto one = mm->add_literal(1.0f);
        auto yb =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), one);
        auto y    = mm->add_instruction(migraphx::make_op("contiguous"), yb);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        mm->add_return({add1});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x}, [=](auto* pm, const auto& inputs) {
            auto y = pm->add_literal(1.0f);
            return pm->add_instruction(migraphx::make_op("add"), inputs[0], y);
        });
        mm->add_return({add1});
    }
    EXPECT(p1 == p2);
}

TEST_CASE(contiguous_boolean_input)
{

    migraphx::shape s{migraphx::shape::bool_type, {2, 3}};
    migraphx::shape s_lit{migraphx::shape::bool_type, {1}, {0}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto one = mm->add_literal(migraphx::literal(s_lit, {1.0}));
        auto yb =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), one);
        auto y    = mm->add_instruction(migraphx::make_op("contiguous"), yb);
        auto xor1 = mm->add_instruction(migraphx::make_op("logical_xor"), x, y);
        mm->add_return({xor1});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto xor1 = add_pointwise(p2, "main:pointwise0", {x}, [=](auto* pm, const auto& inputs) {
            auto y = pm->add_literal(migraphx::literal(s_lit, {1}));
            return pm->add_instruction(migraphx::make_op("logical_xor"), inputs[0], y);
        });
        mm->add_return({xor1});
    }
}

TEST_CASE(all_scalar_input)
{
    migraphx::shape s{migraphx::shape::float_type};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        mm->add_return({add1});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, [=](auto* pm, const auto& inputs) {
            return pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
        });
        mm->add_return({add1});
    }
    EXPECT(p1.get_output_shapes().size() == 1);
    EXPECT(p1.get_output_shapes().front().scalar());
    EXPECT(p1.get_output_shapes() == p2.get_output_shapes());
    EXPECT(p1 == p2);
}

TEST_CASE(no_input)
{
    migraphx::program p;
    {
        auto* mm = p.get_main_module();
        migraphx::shape g_shape{migraphx::shape::int64_type, {1}, {0}};
        migraphx::shape s_indices{migraphx::shape::int32_type, {3}};
        std::vector<int> indices{3, 800, 800};
        auto a0  = mm->add_literal(migraphx::literal{s_indices, indices});
        auto a1  = mm->add_literal(migraphx::literal{g_shape, {1}});
        int axis = 0;
        auto out = mm->add_instruction(migraphx::make_op("gather", {{"axis", axis}}), a0, a1);
        mm->add_return({out});
    }
    run_pass(p);

    // This should NOT create a pointwise module if there are no inputs here.
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        migraphx::shape g_shape{migraphx::shape::int64_type, {1}, {0}};
        migraphx::shape s_indices{migraphx::shape::int32_type, {3}};
        std::vector<int> indices{3, 800, 800};
        auto a0  = mm->add_literal(migraphx::literal{s_indices, indices});
        auto a1  = mm->add_literal(migraphx::literal{g_shape, {1}});
        int axis = 0;
        auto out = mm->add_instruction(migraphx::make_op("gather", {{"axis", axis}}), a0, a1);
        mm->add_return({out});
    }
    EXPECT(p == p2);
}

TEST_CASE(add_reshape_add)
{
    migraphx::shape s1{migraphx::shape::float_type, {3, 10, 16}};
    migraphx::shape s2{migraphx::shape::float_type, {3, 40, 2, 2}};
    migraphx::shape s3{migraphx::shape::float_type, {3, 10, 4, 2, 2}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s1);
        auto y    = mm->add_parameter("y", s1);
        auto z    = mm->add_parameter("z", s2);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), reshape, z);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto x2  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), x);
        auto y2  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), y);
        auto z2  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), z);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {x2, y2, z2}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), fadd);
        mm->add_return({reshape});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_transpose_reshape_add)
{
    migraphx::shape s1{migraphx::shape::float_type, {3, 16, 10}};
    migraphx::shape s2{migraphx::shape::float_type, {3, 40, 2, 2}};
    migraphx::shape s3{migraphx::shape::float_type, {3, 10, 4, 2, 2}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s1);
        auto y    = mm->add_parameter("y", s1);
        auto z    = mm->add_parameter("z", s2);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto transpose =
            mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), add1);
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), transpose);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), reshape, z);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto x2 =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {3, 4, 2, 2, 10}}}), x);
        auto x3 = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 4, 1, 2, 3}}}), x2);
        auto y2 =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", {3, 4, 2, 2, 10}}}), y);
        auto y3 = mm->add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 4, 1, 2, 3}}}), y2);
        auto z2 = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), z);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {x3, y3, z2}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), fadd);
        mm->add_return({reshape});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_contiguous_reshape_add)
{
    auto s1 =
        migraphx::shape::from_permutation(migraphx::shape::float_type, {3, 10, 16}, {0, 2, 1});
    auto s2 = migraphx::shape{migraphx::shape::float_type, {3, 40, 2, 2}};
    auto s3 = migraphx::shape{migraphx::shape::float_type, {3, 10, 4, 2, 2}};
    migraphx::program p1;
    {
        auto* mm        = p1.get_main_module();
        auto x          = mm->add_parameter("x", s1);
        auto y          = mm->add_parameter("y", s1);
        auto z          = mm->add_parameter("z", s2);
        auto add1       = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto contiguous = mm->add_instruction(migraphx::make_op("contiguous"), add1);
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), contiguous);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), reshape, z);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto x2  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), x);
        auto y2  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), y);
        auto z2  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), z);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {x2, y2, z2}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), fadd);
        mm->add_return({reshape});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_reshape_add_nonstandard)
{
    migraphx::shape s1 =
        migraphx::shape::from_permutation(migraphx::shape::float_type, {3, 10, 16}, {2, 0, 1});
    migraphx::shape s2{migraphx::shape::float_type, {3, 40, 2, 2}};
    migraphx::shape s3{migraphx::shape::float_type, {3, 10, 4, 2, 2}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s1);
        auto y    = mm->add_parameter("y", s1);
        auto z    = mm->add_parameter("z", s2);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), reshape, z);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto x2  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), x);
        auto y2  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), y);
        auto z2  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), z);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {x2, y2, z2}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), fadd);
        mm->add_return({reshape});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_unsqueeze_add_nonstandard)
{
    migraphx::shape s1 =
        migraphx::shape::from_permutation(migraphx::shape::float_type, {3, 10, 16}, {2, 0, 1});
    migraphx::shape s2{migraphx::shape::float_type, {3, 10, 1, 16}};
    migraphx::program p1;
    {
        auto* mm       = p1.get_main_module();
        auto x         = mm->add_parameter("x", s1);
        auto y         = mm->add_parameter("y", s1);
        auto z         = mm->add_parameter("z", s2);
        auto add1      = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto unsqueeze = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), add1);
        auto add2      = mm->add_instruction(migraphx::make_op("add"), unsqueeze, z);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto x2  = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), x);
        auto y2  = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), y);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {x2, y2, z}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_reshape_add_error)
{
    migraphx::shape s1{migraphx::shape::float_type, {6, 35}};
    migraphx::shape s2{migraphx::shape::float_type, {3, 7, 2, 5}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s1);
        auto y    = mm->add_parameter("y", s1);
        auto z    = mm->add_parameter("z", s2);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), reshape, z);
        mm->add_return({add2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto x     = mm->add_parameter("x", s1);
        auto y     = mm->add_parameter("y", s1);
        auto z     = mm->add_parameter("z", s2);
        auto fadd1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto reshape =
            mm->add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), fadd1);
        auto fadd2 = add_pointwise(p2, "main:pointwise1", {reshape, z}, single_pointwise("add"));
        mm->add_return({fadd2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_broadcast_add)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 1}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto x     = mm->add_parameter("x", s1);
        auto y     = mm->add_parameter("y", s1);
        auto z     = mm->add_parameter("z", s2);
        auto add1  = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto badd1 = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), badd1, z);
        mm->add_return({add2});
    }
    run_pass(p1, {.enable_rewrite_broadcasts = true});
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto bx =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), x);
        auto by =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), y);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {bx, by, z}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_broadcast_axis_add)
{
    migraphx::shape s1{migraphx::shape::float_type, {3}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto x     = mm->add_parameter("x", s1);
        auto y     = mm->add_parameter("y", s1);
        auto z     = mm->add_parameter("z", s2);
        auto add1  = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto badd1 = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", s2.lens()}}), add1);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), badd1, z);
        mm->add_return({add2});
    }
    run_pass(p1, {.enable_rewrite_broadcasts = true});
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto bx  = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", s2.lens()}}), x);
        auto by = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", s2.lens()}}), y);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {bx, by, z}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_squeeze_broadcast_add)
{
    migraphx::shape s1{migraphx::shape::float_type, {1, 1, 1, 4}};
    migraphx::shape s2{migraphx::shape::float_type, {1, 4, 3, 3}};
    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto x     = mm->add_parameter("x", s1);
        auto y     = mm->add_parameter("y", s1);
        auto z     = mm->add_parameter("z", s2);
        auto add1  = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto sq    = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {1, 2}}}), add1);
        auto badd1 = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", s2.lens()}}), sq);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), badd1, z);
        mm->add_return({add2});
    }
    run_pass(p1, {.enable_rewrite_broadcasts = true});
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto sx  = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {1, 2}}}), x);
        auto bx  = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", s2.lens()}}), sx);
        auto sy = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {1, 2}}}), y);
        auto by = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", s2.lens()}}), sy);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {bx, by, z}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_reshape_multibroadcast_add)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 2}};
    migraphx::shape s2{migraphx::shape::float_type, {3, 4}};
    migraphx::program p1;
    {
        auto* mm     = p1.get_main_module();
        auto x       = mm->add_parameter("x", s1);
        auto y       = mm->add_parameter("y", s1);
        auto z       = mm->add_parameter("z", s2);
        auto add1    = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto reshape = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4}}}), add1);
        auto badd1   = mm->add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), reshape);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), badd1, z);
        mm->add_return({add2});
    }
    run_pass(p1, {.enable_rewrite_broadcasts = true});
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto rx  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {4}}}), x);
        auto bx  = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", s2.lens()}}), rx);
        auto ry = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {4}}}), y);
        auto by = mm->add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", s2.lens()}}), ry);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {bx, by, z}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(add_broadcast_add_dyn)
{
    migraphx::shape s1{migraphx::shape::float_type, {{2, 4}, {1, 1}}};
    migraphx::shape s2{migraphx::shape::float_type, {{2, 4}, {3, 3}}};
    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto x     = mm->add_parameter("x", s1);
        auto y     = mm->add_parameter("y", s1);
        auto z     = mm->add_parameter("z", s2);
        auto add1  = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto badd1 = mm->add_instruction(migraphx::make_op("multibroadcast"), add1, z);
        auto add2  = mm->add_instruction(migraphx::make_op("add"), badd1, z);
        mm->add_return({add2});
    }
    run_pass(p1, {.enable_rewrite_broadcasts = true});
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s1);
        auto y   = mm->add_parameter("y", s1);
        auto z   = mm->add_parameter("z", s2);
        auto bx  = mm->add_instruction(migraphx::make_op("multibroadcast"), x, z);
        auto by  = mm->add_instruction(migraphx::make_op("multibroadcast"), y, z);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {bx, by, z}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(rewrite_broadcast_multi_output)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto l0  = mm->add_literal(1.0f);
        auto l1  = mm->add_literal(2.0f);
        auto mb0 =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), l0);
        auto pw0 =
            add_pointwise(p1, "main:pointwise0", {l0, l1}, [=](auto* pm, const auto& inputs) {
                return pm->add_instruction(migraphx::make_op("mul"), inputs[0], inputs[1]);
            });
        auto mb1 =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), pw0);
        auto pw1 =
            add_pointwise(p1, "main:pointwise1", {mb0, mb1}, [=](auto* pm, const auto& inputs) {
                return pm->add_instruction(migraphx::make_op("mul"), inputs[0], inputs[1]);
            });
        auto pw2 = add_pointwise(p1, "main:pointwise2", {pw1}, [=](auto* pm, const auto& inputs) {
            return pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[0]);
        });
        mm->add_return({pw1, pw2});
    }
    run_pass(p1, {.enable_rewrite_broadcasts = true});
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto l0  = mm->add_literal(1.0f);
        auto l1  = mm->add_literal(2.0f);
        auto mb0 =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), l0);
        auto mb1 =
            mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), l1);
        auto pw0 =
            add_pointwise(p2, "main:pointwise0", {mb0, mb1}, [=](auto* pm, const auto& inputs) {
                auto mul0 = pm->add_instruction(migraphx::make_op("mul"), inputs[0], inputs[1]);
                auto mul1 = pm->add_instruction(migraphx::make_op("mul"), inputs[0], mul0);
                auto add0 = pm->add_instruction(migraphx::make_op("add"), mul1, mul1);
                return std::vector<migraphx::instruction_ref>{add0, mul1};
            });
        auto get_elem1 =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), pw0);
        auto get_elem0 =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), pw0);
        mm->add_return({get_elem1, get_elem0});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(if_cross_module_multi_out_find_output)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s1);
        auto y    = mm->add_parameter("y", s1);
        auto cond = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type, {1}});
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);

        auto* then_mod = p1.create_module("If_then_1");
        {
            auto relu = then_mod->add_instruction(migraphx::make_op("relu"), add1);
            then_mod->add_return({relu});
        }

        auto* else_mod = p1.create_module("If_else_1");
        {
            else_mod->add_return({add1});
        }

        auto if_ins = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});

        auto sqrt = mm->add_instruction(migraphx::make_op("sqrt"), x);
        mm->add_return({sqrt, if_ins});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s1);
        auto y    = mm->add_parameter("y", s1);
        auto cond = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type, {1}});
        auto fused = add_pointwise(
            p2,
            "main:pointwise0",
            {x, y},
            [=](auto* pm, const auto& inputs) -> std::vector<migraphx::instruction_ref> {
                auto sqrt_r = pm->add_instruction(migraphx::make_op("sqrt"), inputs[0]);
                auto add_r  = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return {sqrt_r, add_r};
            });
        auto sqrt_out =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fused);
        auto add_out =
            mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fused);

        auto* then_mod = p2.create_module("If_then_1");
        {
            auto relu = add_pointwise(
                p2, then_mod, "If_then_1:pointwise0", {add_out}, single_pointwise("relu"));
            then_mod->add_return({relu});
        }

        auto* else_mod = p2.create_module("If_else_1");
        {
            else_mod->add_return({add_out});
        }

        auto if_ins = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});
        mm->add_return({sqrt_out, if_ins});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(if_cross_module_multi_out_find_input)
{
    migraphx::shape s1{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s1);
        auto y    = mm->add_parameter("y", s1);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto cond = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type, {1}});

        auto* then_mod = p1.create_module("If_then_1");
        {
            auto relu = then_mod->add_instruction(migraphx::make_op("relu"), add1);
            then_mod->add_return({relu});
        }

        auto* else_mod = p1.create_module("If_else_1");
        {
            else_mod->add_return({x});
        }

        auto if_ins = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});

        auto sqrt = mm->add_instruction(migraphx::make_op("sqrt"), add1);
        mm->add_return({sqrt, if_ins});
    }
    run_pass(p1, {.enable_multi_output = true});
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s1);
        auto y    = mm->add_parameter("y", s1);
        auto cond = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type, {1}});
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));

        auto* then_mod = p2.create_module("If_then_1");
        {
            auto relu = add_pointwise(
                p2, then_mod, "If_then_1:pointwise0", {add1}, single_pointwise("relu"));
            then_mod->add_return({relu});
        }

        auto* else_mod = p2.create_module("If_else_1");
        {
            else_mod->add_return({x});
        }

        auto if_ins = mm->add_instruction(migraphx::make_op("if"), {cond}, {then_mod, else_mod});

        auto sqrt = add_pointwise(p2, "main:pointwise1", {add1}, single_pointwise("sqrt"));
        mm->add_return({sqrt, if_ins});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(split_pointwise_slices)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 6}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto s1   = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), add1);
        auto s2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), add1);
        auto neg1 = mm->add_instruction(migraphx::make_op("neg"), s1);
        auto neg2 = mm->add_instruction(migraphx::make_op("neg"), s2);
        mm->add_return({neg1, neg2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto y   = mm->add_parameter("y", s);
        auto x1  = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), x);
        auto y1 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), y);
        auto x2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), x);
        auto y2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), y);
        auto fused1 =
            add_pointwise(p2, "main:pointwise0:split0", {x1, y1}, [](auto* pm, const auto& inputs) {
                auto add = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("neg"), add);
            });
        auto fused2 =
            add_pointwise(p2, "main:pointwise0:split1", {x2, y2}, [](auto* pm, const auto& inputs) {
                auto add = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("neg"), add);
            });
        mm->add_return({fused1, fused2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(split_pointwise_slices_dynamic)
{
    // Dynamic slices (the 2-4 input form) must not be split through, since the
    // optimization only applies to the single-input (static) slice form. The add
    // and each neg are still fused, but the slices stay in between.
    migraphx::shape s{migraphx::shape::float_type, {2, 6}};
    migraphx::shape si{migraphx::shape::int64_type, {1}};
    migraphx::program p1;
    {
        auto* mm     = p1.get_main_module();
        auto x       = mm->add_parameter("x", s);
        auto y       = mm->add_parameter("y", s);
        auto starts0 = mm->add_parameter("starts0", si);
        auto ends0   = mm->add_parameter("ends0", si);
        auto starts1 = mm->add_parameter("starts1", si);
        auto ends1   = mm->add_parameter("ends1", si);
        auto add1    = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto s1 =
            mm->add_instruction(migraphx::make_op("slice", {{"axes", {1}}}), add1, starts0, ends0);
        auto s2 =
            mm->add_instruction(migraphx::make_op("slice", {{"axes", {1}}}), add1, starts1, ends1);
        auto neg1 = mm->add_instruction(migraphx::make_op("neg"), s1);
        auto neg2 = mm->add_instruction(migraphx::make_op("neg"), s2);
        mm->add_return({neg1, neg2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm     = p2.get_main_module();
        auto x       = mm->add_parameter("x", s);
        auto y       = mm->add_parameter("y", s);
        auto starts0 = mm->add_parameter("starts0", si);
        auto ends0   = mm->add_parameter("ends0", si);
        auto starts1 = mm->add_parameter("starts1", si);
        auto ends1   = mm->add_parameter("ends1", si);
        auto add1    = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto s1 =
            mm->add_instruction(migraphx::make_op("slice", {{"axes", {1}}}), add1, starts0, ends0);
        auto s2 =
            mm->add_instruction(migraphx::make_op("slice", {{"axes", {1}}}), add1, starts1, ends1);
        auto neg1 = add_pointwise(p2, "main:pointwise1", {s1}, single_pointwise("neg"));
        auto neg2 = add_pointwise(p2, "main:pointwise2", {s2}, single_pointwise("neg"));
        mm->add_return({neg1, neg2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(split_pointwise_slices_3way)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 9}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto s1   = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), add1);
        auto s2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), add1);
        auto s3 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {6}}, {"ends", {9}}}), add1);
        auto neg1 = mm->add_instruction(migraphx::make_op("neg"), s1);
        auto neg2 = mm->add_instruction(migraphx::make_op("neg"), s2);
        auto neg3 = mm->add_instruction(migraphx::make_op("neg"), s3);
        mm->add_return({neg1, neg2, neg3});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto y   = mm->add_parameter("y", s);
        auto x1  = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), x);
        auto y1 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), y);
        auto x2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), x);
        auto y2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), y);
        auto x3 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {6}}, {"ends", {9}}}), x);
        auto y3 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {6}}, {"ends", {9}}}), y);
        auto fused1 =
            add_pointwise(p2, "main:pointwise0:split0", {x1, y1}, [](auto* pm, const auto& inputs) {
                auto add = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("neg"), add);
            });
        auto fused2 =
            add_pointwise(p2, "main:pointwise0:split1", {x2, y2}, [](auto* pm, const auto& inputs) {
                auto add = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("neg"), add);
            });
        auto fused3 =
            add_pointwise(p2, "main:pointwise0:split2", {x3, y3}, [](auto* pm, const auto& inputs) {
                auto add = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("neg"), add);
            });
        mm->add_return({fused1, fused2, fused3});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(split_pointwise_slices_not_all_slices)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 6}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto s1   = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), add1);
        auto neg1 = mm->add_instruction(migraphx::make_op("neg"), s1);
        auto neg2 = mm->add_instruction(migraphx::make_op("neg"), add1);
        mm->add_return({neg1, neg2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto s1   = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), add1);
        auto neg1 = add_pointwise(p2, "main:pointwise1", {s1}, single_pointwise("neg"));
        auto neg2 = add_pointwise(p2, "main:pointwise2", {add1}, single_pointwise("neg"));
        mm->add_return({neg1, neg2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(split_pointwise_slices_overlap)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 6}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto s1   = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), add1);
        auto s2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {6}}}), add1);
        auto neg1 = mm->add_instruction(migraphx::make_op("neg"), s1);
        auto neg2 = mm->add_instruction(migraphx::make_op("neg"), s2);
        mm->add_return({neg1, neg2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto s1   = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), add1);
        auto s2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {6}}}), add1);
        auto neg1 = add_pointwise(p2, "main:pointwise1", {s1}, single_pointwise("neg"));
        auto neg2 = add_pointwise(p2, "main:pointwise2", {s2}, single_pointwise("neg"));
        mm->add_return({neg1, neg2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(split_pointwise_slices_no_downstream_pw)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 6}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        auto s1   = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), add1);
        auto s2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), add1);
        mm->add_return({s1, s2});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = add_pointwise(p2, "main:pointwise0", {x, y}, single_pointwise("add"));
        auto s1   = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), add1);
        auto s2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {6}}}), add1);
        mm->add_return({s1, s2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(split_pointwise_slices_3input_add)
{
    // Matches the Topaz model pattern: add_add → slice → add_leaky_relu
    migraphx::shape s{migraphx::shape::float_type, {1, 64, 128, 128}};
    migraphx::shape s_half{migraphx::shape::float_type, {1, 32, 128, 128}};
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto a   = mm->add_parameter("a", s);
        auto b   = mm->add_parameter("b", s);
        auto c   = mm->add_parameter("c", s);
        auto d   = mm->add_parameter("d", s_half);
        // 3-input add (like add_add_kernel)
        auto add1 = mm->add_instruction(migraphx::make_op("add"), a, b);
        auto add2 = mm->add_instruction(migraphx::make_op("add"), add1, c);
        // Two non-overlapping slices
        auto s1 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {32}}}), add2);
        auto s2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {32}}, {"ends", {64}}}), add2);
        // Downstream pointwise ops (bias + leaky_relu pattern)
        auto relu1 = mm->add_instruction(migraphx::make_op("relu"), s1);
        auto add3  = mm->add_instruction(migraphx::make_op("add"), s2, d);
        mm->add_return({relu1, add3});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto a   = mm->add_parameter("a", s);
        auto b   = mm->add_parameter("b", s);
        auto c   = mm->add_parameter("c", s);
        auto d   = mm->add_parameter("d", s_half);
        // Sliced inputs for first path
        auto a1 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {32}}}), a);
        auto b1 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {32}}}), b);
        auto c1 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {32}}}), c);
        // Sliced inputs for second path
        auto a2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {32}}, {"ends", {64}}}), a);
        auto b2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {32}}, {"ends", {64}}}), b);
        auto c2 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {32}}, {"ends", {64}}}), c);
        // Fused: add+add+relu for first slice
        auto fused1 = add_pointwise(
            p2, "main:pointwise0:split0", {a1, b1, c1}, [](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto add2 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
                return pm->add_instruction(migraphx::make_op("relu"), add2);
            });
        // Fused: add+add+add for second slice
        auto fused2 = add_pointwise(
            p2, "main:pointwise0:split1", {a2, b2, c2, d}, [](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto add2 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
                return pm->add_instruction(migraphx::make_op("add"), add2, inputs[3]);
            });
        mm->add_return({fused1, fused2});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(dedup_duplicate_pointwise_inputs)
{
    // A pointwise whose operand list contains the same instruction more than once
    // (as eliminate_common_subexpression can produce by merging two operands). Its
    // submodule still has a distinct parameter per operand slot. Fusing it must not
    // trip the parameter/operand count invariant.
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto add_xyx = [](auto* pm, const auto& inputs) {
        auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
        return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
    };
    migraphx::program p1;
    {
        auto* mm = p1.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto y   = mm->add_parameter("y", s);
        // duplicate operand: x is passed at positions 0 and 2
        auto pw0 = add_pointwise(p1, "main:pointwise0", {x, y, x}, add_xyx);
        auto pw1 = add_pointwise(p1, "main:pointwise1", {pw0}, single_pointwise("relu"));
        mm->add_return({pw1});
    }
    run_pass(p1);
    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto y   = mm->add_parameter("y", s);
        auto fused =
            add_pointwise(p2, "main:pointwise0:dedup", {x, y}, [](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                auto add2 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[0]);
                return pm->add_instruction(migraphx::make_op("relu"), add2);
            });
        mm->add_return({fused});
    }
    EXPECT(p1.sort() == p2.sort());
}

// Two adds fused into a single pointwise op via fuse_pointwise.
// Both symbols should appear on the fused pointwise instruction.
//
//  Before:                          After:
//
//   x   y                           x  y  z
//    \ /                              \ | /
//    add  {add1}                   pointwise  {add1, add2}
//     |  z                             |
//     | /                           @return
//    add  {add2}
//     |
//   @return
//
TEST_CASE(debug_symbols_pw_double_add)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm                       = p1.get_main_module();
        auto x                         = mm->add_parameter("x", s);
        auto y                         = mm->add_parameter("y", s);
        auto z                         = mm->add_parameter("z", s);
        migraphx::instruction_ref add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        mm->add_debug_symbols(add1, {"add1"});
        migraphx::instruction_ref add2 = mm->add_instruction(migraphx::make_op("add"), add1, z);
        mm->add_debug_symbols(add2, {"add2"});
        mm->add_return({add2});
    }
    migraphx::run_passes(p1, {migraphx::fuse_pointwise{}, migraphx::dead_code_elimination{}});

    migraphx::program p2;
    {
        auto* mm = p2.get_main_module();
        auto x   = mm->add_parameter("x", s);
        auto y   = mm->add_parameter("y", s);
        auto z   = mm->add_parameter("z", s);
        auto fadd =
            add_pointwise(p2, "main:pointwise0", {x, y, z}, [=](auto* pm, const auto& inputs) {
                auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
                return pm->add_instruction(migraphx::make_op("add"), add1, inputs[2]);
            });
        mm->add_debug_symbols(fadd, {"add1", "add2"});
        mm->add_return({fadd});
    }
    EXPECT(p1 == p2);
}

//  Before:                       After:
//
//    x   y                        x   y
//     \ /                          \ /
//     add1 {add1}               pointwise  {add1, add2, add3, add4}
//    / \                            |
//   x   y                        @return
//   |   |
//  add2 add3 {add2} {add3}
//    \  /
//    add4 {add4}
//      |
//   @return
//
TEST_CASE(debug_symbols_pw_used_twice_fused)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto add1 = mm->add_instruction(migraphx::make_op("add"), x, y);
        mm->add_debug_symbols(add1, {"onnx:add1"});
        auto add2 = mm->add_instruction(migraphx::make_op("add"), add1, x);
        mm->add_debug_symbols(add2, {"onnx:add2"});
        auto add3 = mm->add_instruction(migraphx::make_op("add"), add1, y);
        mm->add_debug_symbols(add3, {"onnx:add3"});
        auto add4 = mm->add_instruction(migraphx::make_op("add"), add2, add3);
        mm->add_debug_symbols(add4, {"onnx:add4"});
        mm->add_return({add4});
    }
    migraphx::run_passes(p1, {migraphx::fuse_pointwise{}, migraphx::dead_code_elimination{}});

    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto y    = mm->add_parameter("y", s);
        auto fadd = add_pointwise(p2, "main:pointwise0", {x, y}, [=](auto* pm, const auto& inputs) {
            auto add1 = pm->add_instruction(migraphx::make_op("add"), inputs[0], inputs[1]);
            auto add2 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[0]);
            auto add3 = pm->add_instruction(migraphx::make_op("add"), add1, inputs[1]);
            return pm->add_instruction(migraphx::make_op("add"), add2, add3);
        });
        mm->add_debug_symbols(fadd, {"onnx:add1", "onnx:add2", "onnx:add3", "onnx:add4"});
        mm->add_return({fadd});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(hoist_silu_above_slices)
{
    // A SiLU (mul(x, sigmoid(x))) replicated across sibling slices that only
    // partially tile their tensor.  The raw sigmoid/mul diamond blocks the split
    // fusion, but once fuse_pointwise collapses each SiLU into a single pointwise
    // op, find_splits (simplify_algebra) hoists it above the slices: the SiLU is
    // computed once on the bounding slice and each consumer re-slices its
    // sub-range.
    auto s = migraphx::shape{migraphx::shape::float_type, {3, 4}};
    migraphx::program p1;
    {
        auto* mm   = p1.get_main_module();
        auto input = mm->add_parameter("x", s);
        auto s0    = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto s1 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto sig0 = mm->add_instruction(migraphx::make_op("sigmoid"), s0);
        auto mul0 = mm->add_instruction(migraphx::make_op("mul"), s0, sig0);
        auto sig1 = mm->add_instruction(migraphx::make_op("sigmoid"), s1);
        auto mul1 = mm->add_instruction(migraphx::make_op("mul"), s1, sig1);
        mm->add_return({mul0, mul1});
    }
    migraphx::run_passes(p1,
                         {migraphx::simplify_algebra{},
                          migraphx::dead_code_elimination{},
                          migraphx::fuse_pointwise{},
                          migraphx::dead_code_elimination{},
                          migraphx::simplify_algebra{},
                          migraphx::dead_code_elimination{}});

    migraphx::program p2;
    {
        auto* mm   = p2.get_main_module();
        auto input = mm->add_parameter("x", s);
        auto big   = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), input);
        auto silu = add_pointwise(p2, "main:pointwise0", {big}, [=](auto* pm, const auto& inputs) {
            auto sig = pm->add_instruction(migraphx::make_op("sigmoid"), inputs[0]);
            return pm->add_instruction(migraphx::make_op("mul"), inputs[0], sig);
        });
        auto sub0 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), silu);
        auto sub1 = mm->add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), silu);
        mm->add_return({sub0, sub1});
    }
    EXPECT(p1 == p2);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
