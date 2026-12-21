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

#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/lowering.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <test.hpp>

static void run_lowering(migraphx::module& m)
{
    auto ctx = migraphx::gpu::context{};
    migraphx::run_passes(m,
                         {migraphx::gpu::lowering{&ctx, false}, migraphx::dead_code_elimination{}});
}

// The submodule parameter is standard and the input is a transposed view: lowering copies the
// input into the parameter layout, since the compiled submodule reads it in that layout
TEST_CASE(select_module_lowering_copies_input_to_parameter_layout)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    migraphx::program p;
    auto* sub  = p.create_module("sub");
    auto sdata = sub->add_parameter("data", s);
    sub->add_return({sub->add_instruction(migraphx::make_op("neg"), sdata)});
    auto select_op =
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{s}})}});

    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {3, 2}});
        auto transposed =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
        auto select = m1.add_instruction(select_op, {transposed}, {sub});
        m1.add_return(
            {m1.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});
    }
    run_lowering(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {3, 2}});
        auto transposed =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
        auto output =
            m2.add_instruction(migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}));
        auto copy_buffer =
            m2.add_instruction(migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}));
        auto copy =
            m2.add_instruction(migraphx::make_op("gpu::contiguous"), transposed, copy_buffer);
        auto select = m2.add_instruction(select_op, {copy, output}, {sub});
        m2.add_return(
            {m2.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(select_module_lowering_nonstandard_destination)
{
    migraphx::shape standard{migraphx::shape::float_type, {2, 3}};
    migraphx::shape transposed{migraphx::shape::float_type, {2, 3}, {1, 2}};
    migraphx::program p;
    auto* sub = p.create_module("sub");
    auto data = sub->add_parameter("data", transposed);
    sub->add_return({sub->add_instruction(migraphx::make_op("neg"), data)});
    auto op = migraphx::make_op(
        "select_module",
        {{"output_dyn_shapes",
          migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{standard}})}});

    migraphx::module m;
    auto x      = m.add_parameter("x", standard);
    auto select = m.add_instruction(op, {x}, {sub});
    m.add_return({m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});
    run_lowering(m);

    migraphx::module expected;
    auto input  = expected.add_parameter("x", standard);
    auto output = expected.add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(standard)}}));
    auto buffer = expected.add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(transposed)}}));
    auto copy     = expected.add_instruction(migraphx::make_op("hip::copy"), input, buffer);
    auto selected = expected.add_instruction(op, {copy, output}, {sub});
    expected.add_return(
        {expected.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), selected)});
    EXPECT(m == expected);
}

TEST_CASE(select_module_lowering_checks_all_inputs_before_copying)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto* first = p.create_module("first");
    first->add_parameter("a", {migraphx::shape::float_type, {2, 3}, {1, 2}});
    auto small = first->add_parameter("b", {migraphx::shape::float_type, {1, 3}});
    first->add_return({first->add_instruction(migraphx::make_op("neg"), small)});
    auto* second = p.create_module("second");
    auto a       = second->add_parameter("a", s);
    auto b       = second->add_parameter("b", s);
    second->add_return({second->add_instruction(migraphx::make_op("add"), a, b)});
    auto* scratch = p.create_module("scratch");
    auto temp     = scratch->add_parameter("a", s);
    scratch->add_parameter("b", s);
    scratch->add_parameter("scratch", {migraphx::shape::int8_type, {64}});
    scratch->add_return({scratch->add_instruction(migraphx::make_op("neg"), temp)});
    auto op =
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{s}})}});

    migraphx::module m;
    auto x      = m.add_parameter("x", s);
    auto y      = m.add_parameter("y", s);
    auto select = m.add_instruction(op, {x, y}, {first, scratch, second});
    m.add_return({m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});
    run_lowering(m);

    migraphx::module expected;
    auto ex = expected.add_parameter("x", s);
    auto ey = expected.add_parameter("y", s);
    auto output =
        expected.add_instruction(migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}));
    auto selected = expected.add_instruction(op, {ex, ey, output}, {first, scratch, second});
    expected.add_return(
        {expected.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), selected)});
    EXPECT(m == expected);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
