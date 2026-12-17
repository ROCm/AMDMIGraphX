/*
 * The MIT License (MIT)
 *
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include <migraphx/gpu/hoist_load_scalar.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/pass_manager.hpp>
#include <iterator>
#include <test.hpp>

static void run_pass(migraphx::module& m)
{
    migraphx::run_passes(m, {migraphx::gpu::hoist_load_scalar{}});
}

static bool follows(migraphx::instruction_ref ins, migraphx::instruction_ref before)
{
    return std::prev(ins) == before;
}

// The load moves up past kernels that do not feed it, to right after its input
TEST_CASE(load_moves_after_input)
{
    migraphx::shape si{migraphx::shape::int64_type, {1}};
    migraphx::shape sx{migraphx::shape::float_type, {4}};
    migraphx::module m;
    auto idx   = m.add_parameter("idx", si);
    auto x     = m.add_parameter("x", sx);
    auto index = m.add_instruction(migraphx::make_op("add"), idx, idx);
    auto a     = m.add_instruction(migraphx::make_op("add"), x, x);
    auto b     = m.add_instruction(migraphx::make_op("mul"), a, a);
    auto load  = m.add_instruction(migraphx::make_op("hip::load_scalar"), index);
    m.add_return({b, load});
    run_pass(m);
    EXPECT(follows(load, index));
    EXPECT(follows(b, a));
}

// A load of a parameter moves to right after the parameter
TEST_CASE(load_of_parameter)
{
    migraphx::shape si{migraphx::shape::int64_type, {1}};
    migraphx::shape sx{migraphx::shape::float_type, {4}};
    migraphx::module m;
    auto idx  = m.add_parameter("idx", si);
    auto x    = m.add_parameter("x", sx);
    auto a    = m.add_instruction(migraphx::make_op("add"), x, x);
    auto load = m.add_instruction(migraphx::make_op("hip::load_scalar"), idx);
    m.add_return({a, load});
    run_pass(m);
    EXPECT(follows(load, idx));
}

// A load already right after its input stays where it is
TEST_CASE(load_in_place)
{
    migraphx::shape si{migraphx::shape::int64_type, {1}};
    migraphx::module m;
    auto idx   = m.add_parameter("idx", si);
    auto index = m.add_instruction(migraphx::make_op("add"), idx, idx);
    auto load  = m.add_instruction(migraphx::make_op("hip::load_scalar"), index);
    m.add_return({load});
    migraphx::module expected = m;
    run_pass(m);
    EXPECT(m == expected);
}

// With more than one stream the input is only valid here after the wait, so the load
// does not move above it
TEST_CASE(load_stops_at_wait_event)
{
    migraphx::shape si{migraphx::shape::int64_type, {1}};
    migraphx::shape sx{migraphx::shape::float_type, {4}};
    migraphx::module m;
    auto idx   = m.add_parameter("idx", si);
    auto x     = m.add_parameter("x", sx);
    auto index = m.add_instruction(migraphx::make_op("add"), idx, idx);
    auto a     = m.add_instruction(migraphx::make_op("add"), x, x);
    auto wait  = m.add_instruction(migraphx::make_op("gpu::wait_event", {{"event", 0}}));
    auto b     = m.add_instruction(migraphx::make_op("mul"), a, a);
    auto load  = m.add_instruction(migraphx::make_op("hip::load_scalar"), index);
    m.add_return({b, load});
    run_pass(m);
    EXPECT(follows(load, wait));
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
