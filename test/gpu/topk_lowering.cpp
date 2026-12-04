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
#include <migraphx/module.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/serialize.hpp>
#include <test.hpp>

static void run_lowering(migraphx::module& m)
{
    auto ctx = migraphx::gpu::context{};
    migraphx::run_passes(m,
                         {migraphx::gpu::lowering{&ctx, false}, migraphx::dead_code_elimination{}});
}

// Output i of a tuple computed on the host, copied to the GPU
static migraphx::instruction_ref
add_output_copy(migraphx::module& m, migraphx::instruction_ref r, std::size_t i)
{
    auto out    = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", i}}), r);
    auto buffer = m.add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(out->get_shape())}}));
    return m.add_instruction(migraphx::make_op("hip::copy_to_gpu"), out, buffer);
}

// A topk of k = 9000 does not fit the lds of the kernel, so it runs on the host from its input
// copied back from the GPU, and its outputs are copied to the GPU
TEST_CASE(topk_lowering_too_large_for_kernel)
{
    migraphx::shape s{migraphx::shape::float_type, {9000}};
    auto topk = migraphx::make_op("topk", {{"k", 9000}, {"axis", 0}, {"largest", true}});
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s);
        auto r   = m1.add_instruction(topk, x);
        auto val = m1.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), r);
        auto idx = m1.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), r);
        m1.add_return({val, idx});
    }
    run_lowering(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto copy   = m2.add_instruction(migraphx::make_op("hip::copy_from_gpu"), x);
        auto r      = m2.add_instruction(topk, copy);
        auto values = add_output_copy(m2, r, 0);
        m2.add_return({values, add_output_copy(m2, r, 1)});
    }
    EXPECT(m1 == m2);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
