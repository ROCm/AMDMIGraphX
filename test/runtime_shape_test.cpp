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

#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/runtime_shape.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/value.hpp>
#include <test.hpp>

TEST_CASE(runtime_allocation_uses_compound_shape_source)
{
    using dd = migraphx::shape::dynamic_dimension;
    using migraphx::sym::lit;
    using migraphx::sym::var;

    const auto n        = var("n", {1, 8});
    const auto extent   = migraphx::sym::min(n + lit(1), lit(8));
    const auto elements = lit(2) * extent;
    const migraphx::shape source_shape{migraphx::shape::float_type,
                                       std::vector<dd>{dd{extent}, dd{lit(2)}}};
    const std::vector<dd> output_dims = {dd{elements}};

    migraphx::program p;
    auto& m     = *p.get_main_module();
    auto source = m.add_parameter("source", source_shape);
    auto output =
        migraphx::try_add_runtime_allocation(m, migraphx::shape::float_type, output_dims, {source});
    EXPECT(output.has_value());
    if(not output.has_value())
        return;
    m.add_return({*output});

    migraphx::program expected;
    auto& expected_m     = *expected.get_main_module();
    auto expected_source = expected_m.add_parameter("source", source_shape);
    auto resolved_dims   = expected_m.add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{elements})}}),
        expected_source);
    auto expected_output = expected_m.add_instruction(
        migraphx::make_op(
            "allocate",
            {{"shape",
              migraphx::to_value(migraphx::shape{migraphx::shape::float_type, output_dims})}}),
        resolved_dims);
    expected_m.add_return({expected_output});

    EXPECT(p == expected);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
