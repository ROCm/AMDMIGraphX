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
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/eliminate_device_copy.hpp>
#include <migraphx/gpu/hip.hpp>
#include <migraphx/gpu/lowering.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/shape.hpp>
#include <migraphx/value.hpp>
#include <test.hpp>

#include <algorithm>
#include <numeric>

namespace gpu = migraphx::gpu;

static void run_pass(migraphx::module& m)
{
    auto ctx = gpu::context{};
    migraphx::run_passes(m,
                         {gpu::lowering{&ctx, false},
                          gpu::eliminate_device_copy{},
                          migraphx::dead_code_elimination{}});
}

// x is reshaped to {n, 12} through a two-input reshape whose second input is an allocate with the
// output dims computed at run time, which is how a Reshape of a symbolic shape is parsed. The
// reshaped value is read by a kernel that is compiled for its run-time shape.
TEST_CASE(dynamic_allocate_reshape_then_pointwise)
{
    for(std::size_t n : {1, 2, 4})
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x = mm->add_parameter("x",
                                   migraphx::shape::make_symbolic_shape(migraphx::shape::float_type,
                                                                        {"n[1..4]", "3", "4"}));
        auto out_s =
            migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..4]", "12"});
        auto dims = mm->add_instruction(
            migraphx::make_op("eval_expr_from_shape",
                              {{"expressions", migraphx::to_value(out_s.sym_dims())}}),
            x);
        auto buffer = mm->add_instruction(
            migraphx::make_op("allocate", {{"shape", migraphx::to_value(out_s)}}), dims);
        auto reshape = mm->add_instruction(migraphx::make_op("reshape"), x, buffer);
        mm->add_return({mm->add_instruction(migraphx::make_op("relu"), reshape)});

        // negative values on odd positions, so that the relu changes the result
        std::vector<float> data(n * 12);
        std::iota(data.begin(), data.end(), 0.0f);
        for(std::size_t i = 1; i < data.size(); i += 2)
            data[i] = -data[i];

        auto target = migraphx::make_target("gpu");
        p.compile(target);
        migraphx::parameter_map params;
        params["x"] = target.copy_to(
            migraphx::argument{{migraphx::shape::float_type, {n, 3, 4}}, data.data()});
        for(const auto& [name, s] : p.get_parameter_shapes())
            if(not contains(params, name))
                params[name] = target.allocate(s);
        auto result = target.copy_from(p.eval(params).front());

        std::vector<float> expected(data.size());
        std::transform(
            data.begin(), data.end(), expected.begin(), [](float e) { return std::max(e, 0.0f); });
        EXPECT(result.get_shape().lens() == std::vector<std::size_t>{n, 12});
        EXPECT(result.to_vector<float>() == expected);
    }
}

// The buffer of the reshape is the program output
TEST_CASE(dynamic_allocate_reshape_output)
{
    for(std::size_t n : {1, 3})
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x = mm->add_parameter("x",
                                   migraphx::shape::make_symbolic_shape(migraphx::shape::float_type,
                                                                        {"n[1..4]", "3", "4"}));
        auto out_s =
            migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..4]", "12"});
        auto dims = mm->add_instruction(
            migraphx::make_op("eval_expr_from_shape",
                              {{"expressions", migraphx::to_value(out_s.sym_dims())}}),
            x);
        auto buffer = mm->add_instruction(
            migraphx::make_op("allocate", {{"shape", migraphx::to_value(out_s)}}), dims);
        mm->add_return({mm->add_instruction(migraphx::make_op("reshape"), x, buffer)});

        std::vector<float> data(n * 12);
        std::iota(data.begin(), data.end(), 0.0f);

        auto target = migraphx::make_target("gpu");
        p.compile(target);
        migraphx::parameter_map params;
        params["x"] = target.copy_to(
            migraphx::argument{{migraphx::shape::float_type, {n, 3, 4}}, data.data()});
        for(const auto& [name, s] : p.get_parameter_shapes())
            if(not contains(params, name))
                params[name] = target.allocate(s);
        auto result = target.copy_from(p.eval(params).front());

        EXPECT(result.get_shape().lens() == std::vector<std::size_t>{n, 12});
        EXPECT(result.to_vector<float>() == data);
    }
}

// The buffer is computed by a kernel before the reshape, which needs its run-time shape
TEST_CASE(dynamic_allocate_reshape_converted_buffer)
{
    for(std::size_t n : {1, 2, 4})
    {
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x = mm->add_parameter("x",
                                   migraphx::shape::make_symbolic_shape(migraphx::shape::float_type,
                                                                        {"n[1..4]", "3", "4"}));
        auto out_s =
            migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..4]", "12"});
        auto dims = mm->add_instruction(
            migraphx::make_op("eval_expr_from_shape",
                              {{"expressions", migraphx::to_value(out_s.sym_dims())}}),
            x);
        // The type of the buffer is changed to the type of the data, as the type conversion
        // passes do
        auto buffer_s =
            migraphx::shape::make_symbolic_shape(migraphx::shape::int64_type, {"n[1..4]", "12"});
        auto buffer = mm->add_instruction(
            migraphx::make_op("allocate", {{"shape", migraphx::to_value(buffer_s)}}), dims);
        auto converted = mm->add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), buffer);
        auto reshape = mm->add_instruction(migraphx::make_op("reshape"), x, converted);
        mm->add_return({mm->add_instruction(migraphx::make_op("relu"), reshape)});

        std::vector<float> data(n * 12);
        std::iota(data.begin(), data.end(), 0.0f);
        for(std::size_t i = 1; i < data.size(); i += 2)
            data[i] = -data[i];

        auto target = migraphx::make_target("gpu");
        p.compile(target);
        migraphx::parameter_map params;
        params["x"] = target.copy_to(
            migraphx::argument{{migraphx::shape::float_type, {n, 3, 4}}, data.data()});
        for(const auto& [name, s] : p.get_parameter_shapes())
            if(not contains(params, name))
                params[name] = target.allocate(s);
        auto result = target.copy_from(p.eval(params).front());

        std::vector<float> expected(data.size());
        std::transform(
            data.begin(), data.end(), expected.begin(), [](float e) { return std::max(e, 0.0f); });
        EXPECT(result.get_shape().lens() == std::vector<std::size_t>{n, 12});
        EXPECT(result.to_vector<float>() == expected);
    }
}

TEST_CASE(view_dims_shares_buffer)
{
    auto s = migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..4]", "12"});
    auto buffer = gpu::allocate_gpu(migraphx::shape{migraphx::shape::float_type, {4, 12}});
    std::vector<int64_t> dims = {2, 12};
    auto op     = migraphx::make_op("hip::view_dims", {{"shape", migraphx::to_value(s)}});
    auto result = op.compute(
        s, {buffer, migraphx::argument{{migraphx::shape::int64_type, {2}}, dims.data()}});
    EXPECT(result.get_shape().lens() == std::vector<std::size_t>{2, 12});
    EXPECT(result.get_shape().standard());
    EXPECT(result.data() == buffer.data());
}

TEST_CASE(view_dims_int32_dims)
{
    auto s = migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..4]", "12"});
    auto buffer = gpu::allocate_gpu(migraphx::shape{migraphx::shape::float_type, {4, 12}});
    std::vector<int32_t> dims = {3, 12};
    auto op     = migraphx::make_op("hip::view_dims", {{"shape", migraphx::to_value(s)}});
    auto result = op.compute(
        s, {buffer, migraphx::argument{{migraphx::shape::int32_type, {2}}, dims.data()}});
    EXPECT(result.get_shape().lens() == std::vector<std::size_t>{3, 12});
}

TEST_CASE(view_dims_empty)
{
    auto s = migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..4]", "12"});
    auto buffer = gpu::allocate_gpu(migraphx::shape{migraphx::shape::float_type, {4, 12}});
    std::vector<int64_t> dims = {0, 12};
    auto op     = migraphx::make_op("hip::view_dims", {{"shape", migraphx::to_value(s)}});
    auto result = op.compute(
        s, {buffer, migraphx::argument{{migraphx::shape::int64_type, {2}}, dims.data()}});
    EXPECT(result.get_shape().lens() == std::vector<std::size_t>{0, 12});
    EXPECT(result.get_shape().elements() == 0);
}

// Dims that do not fit in the buffer must not be viewed, since a kernel would write past it
TEST_CASE(view_dims_rejects_dims_over_the_maximum)
{
    auto s = migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..4]", "12"});
    auto buffer = gpu::allocate_gpu(migraphx::shape{migraphx::shape::float_type, {4, 12}});
    auto op     = migraphx::make_op("hip::view_dims", {{"shape", migraphx::to_value(s)}});
    std::vector<int64_t> too_many_rows = {5, 12};
    std::vector<int64_t> too_many_cols = {2, 13};
    std::vector<int64_t> wrong_rank    = {24};
    EXPECT(test::throws<migraphx::exception>(
        [&] {
            op.compute(
                s,
                {buffer,
                 migraphx::argument{{migraphx::shape::int64_type, {2}}, too_many_rows.data()}});
        },
        "do not fit"));
    EXPECT(test::throws<migraphx::exception>(
        [&] {
            op.compute(
                s,
                {buffer,
                 migraphx::argument{{migraphx::shape::int64_type, {2}}, too_many_cols.data()}});
        },
        "do not fit"));
    EXPECT(test::throws<migraphx::exception>(
        [&] {
            op.compute(s,
                       {buffer,
                        migraphx::argument{{migraphx::shape::int64_type, {1}}, wrong_rank.data()}});
        },
        "do not fit"));
}

TEST_CASE(view_dims_serialization)
{
    auto s  = migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..4]", "12"});
    auto op = migraphx::make_op("hip::view_dims", {{"shape", migraphx::to_value(s)}});
    auto copy = migraphx::from_value<migraphx::operation>(migraphx::to_value(op));
    EXPECT(copy == op);
}

// An allocate with dims has the buffer of its maximum size, planned like any other allocation, and
// a view of it with the dims, which are read on the host without a copy through the device
TEST_CASE(allocate_with_dims_lowering)
{
    auto s = migraphx::shape::make_symbolic_shape(migraphx::shape::float_type, {"n[1..4]", "12"});
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x",
                                  migraphx::shape::make_symbolic_shape(migraphx::shape::float_type,
                                                                       {"n[1..4]", "3", "4"}));
        auto dims = m1.add_instruction(
            migraphx::make_op("eval_expr_from_shape",
                              {{"expressions", migraphx::to_value(s.sym_dims())}}),
            x);
        auto buffer = m1.add_instruction(
            migraphx::make_op("allocate", {{"shape", migraphx::to_value(s)}}), dims);
        m1.add_return({buffer});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x",
                                  migraphx::shape::make_symbolic_shape(migraphx::shape::float_type,
                                                                       {"n[1..4]", "3", "4"}));
        auto dims = m2.add_instruction(
            migraphx::make_op("eval_expr_from_shape",
                              {{"expressions", migraphx::to_value(s.sym_dims())}}),
            x);
        auto buffer = m2.add_instruction(migraphx::make_op(
            "allocate",
            {{"shape",
              migraphx::to_value(migraphx::shape{migraphx::shape::float_type, {4, 12}})}}));
        auto view   = m2.add_instruction(
            migraphx::make_op("hip::view_dims", {{"shape", migraphx::to_value(s)}}), buffer, dims);
        m2.add_return({view});
    }
    EXPECT(m1 == m2);
}

// A buffer type without a shape has no maximum size, so there is nothing to allocate
TEST_CASE(allocate_with_buffer_type_is_not_viewed)
{
    migraphx::module m1;
    {
        auto dims   = m1.add_parameter("dims", migraphx::shape{migraphx::shape::int64_type, {2}});
        auto buffer = m1.add_instruction(
            migraphx::make_op("allocate", {{"buf_type", migraphx::shape::float_type}}), dims);
        m1.add_return({buffer});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

// An allocate of a static shape is not changed
TEST_CASE(static_allocate_is_not_viewed)
{
    migraphx::module m1;
    {
        auto buffer = m1.add_instruction(migraphx::make_op(
            "allocate",
            {{"shape", migraphx::to_value(migraphx::shape{migraphx::shape::float_type, {2, 3}})}}));
        m1.add_return({buffer});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
