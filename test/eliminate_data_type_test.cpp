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
#include <migraphx/eliminate_data_type.hpp>
#include <migraphx/eliminate_identity.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <basic_ops.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/sym.hpp>

#include <test.hpp>
#include <vector>

static void run_pass(migraphx::module& m, std::set<migraphx::shape::type_t> types)
{
    migraphx::run_passes(
        m,
        {migraphx::eliminate_data_type{std::move(types), migraphx::shape::float_type},
         migraphx::eliminate_identity{},
         migraphx::dead_code_elimination{}});
}

TEST_CASE(simple)
{
    migraphx::shape s{migraphx::shape::int8_type, {2, 2}};
    migraphx::module mm1;
    {
        auto x = mm1.add_parameter("x", s);
        auto y = mm1.add_parameter("y", s);
        mm1.add_instruction(migraphx::make_op("add"), x, y);
    }
    run_pass(mm1, {migraphx::shape::int8_type});

    migraphx::module mm2;
    {
        auto x      = mm2.add_parameter("x", s);
        auto y      = mm2.add_parameter("y", s);
        auto floatx = mm2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), x);
        auto floaty = mm2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), y);
        auto add = mm2.add_instruction(migraphx::make_op("add"), floatx, floaty);
        mm2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int8_type}}), add);
    }
    EXPECT(mm1 == mm2);
}

TEST_CASE(quant)
{
    migraphx::shape s{migraphx::shape::int8_type, {2, 2}};
    migraphx::module mm1;
    {
        auto x = mm1.add_parameter("x", s);
        auto y = mm1.add_parameter("y", s);
        mm1.add_instruction(migraphx::make_op("quant_dot"), x, y);
    }
    run_pass(mm1, {migraphx::shape::int8_type});

    migraphx::module mm2;
    {
        auto x      = mm2.add_parameter("x", s);
        auto y      = mm2.add_parameter("y", s);
        auto floatx = mm2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), x);
        auto floaty = mm2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), y);
        auto add = mm2.add_instruction(migraphx::make_op("dot"), floatx, floaty);
        mm2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), add);
    }
    EXPECT(mm1 == mm2);
}

TEST_CASE(skip_convert_as_shape_view)
{
    using migraphx::shape;
    migraphx::module m;
    const shape scalar{shape::int64_type, {1}};
    const shape view{shape::int64_type, {1}, {0}};
    auto x = m.add_parameter("x", scalar);
    auto y =
        m.add_instruction(migraphx::make_op("as_shape", {{"shape", migraphx::to_value(view)}}), x);
    m.add_return({y});

    const auto expected = m;
    migraphx::run_passes(m,
                         {migraphx::eliminate_data_type{{shape::int64_type}, shape::int32_type}});
    EXPECT(m == expected);
}

TEST_CASE(skip_convert_eval_expr_from_shape)
{
    auto n = migraphx::sym::var("n", {1, 4});
    migraphx::shape input_shape{
        migraphx::shape::int64_type,
        std::vector<migraphx::shape::dynamic_dimension>{migraphx::shape::dynamic_dimension{n}}};
    migraphx::module mm1;
    auto x    = mm1.add_parameter("x", input_shape);
    auto eval = mm1.add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{n})}}),
        x);
    mm1.add_return({eval});

    auto mm2 = mm1;
    run_pass(mm1, {migraphx::shape::int64_type});
    EXPECT(mm1 == mm2);
}

TEST_CASE(skip_convert_dyn_slice_metadata)
{
    migraphx::shape data_shape{migraphx::shape::float_type, {4}};
    migraphx::shape index_shape{migraphx::shape::int64_type, {1}};

    migraphx::module mm1;
    auto data   = mm1.add_parameter("data", data_shape);
    auto starts = mm1.add_parameter("starts", index_shape);
    auto ends   = mm1.add_parameter("ends", index_shape);
    auto slice  = mm1.add_instruction(
        migraphx::make_op("dyn_slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {4}}}),
        data,
        starts,
        ends);
    mm1.add_return({slice});

    auto mm2 = mm1;
    run_pass(mm1, {migraphx::shape::int64_type});
    EXPECT(mm1 == mm2);
}

TEST_CASE(skip_convert_concat_past_present)
{
    migraphx::shape data_shape{migraphx::shape::half_type, {1, 2, 4, 4}};
    migraphx::shape cache_shape{migraphx::shape::half_type, {1, 2, 8, 4}};
    migraphx::shape seqlens_shape{migraphx::shape::int32_type, {1, 1}};

    migraphx::module mm1;
    {
        auto data    = mm1.add_parameter("data", data_shape);
        auto seqlens = mm1.add_parameter("seqlens", seqlens_shape);
        auto cache   = mm1.add_parameter("cache", cache_shape);
        mm1.add_instruction(
            migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), data, seqlens, cache);
    }
    auto mm2 = mm1;
    run_pass(mm1, {migraphx::shape::half_type, migraphx::shape::int32_type});
    EXPECT(mm1 == mm2);
}

TEST_CASE(unpack_int4_skipped)
{
    migraphx::shape ps{migraphx::shape::uint8_type, {2, 2}};
    migraphx::shape s{migraphx::shape::uint8_type, {2, 4}};
    migraphx::module mm1;
    {
        auto x      = mm1.add_parameter("x", ps);
        auto y      = mm1.add_parameter("y", s);
        auto unpack = mm1.add_instruction(migraphx::make_op("unpack_int4"), x);
        mm1.add_instruction(migraphx::make_op("add"), unpack, y);
    }
    run_pass(mm1, {migraphx::shape::uint8_type});

    migraphx::module mm2;
    {
        auto x      = mm2.add_parameter("x", ps);
        auto y      = mm2.add_parameter("y", s);
        auto unpack = mm2.add_instruction(migraphx::make_op("unpack_int4"), x);
        auto floatx = mm2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), unpack);
        auto floaty = mm2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), y);
        auto add = mm2.add_instruction(migraphx::make_op("add"), floatx, floaty);
        mm2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::uint8_type}}), add);
    }
    EXPECT(mm1 == mm2);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
