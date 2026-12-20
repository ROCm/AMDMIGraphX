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
#include <migraphx/register_op.hpp>
#include <migraphx/operation.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/op/convolution.hpp>
#include <migraphx/op/rnn_variable_seq_lens.hpp>
#include <migraphx/module.hpp>
#include <sstream>
#include <string>

#include <migraphx/serialize.hpp>

#include "test.hpp"

TEST_CASE(load_op)
{
    for(const auto& name : migraphx::get_operators())
    {
        auto op = migraphx::load_op(name);
        CHECK(op.name() == name);
    }
}

TEST_CASE(make_op)
{
    for(const auto& name : migraphx::get_operators())
    {
        auto op = migraphx::load_op(name);
        CHECK(op == migraphx::make_op(name));
    }
}

TEST_CASE(save_op)
{
    for(const auto& name : migraphx::get_operators())
    {
        auto op1 = migraphx::load_op(name);
        auto v   = migraphx::to_value(op1);
        auto op2 = migraphx::from_value<migraphx::operation>(v);
        CHECK(op1 == op2);
    }
}

TEST_CASE(make_op_from_value1)
{
    migraphx::operation x = migraphx::make_op(
        "convolution", {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {2, 2}}});
    migraphx::operation y = migraphx::make_op(
        "convolution", {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {2, 2}}});
    EXPECT(x == y);
}

TEST_CASE(make_op_from_value2)
{
    migraphx::operation x = migraphx::make_op("convolution", {{"padding", {1, 1}}});
    migraphx::operation y = migraphx::make_op("convolution", {{"padding", {1, 1}}});
    EXPECT(x == y);
}

TEST_CASE(make_rnn_op_from_value)
{
    migraphx::op::rnn_direction dirct = migraphx::op::rnn_direction::reverse;
    migraphx::operation x             = migraphx::make_op(
        "rnn_var_sl_shift_output", {{"output_name", "hidden_states"}, {"direction", dirct}});
    migraphx::operation y = migraphx::make_op(
        "rnn_var_sl_shift_output",
        {{"output_name", "hidden_states"}, {"direction", migraphx::to_value(dirct)}});
    EXPECT(x == y);
}

TEST_CASE(make_op_invalid_key)
{
    EXPECT(test::throws([] { migraphx::make_op("convolution", {{"paddings", {1, 1}}}); }));
}

TEST_CASE(make_op_from_saved_value)
{
    // A value saved from an operator has all its fields, including operators without any
    for(const auto& name : migraphx::get_operators())
    {
        auto op = migraphx::load_op(name);
        CHECK(migraphx::make_op_from_value(name, op.to_value()) == op);
    }
}

TEST_CASE(make_op_from_saved_value_reads_fields)
{
    // Every field is saved, so this takes the direct path, which must still read the values
    auto op = migraphx::make_op("convolution",
                                {{"padding", {1, 1}}, {"stride", {2, 2}}, {"dilation", {2, 2}}});
    auto v  = op.to_value();
    EXPECT(migraphx::make_op_from_value("convolution", v) == op);
    EXPECT(migraphx::make_op_from_value("convolution", v, migraphx::serialize_context{}) == op);
}

TEST_CASE(make_op_from_value_extra_key_throws)
{
    // Every field of the operator plus one it does not have
    auto v     = migraphx::make_op("convolution").to_value();
    v["extra"] = 1;
    EXPECT(test::throws([&] { migraphx::make_op_from_value("convolution", v); }));
}

TEST_CASE(make_op_from_value_partial_keeps_defaults)
{
    auto x = migraphx::make_op_from_value("convolution", {{"padding", {1, 1}}});
    auto v = x.to_value();
    EXPECT(v.at("padding").to_vector<std::size_t>() == std::vector<std::size_t>{1, 1});
    EXPECT(v.at("stride") == migraphx::make_op("convolution").to_value().at("stride"));
}

TEST_CASE(make_op_from_value_renamed_key_throws)
{
    // Same number of fields as the operator, but one of them is unknown
    auto v            = migraphx::make_op("convolution").to_value();
    migraphx::value w = migraphx::value::object{};
    for(const auto& x : v)
        w[x.get_key() == "padding" ? "paddings" : x.get_key()] = x.without_key();
    EXPECT(w.size() == v.size());
    EXPECT(test::throws([&] { migraphx::make_op_from_value("convolution", w); }));
}

TEST_CASE(binary_broadcast_compute)
{
    // Inputs share the broadcasted output layout, so only its storage is iterated
    migraphx::shape bs{migraphx::shape::float_type, {2, 3}, {0, 1}};
    auto op = migraphx::make_op("add");
    EXPECT(op.compute_shape({bs, bs}) == bs);

    std::vector<float> a = {0, 1, 2};
    std::vector<float> b = {3, 4, 5};
    auto result =
        op.compute(bs, {migraphx::argument{bs, a.data()}, migraphx::argument{bs, b.data()}});
    EXPECT(result.get_shape() == bs);
    EXPECT(result.to_vector<float>() == std::vector<float>{3, 5, 7, 3, 5, 7});
}

// Broadcasts over disjoint axes merge into an output that is packed over both
TEST_CASE(binary_broadcast_merge_compute)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 3, 4}, {0, 1, 0}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 3, 4}, {0, 0, 1}};
    migraphx::shape out{migraphx::shape::float_type, {2, 3, 4}, {0, 4, 1}};
    auto op = migraphx::make_op("add");
    EXPECT(op.compute_shape({as, bs}) == out);

    std::vector<float> a = {1, 2, 3};
    std::vector<float> b = {10, 20, 30, 40};
    auto result =
        op.compute(out, {migraphx::argument{as, a.data()}, migraphx::argument{bs, b.data()}});
    EXPECT(result.get_shape() == out);
    std::vector<float> expected = {11, 21, 31, 41, 12, 22, 32, 42, 13, 23, 33, 43,
                                   11, 21, 31, 41, 12, 22, 32, 42, 13, 23, 33, 43};
    EXPECT(result.to_vector<float>() == expected);
}

TEST_CASE(binary_broadcast_scalar_compute)
{
    migraphx::shape bs{migraphx::shape::float_type, {2, 3}, {0, 1}};
    migraphx::shape ss{migraphx::shape::float_type, {2, 3}, {0, 0}};
    auto op = migraphx::make_op("add");
    EXPECT(op.compute_shape({bs, ss}) == bs);

    std::vector<float> a = {0, 1, 2};
    std::vector<float> b = {10};
    auto result =
        op.compute(bs, {migraphx::argument{bs, a.data()}, migraphx::argument{ss, b.data()}});
    EXPECT(result.get_shape() == bs);
    EXPECT(result.to_vector<float>() == std::vector<float>{10, 11, 12, 10, 11, 12});
}

TEST_CASE(load_offset)
{
    migraphx::shape s{migraphx::shape::float_type, {4}};
    migraphx::shape bs{migraphx::shape::int8_type, {32}};
    auto op = migraphx::make_op("load", {{"offset", 4}, {"shape", migraphx::to_value(s)}});
    EXPECT(op.compute_shape({bs}) == s);

    migraphx::argument a{bs};
    EXPECT(op.compute(bs, {a}).data() == a.data() + 4);
}

TEST_CASE(load_out_of_bounds)
{
    migraphx::shape s{migraphx::shape::float_type, {4}};
    migraphx::shape bs{migraphx::shape::int8_type, {16}};
    auto op = migraphx::make_op("load", {{"offset", 4}, {"shape", migraphx::to_value(s)}});

    migraphx::argument a{bs};
    EXPECT(test::throws([&] { op.compute(bs, {a}); }));
}

TEST_CASE(load_tuple)
{
    migraphx::shape s{{migraphx::shape{migraphx::shape::int8_type, {3}},
                       migraphx::shape{migraphx::shape::float_type, {4}}}};
    migraphx::shape bs{migraphx::shape::int8_type, {32}};
    auto op = migraphx::make_op("load", {{"offset", 4}, {"shape", migraphx::to_value(s)}});
    EXPECT(op.compute_shape({bs}) == s);

    migraphx::argument a{bs};
    auto r = op.compute(bs, {a});
    EXPECT(r.get_sub_objects().size() == 2);
    auto* start = a.data() + 4;
    EXPECT(r.get_sub_objects()[0].data() == start + 16);
    EXPECT(r.get_sub_objects()[1].data() == start);
}

TEST_CASE(ops)
{
    auto names = migraphx::get_operators();
    EXPECT(names.size() > 1);
}

TEST_CASE(if_op)
{
    migraphx::shape s{migraphx::shape::bool_type, {1}};
    std::vector<char> data = {1};
    migraphx::argument cond(s, data.data());
    migraphx::shape sd{migraphx::shape::float_type, {2, 1}};
    std::vector<float> data1(2, 2.0f);
    std::vector<float> data2(2, 3.0f);
    migraphx::argument a1(sd, data1.data());
    migraphx::argument a2(sd, data2.data());

    migraphx::module m("name");
    auto l = m.add_literal(migraphx::literal(sd, data1));
    m.add_return({l});

    auto op = migraphx::make_op("add");
    EXPECT(test::throws([&] { op.compute(s, {cond, a1, a2}, {&m, &m}, {}); }));
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
