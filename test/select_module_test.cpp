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
#include <migraphx/instruction.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/program.hpp>
#include <migraphx/raw_data.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/sym.hpp>
#include <basic_ops.hpp>
#include <test.hpp>
#include <algorithm>
#include <unordered_map>

// Writes its first input into its last one and returns the last one, like a lowered kernel
// writing into an output buffer
struct copy_into_op
{
    std::string name() const { return "copy_into"; }

    migraphx::shape compute_shape(const std::vector<migraphx::shape>& inputs) const
    {
        return inputs.back();
    }

    migraphx::argument compute(const migraphx::shape&, std::vector<migraphx::argument> args) const
    {
        migraphx::visit_all(args.back(), args.front())(
            [](auto output, auto input) { std::copy(input.begin(), input.end(), output.begin()); });
        return args.back();
    }

    std::vector<std::size_t> output_alias(const std::vector<migraphx::shape>& inputs) const
    {
        return {inputs.size() - 1};
    }
};

void finalize_program(migraphx::program& p) { p.finalize(migraphx::make_target("ref")); }

TEST_CASE(select_module_output_parameter_reshapes_larger_buffer)
{
    migraphx::program p;
    std::vector<migraphx::module_ref> candidates;
    for(std::size_t n : {1, 2})
    {
        auto name = "dim_" + std::to_string(n);
        migraphx::shape s{migraphx::shape::float_type, {n, 4}};
        auto* submod = p.create_module(name);
        auto data    = submod->add_parameter("data", s);
        auto output  = submod->add_parameter(name + ":#output_0", s);
        auto neg     = submod->add_instruction(migraphx::make_op("neg"), data);
        submod->add_return({submod->add_instruction(copy_into_op{}, neg, output)});
        candidates.push_back(submod);
    }

    auto* mm = p.get_main_module();
    migraphx::shape dyn_s{migraphx::shape::float_type, {{1, 2}, {4, 4}}};
    migraphx::shape max_s{migraphx::shape::float_type, {2, 4}};
    auto data   = mm->add_parameter("data", dyn_s);
    auto output = mm->add_parameter("output", max_s);
    auto select = mm->add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{dyn_s}})}}),
        {data, output},
        candidates);
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});

    migraphx::shape data_s{migraphx::shape::float_type, {1, 4}};
    std::vector<float> data_vec{1, 2, 3, 4};
    std::vector<float> output_vec(max_s.elements(), 0);
    migraphx::parameter_map params;
    params["data"]   = migraphx::argument{data_s, data_vec.data()};
    params["output"] = migraphx::argument{max_s, output_vec.data()};
    finalize_program(p);
    auto results = p.eval(params);
    EXPECT(results.size() == 1);
    EXPECT(results.front().get_shape() == data_s);
    EXPECT(results.front().data() == params.at("output").data());
    EXPECT(results.front().to_vector<float>() == std::vector<float>{-1, -2, -3, -4});
}

TEST_CASE(select_module_skips_incompatible_static_candidate)
{
    migraphx::program p;
    migraphx::shape small{migraphx::shape::float_type, {1, 4}};
    migraphx::shape large{migraphx::shape::float_type, {2, 4}};
    auto* first = p.create_module("first");
    auto a      = first->add_parameter("data", small);
    auto a_out  = first->add_parameter("first:#output_0", small);
    first->add_return({first->add_instruction(copy_into_op{}, a, a_out)});
    auto* second = p.create_module("second");
    auto b       = second->add_parameter("data", large);
    auto b_out   = second->add_parameter("second:#output_0", large);
    auto neg     = second->add_instruction(migraphx::make_op("neg"), b);
    second->add_return({second->add_instruction(copy_into_op{}, neg, b_out)});

    auto* mm    = p.get_main_module();
    auto data   = mm->add_parameter("data", large);
    auto output = mm->add_parameter("output", large);
    auto select = mm->add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{large}})}}),
        {data, output},
        {first, second});
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});

    finalize_program(p);
    std::vector<float> input{1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<float> buffer(large.elements());
    auto result = p.eval({{"data", migraphx::argument{large, input.data()}},
                          {"output", migraphx::argument{large, buffer.data()}}})
                      .front();
    EXPECT(result.to_vector<float>() == std::vector<float>{-1, -2, -3, -4, -5, -6, -7, -8});
}

// Once lowered, each input is bound to a parameter of the compiled submodules, so a static input
// whose layout differs from the parameter is rejected rather than read in the wrong order
TEST_CASE(select_module_lowered_input_layout_mismatch_error)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto* submod = p.create_module("sub");
    auto data    = submod->add_parameter("data", s);
    auto output  = submod->add_parameter("sub:#output_0", s);
    submod->add_return({submod->add_instruction(copy_into_op{}, data, output)});

    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {3, 2}});
    auto transposed =
        mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
    auto out = mm->add_parameter("output", s);
    EXPECT(test::throws<migraphx::exception>(
        [&] {
            mm->add_instruction(
                migraphx::make_op(
                    "select_module",
                    {{"output_dyn_shapes",
                      migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{s}})}}),
                {transposed, out},
                {submod});
        },
        "does not have the layout of parameter"));
}

TEST_CASE(select_module_lowered_submodule_with_scratch)
{
    // memory_coloring adds a scratch parameter to a compiled submodule, which is not an input
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {2, 3}};
    auto* submod = p.create_module("sub");
    auto data    = submod->add_parameter("data", s);
    submod->add_parameter("scratch", migraphx::shape{migraphx::shape::int8_type, {64}});
    auto output = submod->add_parameter("sub:#output_0", s);
    submod->add_return({submod->add_instruction(copy_into_op{}, data, output)});

    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", s);
    auto out = mm->add_parameter("output", s);
    EXPECT(not test::throws([&] {
        mm->add_instruction(
            migraphx::make_op(
                "select_module",
                {{"output_dyn_shapes",
                  migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{s}})}}),
            {x, out},
            {submod});
    }));
}

TEST_CASE(select_module_output_parameter_buffer_too_small_error)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {2, 4}};
    auto* submod = p.create_module("dim_2");
    auto sdata   = submod->add_parameter("data", s);
    auto soutput = submod->add_parameter("dim_2:#output_0", s);
    submod->add_return({submod->add_instruction(copy_into_op{}, sdata, soutput)});

    auto* mm = p.get_main_module();
    migraphx::shape dyn_s{migraphx::shape::float_type, {{1, 2}, {4, 4}}};
    auto data   = mm->add_parameter("data", s);
    auto output = mm->add_parameter("output", dyn_s);
    auto select = mm->add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{dyn_s}})}}),
        {data, output},
        {submod});
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});

    migraphx::shape small_s{migraphx::shape::float_type, {1, 4}};
    std::vector<float> data_vec(s.elements(), 1);
    std::vector<float> output_vec(small_s.elements(), 0);
    migraphx::parameter_map params;
    params["data"]   = migraphx::argument{s, data_vec.data()};
    params["output"] = migraphx::argument{small_s, output_vec.data()};
    finalize_program(p);
    EXPECT(test::throws<migraphx::exception>([&] { std::ignore = p.eval(params); },
                                             "output buffer for \"dim_2:#output_0\""));
}

TEST_CASE(select_module_missing_output_allocations_error)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {4}};
    auto* submod = p.create_module("sub");
    auto sdata   = submod->add_parameter("data", s);
    auto soutput = submod->add_parameter("sub:#output_0", s);
    submod->add_return({submod->add_instruction(copy_into_op{}, sdata, soutput)});

    auto* mm    = p.get_main_module();
    auto data   = mm->add_parameter("data", s);
    auto select = mm->add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{s}})}}),
        {data},
        {submod});
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});

    std::vector<float> data_vec(s.elements(), 1);
    migraphx::parameter_map params;
    params["data"] = migraphx::argument{s, data_vec.data()};
    finalize_program(p);
    EXPECT(test::throws<migraphx::exception>([&] { std::ignore = p.eval(params); },
                                             "missing output allocations"));
}

TEST_CASE(select_module_output_parameter_read_is_not_alias)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {4}};
    auto* submod = p.create_module("sub");
    submod->add_parameter("data", s);
    auto soutput = submod->add_parameter("sub:#output_0", s);
    submod->add_return({submod->add_instruction(migraphx::make_op("neg"), soutput)});

    auto* mm    = p.get_main_module();
    auto data   = mm->add_parameter("data", s);
    auto output = mm->add_parameter("output", s);
    auto select = mm->add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{s}})}}),
        {data, output},
        {submod});
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});

    std::vector<float> data_vec(s.elements(), 1);
    std::vector<float> output_vec(s.elements(), 0);
    migraphx::parameter_map params;
    params["data"]   = migraphx::argument{s, data_vec.data()};
    params["output"] = migraphx::argument{s, output_vec.data()};
    EXPECT(test::throws<migraphx::exception>([&] { finalize_program(p); },
                                             "does not alias a module output"));
}

// Each return writes an element of the tuple parameter through a view of it, and the elements
// are returned in the opposite order
TEST_CASE(select_module_tuple_output_parameter_through_alias)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {4}};
    auto* submod = p.create_module("fused");
    auto sdata   = submod->add_parameter("data", s);
    auto fused   = submod->add_parameter("fused:#output_0", migraphx::shape{{s, s}});
    auto first =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fused);
    auto second =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fused);
    auto neg = submod->add_instruction(migraphx::make_op("neg"), sdata);
    submod->add_return({submod->add_instruction(copy_into_op{}, sdata, second),
                        submod->add_instruction(copy_into_op{}, neg, first)});

    auto* mm     = p.get_main_module();
    auto data    = mm->add_parameter("data", s);
    auto output0 = mm->add_parameter("output0", s);
    auto output1 = mm->add_parameter("output1", s);
    auto select  = mm->add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes", migraphx::to_value(migraphx::shape{{s, s}})}}),
        {data, output0, output1},
        {submod});
    auto out0 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto out1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), select);
    mm->add_return({out0, out1});

    std::vector<float> data_vec{1, 2, 3, 4};
    std::vector<float> output0_vec(s.elements(), 0);
    std::vector<float> output1_vec(s.elements(), 0);
    migraphx::parameter_map params;
    params["data"]    = migraphx::argument{s, data_vec.data()};
    params["output0"] = migraphx::argument{s, output0_vec.data()};
    params["output1"] = migraphx::argument{s, output1_vec.data()};
    finalize_program(p);
    auto results = p.eval(params);
    EXPECT(results.size() == 2);
    EXPECT(results[0].data() == params.at("output0").data());
    EXPECT(results[1].data() == params.at("output1").data());
    EXPECT(output0_vec == data_vec);
    EXPECT(output1_vec == std::vector<float>{-1, -2, -3, -4});
}

TEST_CASE(select_module_tuple_projection_through_alias_wrapper)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {4}};
    auto* nested  = p.create_module("nested");
    auto ndata    = nested->add_parameter("data", s);
    auto noutput0 = nested->add_parameter("nested:#output_0", s);
    auto noutput1 = nested->add_parameter("nested:#output_1", s);
    auto neg      = nested->add_instruction(migraphx::make_op("neg"), ndata);
    nested->add_return({nested->add_instruction(copy_into_op{}, ndata, noutput0),
                        nested->add_instruction(copy_into_op{}, neg, noutput1)});

    auto* submod = p.create_module("fused");
    auto sdata   = submod->add_parameter("data", s);
    auto fused   = submod->add_parameter("fused:#output_0", migraphx::shape{{s, s}});
    auto first =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fused);
    auto second =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fused);
    auto selected = submod->add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes", migraphx::to_value(migraphx::shape{{s, s}})}}),
        {sdata, second, first},
        {nested});
    auto wrapped = submod->add_instruction(pass_op{}, selected);
    auto out0 =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), wrapped);
    auto out1 =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), wrapped);
    submod->add_return({out0, out1});

    auto* mm     = p.get_main_module();
    auto data    = mm->add_parameter("data", s);
    auto output0 = mm->add_parameter("output0", s);
    auto output1 = mm->add_parameter("output1", s);
    auto select  = mm->add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes", migraphx::to_value(migraphx::shape{{s, s}})}}),
        {data, output0, output1},
        {submod});
    auto result0 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto result1 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), select);
    mm->add_return({result0, result1});

    std::vector<float> data_vec{1, 2, 3, 4};
    std::vector<float> output0_vec(s.elements(), 0);
    std::vector<float> output1_vec(s.elements(), 0);
    migraphx::parameter_map params;
    params["data"]    = migraphx::argument{s, data_vec.data()};
    params["output0"] = migraphx::argument{s, output0_vec.data()};
    params["output1"] = migraphx::argument{s, output1_vec.data()};
    finalize_program(p);
    auto results = p.eval(params);

    EXPECT(results.size() == 2);
    EXPECT(output0_vec == data_vec);
    EXPECT(output1_vec == std::vector<float>{-1, -2, -3, -4});
}

TEST_CASE(select_module_direct_tuple_output_parameter)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {4}};
    migraphx::shape tuple_s{{s, s}};
    auto* submod = p.create_module("fused");
    auto sdata   = submod->add_parameter("data", s);
    auto fused   = submod->add_parameter("fused:#output_0", tuple_s);
    auto first =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fused);
    auto second =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fused);
    auto neg = submod->add_instruction(migraphx::make_op("neg"), sdata);
    submod->add_instruction(copy_into_op{}, sdata, first);
    submod->add_instruction(copy_into_op{}, neg, second);
    submod->add_return({submod->add_instruction(pass_op{}, fused)});

    auto* mm    = p.get_main_module();
    auto data   = mm->add_parameter("data", s);
    auto output = mm->add_parameter("output", tuple_s);
    migraphx::shape output_shapes{std::vector<migraphx::shape>{tuple_s}};
    auto select = mm->add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes", migraphx::to_value(output_shapes)}}),
        {data, output},
        {submod});
    auto tuple_result =
        mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto result0 =
        mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), tuple_result);
    auto result1 =
        mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), tuple_result);
    mm->add_return({result0, result1});

    std::vector<float> data_vec{1, 2, 3, 4};
    std::vector<float> output0_vec(s.elements(), 0);
    std::vector<float> output1_vec(s.elements(), 0);
    migraphx::parameter_map params;
    params["data"]   = migraphx::argument{s, data_vec.data()};
    params["output"] = migraphx::argument{
        {migraphx::argument{s, output0_vec.data()}, migraphx::argument{s, output1_vec.data()}}};
    finalize_program(p);
    auto results = p.eval(params);

    EXPECT(results.size() == 2);
    auto output_objects = params.at("output").get_sub_objects();
    EXPECT(results[0].data() == output_objects[0].data());
    EXPECT(results[1].data() == output_objects[1].data());
    EXPECT(output0_vec == data_vec);
    EXPECT(output1_vec == std::vector<float>{-1, -2, -3, -4});
}

TEST_CASE(select_module_direct_subtuple_output_parameter)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {4}};
    migraphx::shape tail_s{{s, s}};
    migraphx::shape tuple_s{{s, tail_s}};
    auto* submod = p.create_module("fused");
    auto sdata   = submod->add_parameter("data", s);
    auto fused   = submod->add_parameter("fused:#output_0", tuple_s);
    auto first =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), fused);
    auto tail = submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), fused);
    auto second =
        submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), tail);
    auto third = submod->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), tail);
    auto neg   = submod->add_instruction(migraphx::make_op("neg"), sdata);
    auto sum   = submod->add_instruction(migraphx::make_op("add"), sdata, sdata);
    submod->add_instruction(copy_into_op{}, sdata, first);
    submod->add_instruction(copy_into_op{}, neg, second);
    submod->add_instruction(copy_into_op{}, sum, third);
    submod->add_return(
        {submod->add_instruction(pass_op{}, first), submod->add_instruction(pass_op{}, tail)});

    auto* mm     = p.get_main_module();
    auto data    = mm->add_parameter("data", s);
    auto output0 = mm->add_parameter("output0", s);
    auto output1 = mm->add_parameter("output1", tail_s);
    migraphx::shape output_shapes{std::vector<migraphx::shape>{s, tail_s}};
    auto select = mm->add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes", migraphx::to_value(output_shapes)}}),
        {data, output0, output1},
        {submod});
    auto result0 = mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto tail_result =
        mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), select);
    auto result1 =
        mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), tail_result);
    auto result2 =
        mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), tail_result);
    mm->add_return({result0, result1, result2});

    std::vector<float> data_vec{1, 2, 3, 4};
    std::vector<float> output0_vec(s.elements(), 0);
    std::vector<float> output1_vec(s.elements(), 0);
    std::vector<float> output2_vec(s.elements(), 0);
    migraphx::parameter_map params;
    params["data"]    = migraphx::argument{s, data_vec.data()};
    params["output0"] = migraphx::argument{s, output0_vec.data()};
    params["output1"] = migraphx::argument{
        {migraphx::argument{s, output1_vec.data()}, migraphx::argument{s, output2_vec.data()}}};
    finalize_program(p);
    auto results = p.eval(params);

    EXPECT(results.size() == 3);
    EXPECT(output0_vec == data_vec);
    EXPECT(output1_vec == std::vector<float>{-1, -2, -3, -4});
    EXPECT(output2_vec == std::vector<float>{2, 4, 6, 8});
}

// One return is the tuple parameter itself and the other only reads it, so neither identifies the
// element it writes
TEST_CASE(select_module_tuple_output_parameter_unaliased_element_error)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {4}};
    auto* submod = p.create_module("fused");
    submod->add_parameter("data", s);
    auto fused = submod->add_parameter("fused:#output_0", migraphx::shape{{s, s}});
    submod->add_return(
        {submod->add_instruction(pass_op{}, fused), submod->add_instruction(nop{}, fused)});

    auto* mm     = p.get_main_module();
    auto data    = mm->add_parameter("data", s);
    auto output0 = mm->add_parameter("output0", s);
    auto output1 = mm->add_parameter("output1", s);
    auto select  = mm->add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes", migraphx::to_value(migraphx::shape{{s, s}})}}),
        {data, output0, output1},
        {submod});
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});

    std::vector<float> data_vec(s.elements(), 1);
    std::vector<float> output0_vec(s.elements(), 0);
    std::vector<float> output1_vec(s.elements(), 0);
    migraphx::parameter_map params;
    params["data"]    = migraphx::argument{s, data_vec.data()};
    params["output0"] = migraphx::argument{s, output0_vec.data()};
    params["output1"] = migraphx::argument{s, output1_vec.data()};
    EXPECT(test::throws<migraphx::exception>(
        [&] { finalize_program(p); }, "is not aliased by module returns for every subobject"));
}

TEST_CASE(select_module_output_count_mismatch_error)
{
    migraphx::program p;
    migraphx::shape s{migraphx::shape::float_type, {4}};
    auto* submod = p.create_module("sub");
    auto sdata   = submod->add_parameter("data", s);
    auto soutput = submod->add_parameter("sub:#output_0", s);
    submod->add_return({submod->add_instruction(copy_into_op{}, sdata, soutput)});

    auto* mm     = p.get_main_module();
    auto data    = mm->add_parameter("data", s);
    auto output0 = mm->add_parameter("output0", s);
    auto output1 = mm->add_parameter("output1", s);
    auto select  = mm->add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes", migraphx::to_value(migraphx::shape{{s, s}})}}),
        {data, output0, output1},
        {submod});
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select)});

    std::vector<float> data_vec(s.elements(), 1);
    std::vector<float> output0_vec(s.elements(), 0);
    std::vector<float> output1_vec(s.elements(), 0);
    migraphx::parameter_map params;
    params["data"]    = migraphx::argument{s, data_vec.data()};
    params["output0"] = migraphx::argument{s, output0_vec.data()};
    params["output1"] = migraphx::argument{s, output1_vec.data()};
    EXPECT(test::throws<migraphx::exception>([&] { finalize_program(p); },
                                             "output allocation count does not match"));
}

// The operation interface selects the module matching the input shapes and passes its parameters
// by name
TEST_CASE(select_module_compute_maps_parameters_by_name)
{
    migraphx::shape small_s{migraphx::shape::float_type, {1, 4}};
    migraphx::shape s{migraphx::shape::float_type, {2, 4}};
    migraphx::shape max_s{migraphx::shape::float_type, {4, 4}};
    migraphx::module small{"small"};
    auto small_data   = small.add_parameter("data", small_s);
    auto small_output = small.add_parameter("small:#output_0", small_s);
    small.add_return({small.add_instruction(copy_into_op{}, small_data, small_output)});
    migraphx::module submod{"sub"};
    auto sdata   = submod.add_parameter("data", s);
    auto soutput = submod.add_parameter("sub:#output_0", s);
    submod.add_return({submod.add_instruction(copy_into_op{}, sdata, soutput)});

    migraphx::shape dyn_s{migraphx::shape::float_type, {{1, 2}, {4, 4}}};
    auto op = migraphx::make_op(
        "select_module",
        {{"output_dyn_shapes",
          migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{dyn_s}})}});
    std::vector<float> data_vec(s.elements(), 1);
    std::vector<float> output_vec(max_s.elements(), 0);
    migraphx::argument data_arg{s, data_vec.data()};
    migraphx::argument output_arg{max_s, output_vec.data()};
    std::unordered_map<std::string, migraphx::argument> seen;
    migraphx::context ctx;
    op.finalize(ctx, {}, {dyn_s, max_s}, {&small, &submod});
    auto result = op.compute(migraphx::shape{std::vector<migraphx::shape>{s}},
                             {data_arg, output_arg},
                             {&small, &submod},
                             [&](const migraphx::module_ref& m, const auto& params) {
                                 EXPECT(m == &submod);
                                 seen = params;
                                 return std::vector<migraphx::argument>{params.at("sub:#output_0")};
                             });
    EXPECT(seen.size() == 2);
    EXPECT(seen.at("data").data() == data_arg.data());
    EXPECT(seen.at("sub:#output_0").get_shape() == s);
    EXPECT(seen.at("sub:#output_0").data() == output_arg.data());
    EXPECT(result.get_sub_objects().size() == 1);
    EXPECT(result.get_sub_objects().front().get_shape() == s);
}

TEST_CASE(select_module_empty_logical_output_returns_output_allocation)
{
    auto n        = migraphx::sym::var("n", {0, 4});
    auto target_n = migraphx::sym::var("target_n", {0, 4});
    migraphx::shape candidate_s{migraphx::shape::float_type, {2, 4}};
    migraphx::shape empty_s{migraphx::shape::float_type, {2, 0}};
    migraphx::shape output_s{migraphx::shape::float_type,
                             {migraphx::shape::dynamic_dimension{migraphx::sym::lit(2)},
                              migraphx::shape::dynamic_dimension{n}},
                             {target_n, migraphx::sym::lit(1)}};
    migraphx::shape input_s{migraphx::shape::float_type,
                            {migraphx::shape::dynamic_dimension{migraphx::sym::lit(2)},
                             migraphx::shape::dynamic_dimension{n}}};
    migraphx::module submod{"sub"};
    submod.add_parameter("data", candidate_s);
    auto output = submod.add_parameter("sub:#output_0", candidate_s);
    submod.add_return({output});

    auto op = migraphx::make_op(
        "select_module",
        {{"output_dyn_shapes",
          migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{output_s}})}});
    std::vector<float> output_data(candidate_s.elements());
    migraphx::argument data_arg{empty_s, nullptr};
    migraphx::argument output_arg{candidate_s, output_data.data()};
    migraphx::context ctx;
    op.finalize(ctx, {}, {input_s, candidate_s}, {&submod});
    bool invoked = false;
    auto result  = op.compute(migraphx::shape{std::vector<migraphx::shape>{output_s}},
                              {data_arg, output_arg},
                              {&submod},
                              [&](const migraphx::module_ref&, const auto&) {
                                 invoked = true;
                                 return std::vector<migraphx::argument>{};
                              });

    EXPECT(not invoked);
    EXPECT(result.get_sub_objects().size() == 1);
    EXPECT(result.get_sub_objects().front().get_shape() == empty_s);
    EXPECT(result.get_sub_objects().front().data() == output_arg.data());
}

TEST_CASE(select_module_empty_logical_output_builds_empty_arguments)
{
    auto n = migraphx::sym::var("n", {0, 2});
    migraphx::shape candidate_s{migraphx::shape::float_type, {1, 2}};
    migraphx::shape candidate_leaf_s{migraphx::shape::int32_type, {1}};
    migraphx::shape candidate_nested_leaf_s{migraphx::shape::float_type, {1, 1}};
    migraphx::shape candidate_tuple_s{
        {candidate_leaf_s, migraphx::shape{{candidate_nested_leaf_s}}}};
    migraphx::module submod{"sub"};
    auto guard        = submod.add_parameter("guard", candidate_s);
    auto tuple_output = submod.add_parameter("tuple_output", candidate_tuple_s);
    submod.add_return({guard, tuple_output});

    auto dim = migraphx::shape::dynamic_dimension{n};
    migraphx::shape output_s{migraphx::shape::float_type,
                             {dim, migraphx::shape::dynamic_dimension{migraphx::sym::lit(2)}}};
    migraphx::shape output_leaf_s{migraphx::shape::int32_type, {dim}};
    migraphx::shape output_nested_leaf_s{
        migraphx::shape::float_type,
        {dim, migraphx::shape::dynamic_dimension{migraphx::sym::lit(1)}}};
    migraphx::shape output_tuple_s{{output_leaf_s, migraphx::shape{{output_nested_leaf_s}}}};
    std::vector<migraphx::shape> output_shapes = {output_s, output_tuple_s};
    auto op                                    = migraphx::make_op(
        "select_module",
        {{"output_dyn_shapes", migraphx::to_value(migraphx::shape{output_shapes})}});
    migraphx::argument empty_arg{{migraphx::shape::float_type, {0, 2}}, nullptr};
    migraphx::argument tuple_arg{candidate_tuple_s};
    migraphx::context ctx;
    op.finalize(ctx, {}, {output_s, candidate_tuple_s}, {&submod});
    bool invoked = false;
    auto result  = op.compute(migraphx::shape{output_shapes},
                              {empty_arg, tuple_arg},
                              {&submod},
                              [&](const migraphx::module_ref&, const auto&) {
                                 invoked = true;
                                 return std::vector<migraphx::argument>{};
                              });

    EXPECT(not invoked);
    auto outputs = result.get_sub_objects();
    EXPECT(outputs.size() == 2);
    EXPECT(outputs.front().get_shape() == migraphx::shape{migraphx::shape::float_type, {0, 2}});
    migraphx::shape expected_tuple_s{
        {migraphx::shape{migraphx::shape::int32_type, {0}},
         migraphx::shape{{migraphx::shape{migraphx::shape::float_type, {0, 1}}}}}};
    EXPECT(outputs.back().get_shape() == expected_tuple_s);
}

TEST_CASE(select_module_returns_logical_view_of_physical_output)
{
    auto n        = migraphx::sym::var("n", {1, 4});
    auto target_n = migraphx::sym::var("target_n", {1, 4}, {1, 2, 4});
    migraphx::shape input_s{migraphx::shape::float_type,
                            {migraphx::shape::dynamic_dimension{migraphx::sym::lit(2)},
                             migraphx::shape::dynamic_dimension{n}}};
    migraphx::shape candidate_input_s{migraphx::shape::float_type, {{2, 2}, {3, 4}}};
    migraphx::shape candidate_output_s{migraphx::shape::float_type, {2, 4}};
    migraphx::shape output_s{migraphx::shape::float_type,
                             {migraphx::shape::dynamic_dimension{migraphx::sym::lit(2)},
                              migraphx::shape::dynamic_dimension{n}},
                             {target_n, migraphx::sym::lit(1)}};
    migraphx::module submod{"sub"};
    submod.add_parameter("data", candidate_input_s);
    auto output = submod.add_parameter("sub:#output_0", candidate_output_s);
    submod.add_return({output});

    auto op = migraphx::make_op(
        "select_module",
        {{"output_dyn_shapes",
          migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{output_s}})}});
    std::vector<float> input_data(6);
    std::vector<float> output_data(candidate_output_s.elements());
    migraphx::argument input_arg{{migraphx::shape::float_type, {2, 3}}, input_data.data()};
    migraphx::argument output_arg{candidate_output_s, output_data.data()};
    migraphx::context ctx;
    op.finalize(ctx, {}, {input_s, candidate_output_s}, {&submod});
    auto result         = op.compute(migraphx::shape{std::vector<migraphx::shape>{output_s}},
                                     {input_arg, output_arg},
                                     {&submod},
                                     [&](const migraphx::module_ref&, const auto& params) {
                                 return std::vector<migraphx::argument>{params.at("sub:#output_0")};
                                     });
    auto logical_output = result.get_sub_objects().front();
    EXPECT(logical_output.get_shape() ==
           migraphx::shape{migraphx::shape::float_type, {2, 3}, {4, 1}});
    EXPECT(logical_output.data() == output_arg.data());
}

TEST_CASE(select_module_compound_logical_expression)
{
    auto expression = migraphx::sym::min(migraphx::sym::var("n", {0, 8}), migraphx::sym::lit(4));
    auto dim        = migraphx::shape::dynamic_dimension{expression};
    migraphx::shape input_s{migraphx::shape::float_type, {dim, dim}};
    migraphx::shape logical_output_s{
        migraphx::shape::float_type,
        {dim, migraphx::shape::dynamic_dimension{migraphx::sym::lit(1)}}};
    migraphx::shape candidate_s{migraphx::shape::float_type, {1, 1}};
    migraphx::module submod{"sub"};
    auto input = submod.add_parameter("data", candidate_s);
    submod.add_return({input});

    auto op = migraphx::make_op(
        "select_module",
        {{"output_dyn_shapes",
          migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{logical_output_s}})}});
    migraphx::context ctx;
    op.finalize(ctx, {}, {input_s}, {&submod});
    bool invoked = false;
    auto result  = op.compute(migraphx::shape{std::vector<migraphx::shape>{candidate_s}},
                              {migraphx::argument{{migraphx::shape::float_type, {0, 0}}, nullptr}},
                              {&submod},
                              [&](const migraphx::module_ref&, const auto&) {
                                 invoked = true;
                                 return std::vector<migraphx::argument>{};
                              });
    EXPECT(not invoked);
    EXPECT(result.get_sub_objects().front().get_shape() ==
           migraphx::shape{migraphx::shape::float_type, {0, 1}});
    EXPECT(test::throws([&] {
        std::ignore =
            op.compute(migraphx::shape{std::vector<migraphx::shape>{candidate_s}},
                       {migraphx::argument{{migraphx::shape::float_type, {0, 1}}, nullptr}},
                       {&submod},
                       [&](const migraphx::module_ref&, const auto&) {
                           return std::vector<migraphx::argument>{};
                       });
    }));
}

TEST_CASE(select_module_mixed_logical_outputs_runs)
{
    auto n = migraphx::sym::var("n", {0, 1});
    migraphx::shape data_s{migraphx::shape::float_type, {1, 4}};
    migraphx::shape empty_s{migraphx::shape::float_type, {0, 4}};
    migraphx::shape empty_dyn_s{migraphx::shape::float_type,
                                {migraphx::shape::dynamic_dimension{n},
                                 migraphx::shape::dynamic_dimension{migraphx::sym::lit(4)}}};
    migraphx::module submod{"sub"};
    submod.add_parameter("data", data_s);
    submod.add_parameter("empty", empty_s);
    auto output = submod.add_parameter("sub:#output_0", data_s);
    submod.add_return({output});

    auto op = migraphx::make_op(
        "select_module",
        {{"output_dyn_shapes",
          migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{data_s}})}});
    std::vector<float> data(data_s.elements());
    std::vector<float> output_data(data_s.elements());
    migraphx::argument data_arg{data_s, data.data()};
    migraphx::argument empty_arg{empty_s, nullptr};
    migraphx::argument output_arg{data_s, output_data.data()};
    migraphx::context ctx;
    op.finalize(ctx, {}, {data_s, empty_dyn_s, data_s}, {&submod});
    bool invoked = false;
    auto result  = op.compute(migraphx::shape{std::vector<migraphx::shape>{data_s}},
                              {data_arg, empty_arg, output_arg},
                              {&submod},
                              [&](const migraphx::module_ref&, const auto& params) {
                                 invoked = true;
                                 return std::vector<migraphx::argument>{params.at("sub:#output_0")};
                              });

    EXPECT(invoked);
    EXPECT(result.get_sub_objects().size() == 1);
    EXPECT(result.get_sub_objects().front().data() == output_arg.data());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
