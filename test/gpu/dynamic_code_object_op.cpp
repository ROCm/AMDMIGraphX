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

#include <migraphx/algorithm.hpp>
#include <migraphx/compile_options.hpp>
#include <migraphx/gpu/lowering.hpp>
#include <migraphx/gpu/eliminate_device_copy.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/operation.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/module.hpp>
#include <migraphx/register_target.hpp>
#include <numeric>
#include <test.hpp>
#include <pointwise.hpp>

static void run_lowering(migraphx::program& p, bool offload_copy = false)
{
    auto ctx = migraphx::gpu::context{};
    migraphx::run_passes(
        *p.get_main_module(),
        {migraphx::gpu::lowering{&ctx, offload_copy}, migraphx::gpu::eliminate_device_copy{}});
}

TEST_CASE(dynamic_code_object_op)
{
    migraphx::shape s{migraphx::shape::float_type, {{1, 3}, {2, 4}, {6, 6}}};
    migraphx::program p1;
    auto* mm = p1.get_main_module();
    auto a   = mm->add_parameter("a", s);
    auto b   = mm->add_parameter("b", s);

    auto pw               = add_pointwise(p1, "main:pointwise0", {a, b}, single_pointwise("add"));
    auto pw_module_inputs = pw->module_inputs();

    mm->add_return({pw});

    run_lowering(p1);

    bool found = false;
    for(auto ins : iterator_for(*p1.get_main_module()))
    {
        if(ins->name() == "gpu::dynamic_code_object_op")
        {
            found = true;
            EXPECT(ins->module_inputs() == pw_module_inputs);
        }
    }
    EXPECT(found);
}

TEST_CASE(dynamic_code_object_multiple_outputs)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {{1, 3}, {3, 3}}});

    auto* pointwise = p.create_module("main:pointwise0");
    pointwise->set_bypass();
    auto pointwise_x = pointwise->add_parameter("x0", migraphx::shape{migraphx::shape::float_type});
    auto absolute    = pointwise->add_instruction(migraphx::make_op("abs"), pointwise_x);
    auto negated     = pointwise->add_instruction(migraphx::make_op("neg"), absolute);
    pointwise->add_return({absolute, negated});

    auto outputs = mm->add_instruction(migraphx::make_op("pointwise"),
                                       std::vector<migraphx::instruction_ref>{x},
                                       std::vector<migraphx::module_ref>{pointwise});
    auto absolute_output =
        mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), outputs);
    auto negated_output =
        mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), outputs);
    mm->add_return({absolute_output, negated_output});

    auto target = migraphx::make_target("gpu");
    migraphx::compile_options options;
    options.backend_options["disable_range_based_splitting"] = true;
    p.compile(target, options);
    EXPECT(migraphx::any_of(migraphx::iterator_for(*p.get_main_module()),
                            [](auto ins) { return ins->name() == "gpu::dynamic_code_object_op"; }));

    std::vector<float> input_data = {-4.0f, -3.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    migraphx::parameter_map params;
    params["x"] = target.copy_to(migraphx::argument{
        migraphx::shape{migraphx::shape::float_type, {3, 3}}, input_data.data()});
    for(const auto& [name, s] : p.get_parameter_shapes())
    {
        if(params.count(name) == 0)
            params[name] = target.allocate(s);
    }

    auto results = p.eval(params);
    EXPECT(results.size() == 2);
    if(results.size() == 2)
    {
        auto absolute_result = target.copy_from(results[0]).to_vector<float>();
        auto negated_result  = target.copy_from(results[1]).to_vector<float>();
        EXPECT(absolute_result ==
               std::vector<float>{4.0f, 3.0f, 2.0f, 1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f});
        EXPECT(negated_result ==
               std::vector<float>{-4.0f, -3.0f, -2.0f, -1.0f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f});
    }
}

TEST_CASE(dynamic_code_object_uses_lexical_parameter_order)
{
    std::vector<migraphx::shape::dynamic_dimension> dynamic_dims{{1, 4}};

    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, dynamic_dims});
    auto scale =
        mm->add_parameter("scale", migraphx::shape{migraphx::shape::float_type, dynamic_dims});
    auto zero_point =
        mm->add_parameter("zero_point", migraphx::shape{migraphx::shape::uint8_type, dynamic_dims});

    auto* pointwise = p.create_module("main:pointwise0");
    pointwise->set_bypass();
    auto pointwise_zero =
        pointwise->add_parameter("x2", migraphx::shape{migraphx::shape::uint8_type});
    auto pointwise_x = pointwise->add_parameter("x0", migraphx::shape{migraphx::shape::float_type});
    auto pointwise_scale =
        pointwise->add_parameter("x1", migraphx::shape{migraphx::shape::float_type});
    auto quantized = pointwise->add_instruction(
        migraphx::make_op("quantizelinear"), pointwise_x, pointwise_scale, pointwise_zero);
    pointwise->add_return({quantized});

    auto result =
        mm->add_instruction(migraphx::make_op("pointwise"), {x, scale, zero_point}, {pointwise});
    mm->add_return({result});

    auto target = migraphx::make_target("gpu");
    migraphx::compile_options options;
    options.backend_options["disable_range_based_splitting"] = true;
    p.compile(target, options);
    EXPECT(migraphx::any_of(migraphx::iterator_for(*p.get_main_module()),
                            [](auto ins) { return ins->name() == "gpu::dynamic_code_object_op"; }));

    std::vector<float> input_data       = {2.0f, 4.0f, 6.0f};
    std::vector<float> scale_data       = {2.0f, 2.0f, 2.0f};
    std::vector<std::uint8_t> zero_data = {1, 1, 1};
    migraphx::parameter_map params;
    params["x"] = target.copy_to(
        migraphx::argument{migraphx::shape{migraphx::shape::float_type, {3}}, input_data.data()});
    params["scale"] = target.copy_to(
        migraphx::argument{migraphx::shape{migraphx::shape::float_type, {3}}, scale_data.data()});
    params["zero_point"] = target.copy_to(
        migraphx::argument{migraphx::shape{migraphx::shape::uint8_type, {3}}, zero_data.data()});
    auto param_shapes = p.get_parameter_shapes();
    migraphx::transform_if(
        param_shapes.begin(),
        param_shapes.end(),
        std::inserter(params, params.end()),
        [&](const auto& param) { return params.count(param.first) == 0; },
        [&](const auto& param) {
            return std::make_pair(param.first, target.allocate(param.second));
        });

    auto output = target.copy_from(p.eval(params).back());
    EXPECT(output.to_vector<std::uint8_t>() == std::vector<std::uint8_t>{2, 3, 4});
}

TEST_CASE(dynamic_code_object_zero_output)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {1, 1, 2, 2}});
    auto rois =
        mm->add_parameter("rois", migraphx::shape{migraphx::shape::float_type, {{0, 2}, {4, 4}}});
    auto batch_ind =
        mm->add_parameter("batch_ind",
                          migraphx::shape{migraphx::shape::int64_type,
                                          std::vector<migraphx::shape::dynamic_dimension>{{0, 2}}});
    auto r = mm->add_instruction(migraphx::make_op("roialign",
                                                   {{"output_height", int64_t{1}},
                                                    {"output_width", int64_t{1}},
                                                    {"sampling_ratio", int64_t{1}}}),
                                 x,
                                 rois,
                                 batch_ind);
    mm->add_return({r});

    auto target = migraphx::make_target("gpu");
    migraphx::compile_options options;
    options.backend_options["disable_range_based_splitting"] = true;
    p.compile(target, options);
    EXPECT(migraphx::any_of(migraphx::iterator_for(*p.get_main_module()),
                            [](auto ins) { return ins->name() == "gpu::dynamic_code_object_op"; }));

    std::vector<float> x_data       = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> roi_data     = {0.0f, 0.0f, 1.0f, 1.0f};
    std::vector<int64_t> batch_data = {0};
    migraphx::parameter_map params;
    params["x"] = target.copy_to(
        migraphx::argument{{migraphx::shape::float_type, {1, 1, 2, 2}}, x_data.data()});
    params["rois"] =
        target.copy_to(migraphx::argument{{migraphx::shape::float_type, {1, 4}}, roi_data.data()});
    params["batch_ind"] =
        target.copy_to(migraphx::argument{{migraphx::shape::int64_type, {1}}, batch_data.data()});
    for(const auto& [name, s] : p.get_parameter_shapes())
    {
        if(params.count(name) > 0)
            continue;
        auto allocation_shape = s.dynamic() ? migraphx::shape{s.type(), s.max_lens()} : s;
        params[name]          = target.allocate(allocation_shape);
    }

    auto result = target.copy_from(p.eval(params).back());
    EXPECT(result.get_shape() == migraphx::shape{migraphx::shape::float_type, {1, 1, 1, 1}});
    EXPECT(result.to_vector<float>() == std::vector<float>{1.0f});

    params["rois"]      = target.allocate({migraphx::shape::float_type, {0, 4}});
    params["batch_ind"] = target.allocate({migraphx::shape::int64_type, {0}});

    auto empty_result = p.eval(params).back();
    EXPECT(empty_result.get_shape() == migraphx::shape{migraphx::shape::float_type, {0, 1, 1, 1}});
    EXPECT(empty_result.get_shape().elements() == 0);
}

// A gather of rows of a data input with a dynamic number of rows has a static output shape
TEST_CASE(dynamic_input_static_output_lowering)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto data =
        mm->add_parameter("data", migraphx::shape{migraphx::shape::float_type, {{1, 6}, {4, 4}}});
    auto indices = mm->add_parameter("indices", migraphx::shape{migraphx::shape::int32_type, {2}});
    auto gather =
        mm->add_instruction(migraphx::make_op("gather", {{"axis", int64_t{0}}}), data, indices);
    mm->add_return({gather});
    EXPECT(not gather->get_shape().any_of_dynamic());

    run_lowering(p);
    EXPECT(migraphx::any_of(migraphx::iterator_for(*p.get_main_module()),
                            [](auto ins) { return ins->name() == "gpu::dynamic_code_object_op"; }));
}

// The data has a different number of rows in each run, so each run needs a different kernel
TEST_CASE(dynamic_input_static_output_compile)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto data =
        mm->add_parameter("data", migraphx::shape{migraphx::shape::float_type, {{1, 6}, {4, 4}}});
    auto indices = mm->add_parameter("indices", migraphx::shape{migraphx::shape::int32_type, {2}});
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("gather", {{"axis", int64_t{0}}}), data, indices)});

    auto target = migraphx::make_target("gpu");
    migraphx::compile_options options;
    options.backend_options["disable_range_based_splitting"] = true;
    p.compile(target, options);
    EXPECT(migraphx::any_of(migraphx::iterator_for(*p.get_main_module()),
                            [](auto ins) { return ins->name() == "gpu::dynamic_code_object_op"; }));

    for(std::size_t rows : {2, 5, 3})
    {
        std::vector<float> data_values(rows * 4);
        std::iota(data_values.begin(), data_values.end(), 0.0f);
        std::vector<int32_t> index_values = {1, 0};
        migraphx::parameter_map params;
        params["data"]    = target.copy_to(migraphx::argument{
            migraphx::shape{migraphx::shape::float_type, {rows, 4}}, data_values.data()});
        params["indices"] = target.copy_to(
            migraphx::argument{{migraphx::shape::int32_type, {2}}, index_values.data()});
        for(const auto& [name, s] : p.get_parameter_shapes())
            if(params.count(name) == 0)
                params[name] =
                    target.allocate(s.dynamic() ? migraphx::shape{s.type(), s.max_lens()} : s);

        auto result = target.copy_from(p.eval(params).back());
        EXPECT(result.get_shape() == migraphx::shape{migraphx::shape::float_type, {2, 4}});
        EXPECT(result.to_vector<float>() == std::vector<float>{4, 5, 6, 7, 0, 1, 2, 3});
    }
}

// A shape that was seen before runs without being compiled again, whichever shape ran in between
TEST_CASE(dynamic_input_static_output_alternating_shapes)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto data =
        mm->add_parameter("data", migraphx::shape{migraphx::shape::float_type, {{1, 6}, {4, 4}}});
    auto indices = mm->add_parameter("indices", migraphx::shape{migraphx::shape::int32_type, {2}});
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("gather", {{"axis", int64_t{0}}}), data, indices)});

    auto target = migraphx::make_target("gpu");
    migraphx::compile_options options;
    options.backend_options["disable_range_based_splitting"] = true;
    p.compile(target, options);

    for(std::size_t rows : {2, 4, 2, 4, 3, 2})
    {
        std::vector<float> data_values(rows * 4);
        std::iota(data_values.begin(), data_values.end(), 0.0f);
        std::vector<int32_t> index_values = {1, 0};
        migraphx::parameter_map params;
        params["data"]    = target.copy_to(migraphx::argument{
            migraphx::shape{migraphx::shape::float_type, {rows, 4}}, data_values.data()});
        params["indices"] = target.copy_to(
            migraphx::argument{{migraphx::shape::int32_type, {2}}, index_values.data()});
        for(const auto& [name, s] : p.get_parameter_shapes())
            if(params.count(name) == 0)
                params[name] =
                    target.allocate(s.dynamic() ? migraphx::shape{s.type(), s.max_lens()} : s);

        auto result = target.copy_from(p.eval(params).back());
        EXPECT(result.to_vector<float>() == std::vector<float>{4, 5, 6, 7, 0, 1, 2, 3});
    }
}

TEST_CASE(static_zero_outputs_skip_precompile)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    auto data    = mm->add_parameter("data", migraphx::shape{migraphx::shape::float_type, {0, 5}});
    auto indices = mm->add_parameter("indices", migraphx::shape{migraphx::shape::int32_type, {4}});
    auto gather =
        mm->add_instruction(migraphx::make_op("gather", {{"axis", int64_t{1}}}), data, indices);
    auto x    = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {1, 1, 2, 2}});
    auto rois = mm->add_parameter("rois", migraphx::shape{migraphx::shape::float_type, {0, 4}});
    auto batch_ind =
        mm->add_parameter("batch_ind", migraphx::shape{migraphx::shape::int64_type, {0}});
    auto roialign = mm->add_instruction(migraphx::make_op("roialign",
                                                          {{"output_height", int64_t{1}},
                                                           {"output_width", int64_t{1}},
                                                           {"sampling_ratio", int64_t{1}}}),
                                        x,
                                        rois,
                                        batch_ind);
    mm->add_return({gather, roialign});

    run_lowering(p);

    auto outputs = mm->get_returns();
    EXPECT(outputs.size() == 2);
    EXPECT(outputs.at(0)->name() == "allocate");
    EXPECT(outputs.at(0)->get_shape() == migraphx::shape{migraphx::shape::float_type, {0, 4}});
    EXPECT(outputs.at(1)->name() == "allocate");
    EXPECT(outputs.at(1)->get_shape() ==
           migraphx::shape{migraphx::shape::float_type, {0, 1, 1, 1}});
}

TEST_CASE(static_zero_outputs_compile)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    auto data    = mm->add_parameter("data", migraphx::shape{migraphx::shape::float_type, {0, 5}});
    auto indices = mm->add_parameter("indices", migraphx::shape{migraphx::shape::int32_type, {4}});
    auto gather =
        mm->add_instruction(migraphx::make_op("gather", {{"axis", int64_t{1}}}), data, indices);
    auto x    = mm->add_parameter("x", migraphx::shape{migraphx::shape::float_type, {1, 1, 2, 2}});
    auto rois = mm->add_parameter("rois", migraphx::shape{migraphx::shape::float_type, {0, 4}});
    auto batch_ind =
        mm->add_parameter("batch_ind", migraphx::shape{migraphx::shape::int64_type, {0}});
    auto roialign = mm->add_instruction(migraphx::make_op("roialign",
                                                          {{"output_height", int64_t{1}},
                                                           {"output_width", int64_t{1}},
                                                           {"sampling_ratio", int64_t{1}}}),
                                        x,
                                        rois,
                                        batch_ind);
    mm->add_return({gather, roialign});

    auto target = migraphx::make_target("gpu");
    p.compile(target);

    std::vector<float> x_data         = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<int32_t> indices_data = {1, 2, 3, 4};
    migraphx::parameter_map params;
    params["data"] = target.allocate({migraphx::shape::float_type, {0, 5}});
    params["indices"] =
        target.copy_to(migraphx::argument{{migraphx::shape::int32_type, {4}}, indices_data.data()});
    params["x"] = target.copy_to(
        migraphx::argument{{migraphx::shape::float_type, {1, 1, 2, 2}}, x_data.data()});
    params["rois"]      = target.allocate({migraphx::shape::float_type, {0, 4}});
    params["batch_ind"] = target.allocate({migraphx::shape::int64_type, {0}});
    for(const auto& [name, s] : p.get_parameter_shapes())
        if(params.count(name) == 0)
            params[name] = target.allocate(s);

    auto results = p.eval(params);
    EXPECT(results.size() == 2);
    EXPECT(results.at(0).get_shape() == migraphx::shape{migraphx::shape::float_type, {0, 4}});
    EXPECT(results.at(1).get_shape() == migraphx::shape{migraphx::shape::float_type, {0, 1, 1, 1}});
}

TEST_CASE(dynamic_scatter_zero_updates)
{
    migraphx::program p;
    auto* mm  = p.get_main_module();
    auto data = mm->add_parameter(
        "data",
        {migraphx::shape::float_type, std::vector<migraphx::shape::dynamic_dimension>{{1, 4}}});
    auto indices = mm->add_parameter(
        "indices",
        {migraphx::shape::int64_type, std::vector<migraphx::shape::dynamic_dimension>{{0, 4}}});
    auto updates = mm->add_parameter(
        "updates",
        {migraphx::shape::float_type, std::vector<migraphx::shape::dynamic_dimension>{{0, 4}}});
    auto scatter = mm->add_instruction(
        migraphx::make_op("scatter_none", {{"axis", int64_t{0}}}), data, indices, updates);
    mm->add_return({scatter});

    auto target = migraphx::make_target("gpu");
    p.compile(target);

    std::vector<float> data_values = {1.0f, 2.0f, 3.0f, 4.0f};
    migraphx::parameter_map params;
    params["data"] =
        target.copy_to(migraphx::argument{{migraphx::shape::float_type, {4}}, data_values.data()});
    params["indices"] = target.allocate({migraphx::shape::int64_type, {0}});
    params["updates"] = target.allocate({migraphx::shape::float_type, {0}});
    for(const auto& [name, s] : p.get_parameter_shapes())
    {
        if(params.count(name) > 0)
            continue;
        auto allocation_shape = s.dynamic() ? migraphx::shape{s.type(), s.max_lens()} : s;
        params[name]          = target.allocate(allocation_shape);
    }

    auto result = target.copy_from(p.eval(params).back());
    EXPECT(result.to_vector<float>() == data_values);
}

int main(int argc, const char* argv[])
{
#ifdef _WIN32
    _putenv_s("MIGRAPHX_ENABLE_FULL_DYNAMIC", "1");
#else
    setenv("MIGRAPHX_ENABLE_FULL_DYNAMIC", "1", 1);
#endif
    test::run(argc, argv);
}
