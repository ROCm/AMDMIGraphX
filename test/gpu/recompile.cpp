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
#include <migraphx/program.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/builtin.hpp>
#include <migraphx/external_data.hpp>
#include <migraphx/file_buffer.hpp>
#include <migraphx/filesystem.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/load_save.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/mapped_file.hpp>
#include <migraphx/msgpack.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/tmp_dir.hpp>
#include <migraphx/verify.hpp>
#include <migraphx/gpu/code_object_op.hpp>
#include <migraphx/gpu/compile_ops.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/device_description.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <migraphx/gpu/fuse_mlir.hpp>
#include <migraphx/gpu/check_external_libraries.hpp>
#include <migraphx/gpu/check_recompiled_memory.hpp>
#include <migraphx/gpu/record_compiled_for.hpp>
#include <test.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

static migraphx::target cross_target(const std::string& arch)
{
    return migraphx::make_target("gpu", migraphx::value{{"gpu_arch", arch}});
}

static migraphx::compile_options recipe_options()
{
    migraphx::compile_options options;
    options.recompilable = true;
    options.offload_copy = true;
    return options;
}

static migraphx::program reload(const migraphx::program& p)
{
    return migraphx::load_buffer(migraphx::save_buffer(p), {.finalize = false});
}

static std::vector<migraphx::instruction_ref> kernel_instructions(const migraphx::program& p)
{
    std::vector<migraphx::instruction_ref> result;
    for(const auto* mod : p.get_modules())
    {
        for(auto ins : migraphx::iterator_for(*mod))
        {
            if(ins->name() == "gpu::code_object")
                result.push_back(ins);
        }
    }
    return result;
}

static std::vector<migraphx::gpu::code_object_op> get_kernels(const migraphx::program& p)
{
    auto kernels = kernel_instructions(p);
    std::vector<migraphx::gpu::code_object_op> result;
    std::transform(kernels.begin(), kernels.end(), std::back_inserter(result), [](auto ins) {
        return migraphx::any_cast<migraphx::gpu::code_object_op>(ins->get_operator());
    });
    return result;
}

static bool all_have_recipes(const migraphx::program& p)
{
    auto kernels = kernel_instructions(p);
    return not kernels.empty() and std::all_of(kernels.begin(), kernels.end(), [](auto ins) {
        return migraphx::gpu::find_recipe(ins).has_value();
    });
}

static std::ptrdiff_t count_comments(const migraphx::program& p, const std::string& tag)
{
    const auto* mm = p.get_main_module();
    return std::count_if(mm->begin(), mm->end(), [&](const auto& ins) {
        return ins.name() == "@comment" and
               migraphx::any_cast<migraphx::builtin::comment>(ins.get_operator()).tag == tag;
    });
}

static std::string compiled_arch(const migraphx::program& p)
{
    auto device = migraphx::gpu::get_compiled_for(*p.get_main_module());
    return device.has_value() ? device->arch : "";
}

static migraphx::parameter_map make_params()
{
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    return {{"x", migraphx::generate_argument(s, 0)}, {"y", migraphx::generate_argument(s, 1)}};
}

static void expect_same_as_ref(const migraphx::program& p,
                               migraphx::program ref,
                               const migraphx::parameter_map& params)
{
    ref.compile(migraphx::make_target("ref"));
    auto expected = ref.eval(params);
    auto results  = p.eval(params);
    EXPECT(results.size() == expected.size());
    for(std::size_t i = 0; i < results.size(); i++)
        EXPECT(migraphx::verify::verify_rms_range(results[i].to_vector<float>(),
                                                  expected[i].to_vector<float>()));
}

static void expect_nms_result(const migraphx::program& p)
{
    migraphx::shape boxes_s{migraphx::shape::float_type, {1, 6, 4}};
    migraphx::shape scores_s{migraphx::shape::float_type, {1, 1, 6}};
    std::vector<float> boxes  = {0.5, 0.5,  1.0, 1.0, 0.5, 0.6,  1.0, 1.0, 0.5, 0.4,   1.0, 1.0,
                                 0.5, 10.5, 1.0, 1.0, 0.5, 10.6, 1.0, 1.0, 0.5, 100.5, 1.0, 1.0};
    std::vector<float> scores = {0.9f, 0.75f, 0.6f, 0.95f, 0.5f, 0.3f};
    auto results              = p.eval({{"boxes", migraphx::argument(boxes_s, boxes.data())},
                                        {"scores", migraphx::argument(scores_s, scores.data())}});
    EXPECT(results.size() == 2);
    EXPECT(results[1].to_vector<std::int64_t>().front() == 3);
    auto indices = results[0].to_vector<std::int64_t>();
    indices.resize(9);
    EXPECT(indices == std::vector<std::int64_t>{0, 0, 3, 0, 0, 0, 0, 0, 5});
}

// Library calls, which recompile cannot regenerate for another device. Listed by hand on purpose,
// so the tests check gpu::external_library instead of repeating it.
static bool has_out_of_scope_kernel(const migraphx::program& p)
{
    static const std::vector<std::string> out_of_scope = {"gpu::gemm",
                                                          "gpu::quant_gemm",
                                                          "gpu::hip_gemm",
                                                          "gpu::hip_quant_gemm",
                                                          "gpu::hipblaslt_op",
                                                          "gpu::convolution",
                                                          "gpu::quant_convolution",
                                                          "gpu::convolution_backwards",
                                                          "gpu::miopen_op",
                                                          "gpu::miopen_fusion",
                                                          "gpu::conv_bias",
                                                          "gpu::conv_bias_relu",
                                                          "gpu::lrn",
                                                          "gpu::pooling"};

    auto mods = p.get_modules();
    return migraphx::any_of(mods, [&](const auto* mod) {
        return migraphx::any_of(
            *mod, [&](const auto& ins) { return migraphx::contains(out_of_scope, ins.name()); });
    });
}

static bool has_kernel(const migraphx::program& p, const std::string& symbol)
{
    auto kernels = get_kernels(p);
    return std::any_of(
        kernels.begin(), kernels.end(), [&](const auto& co) { return co.symbol_name == symbol; });
}

static migraphx::value recorded_options(const migraphx::program& p)
{
    return migraphx::gpu::get_compile_options(*p.get_main_module());
}

static std::size_t recorded_staging(const migraphx::program& p)
{
    return recorded_options(p)
        .at("backend_options")
        .at("literal_staging_peak_percent")
        .to<std::size_t>();
}

static bool exhaustive_context(const migraphx::program& p)
{
    return migraphx::any_cast<migraphx::gpu::context>(p.get_context()).get_exhaustive_tune_flag();
}

// The external references of the gpu::literal instructions in a saved msgpack program
static std::vector<migraphx::external_data> saved_literal_refs(const std::string& file)
{
    auto v            = migraphx::from_msgpack(migraphx::read_buffer(file));
    const auto& nodes = v.at("modules").at("main").at("nodes");
    std::vector<migraphx::external_data> result;
    migraphx::transform_if(
        nodes.begin(),
        nodes.end(),
        std::back_inserter(result),
        [](const migraphx::value& node) {
            return node.at("name").to<std::string>() == "gpu::literal" and
                   node.at("operator").at("data").contains("external");
        },
        [](const migraphx::value& node) {
            return migraphx::from_value<migraphx::external_data>(
                node.at("operator").at("data").at("external"));
        });
    return result;
}

// Instructions of the main module that nothing uses, other than the last one
static std::ptrdiff_t count_unused(const migraphx::program& p)
{
    const auto* mm = p.get_main_module();
    return std::count_if(mm->begin(), std::prev(mm->end()), [](const auto& ins) {
        return ins.outputs().empty() and ins.get_shape().ndim() != 0 and ins.name() != "@param" and
               ins.name() != "@literal";
    });
}

TEST_CASE(gfx_generation)
{
    EXPECT(migraphx::gpu::get_gfx_generation("gfx90a") == 9);
    EXPECT(migraphx::gpu::get_gfx_generation("gfx942:sramecc+:xnack-") == 9);
    EXPECT(migraphx::gpu::get_gfx_generation("gfx1030") == 10);
    EXPECT(migraphx::gpu::get_gfx_generation("gfx1151") == 11);
    EXPECT(migraphx::gpu::get_gfx_generation("gfx1201") == 12);
    EXPECT(migraphx::gpu::get_gfx_generation("sm_80") == 0);
}

TEST_CASE(compile_options_recorded_as_comment)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    mm->add_return({mm->add_instruction(migraphx::make_op("relu"), x)});
    auto options                                            = recipe_options();
    options.backend_options["literal_staging_peak_percent"] = 7;
    p.compile(migraphx::make_target("gpu"), options);

    auto rec = recorded_options(p);
    EXPECT(count_comments(p, "gpu_compile_options") == 1);
    EXPECT(rec.at("offload_copy").to<bool>());
    EXPECT(rec.at("recompilable").to<bool>());
    EXPECT(not rec.at("exhaustive_tune").to<bool>());
    EXPECT(rec.at("compile_mode").to<std::string>() == "balanced");
    EXPECT(recorded_staging(p) == 7);
    EXPECT(recorded_options(reload(p)) == rec);
}

TEST_CASE(check_recompiled_memory_refuses_allocation)
{
    migraphx::module m;
    migraphx::shape s{migraphx::shape::float_type, {4}};
    auto x = m.add_parameter("x", s);
    m.add_return({m.add_instruction(migraphx::make_op("relu"), x)});
    migraphx::gpu::check_recompiled_memory{}.apply(m);

    auto alloc =
        m.add_instruction(migraphx::make_op("hip::allocate", {{"shape", migraphx::to_value(s)}}));
    m.add_instruction(migraphx::make_op("identity"), alloc);
    EXPECT(test::throws<migraphx::exception>(
        [&] { migraphx::gpu::check_recompiled_memory{}.apply(m); }, "need memory"));
}

TEST_CASE(recipes_kept)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x    = mm->add_parameter("x", s);
    auto y    = mm->add_parameter("y", s);
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, y);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), add);
    auto sum  = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), relu);
    mm->add_return({relu, sum});
    auto ref = p;
    p.compile(migraphx::make_target("gpu"), recipe_options());

    EXPECT(all_have_recipes(p));
    for(auto ins : kernel_instructions(p))
    {
        // The recipe takes the same arguments as the kernel and is skipped by passes
        auto recipe = *migraphx::gpu::find_recipe(ins);
        EXPECT(recipe->inputs().size() == ins->inputs().size());
        EXPECT(not migraphx::gpu::recipe_op_name(recipe).empty());
        EXPECT(ins->module_inputs().front()->bypass());
    }
    expect_same_as_ref(p, ref, make_params());
}

TEST_CASE(recipes_survive_save_and_load)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    auto y = mm->add_parameter("y", s);
    mm->add_return({mm->add_instruction(migraphx::make_op("add"), x, y)});
    p.compile(migraphx::make_target("gpu"), recipe_options());

    auto q = reload(p);
    EXPECT(all_have_recipes(q));
    EXPECT(kernel_instructions(q).size() == kernel_instructions(p).size());
}

TEST_CASE(no_recipes_by_default)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    auto y = mm->add_parameter("y", s);
    mm->add_return({mm->add_instruction(migraphx::make_op("add"), x, y)});
    p.compile(migraphx::make_target("gpu"), {.offload_copy = true});

    for(auto ins : kernel_instructions(p))
    {
        EXPECT(not migraphx::gpu::find_recipe(ins).has_value());
        EXPECT(ins->module_inputs().empty());
    }
    EXPECT(count_comments(p, "gpu_target") == 0);
    EXPECT(count_comments(p, "gpu_compile_options") == 0);
}

TEST_CASE(compiled_for_recorded_as_comment)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    mm->add_return({mm->add_instruction(migraphx::make_op("relu"), x)});
    p.compile(cross_target("gfx1100"), recipe_options());

    EXPECT(count_comments(p, "gpu_target") == 1);
    EXPECT(compiled_arch(p) == "gfx1100");
}

TEST_CASE(load_without_finalize)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    auto y = mm->add_parameter("y", s);
    mm->add_return({mm->add_instruction(migraphx::make_op("add"), x, y)});
    auto ref = p;
    p.compile(migraphx::make_target("gpu"), recipe_options());

    auto q = reload(p);
    EXPECT(q.is_compiled());
    EXPECT(compiled_arch(q) == compiled_arch(p));
    EXPECT(test::throws<migraphx::exception>([&] { q.eval(make_params()); }, "without finalizing"));
    // Saving an unfinalized program keeps the device it was compiled for, and the contexts are
    // created when it is finalized
    auto r = reload(q);
    EXPECT(compiled_arch(r) == compiled_arch(p));
    r.finalize();
    expect_same_as_ref(r, ref, make_params());
}

TEST_CASE(recompile_same_target)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x    = mm->add_parameter("x", s);
    auto y    = mm->add_parameter("y", s);
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, y);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), add);
    auto sum  = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), relu);
    mm->add_return({relu, sum});
    auto ref = p;
    p.compile(migraphx::make_target("gpu"), recipe_options());

    auto q = reload(p);
    q.recompile(migraphx::make_target("gpu"));
    EXPECT(get_kernels(q).size() == get_kernels(p).size());
    EXPECT(all_have_recipes(q));
    EXPECT(compiled_arch(q) == compiled_arch(p));
    expect_same_as_ref(q, ref, make_params());
}

TEST_CASE(recompile_shares_modules)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    auto y = mm->add_parameter("y", s);
    mm->add_return({mm->add_instruction(migraphx::make_op("relu"), x),
                    mm->add_instruction(migraphx::make_op("relu"), y)});
    p.compile(migraphx::make_target("gpu"), recipe_options());

    p.recompile(migraphx::make_target("gpu"));
    auto kernels = get_kernels(p);
    EXPECT(kernels.size() == 2);
    EXPECT(kernels[0].code_object == kernels[1].code_object);
    EXPECT(kernels[0].module_id != -1);
    EXPECT(kernels[0].module_id == kernels[1].module_id);
    EXPECT(all_have_recipes(p));
}

TEST_CASE(recompile_uses_given_options)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    auto y = mm->add_parameter("y", s);
    mm->add_return({mm->add_instruction(migraphx::make_op("add"), x, y)});
    auto ref                                                = p;
    auto options                                            = recipe_options();
    options.backend_options["literal_staging_peak_percent"] = 7;
    p.compile(migraphx::make_target("gpu"), options);
    auto rec = recorded_options(p);

    // The given options are used and the recorded ones are kept as they were
    migraphx::compile_options exhaustive;
    exhaustive.exhaustive_tune                                 = true;
    exhaustive.backend_options["literal_staging_peak_percent"] = 9;
    p.recompile(migraphx::make_target("gpu"), exhaustive);
    EXPECT(exhaustive_context(p));
    EXPECT(recorded_options(p) == rec);
    EXPECT(recorded_staging(p) == 7);
    EXPECT(count_comments(p, "gpu_compile_options") == 1);

    // Exhaustive tuning from an earlier recompile is not kept
    p.recompile(migraphx::make_target("gpu"));
    EXPECT(not exhaustive_context(p));
    EXPECT(recorded_options(p) == rec);
    expect_same_as_ref(p, ref, make_params());
}

TEST_CASE(retarget_cross_compile_newer_generation)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x    = mm->add_parameter("x", s);
    auto y    = mm->add_parameter("y", s);
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, y);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), add);
    auto sum  = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), relu);
    mm->add_return({relu, sum});
    p.compile(cross_target("gfx1100"), recipe_options());
    EXPECT(compiled_arch(p) == "gfx1100");

    auto before = get_kernels(p);
    p.recompile(cross_target("gfx1201"));
    EXPECT(compiled_arch(p) == "gfx1201");
    auto after = get_kernels(p);
    EXPECT(before.size() == after.size());
    EXPECT(all_have_recipes(p));
    for(std::size_t i = 0; i < before.size(); i++)
    {
        EXPECT(before[i].code_object != after[i].code_object);
        EXPECT(before[i].expected_inputs == after[i].expected_inputs);
    }
    // The retargeted program round trips through a file
    EXPECT(compiled_arch(reload(p)) == "gfx1201");
}

TEST_CASE(retarget_cross_compile_same_generation)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    mm->add_return({mm->add_instruction(migraphx::make_op("relu"), x)});
    p.compile(cross_target("gfx1151"), recipe_options());

    p.recompile(cross_target("gfx1100"));
    EXPECT(compiled_arch(p) == "gfx1100");
}

TEST_CASE(retarget_cross_compile_older_generation)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x    = mm->add_parameter("x", s);
    auto y    = mm->add_parameter("y", s);
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, y);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), add);
    auto sum  = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), relu);
    mm->add_return({relu, sum});
    // gfx11 to gfx9
    p.compile(cross_target("gfx1151"), recipe_options());
    EXPECT(compiled_arch(p) == "gfx1151");

    auto before = get_kernels(p);
    p.recompile(cross_target("gfx942"));
    EXPECT(compiled_arch(p) == "gfx942");
    auto after = get_kernels(p);
    EXPECT(before.size() == after.size());
    EXPECT(all_have_recipes(p));
    for(std::size_t i = 0; i < before.size(); i++)
    {
        EXPECT(before[i].code_object != after[i].code_object);
        EXPECT(before[i].expected_inputs == after[i].expected_inputs);
    }
    // The retargeted program round trips through a file
    EXPECT(compiled_arch(reload(p)) == "gfx942");
}

// Each hop keeps its recipes, so a program can go to an older generation and back to a newer one
TEST_CASE(retarget_older_and_newer_round_trip)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x    = mm->add_parameter("x", s);
    auto y    = mm->add_parameter("y", s);
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, y);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), add);
    mm->add_return({relu});
    p.compile(cross_target("gfx1201"), recipe_options());
    EXPECT(compiled_arch(p) == "gfx1201");

    // gfx12 -> gfx11 -> gfx9 -> gfx11
    for(const std::string arch : {"gfx1100", "gfx942", "gfx1151"})
    {
        p.recompile(cross_target(arch));
        EXPECT(compiled_arch(p) == arch);
        EXPECT(all_have_recipes(p));
    }
}

TEST_CASE(retarget_without_recipes_refused)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    mm->add_return({mm->add_instruction(migraphx::make_op("relu"), x)});
    p.compile(cross_target("gfx1100"), {.offload_copy = true});

    EXPECT(test::throws<migraphx::exception>([&] { p.recompile(cross_target("gfx1201")); },
                                             "compile the model again"));
}

// Lowering fills the output of nms_compact before the kernel runs
TEST_CASE(recompile_kernel_with_lowering_fill)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape scalar_s{migraphx::shape::float_type, {1}};
    auto boxes   = mm->add_parameter("boxes", {migraphx::shape::float_type, {1, 6, 4}});
    auto scores  = mm->add_parameter("scores", {migraphx::shape::float_type, {1, 1, 6}});
    auto max_out = mm->add_literal(
        migraphx::literal{{migraphx::shape::int64_type, {1}}, std::vector<std::int64_t>{4}});
    auto iou   = mm->add_literal(migraphx::literal{scalar_s, std::vector<float>{0.5f}});
    auto score = mm->add_literal(migraphx::literal{scalar_s, std::vector<float>{0.0f}});
    auto nms =
        mm->add_instruction(migraphx::make_op("nonmaxsuppression", {{"center_point_box", true}}),
                            boxes,
                            scores,
                            max_out,
                            iou,
                            score);
    mm->add_return({mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nms),
                    mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nms)});
    p.compile(migraphx::make_target("gpu"), recipe_options());
    EXPECT(has_kernel(p, "nms_compact_kernel"));

    auto q = reload(p);
    q.recompile(migraphx::make_target("gpu"));
    EXPECT(has_kernel(q, "nms_compact_kernel"));
    expect_nms_result(q);
}

TEST_CASE(retarget_kernel_with_lowering_fill)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape scalar_s{migraphx::shape::float_type, {1}};
    auto boxes   = mm->add_parameter("boxes", {migraphx::shape::float_type, {1, 6, 4}});
    auto scores  = mm->add_parameter("scores", {migraphx::shape::float_type, {1, 1, 6}});
    auto max_out = mm->add_literal(
        migraphx::literal{{migraphx::shape::int64_type, {1}}, std::vector<std::int64_t>{4}});
    auto iou   = mm->add_literal(migraphx::literal{scalar_s, std::vector<float>{0.5f}});
    auto score = mm->add_literal(migraphx::literal{scalar_s, std::vector<float>{0.0f}});
    auto nms =
        mm->add_instruction(migraphx::make_op("nonmaxsuppression", {{"center_point_box", true}}),
                            boxes,
                            scores,
                            max_out,
                            iou,
                            score);
    mm->add_return({mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nms),
                    mm->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nms)});
    p.compile(cross_target("gfx1151"), recipe_options());

    p.recompile(cross_target("gfx1100"));
    EXPECT(compiled_arch(p) == "gfx1100");
    EXPECT(has_kernel(p, "nms_compact_kernel"));

    // Also to an older generation, where the wavefront size is 64
    p.recompile(cross_target("gfx942"));
    EXPECT(compiled_arch(p) == "gfx942");
    EXPECT(has_kernel(p, "nms_compact_kernel"));
}

// The compiler of scatter copies the data into the output before the kernel, so the kernel does
// not take the data as an argument
TEST_CASE(recompile_scatter)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape data_s{migraphx::shape::float_type, {4, 4}};
    migraphx::shape updates_s{migraphx::shape::float_type, {2, 4}};
    auto data    = mm->add_parameter("data", data_s);
    auto indices = mm->add_literal(
        migraphx::literal{{migraphx::shape::int64_type, {2, 1}}, std::vector<std::int64_t>{0, 2}});
    auto updates = mm->add_parameter("updates", updates_s);
    mm->add_return(
        {mm->add_instruction(migraphx::make_op("scatternd_none"), data, indices, updates)});
    auto ref = p;
    p.compile(migraphx::make_target("gpu"), recipe_options());

    // The recipe finds the data through the copy
    auto kernels = kernel_instructions(p);
    EXPECT(std::any_of(kernels.begin(), kernels.end(), [](auto ins) {
        auto inputs = migraphx::gpu::recipe_inputs(ins);
        return inputs.has_value() and inputs->size() == 4 and ins->inputs().size() == 3;
    }));
    p.recompile(migraphx::make_target("gpu"));
    EXPECT(all_have_recipes(p));
    expect_same_as_ref(p,
                       ref,
                       {{"data", migraphx::generate_argument(data_s, 0)},
                        {"updates", migraphx::generate_argument(updates_s, 1)}});
}

// The concat is eliminated, so the reductions write into parts of its buffer and nothing uses
// them
TEST_CASE(recompile_keeps_unused_writers)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x = mm->add_parameter("x", s);
    auto y = mm->add_parameter("y", s);
    auto a = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {1}}}), x);
    auto b = mm->add_instruction(migraphx::make_op("reduce_max", {{"axes", {1}}}), y);
    auto c = mm->add_instruction(migraphx::make_op("concat", {{"axis", 1}}), a, b);
    mm->add_return({mm->add_instruction(migraphx::make_op("softmax", {{"axis", 1}}), c)});
    auto ref = p;
    p.compile(migraphx::make_target("gpu"), recipe_options());

    auto unused = count_unused(p);
    EXPECT(unused > 0);
    auto kernels = get_kernels(p).size();
    p.recompile(migraphx::make_target("gpu"));
    EXPECT(count_unused(p) == unused);
    EXPECT(get_kernels(p).size() == kernels);
    expect_same_as_ref(p, ref, make_params());
}

TEST_CASE(recompilable_mxr_with_external_weights)
{
    migraphx::tmp_dir td{"gpu-recompile-external-weights"};
    auto filename = (td.path / "model.mxr").string();
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x    = mm->add_parameter("x", s);
    auto a    = mm->add_literal(migraphx::generate_literal(s, 1));
    auto b    = mm->add_literal(migraphx::generate_literal(s, 2));
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, a);
    auto mul  = mm->add_instruction(migraphx::make_op("mul"), add, b);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), mul);
    auto sum  = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), relu);
    mm->add_return({relu, sum});
    auto ref = p;
    p.compile(migraphx::make_target("gpu"), recipe_options());

    migraphx::file_options options;
    options.external_weights_threshold = 1;
    migraphx::save(p, filename, options);
    auto refs = saved_literal_refs(filename);
    EXPECT(not refs.empty());
    EXPECT(migraphx::is_weights_generation(td.path / "model.mxr.data",
                                           td.path / refs.front().file_path));
    EXPECT(migraphx::fs::exists(td.path / refs.front().file_path));
    EXPECT(std::all_of(refs.begin(), refs.end(), [&](const auto& ext) {
        return ext.offset % migraphx::external_data_alignment == 0 and
               ext.file_path == refs.front().file_path;
    }));

    // The recipes survive next to the external weights, and the program recompiles from them
    auto q = migraphx::load(filename, {.finalize = false});
    EXPECT(q.is_compiled());
    EXPECT(all_have_recipes(q));
    EXPECT(compiled_arch(q) == compiled_arch(p));
    q.recompile(migraphx::make_target("gpu"));
    EXPECT(all_have_recipes(q));
    expect_same_as_ref(q, ref, {{"x", migraphx::generate_argument(s, 0)}});
}

TEST_CASE(recompile_shares_external_weights)
{
    migraphx::tmp_dir td{"gpu-recompile-external-weights"};
    auto filename = (td.path / "model.mxr").string();
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x    = mm->add_parameter("x", s);
    auto a    = mm->add_literal(migraphx::generate_literal(s, 1));
    auto b    = mm->add_literal(migraphx::generate_literal(s, 2));
    auto add  = mm->add_instruction(migraphx::make_op("add"), x, a);
    auto mul  = mm->add_instruction(migraphx::make_op("mul"), add, b);
    auto relu = mm->add_instruction(migraphx::make_op("relu"), mul);
    auto sum  = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), relu);
    mm->add_return({relu, sum});
    auto ref = p;
    p.compile(migraphx::make_target("gpu"), recipe_options());

    migraphx::file_options options;
    options.external_weights_threshold = 1;
    migraphx::save(p, filename, options);
    auto original_refs = saved_literal_refs(filename);
    EXPECT(not original_refs.empty());
    auto weights_file  = td.path / original_refs.front().file_path;
    auto weights_bytes = migraphx::read_buffer(weights_file);

    auto q = migraphx::load(filename, {.finalize = false});
    q.recompile(migraphx::make_target("gpu"));
    // The copy recompile works on is gone, so the recompiled program itself maps the weights
    EXPECT(migraphx::mapped_file::is_mapped(weights_file));

    auto recompiled = (td.path / "recompiled.mxr").string();
    migraphx::file_options reuse;
    reuse.reuse_external_data = true;
    migraphx::save(q, recompiled, reuse);
    EXPECT(not migraphx::fs::exists(recompiled + ".data"));
    EXPECT(migraphx::to_value(saved_literal_refs(recompiled)) == migraphx::to_value(original_refs));
    EXPECT(migraphx::read_buffer(weights_file) == weights_bytes);

    auto r = migraphx::load(recompiled);
    expect_same_as_ref(r, ref, {{"x", migraphx::generate_argument(s, 0)}});
}

TEST_CASE(retarget_shares_external_weights)
{
    migraphx::tmp_dir td{"gpu-recompile-external-weights"};
    auto filename = (td.path / "model.mxr").string();
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {4, 256}};
    auto x   = mm->add_parameter("x", s);
    auto a   = mm->add_literal(migraphx::generate_literal(s, 1));
    auto add = mm->add_instruction(migraphx::make_op("add"), x, a);
    mm->add_return({mm->add_instruction(migraphx::make_op("relu"), add)});
    p.compile(cross_target("gfx1100"), recipe_options());

    migraphx::file_options options;
    options.external_weights_threshold = 1;
    migraphx::save(p, filename, options);
    auto original_refs = saved_literal_refs(filename);
    EXPECT(not original_refs.empty());
    auto weights_file  = td.path / original_refs.front().file_path;
    auto weights_bytes = migraphx::read_buffer(weights_file);

    // A cross-compiled program is never finalized, so its weights are only ever mapped
    auto q = migraphx::load(filename, {.finalize = false});
    q.recompile(cross_target("gfx1201"));
    EXPECT(compiled_arch(q) == "gfx1201");

    auto recompiled = (td.path / "recompiled.mxr").string();
    migraphx::file_options reuse;
    reuse.reuse_external_data = true;
    migraphx::save(q, recompiled, reuse);
    EXPECT(not migraphx::fs::exists(recompiled + ".data"));
    EXPECT(migraphx::to_value(saved_literal_refs(recompiled)) == migraphx::to_value(original_refs));
    EXPECT(migraphx::read_buffer(weights_file) == weights_bytes);
    EXPECT(compiled_arch(migraphx::load(recompiled, {.finalize = false})) == "gfx1201");
}

// gpu::lrn is a MIOpen call with no recipe; a recompilable program rewrites lrn into ops that
// do have one, same as MIGRAPHX_REWRITE_LRN=1 (target.cpp's required_pipeline).
TEST_CASE(recompilable_rewrites_lrn)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape s{migraphx::shape::float_type, {1, 8, 4, 4}};
    auto x = mm->add_parameter("x", s);
    mm->add_return({mm->add_instruction(
        migraphx::make_op("lrn", {{"alpha", 0.0001}, {"beta", 0.75}, {"bias", 1.0}, {"size", 5}}),
        x)});
    auto ref = p;
    p.compile(migraphx::make_target("gpu"), recipe_options());

    EXPECT(not has_out_of_scope_kernel(p));
    EXPECT(all_have_recipes(p));
    expect_same_as_ref(p, ref, {{"x", migraphx::generate_argument(s, 0)}});
}

// dot and convolution lower to rocBLAS/hipBLASLt/MIOpen calls with no recipe unless forced onto
// MLIR; a recompilable program forces them on (target.cpp's force_mlir_ops_for_recompile), so
// every kernel is one recompile can regenerate for another device.
TEST_CASE(recompilable_avoids_out_of_scope_kernels)
{
    // Without MLIR, dot and convolution stay rocBLAS/hipBLASLt/MIOpen calls with no recipe
    if(not migraphx::gpu::mlir_enabled())
        return;
    migraphx::program p;
    auto* mm = p.get_main_module();
    // K (the shared 2048 dim) past 1535 makes is_mlir_dot's fast-mode heuristic skip MLIR by
    // default (fuse_mlir.cpp); forcing mode to "all" for a recompilable program bypasses that.
    migraphx::shape a_s{migraphx::shape::float_type, {4, 2048}};
    migraphx::shape b_s{migraphx::shape::float_type, {2048, 256}};
    auto a   = mm->add_parameter("a", a_s);
    auto b   = mm->add_parameter("b", b_s);
    auto dot = mm->add_instruction(migraphx::make_op("dot"), a, b);

    migraphx::shape img_s{migraphx::shape::float_type, {1, 3, 8, 8}};
    migraphx::shape w_s{migraphx::shape::float_type, {4, 3, 3, 3}};
    auto img  = mm->add_parameter("img", img_s);
    auto w    = mm->add_literal(migraphx::generate_literal(w_s, 1));
    auto conv = mm->add_instruction(migraphx::make_op("convolution"), img, w);
    mm->add_return({dot, mm->add_instruction(migraphx::make_op("flatten"), conv)});
    // Cross-compile for a non-Navi device with MIOpen/rocBLAS/hipBLASLt all available, so the
    // forcing in target.cpp, not a build config or gfx11/12 default, is what is under test.
    // channels_first keeps the convolution out of is_mlir_conv's "always use mlir for NHWC"
    // shortcut, so its square, 3-divisible 3x3 kernel exercises the same fast-mode profitability
    // check (false by default) that the forcing bypasses.
    auto options                                  = recipe_options();
    options.backend_options["convolution_layout"] = "channels_first";
    p.compile(cross_target("gfx942"), options);

    EXPECT(not has_out_of_scope_kernel(p));
    EXPECT(all_have_recipes(p));
}

// convolution_backwards (ONNX ConvTranspose) uses MIOpen when it is built, except on gfx12
// (fuse_mlir.cpp), so a recompilable program has to force it onto MLIR too. Eager compilation
// skips rewrite_convolution, which would otherwise decompose it into forward convolutions that
// are already forced onto MLIR, so it is what reaches fuse_mlir as convolution_backwards.
TEST_CASE(recompilable_avoids_out_of_scope_convolution_backwards)
{
    // Without MLIR, convolution_backwards stays a MIOpen call with no recipe
    if(not migraphx::gpu::mlir_enabled())
        return;
    migraphx::program p;
    auto* mm = p.get_main_module();
    migraphx::shape x_s{migraphx::shape::float_type, {1, 3, 8, 8}};
    // The weights are {input channels, output channels, kh, kw}
    migraphx::shape w_s{migraphx::shape::float_type, {3, 4, 3, 3}};
    auto x = mm->add_parameter("x", x_s);
    auto w = mm->add_literal(migraphx::generate_literal(w_s, 1));
    mm->add_return({mm->add_instruction(migraphx::make_op("convolution_backwards"), x, w)});
    // A non-gfx12 device, where convolution_backwards defaults to MIOpen instead of MLIR
    auto options         = recipe_options();
    options.compile_mode = migraphx::compile_modes::eager;
    p.compile(cross_target("gfx942"), options);

    EXPECT(not has_out_of_scope_kernel(p));
    EXPECT(all_have_recipes(p));
}

// A rejected op stays a library call even though recompilable forces it onto MLIR, so the
// compile must refuse it. Cross-compiled for gfx942, since gfx11 and gfx12 use MLIR regardless.
// With no library call (library not built, or the env var requests the op), it just compiles.
TEST_CASE(recompilable_refuses_external_dot)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto a   = mm->add_parameter("a", {migraphx::shape::float_type, {4, 2048}});
    auto b   = mm->add_parameter("b", {migraphx::shape::float_type, {2048, 256}});
    mm->add_return({mm->add_instruction(migraphx::make_op("dot"), a, b)});
    auto options = recipe_options();
    options.backend_options["mlir_use_specific_ops"] =
        migraphx::to_value(std::vector<std::string>{"!dot"});

    std::string error;
    try
    {
        p.compile(cross_target("gfx942"), options);
    }
    catch(const migraphx::exception& e)
    {
        error = e.what();
    }
    if(error.empty())
    {
        EXPECT(not has_out_of_scope_kernel(p));
        return;
    }
    EXPECT(migraphx::contains(error, "cannot use external libraries"));
    EXPECT(migraphx::contains(error, "(rocBLAS)") or migraphx::contains(error, "(hipBLASLt)"));
}

// Same as the dot, for a MIOpen convolution
TEST_CASE(recompilable_refuses_external_convolution)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto img = mm->add_parameter("img", {migraphx::shape::float_type, {1, 3, 8, 8}});
    auto w =
        mm->add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4, 3, 3, 3}}, 1));
    mm->add_return({mm->add_instruction(migraphx::make_op("convolution"), img, w)});
    auto options                                  = recipe_options();
    options.backend_options["convolution_layout"] = "channels_first";
    options.backend_options["mlir_use_specific_ops"] =
        migraphx::to_value(std::vector<std::string>{"!convolution"});

    std::string error;
    try
    {
        p.compile(cross_target("gfx942"), options);
    }
    catch(const migraphx::exception& e)
    {
        error = e.what();
    }
    if(error.empty())
    {
        EXPECT(not has_out_of_scope_kernel(p));
        return;
    }
    EXPECT(migraphx::contains(error, "cannot use external libraries"));
    EXPECT(migraphx::contains(error, "(MIOpen)"));
}

TEST_CASE(check_external_libraries_refuses_ck)
{
    migraphx::module m;
    migraphx::shape s{migraphx::shape::float_type, {1, 4, 4}};
    auto a   = m.add_parameter("a", s);
    auto b   = m.add_parameter("b", s);
    auto out = m.add_parameter("output", s);
    auto ck  = m.add_instruction(
        migraphx::make_op("gpu::precompile_op",
                          {{"op", migraphx::to_value(migraphx::make_op("gpu::ck_gemm"))}}),
        {a, b, out},
        {});
    m.add_return({ck});

    EXPECT(not migraphx::gpu::external_library(a).has_value());
    EXPECT(migraphx::gpu::external_library(ck) == std::string{"CK"});
    EXPECT(test::throws<migraphx::exception>(
        [&] { migraphx::gpu::check_external_libraries{}.apply(m); },
        "gpu::precompile_op[gpu::ck_gemm] (CK)"));
}

TEST_CASE(check_external_libraries_accepts_generated_kernels)
{
    migraphx::module m;
    migraphx::shape s{migraphx::shape::float_type, {4, 4}};
    auto x   = m.add_parameter("x", s);
    auto out = m.add_parameter("output", s);
    auto pre = m.add_instruction(
        migraphx::make_op("gpu::precompile_op",
                          {{"op", migraphx::to_value(migraphx::make_op("relu"))}}),
        {x, out},
        {});
    m.add_return({pre});

    EXPECT(not migraphx::gpu::external_library(pre).has_value());
    migraphx::gpu::check_external_libraries{}.apply(m);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
