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

#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/dim_like.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/op/pooling.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/split_sym_dim.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/value.hpp>
#include <test.hpp>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace {

using dd = migraphx::shape::dynamic_dimension;
using se = migraphx::sym::expr;
using migraphx::sym::lit;
using migraphx::sym::var;

struct clone_spec
{
    std::size_t min;
    std::size_t max;
};

void run_pass(migraphx::program& p, std::size_t max_clones = migraphx::split_sym_dim{}.max_clones)
{
    migraphx::run_passes(p,
                         {migraphx::split_sym_dim{max_clones}, migraphx::dead_code_elimination{}});
}

bool matches_expected(migraphx::program& actual, migraphx::program expected)
{
    return actual.sort() == expected.sort();
}

migraphx::program make_concat_past_present_program(const dd& sequence,
                                                   const migraphx::shape& cache_shape)
{
    migraphx::program p;
    auto& m      = *p.get_main_module();
    auto present = m.add_parameter("present",
                                   migraphx::shape{migraphx::shape::float_type,
                                                   {dd{lit(1)}, dd{lit(2)}, sequence, dd{lit(4)}}});
    auto seqlens = m.add_parameter("seqlens", {migraphx::shape::int32_type, {1}});
    auto past    = m.add_parameter("past", cache_shape);
    auto output  = m.add_instruction(
        migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), present, seqlens, past);
    m.add_return({output});
    return p;
}

migraphx::instruction_ref add_expected_clone_extent(migraphx::module& m,
                                                    const se& expression,
                                                    const se& root,
                                                    const clone_spec& clone,
                                                    migraphx::instruction_ref input)
{
    if(clone.min != clone.max)
        return m.add_instruction(
            migraphx::make_op("eval_expr_from_shape",
                              {{"expressions", migraphx::to_value(std::vector<se>{expression})}}),
            input);
    auto value = expression.eval_uint({{migraphx::sym::as_symbol(root), clone.min}});
    return m.add_literal(
        migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {int64_t(value)}});
}

migraphx::instruction_ref add_mask(migraphx::module& m,
                                   migraphx::instruction_ref input,
                                   migraphx::instruction_ref indices,
                                   migraphx::instruction_ref extent,
                                   migraphx::instruction_ref fill,
                                   int64_t axis)
{
    const auto& lens = input->get_shape().lens();
    auto index       = m.add_instruction(
        migraphx::make_op("broadcast", {{"axis", axis}, {"out_lens", lens}}), indices);
    auto limit =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}), extent);
    auto less      = m.add_instruction(migraphx::make_op("less"), index, limit);
    auto condition = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), less);
    auto fill_value =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}), fill);
    return m.add_instruction(migraphx::make_op("where"), condition, input, fill_value);
}

// The normalization of negative indices that the scatternd rewrite emits: they count back from the
// end of the runtime extents of the unpadded data.
migraphx::instruction_ref add_expected_index_normalization(
    migraphx::module& m,
    migraphx::instruction_ref indices,
    const std::vector<se>& extent_expressions,
    const se& root,
    const clone_spec& clone,
    std::optional<migraphx::instruction_ref> existing_extent = std::nullopt)
{
    // Constant indices with fixed extents are folded by the rewrite; these tests only use
    // non-negative ones, which the folding leaves unchanged.
    if(clone.min == clone.max and indices->can_eval())
        return indices;
    auto lens = indices->get_shape().lens();
    migraphx::instruction_ref extent;
    if(existing_extent.has_value())
    {
        extent = *existing_extent;
    }
    else if(clone.min == clone.max)
    {
        std::vector<int64_t> values;
        std::transform(extent_expressions.begin(),
                       extent_expressions.end(),
                       std::back_inserter(values),
                       [&](const auto& expression) {
                           return int64_t(
                               expression.eval_uint({{migraphx::sym::as_symbol(root), clone.min}}));
                       });
        extent = m.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {values.size()}}, values});
    }
    else
    {
        extent = m.add_instruction(
            migraphx::make_op("eval_expr_from_shape",
                              {{"expressions", migraphx::to_value(extent_expressions)}}),
            m.get_parameters());
    }
    extent = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}), extent);
    auto zero = m.add_literal(
        migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
    zero = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", lens}}), zero);
    auto negative = m.add_instruction(migraphx::make_op("less"), indices, zero);
    auto wrapped  = m.add_instruction(migraphx::make_op("add"), indices, extent);
    return m.add_instruction(migraphx::make_op("where"), negative, wrapped, indices);
}

migraphx::instruction_ref
add_expected_scatternd(migraphx::module& m,
                       migraphx::instruction_ref data,
                       migraphx::instruction_ref indices,
                       migraphx::instruction_ref updates,
                       const std::vector<se>& data_extents,
                       const se& extent_expression,
                       const se& root,
                       const clone_spec& clone,
                       std::optional<migraphx::instruction_ref> existing_extent = std::nullopt)
{
    const auto& index_shape = indices->get_shape();
    auto index_lens         = index_shape.dynamic() ? index_shape.max_lens() : index_shape.lens();
    auto index_depth        = index_lens.back();
    index_lens.pop_back();

    std::vector<int64_t> positions_data(index_lens.front());
    std::iota(positions_data.begin(), positions_data.end(), 0);
    auto positions = m.add_literal(migraphx::literal{
        migraphx::shape{migraphx::shape::int64_type, {index_lens.front()}}, positions_data});
    positions      = m.add_instruction(
        migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", index_lens}}), positions);

    migraphx::instruction_ref extent;
    if(existing_extent.has_value())
    {
        extent = *existing_extent;
    }
    else if(clone.min == clone.max)
    {
        auto value = extent_expression.eval_uint({{migraphx::sym::as_symbol(root), clone.min}});
        extent     = m.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {int64_t(value)}});
    }
    else
    {
        extent = m.add_instruction(
            migraphx::make_op(
                "eval_expr_from_shape",
                {{"expressions", migraphx::to_value(std::vector<se>{extent_expression})}}),
            m.get_parameters());
    }
    if(index_depth > 0)
    {
        std::optional<migraphx::instruction_ref> normalization_extent;
        if(data_extents == std::vector<se>{extent_expression})
            normalization_extent = extent;
        indices = add_expected_index_normalization(
            m, indices, data_extents, root, clone, normalization_extent);
    }
    extent =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", index_lens}}), extent);
    auto valid = m.add_instruction(migraphx::make_op("less"), positions, extent);

    auto effective_index_depth = index_depth;
    if(index_depth == 0)
    {
        if(data->get_shape().scalar())
            data = m.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1}}}), data);
        else
            data = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), data);
        effective_index_depth = 1;
    }

    auto data_lens = data->get_shape().lens();
    std::vector<int64_t> pads(data_lens.size() * 2, 0);
    std::fill(pads.begin() + data_lens.size(),
              pads.begin() + data_lens.size() + effective_index_depth,
              int64_t{1});
    auto padded_data = m.add_instruction(migraphx::make_op("pad", {{"pads", pads}}), data);

    auto rewritten_index_lens = index_lens;
    rewritten_index_lens.push_back(effective_index_depth);
    auto condition =
        m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {index_lens.size()}}}), valid);
    condition = m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", rewritten_index_lens}}), condition);

    std::vector<int64_t> data_prefix_lens(data_lens.begin(),
                                          data_lens.begin() + effective_index_depth);
    auto sink = m.add_literal(migraphx::literal{
        migraphx::shape{migraphx::shape::int64_type, {effective_index_depth}}, data_prefix_lens});
    sink      = m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", rewritten_index_lens}}), sink);

    if(index_depth == 0)
    {
        std::vector<int64_t> zeros(effective_index_depth, 0);
        indices = m.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {effective_index_depth}}, zeros});
        indices = m.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", rewritten_index_lens}}), indices);
    }
    indices = m.add_instruction(migraphx::make_op("where"), condition, indices, sink);

    auto scattered =
        m.add_instruction(migraphx::make_op("scatternd_none"), padded_data, indices, updates);
    std::vector<int64_t> axes(effective_index_depth);
    std::iota(axes.begin(), axes.end(), int64_t{0});
    std::vector<int64_t> starts(effective_index_depth, 0);
    auto result = m.add_instruction(
        migraphx::make_op("slice",
                          {{"axes", axes}, {"starts", starts}, {"ends", data_prefix_lens}}),
        scattered);
    if(index_depth == 0)
        result = m.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), result);
    return m.add_instruction(migraphx::make_op("contiguous"), result);
}

template <class Spec, class F>
std::vector<migraphx::module_ref>
add_clones(migraphx::program& p, std::size_t block, const std::vector<Spec>& specs, F f)
{
    std::vector<migraphx::module_ref> modules;
    for(std::size_t i = 0; i < specs.size(); ++i)
    {
        auto* sm = p.create_module("main:split_sym_dim_" + std::to_string(block) + "_" +
                                   std::to_string(i));
        f(*sm, specs.at(i));
        // Fixed parameters stay symbolic if shape evaluations need them or output layouts change.
        if(migraphx::none_of(*sm,
                             [](const auto& ins) { return ins.name() == "eval_expr_from_shape"; }))
        {
            auto static_clone = *sm;
            for(auto parameter : static_clone.get_parameters())
            {
                const auto& s = parameter->get_shape();
                if(s.symbolic() and s.is_fixed() and
                   migraphx::all_of(s.dyn_strides(), [](const auto& stride) {
                       return migraphx::sym::fixed_value(stride).has_value();
                   }))
                    migraphx::instruction::replace(
                        parameter, parameter->get_operator(), s.to_static(), {});
            }
            if(static_clone.get_output_shapes() == sm->get_output_shapes())
                *sm = std::move(static_clone);
        }
        modules.push_back(sm);
    }
    return modules;
}

migraphx::instruction_ref
add_residual_diamonds(migraphx::module& m, migraphx::instruction_ref input, std::size_t count)
{
    auto diamonds = migraphx::range(count);
    return std::accumulate(diamonds.begin(), diamonds.end(), input, [&](auto current, auto) {
        auto branch = m.add_instruction(migraphx::make_op("relu"), current);
        return m.add_instruction(migraphx::make_op("add"), current, branch);
    });
}

} // namespace

TEST_CASE(split_sym_dim_skips_unbounded_root)
{
    auto n = var("n", {0, std::numeric_limits<int64_t>::max()});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto y = m.add_instruction(migraphx::make_op("relu"), x);
    m.add_return({y});
    auto expected = p;

    run_pass(p);

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_supports_zero_length_root)
{
    auto n = var("n", {0, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto input =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}}});
    auto output = m.add_instruction(migraphx::make_op("softmax", {{"axis", 1}}), input);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{0, 1}, {2, 4}};
    auto modules        = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n     = var("n", {clone.min, clone.max});
        auto clone_input = sm.add_parameter(
            "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{clone_n}}});
        auto padded =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto masked = padded;
        if(clone.max != 0)
        {
            auto negative_infinity =
                sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}},
                                                 {-std::numeric_limits<float>::infinity()}});
            std::vector<int64_t> indices_data(clone.max);
            std::iota(indices_data.begin(), indices_data.end(), 0);
            auto indices = sm.add_literal(migraphx::literal{
                migraphx::shape{migraphx::shape::int64_type, {clone.max}}, indices_data});
            auto extent  = add_expected_clone_extent(sm, n, n, clone, clone_input);
            masked       = add_mask(sm, padded, indices, extent, negative_infinity, 1);
        }
        auto clone_output = sm.add_instruction(migraphx::make_op("softmax", {{"axis", 1}}), masked);
        sm.add_return({clone_output});
    });
    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}}});
    auto target_n = var("split_sym_dim_n_target", {0, 4}, {1, 4});
    auto select   = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{lit(1)}, dd{n}}, {target_n, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_covers_full_interval)
{
    auto n = var("n", {1, 8}, {2, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto y = m.add_instruction(migraphx::make_op("relu"), x);
    m.add_return({y});
    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}, {5, 8}};
    auto modules        = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        auto pad    = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto output = sm.add_instruction(migraphx::make_op("relu"), pad);
        sm.add_return({output});
    });
    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_roialign)
{
    auto r = var("r", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter("x", {migraphx::shape::float_type, {1, 1, 2, 2}});
    auto rois =
        m.add_parameter("rois", migraphx::shape{migraphx::shape::float_type, {dd{r}, dd{lit(4)}}});
    auto batch_ind =
        m.add_parameter("batch_ind", migraphx::shape{migraphx::shape::int64_type, {dd{r}}});
    auto output = m.add_instruction(migraphx::make_op("roialign"), x, rois, batch_ind);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_r    = var("r", {clone.min, clone.max});
        auto clone_x    = sm.add_parameter("x", {migraphx::shape::float_type, {1, 1, 2, 2}});
        auto clone_rois = sm.add_parameter(
            "rois", migraphx::shape{migraphx::shape::float_type, {dd{clone_r}, dd{lit(4)}}});
        auto clone_batch_ind = sm.add_parameter(
            "batch_ind", migraphx::shape{migraphx::shape::int64_type, {dd{clone_r}}});
        auto padded_rois =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_rois);
        auto padded_batch_ind =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_batch_ind);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("roialign"), clone_x, padded_rois, padded_batch_ind);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x = expected_main.add_parameter("x", {migraphx::shape::float_type, {1, 1, 2, 2}});
    auto expected_rois = expected_main.add_parameter(
        "rois", migraphx::shape{migraphx::shape::float_type, {dd{r}, dd{lit(4)}}});
    auto expected_batch_ind = expected_main.add_parameter(
        "batch_ind", migraphx::shape{migraphx::shape::int64_type, {dd{r}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{r}, dd{lit(1)}, dd{lit(1)}, dd{lit(1)}},
                                                {lit(1), lit(1), lit(1), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_batch_ind, expected_rois, expected_x},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_preserves_roialign_with_dynamic_feature_map)
{
    auto n = var("n", {1, 2});
    auto r = var("r", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter(
        "x",
        migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(1)}, dd{lit(2)}, dd{lit(2)}}});
    auto rois =
        m.add_parameter("rois", migraphx::shape{migraphx::shape::float_type, {dd{r}, dd{lit(4)}}});
    auto batch_ind =
        m.add_parameter("batch_ind", migraphx::shape{migraphx::shape::int64_type, {dd{r}}});
    auto output = m.add_instruction(migraphx::make_op("roialign"), x, rois, batch_ind);
    m.add_return({output});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_supports_one_to_one_axis_transforms)
{
    auto n = var("n", {1, 8}, {2, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(4)}}});
    x = m.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), x);
    x = m.add_instruction(migraphx::make_op("reshape", {{"dims", {0, 0}}}), x);
    x = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
    m.add_return({x});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}, {5, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input = sm.add_parameter(
            "data",
            migraphx::shape{migraphx::shape::float_type,
                            {dd{lit(1)}, dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        auto output = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        output      = sm.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), output);
        output      = sm.add_instruction(migraphx::make_op("reshape", {{"dims", {0, 0}}}), output);
        output =
            sm.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), output);
        sm.add_return({output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(4)}}});
    migraphx::shape output_shape{
        migraphx::shape::float_type, {dd{lit(4)}, dd{n}}, {lit(1), lit(4)}};
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_stepped_unsqueeze_is_noop)
{
    auto n = var("n", {4, 8}, {8});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto input = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto output =
        m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}, {"steps", {2}}}), input);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    auto& expected_main = *expected.get_main_module();
    auto expected_input =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto expected_output = expected_main.add_instruction(
        migraphx::make_op("unsqueeze", {{"axes", {0}}, {"steps", {2}}}), expected_input);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_freezes_one_input_reshape_symbolic_dims)
{
    auto n = var("n", {1, 8}, {2, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto input =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    std::vector<migraphx::dim_like> reshape_dims = {dd{n}, 4, 1};
    auto output                                  = m.add_instruction(
        migraphx::make_op("reshape", {{"dims", migraphx::to_value(reshape_dims)}}), input);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}, {5, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_input =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        auto padded_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("reshape", {{"dims", {clone.max, 4, 1}}}), padded_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{n}, dd{lit(4)}, dd{lit(1)}},
                                                {lit(4), lit(1), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_freezes_non_unit_one_input_reshape_symbolic_dims)
{
    auto n = var("n", {1, 8}, {2, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto input =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    std::vector<migraphx::dim_like> reshape_dims = {dd{n}, 2, 2};
    auto output                                  = m.add_instruction(
        migraphx::make_op("reshape", {{"dims", migraphx::to_value(reshape_dims)}}), input);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}, {5, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_input =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        auto padded_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("reshape", {{"dims", {clone.max, 2, 2}}}), padded_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{n}, dd{lit(2)}, dd{lit(2)}},
                                                {lit(4), lit(2), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_splits_at_nonparallel_symbolic_reshape)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto target = m.add_parameter(
        "target", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{n}}});
    auto reshape = m.add_instruction(migraphx::make_op("reshape"), data, target);
    auto output  = m.add_instruction(migraphx::make_op("relu"), reshape);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto input   = sm.add_parameter(
            "#split_sym_dim_input_0_0",
            migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{clone_n}}});
        sm.add_parameter("data",
                         migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}});
        auto padded = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto result = sm.add_instruction(migraphx::make_op("relu"), padded);
        sm.add_return({result});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto expected_target = expected_main.add_parameter(
        "target", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{n}}});
    auto expected_reshape =
        expected_main.add_instruction(migraphx::make_op("reshape"), expected_data, expected_target);
    auto target_n = var("split_sym_dim_n_target", {1, 4}, {1, 2, 4});
    auto select   = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{lit(4)}, dd{n}}, {target_n, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_reshape, expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_symbolic_multibroadcast)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}});
    auto bias  = m.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {3}});
    auto bcast = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}, dd{lit(3)}})}}),
        std::vector<migraphx::instruction_ref>{bias, data});
    auto output = m.add_instruction(migraphx::make_op("add"), data, bcast);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_bias =
            sm.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {3}});
        auto clone_data =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(3)}}});
        auto clone_bcast = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max, 3}}}), clone_bias);
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_output = sm.add_instruction(migraphx::make_op("add"), padded_data, clone_bcast);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}});
    auto expected_bias =
        expected_main.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {3}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(3), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_bias, expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_symbolic_multibroadcast_with_multiple_shape_inputs)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}});
    auto shape_input =
        m.add_parameter("shape_input", migraphx::shape{migraphx::shape::float_type, {1, 3}});
    auto bias  = m.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {3}});
    auto bcast = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}, dd{lit(3)}})}}),
        std::vector<migraphx::instruction_ref>{bias, data, shape_input});
    auto output = m.add_instruction(migraphx::make_op("add"), data, bcast);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_bias =
            sm.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {3}});
        auto clone_data =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(3)}}});
        auto clone_bcast = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max, 3}}}), clone_bias);
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_output = sm.add_instruction(migraphx::make_op("add"), padded_data, clone_bcast);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}});
    expected_main.add_parameter("shape_input",
                                migraphx::shape{migraphx::shape::float_type, {1, 3}});
    auto expected_bias =
        expected_main.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {3}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(3)}}, {lit(3), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_bias, expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_absorbs_fixed_symbolic_multibroadcast)
{
    auto fixed_batch = var("fixed_batch", {1, 1});
    auto sequence    = var("sequence", {1, 4}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{sequence}, dd{lit(4)}}});
    auto weights = m.add_parameter("weights", migraphx::shape{migraphx::shape::float_type, {4, 4}});
    auto target  = m.add_parameter(
        "target",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{lit(4)}, dd{lit(4)}}});
    auto broadcast = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims",
              migraphx::to_value(std::vector<dd>{dd{fixed_batch}, dd{lit(4)}, dd{lit(4)}})}}),
        std::vector<migraphx::instruction_ref>{weights, target});
    auto output = m.add_instruction(migraphx::make_op("dot"), data, broadcast);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_batch    = var("fixed_batch", {1, 1});
        auto clone_sequence = var("sequence", {clone.min, clone.max});
        auto clone_data =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{clone_batch}, dd{clone_sequence}, dd{lit(4)}}});
        auto clone_weights =
            sm.add_parameter("weights", migraphx::shape{migraphx::shape::float_type, {4, 4}});
        auto clone_broadcast = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 4, 4}}}), clone_weights);
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto padded_broadcast =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_broadcast);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("dot"), padded_data, padded_broadcast);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{sequence}, dd{lit(4)}}});
    auto expected_weights = expected_main.add_parameter(
        "weights", migraphx::shape{migraphx::shape::float_type, {4, 4}});
    expected_main.add_parameter(
        "target",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{lit(4)}, dd{lit(4)}}});
    auto target_sequence = var("split_sym_dim_sequence_target", {1, 4}, {1, 2, 4});
    auto select          = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{sequence}, dd{lit(4)}},
                                                {target_sequence * 4, lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_weights},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_symbolic_broadcast)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}});
    auto bias  = m.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {3}});
    auto bcast = m.add_instruction(
        migraphx::make_op(
            "broadcast",
            {{"axis", 1},
             {"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}, dd{lit(3)}, dd{lit(4)}})}}),
        bias,
        data);
    auto output = m.add_instruction(migraphx::make_op("add"), data, bcast);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_bias =
            sm.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {3}});
        auto clone_data = sm.add_parameter(
            "data",
            migraphx::shape{migraphx::shape::float_type,
                            {dd{var("n", {clone.min, clone.max})}, dd{lit(3)}, dd{lit(4)}}});
        auto clone_bcast = sm.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {clone.max, 3, 4}}}),
            clone_bias);
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_output = sm.add_instruction(migraphx::make_op("add"), padded_data, clone_bcast);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}});
    auto expected_bias =
        expected_main.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {3}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{n}, dd{lit(3)}, dd{lit(4)}},
                                                {lit(12), lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_bias, expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_symbolic_broadcast_with_dims)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{n}, dd{n}}});
    auto dims =
        m.add_parameter("dims", migraphx::shape{migraphx::shape::int64_type, {std::size_t{4}}});
    auto output = m.add_instruction(
        migraphx::make_op(
            "broadcast_with_dims",
            {{"out_dyn_dims",
              migraphx::to_value(std::vector<dd>{dd{lit(1)}, dd{lit(1)}, dd{n}, dd{n}})}}),
        data,
        dims);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_data = sm.add_parameter("data",
                                           migraphx::shape{migraphx::shape::float_type,
                                                           {dd{lit(1)},
                                                            dd{lit(1)},
                                                            dd{var("n", {clone.min, clone.max})},
                                                            dd{var("n", {clone.min, clone.max})}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, clone.max, clone.max}}}),
            padded_data);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{n}, dd{n}}});
    expected_main.add_parameter("dims",
                                migraphx::shape{migraphx::shape::int64_type, {std::size_t{4}}});
    auto target_n = var("split_sym_dim_n_target", {1, 4}, {1, 2, 4});
    auto select   = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type,
                  {dd{lit(1)}, dd{lit(1)}, dd{n}, dd{n}},
                  {target_n * target_n, target_n * target_n, target_n, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_coalesces_into_symbolic_broadcast_with_dims)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}}});
    auto dims =
        m.add_parameter("dims", migraphx::shape{migraphx::shape::int64_type, {std::size_t{3}}});
    auto relu   = m.add_instruction(migraphx::make_op("relu"), data);
    auto output = m.add_instruction(
        migraphx::make_op(
            "broadcast_with_dims",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{lit(1)}, dd{n}, dd{n}})}}),
        relu,
        dims);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_data =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{var("n", {clone.min, clone.max})}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_relu   = sm.add_instruction(migraphx::make_op("relu"), padded_data);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, clone.max, clone.max}}}),
            clone_relu);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}}});
    expected_main.add_parameter("dims",
                                migraphx::shape{migraphx::shape::int64_type, {std::size_t{3}}});
    migraphx::shape output_shape{
        migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{n}}, {lit(0), lit(0), lit(1)}};
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_symbolic_allocate)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    m.add_parameter("source", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto dims =
        m.add_parameter("dims", migraphx::shape{migraphx::shape::int64_type, {std::size_t{2}}});
    auto output_shape = migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}};
    auto output       = m.add_instruction(
        migraphx::make_op("allocate", {{"shape", migraphx::to_value(output_shape)}}), dims);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        sm.add_parameter(
            "source",
            migraphx::shape{migraphx::shape::float_type, {dd{var("n", {clone.min, clone.max})}}});
        migraphx::shape clone_output_shape{migraphx::shape::float_type, {clone.max, 4}};
        auto clone_output = sm.add_instruction(
            migraphx::make_op("allocate", {{"shape", migraphx::to_value(clone_output_shape)}}));
        sm.add_return({clone_output});
    });

    auto& expected_main  = *expected.get_main_module();
    auto expected_source = expected_main.add_parameter(
        "source", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    expected_main.add_parameter("dims",
                                migraphx::shape{migraphx::shape::int64_type, {std::size_t{2}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_source},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_two_input_symbolic_reshape)
{
    auto batch = var("batch", {1, 1});
    auto n     = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{batch}, dd{n}, dd{lit(16)}}});
    auto target = m.add_parameter(
        "target",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(4)}, dd{lit(4)}}});
    auto reshape = m.add_instruction(migraphx::make_op("reshape"), data, target);
    m.add_return({reshape});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_data = sm.add_parameter(
            "data",
            migraphx::shape{
                migraphx::shape::float_type,
                {dd{var("batch", {1, 1})}, dd{var("n", {clone.min, clone.max})}, dd{lit(16)}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, clone.max, 4, 4}}}), padded_data);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{batch}, dd{n}, dd{lit(16)}}});
    expected_main.add_parameter(
        "target",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}, dd{lit(4)}, dd{lit(4)}}});
    auto target_n = var("split_sym_dim_n_target", {1, 4}, {1, 2, 4});
    auto select   = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{n}, dd{lit(4)}, dd{lit(4)}},
                                                {target_n * 16, lit(16), lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_specializes_two_input_symbolic_reshape_with_unit_axis)
{
    auto batch = var("batch", {1, 1});
    auto n     = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{batch}, dd{n}, dd{lit(4)}}});
    auto target = m.add_parameter(
        "target",
        migraphx::shape{migraphx::shape::float_type, {dd{batch}, dd{lit(1)}, dd{n}, dd{lit(4)}}});
    auto reshape = m.add_instruction(migraphx::make_op("reshape"), data, target);
    m.add_return({reshape});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_data = sm.add_parameter(
            "data",
            migraphx::shape{
                migraphx::shape::float_type,
                {dd{var("batch", {1, 1})}, dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, 1, clone.max, 4}}}), padded_data);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{batch}, dd{n}, dd{lit(4)}}});
    expected_main.add_parameter(
        "target",
        migraphx::shape{migraphx::shape::float_type, {dd{batch}, dd{lit(1)}, dd{n}, dd{lit(4)}}});
    auto target_n = var("split_sym_dim_n_target", {1, 4}, {1, 2, 4});
    auto select   = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{lit(1)}, dd{n}, dd{lit(4)}},
                                                {target_n * 4, target_n * 4, lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_absorbs_fixed_symbolic_reshape)
{
    auto fixed_batch = var("fixed_batch", {1, 1});
    auto sequence    = var("sequence", {1, 4}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{sequence}, dd{lit(4)}}});
    auto weights = m.add_parameter(
        "weights", migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{lit(16)}}});
    auto target = m.add_parameter(
        "target",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{lit(4)}, dd{lit(4)}}});
    auto reshape = m.add_instruction(migraphx::make_op("reshape"), weights, target);
    auto output  = m.add_instruction(migraphx::make_op("dot"), data, reshape);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_batch    = var("fixed_batch", {1, 1});
        auto clone_sequence = var("sequence", {clone.min, clone.max});
        auto clone_data =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{clone_batch}, dd{clone_sequence}, dd{lit(4)}}});
        auto clone_weights =
            sm.add_parameter("weights", migraphx::shape{migraphx::shape::float_type, {1, 16}});
        auto clone_reshape =
            sm.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 4}}}), clone_weights);
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto padded_reshape =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_reshape);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("dot"), padded_data, padded_reshape);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{sequence}, dd{lit(4)}}});
    auto expected_weights = expected_main.add_parameter(
        "weights", migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{lit(16)}}});
    expected_main.add_parameter(
        "target",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{lit(4)}, dd{lit(4)}}});
    auto target_sequence = var("split_sym_dim_sequence_target", {1, 4}, {1, 2, 4});
    auto select          = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{sequence}, dd{lit(4)}},
                                                {target_sequence * 4, lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_weights},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_drops_absorbed_reshape_shape_dependencies)
{
    auto fixed_batch = var("fixed_batch", {1, 1});
    auto sequence    = var("sequence", {1, 4}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{sequence}, dd{lit(4)}}});
    auto weights = m.add_parameter(
        "weights", migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{lit(16)}}});
    auto target_dims = m.add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<se>{fixed_batch, lit(4), lit(4)})}}),
        weights);
    auto target = m.add_instruction(
        migraphx::make_op(
            "allocate",
            {{"shape",
              migraphx::to_value(migraphx::shape{migraphx::shape::float_type,
                                                 {dd{fixed_batch}, dd{lit(4)}, dd{lit(4)}}})}}),
        target_dims);
    auto reshape = m.add_instruction(migraphx::make_op("reshape"), weights, target);
    auto output  = m.add_instruction(migraphx::make_op("dot"), data, reshape);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_batch    = var("fixed_batch", {1, 1});
        auto clone_sequence = var("sequence", {clone.min, clone.max});
        auto clone_data =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{clone_batch}, dd{clone_sequence}, dd{lit(4)}}});
        auto clone_weights =
            sm.add_parameter("weights", migraphx::shape{migraphx::shape::float_type, {1, 16}});
        auto clone_reshape =
            sm.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 4}}}), clone_weights);
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto padded_reshape =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_reshape);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("dot"), padded_data, padded_reshape);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{sequence}, dd{lit(4)}}});
    auto expected_weights = expected_main.add_parameter(
        "weights", migraphx::shape{migraphx::shape::float_type, {dd{fixed_batch}, dd{lit(16)}}});
    auto target_sequence = var("split_sym_dim_sequence_target", {1, 4}, {1, 2, 4});
    auto select          = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{sequence}, dd{lit(4)}},
                                                {target_sequence * 4, lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_weights},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_keeps_padded_reshape_dependency_at_boundary)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{n}}});
    auto target = m.add_parameter(
        "target", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto before  = m.add_instruction(migraphx::make_op("relu"), data);
    auto reshape = m.add_instruction(migraphx::make_op("reshape"), before, target);
    auto output  = m.add_instruction(migraphx::make_op("relu"), reshape);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto before_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n    = var("n", {clone.min, clone.max});
        auto clone_data = sm.add_parameter(
            "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{clone_n}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_output = sm.add_instruction(migraphx::make_op("relu"), padded_data);
        sm.add_return({clone_output});
    });
    auto after_modules  = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        sm.add_parameter("data",
                         migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{clone_n}}});
        auto clone_input = sm.add_parameter(
            "#split_sym_dim_input_1_0",
            migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}});
        auto padded_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output = sm.add_instruction(migraphx::make_op("relu"), padded_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{n}}});
    auto expected_target = expected_main.add_parameter(
        "target", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto target_n      = var("split_sym_dim_n_target", {1, 4}, {1, 2, 4});
    auto select_before = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{lit(4)}, dd{n}}, {target_n, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        before_modules);
    auto before_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), select_before);
    auto expected_reshape =
        expected_main.add_instruction(migraphx::make_op("reshape"), before_output, expected_target);
    auto select_after = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_reshape, expected_data},
        after_modules);
    auto expected_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), select_after);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_retries_affected_connected_edge)
{
    auto n = var("n", {1, 2}, {1, 2});
    auto m = var("m", {1, 2}, {1, 2});
    auto q = var("q", {1, 2}, {1, 2});
    migraphx::program p;
    auto& main = *p.get_main_module();
    auto input = main.add_parameter(
        "input", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto other = main.add_parameter(
        "other", migraphx::shape{migraphx::shape::float_type, {dd{m}, dd{lit(4)}}});
    auto q_source = main.add_parameter(
        "q_source", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{q}}});
    auto before   = main.add_instruction(migraphx::make_op("relu"), input);
    other         = main.add_instruction(migraphx::make_op("relu"), other);
    auto reduced  = main.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), input);
    auto expanded = main.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 1}}}), reduced);
    expanded      = main.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{lit(4)}, dd{q}})}}),
        std::vector<migraphx::instruction_ref>{expanded, q_source});
    auto packed = main.add_instruction(migraphx::make_op("contiguous"), expanded);
    auto output = main.add_instruction(migraphx::make_op("dot"), before, packed);
    main.add_return({output, other});

    run_pass(p, 4);

    migraphx::program expected;
    struct connected_clone_spec
    {
        std::size_t n;
        std::size_t q;
    };
    std::vector<connected_clone_spec> connected_clones = {{1, 1}, {2, 1}, {1, 2}, {2, 2}};
    auto connected_modules =
        add_clones(expected, 0, connected_clones, [&](auto& sm, const auto& clone) {
            sm.add_parameter("q_source",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(4)}, dd{var("q", {clone.q, clone.q})}}});
            auto clone_input =
                sm.add_parameter("input",
                                 migraphx::shape{migraphx::shape::float_type,
                                                 {dd{var("n", {clone.n, clone.n})}, dd{lit(4)}}});
            auto padded_input =
                sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
            auto clone_before = sm.add_instruction(migraphx::make_op("relu"), padded_input);
            auto reduced_input =
                sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
            auto clone_reduced =
                sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), reduced_input);
            auto clone_expanded =
                sm.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 1}}}), clone_reduced);
            clone_expanded = sm.add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {4, clone.q}}}), clone_expanded);
            auto clone_packed = sm.add_instruction(migraphx::make_op("contiguous"), clone_expanded);
            auto clone_output =
                sm.add_instruction(migraphx::make_op("dot"), clone_before, clone_packed);
            sm.add_return({clone_output});
        });

    std::vector<clone_spec> other_clones = {{1, 1}, {2, 2}};
    auto other_modules = add_clones(expected, 1, other_clones, [&](auto& sm, const auto& clone) {
        auto clone_other =
            sm.add_parameter("other",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("m", {clone.min, clone.max})}, dd{lit(4)}}});
        auto padded_other =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_other);
        auto clone_output = sm.add_instruction(migraphx::make_op("relu"), padded_other);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "input", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto expected_other = expected_main.add_parameter(
        "other", migraphx::shape{migraphx::shape::float_type, {dd{m}, dd{lit(4)}}});
    auto expected_q_source = expected_main.add_parameter(
        "q_source", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{q}}});

    auto target_q  = var("split_sym_dim_q_target", {1, 2}, {1, 2});
    auto select_nq = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{q}}, {target_q, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input, expected_q_source},
        connected_modules);
    auto output_nq = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), select_nq);

    auto select_m = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{m}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_other},
        other_modules);
    auto output_m = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), select_m);
    expected_main.add_return({output_nq, output_m});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_preserves_two_input_reshape_target_layout)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    migraphx::shape target_shape{
        migraphx::shape::float_type, {dd{lit(4)}, dd{n}}, {lit(1), lit(4)}};
    auto target  = m.add_parameter("target", target_shape);
    auto reshape = m.add_instruction(migraphx::make_op("reshape"), data, target);
    m.add_return({reshape});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_preserves_unroutable_symbolic_stride)
{
    auto n      = var("n", {1, 4}, {2});
    auto stride = var("stride", {4, 8}, {4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    migraphx::shape input_shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {stride, lit(1)}};
    auto input  = m.add_parameter("input", input_shape);
    auto output = m.add_instruction(migraphx::make_op("relu"), input);
    m.add_return({output});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_preserves_routed_symbolic_parameter_strides)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    migraphx::shape data_shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(1), n}};
    migraphx::shape weights_shape{
        migraphx::shape::float_type, {dd{lit(4)}, dd{lit(4)}}, {n + 4, lit(1)}};
    auto data    = m.add_parameter("data", data_shape);
    auto weights = m.add_parameter("weights", weights_shape);
    auto output  = m.add_instruction(migraphx::make_op("dot"), data, weights);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        migraphx::shape clone_data_shape;
        migraphx::shape clone_weights_shape;
        if(clone.min == clone.max)
        {
            clone_data_shape    = {migraphx::shape::float_type, {clone.min, 4}, {1, clone.min}};
            clone_weights_shape = {migraphx::shape::float_type, {4, 4}, {clone.min + 4, 1}};
        }
        else
        {
            auto clone_n     = var("n", {clone.min, clone.max});
            clone_data_shape = {
                migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}, {lit(1), clone_n}};
            clone_weights_shape = {
                migraphx::shape::float_type, {dd{lit(4)}, dd{lit(4)}}, {clone_n + 4, lit(1)}};
        }

        auto clone_weights = sm.add_parameter("weights", clone_weights_shape);
        auto clone_data    = sm.add_parameter("data", clone_data_shape);
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto padded_weights =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_weights);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("dot"), padded_data, padded_weights);
        sm.add_return({clone_output});
    });

    auto& expected_main   = *expected.get_main_module();
    auto expected_data    = expected_main.add_parameter("data", data_shape);
    auto expected_weights = expected_main.add_parameter("weights", weights_shape);
    auto select           = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_weights},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_keeps_variable_stride_dependency_at_boundary)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    migraphx::shape weights_shape{
        migraphx::shape::float_type, {dd{lit(4)}, dd{lit(4)}}, {n + 4, lit(1)}};
    auto weights  = m.add_parameter("weights", weights_shape);
    auto identity = m.add_instruction(migraphx::make_op("identity"), weights);
    auto output   = m.add_instruction(migraphx::make_op("dot"), data, identity);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n    = var("n", {clone.min, clone.max});
        auto clone_data = sm.add_parameter(
            "data", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}});
        migraphx::shape clone_dependency_shape;
        if(clone.min == clone.max)
        {
            clone_dependency_shape = {migraphx::shape::float_type, {4, 4}, {clone.min + 4, 1}};
        }
        else
        {
            clone_dependency_shape = {
                migraphx::shape::float_type, {dd{lit(4)}, dd{lit(4)}}, {clone_n + 4, lit(1)}};
        }
        auto clone_dependency =
            sm.add_parameter("#split_sym_dim_input_0_0", clone_dependency_shape);
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto padded_dependency =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_dependency);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("dot"), padded_data, padded_dependency);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto expected_weights = expected_main.add_parameter("weights", weights_shape);
    auto expected_identity =
        expected_main.add_instruction(migraphx::make_op("identity"), expected_weights);
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_identity, expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_uses_clone_output_layout_for_dispatch)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    migraphx::shape input_shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(1), n}};
    auto input  = m.add_parameter("input", input_shape);
    auto output = m.add_instruction(migraphx::make_op("relu"), input);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        migraphx::shape clone_input_shape{
            migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}, {lit(1), clone_n}};
        auto clone_input = sm.add_parameter("input", clone_input_shape);
        auto padded_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output = sm.add_instruction(migraphx::make_op("relu"), padded_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter("input", input_shape);
    auto select         = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_uses_non_degenerate_clone_layout_for_dispatch)
{
    auto n = var("n", {1, 3}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    migraphx::shape input_shape{migraphx::shape::float_type, {dd{n}, dd{n}}, {lit(1), n}};
    auto input = m.add_parameter("input", input_shape);
    auto output =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), input);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 3}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        migraphx::shape clone_input_shape{
            migraphx::shape::float_type, {dd{clone_n}, dd{clone_n}}, {lit(1), clone_n}};
        auto clone_input = sm.add_parameter("input", clone_input_shape);
        auto padded_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 0}}}), padded_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter("input", input_shape);
    auto target_n       = var("split_sym_dim_n_target", {1, 3}, {1, 2, 3});
    migraphx::shape output_shape{migraphx::shape::float_type, {dd{n}, dd{n}}, {lit(1), target_n}};
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_reshape_with_shape_chain_target)
{
    auto batch = var("batch", {1, 1});
    auto n     = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{batch}, dd{n}, dd{lit(16)}}});
    auto shape =
        m.add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 3}}), data);
    auto index0 = m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}},
                                                  std::vector<int64_t>{0}});
    auto index1 = m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}},
                                                  std::vector<int64_t>{1}});
    auto batch_dim = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), shape, index0);
    auto sequence_dim =
        m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), shape, index1);
    auto four = m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}},
                                                std::vector<int64_t>{4}});
    auto target_dims = m.add_instruction(
        migraphx::make_op("concat", {{"axis", 0}}), batch_dim, sequence_dim, four, four);
    auto target = m.add_instruction(
        migraphx::make_op(
            "allocate",
            {{"shape",
              migraphx::to_value(migraphx::shape{migraphx::shape::float_type,
                                                 {dd{lit(1)}, dd{n}, dd{lit(4)}, dd{lit(4)}}})}}),
        target_dims);
    auto reshape = m.add_instruction(migraphx::make_op("reshape"), data, target);
    m.add_return({reshape});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_data = sm.add_parameter(
            "data",
            migraphx::shape{
                migraphx::shape::float_type,
                {dd{var("batch", {1, 1})}, dd{var("n", {clone.min, clone.max})}, dd{lit(16)}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("reshape", {{"dims", {1, clone.max, 4, 4}}}), padded_data);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{batch}, dd{n}, dd{lit(16)}}});
    auto target_n = var("split_sym_dim_n_target", {1, 4}, {1, 2, 4});
    auto select   = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{n}, dd{lit(4)}, dd{lit(4)}},
                                                {target_n * 16, lit(16), lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_multi_input_multibroadcast_is_noop)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto shape_input =
        m.add_parameter("shape", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(3)}}});
    auto data   = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {3}});
    auto output = m.add_instruction(migraphx::make_op("multibroadcast"), data, shape_input);
    m.add_return({output});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_two_input_broadcast_is_noop)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m          = *p.get_main_module();
    auto shape_input = m.add_parameter(
        "shape", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(3)}, dd{lit(4)}}});
    auto data = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {3}});
    auto output =
        m.add_instruction(migraphx::make_op("broadcast", {{"axis", 1}}), data, shape_input);
    m.add_return({output});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_uses_interval_bounds_without_optimals)
{
    auto n = var("n", {1, 8});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto y = m.add_instruction(migraphx::make_op("relu"), x);
    m.add_return({y});
    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        auto pad    = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto output = sm.add_instruction(migraphx::make_op("relu"), pad);
        sm.add_return({output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_clone_cap_is_noop)
{
    auto n = var("n", {1, 8}, {2, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto y = m.add_instruction(migraphx::make_op("relu"), x);
    m.add_return({y});
    auto expected = p;
    run_pass(p, 2);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_default_clone_cap_is_noop)
{
    const migraphx::split_sym_dim pass{};
    const auto max_clones = pass.max_clones;
    std::set<migraphx::sym::scalar> optimals;
    auto optimal_values = migraphx::range(std::size_t{2}, max_clones + 1);
    std::transform(optimal_values.begin(),
                   optimal_values.end(),
                   std::inserter(optimals, optimals.end()),
                   [](auto value) { return static_cast<int64_t>(value); });
    auto n = var("n", {1, static_cast<int64_t>(max_clones + 1)}, optimals);

    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto y = m.add_instruction(migraphx::make_op("relu"), x);
    m.add_return({y});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_specializes_static_output_reduce)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m     = *p.get_main_module();
    auto data   = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto output = m.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), data);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input = sm.add_parameter(
            "data",
            migraphx::shape{migraphx::shape::float_type, {dd{var("n", {clone.min, clone.max})}}});
        input = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", -std::numeric_limits<float>::max()}}), input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_specializes_static_output_gemm)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto a =
        m.add_parameter("a", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{n}}});
    auto b =
        m.add_parameter("b", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto output = m.add_instruction(migraphx::make_op("dot"), a, b);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_a = sm.add_parameter(
            "a", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{clone_n}}});
        auto clone_b = sm.add_parameter(
            "b", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}});
        auto padded_a =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_a);
        auto padded_b =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_b);
        std::vector<int64_t> indices_data(clone.max);
        std::iota(indices_data.begin(), indices_data.end(), 0);
        auto indices = sm.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {clone.max}}, indices_data});
        auto extent  = add_expected_clone_extent(sm, n, n, clone, clone_a);
        auto zero    = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
        auto masked_a     = add_mask(sm, padded_a, indices, extent, zero, 1);
        auto masked_b     = add_mask(sm, padded_b, indices, extent, zero, 0);
        auto clone_output = sm.add_instruction(migraphx::make_op("dot"), masked_a, masked_b);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_a     = expected_main.add_parameter(
        "a", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{n}}});
    auto expected_b = expected_main.add_parameter(
        "b", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}, dd{lit(4)}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_a, expected_b},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_reduce_mean_is_noop)
{
    auto b = var("b", {1, 4}, {2, 4});
    auto s = var("s", {2, 8}, {4, 8});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{b}, dd{s}}});
    auto y  = m.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1}}}), x);
    m.add_return({y});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_argmax_is_noop)
{
    auto b = var("b", {1, 4}, {2, 4});
    auto s = var("s", {2, 8}, {4, 8});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{b}, dd{s}}});
    auto y  = m.add_instruction(migraphx::make_op("argmax", {{"axis", 1}}), x);
    m.add_return({y});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_reduce_all_uses_one)
{
    auto b = var("b", {1, 2}, {2});
    auto s = var("s", {2, 4}, {4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter("data", migraphx::shape{migraphx::shape::bool_type, {dd{b}, dd{s}}});
    auto y  = m.add_instruction(migraphx::make_op("reduce_all", {{"axes", {1}}}), x);
    m.add_return({y});
    run_pass(p);

    migraphx::program expected;
    struct reduce_clone_spec
    {
        std::size_t b_min;
        std::size_t b_max;
        std::size_t s_min;
        std::size_t s_max;
    };
    std::vector<reduce_clone_spec> clones = {
        {1, 1, 2, 2}, {2, 2, 2, 2}, {1, 1, 3, 4}, {2, 2, 3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input  = sm.add_parameter("data",
                                       migraphx::shape{migraphx::shape::bool_type,
                                                       {dd{var("b", {clone.b_min, clone.b_max})},
                                                        dd{var("s", {clone.s_min, clone.s_max})}}});
        auto pad    = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 1.0f}}), input);
        auto output = sm.add_instruction(migraphx::make_op("reduce_all", {{"axes", {1}}}), pad);
        sm.add_return({output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::bool_type, {dd{b}, dd{s}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::bool_type, {dd{b}, dd{lit(1)}}, {lit(1), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_pads_absorbed_reduction_input)
{
    auto batch = var("batch", {1, 1});
    auto n     = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto mask =
        m.add_parameter("mask", migraphx::shape{migraphx::shape::int64_type, {dd{batch}, dd{n}}});
    auto values =
        m.add_parameter("values", migraphx::shape{migraphx::shape::int32_type, {dd{batch}, dd{n}}});
    auto reduced = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), mask);
    reduced      = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), reduced);
    auto expanded = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{batch}, dd{n}})}}),
        std::vector<migraphx::instruction_ref>{reduced, values});
    auto output = m.add_instruction(migraphx::make_op("add"), values, expanded);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_batch = var("batch", {1, 1});
        auto clone_n     = var("n", {clone.min, clone.max});
        auto clone_mask  = sm.add_parameter(
            "mask", migraphx::shape{migraphx::shape::int64_type, {dd{clone_batch}, dd{clone_n}}});
        auto clone_values = sm.add_parameter(
            "values", migraphx::shape{migraphx::shape::int32_type, {dd{clone_batch}, dd{clone_n}}});
        auto padded_mask =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_mask);
        auto clone_reduced =
            sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), padded_mask);
        clone_reduced = sm.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}),
            clone_reduced);
        clone_reduced =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_reduced);
        auto clone_expanded = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, clone.max}}}), clone_reduced);
        auto padded_values =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_values);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("add"), padded_values, clone_expanded);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_mask  = expected_main.add_parameter(
        "mask", migraphx::shape{migraphx::shape::int64_type, {dd{batch}, dd{n}}});
    auto expected_values = expected_main.add_parameter(
        "values", migraphx::shape{migraphx::shape::int32_type, {dd{batch}, dd{n}}});
    auto target_n = var("split_sym_dim_n_target", {1, 4}, {1, 2, 4});
    auto select   = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::int32_type, {dd{lit(1)}, dd{n}}, {target_n, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_mask, expected_values},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_auto_pad_spatial_is_noop)
{
    auto s = var("s", {4, 8}, {6, 8});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto input = m.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{s}, dd{s}}});
    auto weights =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 3, 3}}));
    auto conv = m.add_instruction(
        migraphx::make_op("convolution",
                          {{"padding_mode", migraphx::op::padding_mode_t::same_upper},
                           {"stride", {2, 2}},
                           {"dilation", {1, 1}}}),
        input,
        weights);
    m.add_return({conv});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_preserves_ceil_average_pooling)
{
    auto n = var("n", {2, 4});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto input = m.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{n}}});
    auto output =
        m.add_instruction(migraphx::make_op("pooling",
                                            {{"mode", migraphx::op::pooling_mode::average},
                                             {"padding", {0}},
                                             {"stride", {2}},
                                             {"lengths", {2}},
                                             {"dilations", {1}},
                                             {"ceil_mode", true},
                                             {"count_include_pad", true}}),
                          input);
    m.add_return({output});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_global_max_pooling_preserves_runtime_spatial_extent)
{
    auto n = var("n", {1, 8}, {8});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto input = m.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{n}, dd{lit(1)}}});
    auto neg    = m.add_instruction(migraphx::make_op("neg"), input);
    auto output = m.add_instruction(
        migraphx::make_op("pooling",
                          {{"mode", migraphx::op::pooling_mode::max}, {"dyn_global", true}}),
        neg);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 8}};
    auto neg_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_input =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{lit(1)}, dd{clone_n}, dd{lit(1)}}});
        clone_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output = sm.add_instruction(migraphx::make_op("neg"), clone_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{n}, dd{lit(1)}}});
    auto target_n   = var("split_sym_dim_n_target", {1, 8}, {1, 8});
    auto neg_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{lit(1)}, dd{n}, dd{lit(1)}},
                                                {target_n, target_n, lit(1), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        neg_modules);
    auto neg_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), neg_select);

    auto pooling_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        sm.add_parameter("data",
                         migraphx::shape{migraphx::shape::float_type,
                                         {dd{lit(1)}, dd{lit(1)}, dd{clone_n}, dd{lit(1)}}});
        auto clone_extent = migraphx::sym::min(clone_n, lit(clone.max));
        auto boundary =
            sm.add_parameter("#split_sym_dim_input_1_0",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{lit(1)}, dd{clone_extent}, dd{lit(1)}},
                                             {target_n, target_n, lit(1), lit(1)}});
        boundary = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", std::numeric_limits<float>::lowest()}}),
            boundary);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("pooling",
                              {{"mode", migraphx::op::pooling_mode::max}, {"dyn_global", true}}),
            boundary);
        sm.add_return({clone_output});
    });

    auto pool_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1, 1, 1, 1}}}})}}),
        std::vector<migraphx::instruction_ref>{neg_output, expected_input},
        pooling_modules);
    auto expected_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), pool_select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_splits_windowed_boundary)
{
    auto s = var("s", {8, 16}, {12, 16});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto input = m.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{s}, dd{s}}});
    auto weights =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 3, 3}}));
    auto conv = m.add_instruction(migraphx::make_op("convolution"), input, weights);
    auto pool = m.add_instruction(migraphx::make_op("pooling",
                                                    {{"mode", migraphx::op::pooling_mode::max},
                                                     {"padding", {1, 1}},
                                                     {"stride", {2, 2}},
                                                     {"lengths", {3, 3}}}),
                                  conv);
    m.add_return({pool});

    run_pass(p);

    migraphx::program expected;
    migraphx::shape weights_shape{migraphx::shape::float_type, {1, 1, 3, 3}};
    std::vector<clone_spec> clones = {{8, 8}, {9, 12}, {13, 16}};
    auto convolution_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_s = var("s", {clone.min, clone.max});
        auto clone_input =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{lit(1)}, dd{clone_s}, dd{clone_s}}});
        auto clone_weights = sm.add_literal(migraphx::generate_literal(weights_shape));
        auto pad =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto output = sm.add_instruction(migraphx::make_op("convolution"), pad, clone_weights);
        sm.add_return({output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{s}, dd{s}}});
    auto target_s    = var("split_sym_dim_s_target", {8, 16}, {8, 12, 16});
    auto conv_extent = target_s - 2;
    auto conv_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{lit(1)}, dd{s - 2}, dd{s - 2}},
                                                {conv_extent * conv_extent,
                                                 conv_extent * conv_extent,
                                                 conv_extent,
                                                 lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        convolution_modules);
    auto conv_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), conv_select);

    auto pooling_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        auto clone_s = var("s", {clone.min, clone.max});
        sm.add_parameter("data",
                         migraphx::shape{migraphx::shape::float_type,
                                         {dd{lit(1)}, dd{lit(1)}, dd{clone_s}, dd{clone_s}}});
        auto clone_extent         = migraphx::sym::min(clone_s - 2, lit(clone.max - 2));
        auto clone_boundary_shape = migraphx::shape{
            migraphx::shape::float_type,
            {dd{lit(1)}, dd{lit(1)}, dd{clone_extent}, dd{clone_extent}},
            {conv_extent * conv_extent, conv_extent * conv_extent, conv_extent, lit(1)}};
        auto boundary = sm.add_parameter("#split_sym_dim_input_1_0", clone_boundary_shape);
        auto pad      = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", std::numeric_limits<float>::lowest()}}),
            boundary);
        auto output =
            sm.add_instruction(migraphx::make_op("pooling",
                                                 {{"mode", migraphx::op::pooling_mode::max},
                                                  {"padding", {1, 1}},
                                                  {"stride", {2, 2}},
                                                  {"lengths", {3, 3}}}),
                               pad);
        sm.add_return({output});
    });

    auto pooled_extent = (target_s - 3) / 2 + 1;
    auto output_extent = (s - 3) / 2 + 1;
    auto pool_select   = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type,
                                  {dd{lit(1)}, dd{lit(1)}, dd{output_extent}, dd{output_extent}},
                                  {pooled_extent * pooled_extent,
                                   pooled_extent * pooled_extent,
                                   pooled_extent,
                                   lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{conv_output, expected_input},
        pooling_modules);
    auto output = expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}),
                                                pool_select);
    expected_main.add_return({output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_retains_only_nonparallel_boundary_axes)
{
    auto batch   = var("batch", {1, 2}, {2});
    auto spatial = var("spatial", {8, 16}, {12, 16});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto input =
        m.add_parameter("data",
                        migraphx::shape{migraphx::shape::float_type,
                                        {dd{batch}, dd{lit(1)}, dd{spatial}, dd{spatial}}});
    auto weights =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 3, 3}}));
    auto conv = m.add_instruction(migraphx::make_op("convolution"), input, weights);
    auto pool = m.add_instruction(migraphx::make_op("pooling",
                                                    {{"mode", migraphx::op::pooling_mode::max},
                                                     {"padding", {1, 1}},
                                                     {"stride", {2, 2}},
                                                     {"lengths", {3, 3}}}),
                                  conv);
    m.add_return({pool});

    run_pass(p);

    migraphx::program expected;
    migraphx::shape weights_shape{migraphx::shape::float_type, {1, 1, 3, 3}};
    struct boundary_clone_spec
    {
        std::size_t batch;
        std::size_t spatial_min;
        std::size_t spatial_max;
    };
    std::vector<boundary_clone_spec> clones = {
        {1, 8, 8}, {2, 8, 8}, {1, 9, 12}, {2, 9, 12}, {1, 13, 16}, {2, 13, 16}};
    auto convolution_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_batch   = var("batch", {clone.batch, clone.batch});
        auto clone_spatial = var("spatial", {clone.spatial_min, clone.spatial_max});
        auto clone_input   = sm.add_parameter(
            "data",
            migraphx::shape{migraphx::shape::float_type,
                            {dd{clone_batch}, dd{lit(1)}, dd{clone_spatial}, dd{clone_spatial}}});
        auto clone_weights = sm.add_literal(migraphx::generate_literal(weights_shape));
        auto pad =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto output = sm.add_instruction(migraphx::make_op("convolution"), pad, clone_weights);
        sm.add_return({output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type,
                        {dd{batch}, dd{lit(1)}, dd{spatial}, dd{spatial}}});
    auto target_batch   = var("split_sym_dim_batch_target", {1, 2}, {1, 2});
    auto target_spatial = var("split_sym_dim_spatial_target", {8, 16}, {8, 12, 16});
    auto conv_extent    = target_spatial - 2;
    auto conv_strides =
        std::vector<se>{conv_extent * conv_extent, conv_extent * conv_extent, conv_extent, lit(1)};
    auto retained_conv_shape =
        migraphx::shape{migraphx::shape::float_type,
                        {dd{target_batch}, dd{lit(1)}, dd{spatial - 2}, dd{spatial - 2}},
                        conv_strides};
    auto conv_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{
                                std::vector<migraphx::shape>{retained_conv_shape}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        convolution_modules);
    auto conv_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), conv_select);

    auto pooling_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        auto clone_batch   = var("batch", {clone.batch, clone.batch});
        auto clone_spatial = var("spatial", {clone.spatial_min, clone.spatial_max});
        sm.add_parameter(
            "data",
            migraphx::shape{migraphx::shape::float_type,
                            {dd{clone_batch}, dd{lit(1)}, dd{clone_spatial}, dd{clone_spatial}}});
        auto clone_extent = migraphx::sym::min(clone_spatial - 2, lit(clone.spatial_max - 2));
        auto clone_boundary_shape = migraphx::shape{
            migraphx::shape::float_type,
            {dd{lit(clone.batch)}, dd{lit(1)}, dd{clone_extent}, dd{clone_extent}},
            {conv_extent * conv_extent, conv_extent * conv_extent, conv_extent, lit(1)}};
        auto boundary = sm.add_parameter("#split_sym_dim_input_1_0", clone_boundary_shape);
        auto pad      = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", std::numeric_limits<float>::lowest()}}),
            boundary);
        auto output =
            sm.add_instruction(migraphx::make_op("pooling",
                                                 {{"mode", migraphx::op::pooling_mode::max},
                                                  {"padding", {1, 1}},
                                                  {"stride", {2, 2}},
                                                  {"lengths", {3, 3}}}),
                               pad);
        sm.add_return({output});
    });

    auto pooled_extent = (target_spatial - 3) / 2 + 1;
    auto output_extent = (spatial - 3) / 2 + 1;
    auto pool_select   = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type,
                                  {dd{batch}, dd{lit(1)}, dd{output_extent}, dd{output_extent}},
                                  {pooled_extent * pooled_extent,
                                   pooled_extent * pooled_extent,
                                   pooled_extent,
                                   lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{conv_output, expected_input},
        pooling_modules);
    auto output = expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}),
                                                pool_select);
    expected_main.add_return({output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_merges_independent_supported_branches)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x0 =
        m.add_parameter("x0", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto x1 =
        m.add_parameter("x1", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto y0 = m.add_instruction(migraphx::make_op("relu"), x0);
    auto y1 = m.add_instruction(migraphx::make_op("relu"), x1);
    m.add_return({y0, y1});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto x1      = sm.add_parameter(
            "x1", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}});
        auto x0 = sm.add_parameter(
            "x0", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}});
        auto pad0 = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), x0);
        auto y0   = sm.add_instruction(migraphx::make_op("relu"), pad0);
        auto pad1 = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), x1);
        auto y1   = sm.add_instruction(migraphx::make_op("relu"), pad1);
        sm.add_return({y0, y1});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x0    = expected_main.add_parameter(
        "x0", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto expected_x1 = expected_main.add_parameter(
        "x1", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto output_shape =
        migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}};
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{
                                std::vector<migraphx::shape>{output_shape, output_shape}})}}),
        std::vector<migraphx::instruction_ref>{expected_x0, expected_x1},
        modules);
    auto output0 =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto output1 =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), select);
    expected_main.add_return({output0, output1});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_deduplicates_duplicate_block_returns)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto output = m.add_instruction(migraphx::make_op("relu"), x);
    m.add_return({output, output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_x = sm.add_parameter(
            "x", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}});
        auto padded_x =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_x);
        auto clone_output = sm.add_instruction(migraphx::make_op("relu"), padded_x);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x     = expected_main.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto output_shape =
        migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}};
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
        std::vector<migraphx::instruction_ref>{expected_x},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output, expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_orders_merged_blocks_by_dependencies)
{
    auto n = var("n", {1, 4}, {2});
    auto k = var("k", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto y  = m.add_parameter("y", migraphx::shape{migraphx::shape::float_type, {dd{k}}});

    auto independent = m.add_instruction(migraphx::make_op("relu"), x);
    auto producer    = m.add_instruction(migraphx::make_op("relu"), y);
    auto reduced  = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), producer);
    auto consumer = m.add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
        std::vector<migraphx::instruction_ref>{reduced, x});
    m.add_return({independent, producer, consumer});

    run_pass(p, 3);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto producer_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_k = var("k", {clone.min, clone.max});
        auto clone_y =
            sm.add_parameter("y", migraphx::shape{migraphx::shape::float_type, {dd{clone_k}}});
        auto padded_y =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_y);
        auto clone_producer = sm.add_instruction(migraphx::make_op("relu"), padded_y);
        sm.add_return({clone_producer});
    });
    auto consumer_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_x =
            sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        auto clone_producer = sm.add_parameter(
            "#split_sym_dim_input_1_0", migraphx::shape{migraphx::shape::float_type, {dd{k}}});
        auto padded_x =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_x);
        auto clone_independent = sm.add_instruction(migraphx::make_op("relu"), padded_x);
        auto padded_producer =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_producer);
        auto clone_reduced =
            sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), padded_producer);
        auto clone_consumer = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_reduced);
        sm.add_return({clone_independent, clone_consumer});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto expected_y =
        expected_main.add_parameter("y", migraphx::shape{migraphx::shape::float_type, {dd{k}}});
    auto producer_select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{k}}, {lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_y},
        producer_modules);
    auto expected_producer = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), producer_select);
    auto output_shapes = std::vector<migraphx::shape>{
        migraphx::shape{migraphx::shape::float_type, {dd{n}}, {lit(1)}},
        migraphx::shape{migraphx::shape::float_type, {dd{n}}, {lit(0)}}};
    auto consumer_select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes", migraphx::to_value(migraphx::shape{output_shapes})}}),
        std::vector<migraphx::instruction_ref>{expected_producer, expected_x},
        consumer_modules);
    auto expected_independent = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), consumer_select);
    auto expected_consumer = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 1}}), consumer_select);
    expected_main.add_return({expected_independent, expected_producer, expected_consumer});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_exports_value_absorbed_by_two_blocks)
{
    // row has a fixed shape and reads producer, so the first block absorbs it. The second block
    // reads row2d as an output of the first block instead of recomputing it from producer.
    auto n = var("n", {1, 4}, {2});
    auto k = var("k", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto y =
        m.add_parameter("y", migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}});
    auto index =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {0}});

    auto producer = m.add_instruction(migraphx::make_op("relu"), y);
    auto row      = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), producer, index);
    auto row2d    = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), row);
    auto local    = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{k}, dd{lit(4)}})}}),
        std::vector<migraphx::instruction_ref>{row2d, producer});
    auto same     = m.add_instruction(migraphx::make_op("equal"), producer, local);
    auto consumer = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}, dd{lit(4)}})}}),
        std::vector<migraphx::instruction_ref>{row2d, x});
    auto shifted = m.add_instruction(migraphx::make_op("add"), x, consumer);
    m.add_return({same, shifted});

    run_pass(p, 3);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    // The first block returns row2d as a second output.
    auto first_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_k = var("k", {clone.min, clone.max});
        auto clone_index =
            sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {0}});
        auto clone_y = sm.add_parameter(
            "y", migraphx::shape{migraphx::shape::float_type, {dd{clone_k}, dd{lit(4)}}});
        clone_y = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_y);
        auto clone_producer = sm.add_instruction(migraphx::make_op("relu"), clone_y);
        auto clone_row      = sm.add_instruction(
            migraphx::make_op("gather", {{"axis", 0}}), clone_producer, clone_index);
        auto clone_row2d =
            sm.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), clone_row);
        auto clone_local = sm.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_lens", std::vector<std::size_t>{clone.max, 4}}}),
            clone_row2d);
        auto clone_same =
            sm.add_instruction(migraphx::make_op("equal"), clone_producer, clone_local);
        sm.add_return({clone_same, clone_row2d});
    });
    // The second block reads row2d from the first block, with no pad or gather.
    auto second_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_x = sm.add_parameter(
            "x", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}});
        auto clone_row2d = sm.add_parameter("#split_sym_dim_input_1_0",
                                            migraphx::shape{migraphx::shape::float_type, {1, 4}});
        auto clone_consumer = sm.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_lens", std::vector<std::size_t>{clone.max, 4}}}),
            clone_row2d);
        clone_x = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_x);
        auto clone_shifted = sm.add_instruction(migraphx::make_op("add"), clone_x, clone_consumer);
        sm.add_return({clone_shifted});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_y     = expected_main.add_parameter(
        "y", migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}});
    auto expected_x = expected_main.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto first_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}},
                                migraphx::shape{migraphx::shape::float_type, {1, 4}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_y},
        first_modules);
    auto expected_same = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), first_select);
    auto expected_row2d = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 1}}), first_select);
    auto second_select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_row2d, expected_x},
        second_modules);
    auto expected_shifted = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), second_select);
    expected_main.add_return({expected_same, expected_shifted});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_exports_absorbed_value_used_in_main)
{
    // neg stays in main and reads row2d, which the block absorbs. main cannot recompute row2d from
    // producer, so the block exports it.
    auto k = var("k", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto y =
        m.add_parameter("y", migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}});
    auto index =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {0}});
    auto producer = m.add_instruction(migraphx::make_op("relu"), y);
    auto row      = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), producer, index);
    auto row2d    = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), row);
    auto local    = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{k}, dd{lit(4)}})}}),
        std::vector<migraphx::instruction_ref>{row2d, producer});
    auto same = m.add_instruction(migraphx::make_op("equal"), producer, local);
    auto neg  = m.add_instruction(migraphx::make_op("neg"), row2d);
    m.add_return({same, neg});

    run_pass(p, 3);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_index =
            sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {0}});
        auto clone_k = var("k", {clone.min, clone.max});
        auto clone_y = sm.add_parameter(
            "y", migraphx::shape{migraphx::shape::float_type, {dd{clone_k}, dd{lit(4)}}});
        clone_y = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_y);
        auto clone_producer = sm.add_instruction(migraphx::make_op("relu"), clone_y);
        auto clone_row      = sm.add_instruction(
            migraphx::make_op("gather", {{"axis", 0}}), clone_producer, clone_index);
        auto clone_row2d =
            sm.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), clone_row);
        auto clone_local = sm.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_lens", std::vector<std::size_t>{clone.max, 4}}}),
            clone_row2d);
        auto clone_same =
            sm.add_instruction(migraphx::make_op("equal"), clone_producer, clone_local);
        sm.add_return({clone_same, clone_row2d});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_y     = expected_main.add_parameter(
        "y", migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}},
                                migraphx::shape{migraphx::shape::float_type, {1, 4}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_y},
        modules);
    auto expected_same =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto expected_row2d =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), select);
    auto expected_neg = expected_main.add_instruction(migraphx::make_op("neg"), expected_row2d);
    expected_main.add_return({expected_same, expected_neg});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_recomputes_absorbed_value_without_planned_inputs)
{
    // index reads only a literal, so main recomputes it for the gather of z instead of the block
    // exporting it.
    auto k = var("k", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto y =
        m.add_parameter("y", migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}});
    auto z = m.add_parameter("z", migraphx::shape{migraphx::shape::float_type, {3, 4}});
    auto index_literal =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int32_type}, {0}});
    auto index = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}),
        index_literal);
    auto producer = m.add_instruction(migraphx::make_op("relu"), y);
    auto row      = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), producer, index);
    auto row2d    = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), row);
    auto local    = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{k}, dd{lit(4)}})}}),
        std::vector<migraphx::instruction_ref>{row2d, producer});
    auto same = m.add_instruction(migraphx::make_op("equal"), producer, local);
    auto zrow = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), z, index);
    m.add_return({same, zrow});

    run_pass(p, 3);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_index_literal =
            sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int32_type}, {0}});
        auto clone_index = sm.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}),
            clone_index_literal);
        auto clone_k = var("k", {clone.min, clone.max});
        auto clone_y = sm.add_parameter(
            "y", migraphx::shape{migraphx::shape::float_type, {dd{clone_k}, dd{lit(4)}}});
        clone_y = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_y);
        auto clone_producer = sm.add_instruction(migraphx::make_op("relu"), clone_y);
        auto clone_row      = sm.add_instruction(
            migraphx::make_op("gather", {{"axis", 0}}), clone_producer, clone_index);
        auto clone_row2d =
            sm.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), clone_row);
        auto clone_local = sm.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_lens", std::vector<std::size_t>{clone.max, 4}}}),
            clone_row2d);
        auto clone_same =
            sm.add_instruction(migraphx::make_op("equal"), clone_producer, clone_local);
        sm.add_return({clone_same});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_y     = expected_main.add_parameter(
        "y", migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}});
    auto expected_z =
        expected_main.add_parameter("z", migraphx::shape{migraphx::shape::float_type, {3, 4}});
    auto expected_index_literal = expected_main.add_literal(
        migraphx::literal{migraphx::shape{migraphx::shape::int32_type}, {0}});
    auto expected_index = expected_main.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}),
        expected_index_literal);
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{k}, dd{lit(4)}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_y},
        modules);
    auto expected_same =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto expected_zrow = expected_main.add_instruction(
        migraphx::make_op("gather", {{"axis", 0}}), expected_z, expected_index);
    expected_main.add_return({expected_same, expected_zrow});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_rejects_cyclic_residual_merge)
{
    migraphx::program p;
    {
        auto spatial = var("spatial", {4, 8}, {4});
        auto& m      = *p.get_main_module();
        auto x =
            m.add_parameter("x",
                            migraphx::shape{migraphx::shape::float_type,
                                            {dd{lit(1)}, dd{lit(4)}, dd{spatial}, dd{spatial}}});
        auto w =
            m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4, 4, 3, 3}}));
        auto activation  = m.add_instruction(migraphx::make_op("relu"), x);
        auto convolution = m.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), activation, w);
        auto output = m.add_instruction(migraphx::make_op("add"), activation, convolution);
        m.add_return({output});
    }
    run_pass(p);

    migraphx::program expected;
    {
        auto spatial                   = var("spatial", {4, 8}, {4});
        auto target_spatial            = var("split_sym_dim_spatial_target", {4, 8}, {4, 8});
        std::vector<clone_spec> clones = {{4, 4}, {5, 8}};
        auto activation_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
            auto clone_spatial = var("spatial", {clone.min, clone.max});
            auto x             = sm.add_parameter(
                "x",
                migraphx::shape{migraphx::shape::float_type,
                                {dd{lit(1)}, dd{lit(4)}, dd{clone_spatial}, dd{clone_spatial}}});
            x           = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), x);
            auto output = sm.add_instruction(migraphx::make_op("relu"), x);
            sm.add_return({output});
        });
        auto convolution_modules =
            add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
                auto clone_spatial = var("spatial", {clone.min, clone.max});
                auto w             = sm.add_literal(
                    migraphx::generate_literal({migraphx::shape::float_type, {4, 4, 3, 3}}));
                sm.add_parameter(
                    "x",
                    migraphx::shape{
                        migraphx::shape::float_type,
                        {dd{lit(1)}, dd{lit(4)}, dd{clone_spatial}, dd{clone_spatial}}});
                auto clone_extent = migraphx::sym::min(clone_spatial, lit(clone.max));
                migraphx::shape boundary_shape{
                    migraphx::shape::float_type,
                    {dd{lit(1)}, dd{lit(4)}, dd{clone_extent}, dd{clone_extent}},
                    {lit(4) * target_spatial * target_spatial,
                     target_spatial * target_spatial,
                     target_spatial,
                     lit(1)}};
                auto activation = sm.add_parameter("#split_sym_dim_input_1_0", boundary_shape);
                activation = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}),
                                                activation);
                auto convolution = sm.add_instruction(
                    migraphx::make_op("convolution", {{"padding", {1, 1}}}), activation, w);
                auto output = sm.add_instruction(migraphx::make_op("add"), activation, convolution);
                sm.add_return({output});
            });
        auto& m = *expected.get_main_module();
        auto x =
            m.add_parameter("x",
                            migraphx::shape{migraphx::shape::float_type,
                                            {dd{lit(1)}, dd{lit(4)}, dd{spatial}, dd{spatial}}});
        auto output_shape      = migraphx::shape{migraphx::shape::float_type,
                                                 {dd{lit(1)}, dd{lit(4)}, dd{spatial}, dd{spatial}},
                                                 {lit(4) * target_spatial * target_spatial,
                                                  target_spatial * target_spatial,
                                                  target_spatial,
                                                  lit(1)}};
        auto select_activation = m.add_instruction(
            migraphx::make_op("select_module",
                              {{"output_dyn_shapes",
                                migraphx::to_value(
                                    migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
            std::vector<migraphx::instruction_ref>{x},
            activation_modules);
        auto activation = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}),
                                            select_activation);
        auto select_convolution = m.add_instruction(
            migraphx::make_op("select_module",
                              {{"output_dyn_shapes",
                                migraphx::to_value(
                                    migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
            std::vector<migraphx::instruction_ref>{activation, x},
            convolution_modules);
        auto output = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}),
                                        select_convolution);
        m.add_return({output});
    }
    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_rejects_cyclic_residual_merge_reversed_inputs)
{
    migraphx::program p;
    {
        auto spatial = var("spatial", {4, 8}, {4});
        auto& m      = *p.get_main_module();
        auto x =
            m.add_parameter("x",
                            migraphx::shape{migraphx::shape::float_type,
                                            {dd{lit(1)}, dd{lit(4)}, dd{spatial}, dd{spatial}}});
        auto w =
            m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4, 4, 3, 3}}));
        auto activation  = m.add_instruction(migraphx::make_op("relu"), x);
        auto convolution = m.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), activation, w);
        auto output = m.add_instruction(migraphx::make_op("add"), convolution, activation);
        m.add_return({output});
    }
    run_pass(p);

    migraphx::program expected;
    {
        auto spatial                   = var("spatial", {4, 8}, {4});
        auto target_spatial            = var("split_sym_dim_spatial_target", {4, 8}, {4, 8});
        std::vector<clone_spec> clones = {{4, 4}, {5, 8}};
        auto activation_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
            auto clone_spatial = var("spatial", {clone.min, clone.max});
            auto x             = sm.add_parameter(
                "x",
                migraphx::shape{migraphx::shape::float_type,
                                {dd{lit(1)}, dd{lit(4)}, dd{clone_spatial}, dd{clone_spatial}}});
            x           = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), x);
            auto output = sm.add_instruction(migraphx::make_op("relu"), x);
            sm.add_return({output});
        });
        auto convolution_modules =
            add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
                auto clone_spatial = var("spatial", {clone.min, clone.max});
                auto w             = sm.add_literal(
                    migraphx::generate_literal({migraphx::shape::float_type, {4, 4, 3, 3}}));
                sm.add_parameter(
                    "x",
                    migraphx::shape{
                        migraphx::shape::float_type,
                        {dd{lit(1)}, dd{lit(4)}, dd{clone_spatial}, dd{clone_spatial}}});
                auto clone_extent = migraphx::sym::min(clone_spatial, lit(clone.max));
                migraphx::shape boundary_shape{
                    migraphx::shape::float_type,
                    {dd{lit(1)}, dd{lit(4)}, dd{clone_extent}, dd{clone_extent}},
                    {lit(4) * target_spatial * target_spatial,
                     target_spatial * target_spatial,
                     target_spatial,
                     lit(1)}};
                auto activation = sm.add_parameter("#split_sym_dim_input_1_0", boundary_shape);
                activation = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}),
                                                activation);
                auto convolution = sm.add_instruction(
                    migraphx::make_op("convolution", {{"padding", {1, 1}}}), activation, w);
                auto output = sm.add_instruction(migraphx::make_op("add"), convolution, activation);
                sm.add_return({output});
            });
        auto& m = *expected.get_main_module();
        auto x =
            m.add_parameter("x",
                            migraphx::shape{migraphx::shape::float_type,
                                            {dd{lit(1)}, dd{lit(4)}, dd{spatial}, dd{spatial}}});
        auto output_shape      = migraphx::shape{migraphx::shape::float_type,
                                                 {dd{lit(1)}, dd{lit(4)}, dd{spatial}, dd{spatial}},
                                                 {lit(4) * target_spatial * target_spatial,
                                                  target_spatial * target_spatial,
                                                  target_spatial,
                                                  lit(1)}};
        auto select_activation = m.add_instruction(
            migraphx::make_op("select_module",
                              {{"output_dyn_shapes",
                                migraphx::to_value(
                                    migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
            std::vector<migraphx::instruction_ref>{x},
            activation_modules);
        auto activation = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}),
                                            select_activation);
        auto select_convolution = m.add_instruction(
            migraphx::make_op("select_module",
                              {{"output_dyn_shapes",
                                migraphx::to_value(
                                    migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
            std::vector<migraphx::instruction_ref>{activation, x},
            convolution_modules);
        auto output = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}),
                                        select_convolution);
        m.add_return({output});
    }
    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_fixed_axis_slice)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto y = m.add_instruction(migraphx::make_op("relu"), x);
    y      = m.add_instruction(
        migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), y);
    y = m.add_instruction(migraphx::make_op("relu"), y);
    m.add_return({y});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input =
            sm.add_parameter("x",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        auto pad    = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto output = sm.add_instruction(migraphx::make_op("relu"), pad);
        output      = sm.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), output);
        output = sm.add_instruction(migraphx::make_op("relu"), output);
        sm.add_return({output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(2)}}, {lit(2), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_preserves_nonprefix_dyn_slice)
{
    auto rows    = var("rows", {1, 4}, {2});
    auto columns = var("columns", {2, 4});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{rows}, dd{columns}}});
    auto start_expr = columns - 2;
    auto start      = m.add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(std::vector<se>{start_expr})}}),
        data);
    auto end = m.add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(std::vector<se>{columns})}}),
        data);
    auto output = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", migraphx::to_value(std::vector<se>{start_expr})},
                           {"ends", migraphx::to_value(std::vector<se>{columns})}}),
        data,
        start,
        end);
    m.add_return({output});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_preserves_negative_bound_dyn_slice)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto start =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
    auto end =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {-1}});
    auto output = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", migraphx::to_value(std::vector<se>{lit(0)})},
                           {"ends", migraphx::to_value(std::vector<se>{lit(-1)})}}),
        data,
        start,
        end);
    m.add_return({output});

    auto expected = p;
    run_pass(p);

    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_materializes_gather_concat_and_dyn_slice)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto ids   = m.add_parameter("ids", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto table = m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 4}}));
    auto gathered = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), table, ids);
    auto start =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
    auto end =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {2}});
    auto sliced = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", migraphx::to_value(std::vector<se>{lit(0)})},
                           {"ends", migraphx::to_value(std::vector<se>{lit(2)})}}),
        gathered,
        start,
        end);
    auto joined = m.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), sliced, sliced);
    auto output = m.add_instruction(migraphx::make_op("relu"), joined);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_table =
            sm.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 4}}));
        auto clone_ids = sm.add_parameter(
            "ids",
            migraphx::shape{migraphx::shape::int64_type, {dd{var("n", {clone.min, clone.max})}}});
        auto padded_ids =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_ids);
        auto clone_gather =
            sm.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), clone_table, padded_ids);
        auto clone_slice = sm.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}),
            clone_gather);
        auto clone_concat = sm.add_instruction(
            migraphx::make_op("concat", {{"axis", 1}}), clone_slice, clone_slice);
        auto clone_output = sm.add_instruction(migraphx::make_op("relu"), clone_concat);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_ids =
        expected_main.add_parameter("ids", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_ids},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_gathernd)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m      = *p.get_main_module();
    auto indices = m.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{lit(1)}, dd{n}, dd{lit(1)}}});
    auto table  = m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 4}}));
    auto output = m.add_instruction(migraphx::make_op("gathernd"), table, indices);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_table =
            sm.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 4}}));
        auto clone_indices = sm.add_parameter(
            "indices",
            migraphx::shape{migraphx::shape::int64_type,
                            {dd{lit(1)}, dd{var("n", {clone.min, clone.max})}, dd{lit(1)}}});
        auto padded_indices =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_indices);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("gathernd"), clone_table, padded_indices);
        sm.add_return({clone_output});
    });

    auto& expected_main   = *expected.get_main_module();
    auto expected_indices = expected_main.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{lit(1)}, dd{n}, dd{lit(1)}}});
    auto target_n = var("split_sym_dim_n_target", {1, 4}, {1, 2, 4});
    auto select   = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{n}, dd{lit(4)}},
                                                {target_n * 4, lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_indices},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_specializes_mixed_static_symbolic_concat)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto static_data =
        m.add_parameter("static_data", migraphx::shape{migraphx::shape::float_type, {2, 4}});
    auto symbolic_data = m.add_parameter(
        "symbolic_data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto output =
        m.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), static_data, symbolic_data);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_static_data =
            sm.add_parameter("static_data", migraphx::shape{migraphx::shape::float_type, {2, 4}});
        auto clone_symbolic_data =
            sm.add_parameter("symbolic_data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        clone_symbolic_data = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}),
                                                 clone_symbolic_data);
        auto clone_output   = sm.add_instruction(
            migraphx::make_op("concat", {{"axis", 0}}), clone_static_data, clone_symbolic_data);
        sm.add_return({clone_output});
    });

    auto& expected_main       = *expected.get_main_module();
    auto expected_static_data = expected_main.add_parameter(
        "static_data", migraphx::shape{migraphx::shape::float_type, {2, 4}});
    auto expected_symbolic_data = expected_main.add_parameter(
        "symbolic_data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{n + lit(2)}, dd{lit(4)}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_static_data, expected_symbolic_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_concat_past_present_is_noop)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m      = *p.get_main_module();
    auto present = m.add_parameter(
        "present",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(2)}, dd{n}, dd{lit(4)}}});
    auto seqlens = m.add_parameter("seqlens", {migraphx::shape::int32_type, {1}});
    auto past    = m.add_parameter(
        "past",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(2)}, dd{n}, dd{lit(4)}}});
    auto output = m.add_instruction(
        migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), present, seqlens, past);
    m.add_return({output});

    auto expected = p;
    run_pass(p);

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_concat_past_present_static_cache)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m      = *p.get_main_module();
    auto present = m.add_parameter(
        "present",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(2)}, dd{n}, dd{lit(4)}}});
    auto seqlens = m.add_parameter("seqlens", {migraphx::shape::int32_type, {1}});
    auto past    = m.add_parameter("past", {migraphx::shape::float_type, {1, 2, 4, 4}});
    auto output  = m.add_instruction(
        migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}), present, seqlens, past);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto present =
            sm.add_parameter("present",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{lit(2)}, dd{clone_n}, dd{lit(4)}}});
        auto seqlens = sm.add_parameter("seqlens", {migraphx::shape::int32_type, {1}});
        auto past    = sm.add_parameter("past", {migraphx::shape::float_type, {1, 2, 4, 4}});
        present = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), present);
        auto output =
            sm.add_instruction(migraphx::make_op("concat_past_present", {{"kv_num_heads", 2}}),
                               present,
                               seqlens,
                               past);
        sm.add_return({output});
    });

    auto& expected_main   = *expected.get_main_module();
    auto expected_present = expected_main.add_parameter(
        "present",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(2)}, dd{n}, dd{lit(4)}}});
    auto expected_seqlens =
        expected_main.add_parameter("seqlens", {migraphx::shape::int32_type, {1}});
    auto expected_past =
        expected_main.add_parameter("past", {migraphx::shape::float_type, {1, 2, 4, 4}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1, 2, 4, 4}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_past, expected_present, expected_seqlens},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_concat_past_present_rejects_compound_sequence)
{
    auto n = var("n", {0, 3}, {1});
    auto p = make_concat_past_present_program(
        dd{n + lit(1)}, migraphx::shape{migraphx::shape::float_type, {1, 2, 4, 4}});
    auto expected = p;

    run_pass(p);

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_concat_past_present_rejects_zero_sequence)
{
    auto n = var("n", {0, 4}, {2});
    auto p = make_concat_past_present_program(
        dd{n}, migraphx::shape{migraphx::shape::float_type, {1, 2, 4, 4}});
    auto expected = p;

    run_pass(p);

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_concat_past_present_rejects_insufficient_cache)
{
    auto n = var("n", {1, 8}, {4});
    auto p = make_concat_past_present_program(
        dd{n}, migraphx::shape{migraphx::shape::float_type, {1, 2, 4, 4}});
    auto expected = p;

    run_pass(p);

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_fill_range_and_scatter)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data_buffer =
        m.add_parameter("data_buffer", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto update_buffer =
        m.add_parameter("update_buffer", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto zero =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
    auto one =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}});
    auto start =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
    auto delta =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {1}});
    auto limit   = m.add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 1}}),
                                     data_buffer);
    auto indices = m.add_instruction(
        migraphx::make_op("dynamic_range", {{"output_dim", migraphx::to_value(dd{n})}}),
        start,
        limit,
        delta);
    indices      = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), indices);
    auto data    = m.add_instruction(migraphx::make_op("fill"), zero, data_buffer);
    auto updates = m.add_instruction(migraphx::make_op("fill"), one, update_buffer);
    auto output  = m.add_instruction(migraphx::make_op("scatternd_none"), data, indices, updates);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
        auto one = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}});
        migraphx::instruction_ref clone_start;
        migraphx::instruction_ref clone_delta;
        if(clone.min != clone.max)
        {
            clone_start = sm.add_literal(
                migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
            clone_delta = sm.add_literal(
                migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {1}});
        }
        auto clone_n    = var("n", {clone.min, clone.max});
        auto clone_data = sm.add_parameter(
            "data_buffer", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        auto clone_updates = sm.add_parameter(
            "update_buffer", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        auto clone_extent = add_expected_clone_extent(sm, n, n, clone, clone_data);

        std::vector<int64_t> range_indices_data(clone.max);
        std::iota(range_indices_data.begin(), range_indices_data.end(), 0);
        migraphx::instruction_ref range_indices;
        if(clone.min == clone.max)
        {
            // Constant indices with fixed extents are folded into a single literal
            range_indices = sm.add_literal(migraphx::literal{
                migraphx::shape{migraphx::shape::int64_type, {clone.max, 1}}, range_indices_data});
        }
        else
        {
            range_indices = sm.add_literal(migraphx::literal{
                migraphx::shape{migraphx::shape::int64_type, {clone.max}}, range_indices_data});
            auto starts   = sm.add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_start);
            auto deltas = sm.add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_delta);
            range_indices = sm.add_instruction(migraphx::make_op("mul"), range_indices, deltas);
            range_indices = sm.add_instruction(migraphx::make_op("add"), starts, range_indices);
            range_indices =
                sm.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), range_indices);
        }

        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto filled_data = sm.add_instruction(migraphx::make_op("fill"), zero, padded_data);
        auto padded_updates =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_updates);
        auto filled_updates = sm.add_instruction(migraphx::make_op("fill"), one, padded_updates);
        auto clone_output   = add_expected_scatternd(
            sm, filled_data, range_indices, filled_updates, {n}, n, n, clone, clone_extent);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data_buffer", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto expected_updates = expected_main.add_parameter(
        "update_buffer", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{n}}, {lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_updates},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_materializes_scatternd_with_static_indices)
{
    auto n = var("n", {1, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto indices = m.add_parameter("indices", {migraphx::shape::int64_type, {1, 1}});
    auto updates = m.add_parameter("updates", {migraphx::shape::float_type, {1, 4}});
    auto output  = m.add_instruction(migraphx::make_op("scatternd_none"), data, indices, updates);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n    = var("n", {clone.min, clone.max});
        auto clone_data = sm.add_parameter(
            "data", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(4)}}});
        auto clone_indices = sm.add_parameter("indices", {migraphx::shape::int64_type, {1, 1}});
        auto clone_updates = sm.add_parameter("updates", {migraphx::shape::float_type, {1, 4}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto normalized_indices =
            add_expected_index_normalization(sm, clone_indices, {n}, n, clone);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("scatternd_none"), padded_data, normalized_indices, clone_updates);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto expected_indices =
        expected_main.add_parameter("indices", {migraphx::shape::int64_type, {1, 1}});
    auto expected_updates =
        expected_main.add_parameter("updates", {migraphx::shape::float_type, {1, 4}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_indices, expected_updates},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_rewrites_padded_scatter_indices)
{
    auto n = var("n", {1, 4});
    migraphx::program p;
    auto& m      = *p.get_main_module();
    auto data    = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto indices = m.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{n}, dd{lit(1)}}});
    auto updates =
        m.add_parameter("updates", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto output = m.add_instruction(migraphx::make_op("scatternd_none"), data, indices, updates);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_data =
            sm.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        auto clone_indices = sm.add_parameter(
            "indices", migraphx::shape{migraphx::shape::int64_type, {dd{clone_n}, dd{lit(1)}}});
        auto clone_updates = sm.add_parameter(
            "updates", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto padded_indices =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_indices);
        auto padded_updates =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_updates);
        auto clone_output = add_expected_scatternd(
            sm, padded_data, padded_indices, padded_updates, {n}, n, n, clone);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto expected_indices = expected_main.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{n}, dd{lit(1)}}});
    auto expected_updates = expected_main.add_parameter(
        "updates", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{n}}, {lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_indices, expected_updates},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_rewrites_zero_depth_scatter_indices)
{
    auto m_dim = var("m", {1, 2});
    auto n     = var("n", {1, 4});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{m_dim}, dd{lit(2)}}});
    auto indices = m.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{n}, dd{lit(0)}}});
    auto updates = m.add_parameter(
        "updates", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{m_dim}, dd{lit(2)}}});
    auto output = m.add_instruction(migraphx::make_op("scatternd_none"), data, indices, updates);
    m.add_return({output});

    run_pass(p);

    struct scatter_clone_spec
    {
        clone_spec n;
        clone_spec m;
    };

    migraphx::program expected;
    std::vector<scatter_clone_spec> clones = {
        {{1, 1}, {1, 1}}, {{1, 1}, {2, 2}}, {{2, 4}, {1, 1}}, {{2, 4}, {2, 2}}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n    = var("n", {clone.n.min, clone.n.max});
        auto clone_m    = var("m", {clone.m.min, clone.m.max});
        auto clone_data = sm.add_parameter(
            "data", migraphx::shape{migraphx::shape::float_type, {dd{clone_m}, dd{lit(2)}}});
        auto clone_indices = sm.add_parameter(
            "indices", migraphx::shape{migraphx::shape::int64_type, {dd{clone_n}, dd{lit(0)}}});
        auto clone_updates = sm.add_parameter(
            "updates",
            migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{clone_m}, dd{lit(2)}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto padded_updates =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_updates);
        auto clone_output = add_expected_scatternd(
            sm, padded_data, clone_indices, padded_updates, {}, n, n, clone.n);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{m_dim}, dd{lit(2)}}});
    auto expected_indices = expected_main.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{n}, dd{lit(0)}}});
    auto expected_updates = expected_main.add_parameter(
        "updates", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{m_dim}, dd{lit(2)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{m_dim}, dd{lit(2)}}, {lit(2), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_indices, expected_updates},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_rewrites_scalar_zero_depth_scatter_indices)
{
    auto n = var("n", {1, 4});
    migraphx::program p;
    auto& m      = *p.get_main_module();
    auto data    = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type});
    auto indices = m.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{n}, dd{lit(0)}}});
    auto updates = m.add_parameter(
        "updates", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(1)}}});
    auto output = m.add_instruction(migraphx::make_op("scatternd_none"), data, indices, updates);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n       = var("n", {clone.min, clone.max});
        auto clone_data    = sm.add_parameter("data", migraphx::shape{migraphx::shape::float_type});
        auto clone_indices = sm.add_parameter(
            "indices", migraphx::shape{migraphx::shape::int64_type, {dd{clone_n}, dd{lit(0)}}});
        auto clone_updates = sm.add_parameter(
            "updates", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}, dd{lit(1)}}});
        auto padded_updates =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_updates);
        auto clone_output =
            add_expected_scatternd(sm, clone_data, clone_indices, padded_updates, {}, n, n, clone);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::float_type});
    auto expected_indices = expected_main.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{n}, dd{lit(0)}}});
    auto expected_updates = expected_main.add_parameter(
        "updates", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(1)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_indices, expected_updates},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_keeps_maybe_negative_scatter_at_boundary)
{
    auto data_count   = var("negative_scatter_data_count", {1, 4});
    auto update_count = var("negative_scatter_update_count", {1, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{data_count}}});
    auto indices = m.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{update_count}}});
    auto updates = m.add_parameter(
        "updates", migraphx::shape{migraphx::shape::float_type, {dd{update_count}}});
    auto scattered =
        m.add_instruction(migraphx::make_op("scatter_none", {{"axis", 0}}), data, indices, updates);
    m.add_return({scattered});

    run_pass(p);

    EXPECT(m.has_instruction(scattered));
    EXPECT(scattered->get_shape().any_of_dynamic());
}

TEST_CASE(split_sym_dim_materializes_attention_chain)
{
    auto sequence = var("sequence_length", {1, 4}, {2});
    migraphx::program p;
    auto& m  = *p.get_main_module();
    auto ids = m.add_parameter(
        "input_ids", migraphx::shape{migraphx::shape::int64_type, {dd{lit(1)}, dd{sequence}}});
    auto mask_buffer = m.add_parameter(
        "mask_buffer", migraphx::shape{migraphx::shape::float_type, {dd{sequence}}});
    auto update_buffer = m.add_parameter(
        "update_buffer", migraphx::shape{migraphx::shape::float_type, {dd{sequence}}});
    auto table  = m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 4}}));
    auto hidden = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), table, ids);
    auto key =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), hidden);
    auto scores = m.add_instruction(migraphx::make_op("dot"), hidden, key);

    auto start =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
    auto dimensions =
        m.add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 2}}), ids);
    auto sequence_index =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {1}});
    auto limit =
        m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), dimensions, sequence_index);
    auto delta = m.add_instruction(
        migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), dimensions);
    auto indices = m.add_instruction(
        migraphx::make_op("dynamic_range", {{"output_dim", migraphx::to_value(dd{sequence})}}),
        start,
        limit,
        delta);
    indices = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), indices);
    auto zero =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
    auto one =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}});
    auto mask_data = m.add_instruction(migraphx::make_op("fill"), zero, mask_buffer);
    auto updates   = m.add_instruction(migraphx::make_op("fill"), one, update_buffer);
    auto mask = m.add_instruction(migraphx::make_op("scatternd_none"), mask_data, indices, updates);
    mask      = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims",
              migraphx::to_value(std::vector<dd>{dd{lit(1)}, dd{sequence}, dd{sequence}})}}),
        std::vector<migraphx::instruction_ref>{mask, scores});
    scores       = m.add_instruction(migraphx::make_op("add"), scores, mask);
    auto probs   = m.add_instruction(migraphx::make_op("softmax", {{"axis", 2}}), scores);
    auto context = m.add_instruction(migraphx::make_op("dot"), probs, hidden);
    auto output  = m.add_instruction(migraphx::make_op("relu"), context);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto negative_infinity =
            sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}},
                                             {-std::numeric_limits<float>::infinity()}});
        auto zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
        auto contracted_zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
        auto one = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}});
        migraphx::instruction_ref clone_start;
        migraphx::instruction_ref clone_delta;
        if(clone.min != clone.max)
        {
            clone_start = sm.add_literal(
                migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
            clone_delta = sm.add_literal(
                migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {1}});
        }
        auto clone_table =
            sm.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 4}}));
        auto clone_sequence = var("sequence_length", {clone.min, clone.max});
        auto clone_ids      = sm.add_parameter(
            "input_ids",
            migraphx::shape{migraphx::shape::int64_type, {dd{lit(1)}, dd{clone_sequence}}});
        auto clone_mask_buffer = sm.add_parameter(
            "mask_buffer", migraphx::shape{migraphx::shape::float_type, {dd{clone_sequence}}});
        auto clone_update_buffer = sm.add_parameter(
            "update_buffer", migraphx::shape{migraphx::shape::float_type, {dd{clone_sequence}}});
        auto clone_extent = add_expected_clone_extent(sm, sequence, sequence, clone, clone_ids);

        auto padded_ids =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_ids);
        auto clone_hidden =
            sm.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), clone_table, padded_ids);
        auto clone_key = sm.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), clone_hidden);
        auto clone_scores = sm.add_instruction(migraphx::make_op("dot"), clone_hidden, clone_key);

        std::vector<int64_t> range_indices_data(clone.max);
        std::iota(range_indices_data.begin(), range_indices_data.end(), 0);
        migraphx::instruction_ref range_indices;
        if(clone.min == clone.max)
        {
            // Constant indices with fixed extents are folded into a single literal
            range_indices = sm.add_literal(migraphx::literal{
                migraphx::shape{migraphx::shape::int64_type, {clone.max, 1}}, range_indices_data});
        }
        else
        {
            range_indices = sm.add_literal(migraphx::literal{
                migraphx::shape{migraphx::shape::int64_type, {clone.max}}, range_indices_data});
            auto starts   = sm.add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_start);
            auto deltas = sm.add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_delta);
            range_indices = sm.add_instruction(migraphx::make_op("mul"), range_indices, deltas);
            range_indices = sm.add_instruction(migraphx::make_op("add"), starts, range_indices);
            range_indices =
                sm.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), range_indices);
        }

        auto padded_mask_buffer = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_mask_buffer);
        auto mask_data = sm.add_instruction(migraphx::make_op("fill"), zero, padded_mask_buffer);
        auto padded_update_buffer = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_update_buffer);
        auto mask_updates =
            sm.add_instruction(migraphx::make_op("fill"), one, padded_update_buffer);
        auto clone_mask = add_expected_scatternd(sm,
                                                 mask_data,
                                                 range_indices,
                                                 mask_updates,
                                                 {sequence},
                                                 sequence,
                                                 sequence,
                                                 clone,
                                                 clone_extent);
        clone_mask      = sm.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_lens", {std::size_t{1}, clone.max, clone.max}}}),
            clone_mask);
        clone_scores = sm.add_instruction(migraphx::make_op("add"), clone_scores, clone_mask);

        std::vector<int64_t> softmax_indices_data(clone.max);
        std::iota(softmax_indices_data.begin(), softmax_indices_data.end(), 0);
        auto softmax_indices = sm.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {clone.max}}, softmax_indices_data});
        clone_scores =
            add_mask(sm, clone_scores, softmax_indices, clone_extent, negative_infinity, 2);
        auto probabilities =
            sm.add_instruction(migraphx::make_op("softmax", {{"axis", 2}}), clone_scores);
        auto masked_hidden =
            add_mask(sm, clone_hidden, softmax_indices, clone_extent, contracted_zero, 1);
        auto context = sm.add_instruction(migraphx::make_op("dot"), probabilities, masked_hidden);
        auto clone_output = sm.add_instruction(migraphx::make_op("relu"), context);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_ids   = expected_main.add_parameter(
        "input_ids", migraphx::shape{migraphx::shape::int64_type, {dd{lit(1)}, dd{sequence}}});
    auto expected_mask_buffer = expected_main.add_parameter(
        "mask_buffer", migraphx::shape{migraphx::shape::float_type, {dd{sequence}}});
    auto expected_update_buffer = expected_main.add_parameter(
        "update_buffer", migraphx::shape{migraphx::shape::float_type, {dd{sequence}}});
    auto target_sequence = var("split_sym_dim_sequence_length_target", {1, 4}, {1, 2, 4});
    auto select          = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{sequence}, dd{lit(4)}},
                                                {target_sequence * 4, lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{
            expected_ids, expected_mask_buffer, expected_update_buffer},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_clones_fixed_shape_dependencies_into_cases)
{
    auto sequence = var("sequence_length", {1, 4}, {2});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto input = m.add_parameter(
        "input", migraphx::shape{migraphx::shape::float_type, {dd{sequence}, dd{lit(4)}}});
    auto dims =
        m.add_instruction(migraphx::make_op("dimensions_of", {{"start", 1}, {"end", 2}}), input);
    auto extent = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), dims);
    auto scale = m.add_instruction(migraphx::make_op("sqrt"), extent);
    scale      = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{sequence}, dd{lit(4)}})}}),
        std::vector<migraphx::instruction_ref>{scale, input});
    auto output = m.add_instruction(migraphx::make_op("mul"), input, scale);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_sequence = var("sequence_length", {clone.min, clone.max});
        auto clone_input    = sm.add_parameter(
            "input",
            migraphx::shape{migraphx::shape::float_type, {dd{clone_sequence}, dd{lit(4)}}});
        auto clone_extent = sm.add_parameter("#split_sym_dim_input_0_0",
                                             migraphx::shape{migraphx::shape::int64_type, {1}});
        auto clone_scale  = sm.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
            clone_extent);
        clone_scale = sm.add_instruction(migraphx::make_op("sqrt"), clone_scale);
        clone_scale = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max, std::size_t{4}}}}),
            clone_scale);
        auto padded_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output = sm.add_instruction(migraphx::make_op("mul"), padded_input, clone_scale);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "input", migraphx::shape{migraphx::shape::float_type, {dd{sequence}, dd{lit(4)}}});
    auto expected_extent = expected_main.add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(std::vector<se>{lit(4)})}}),
        expected_input);
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{sequence}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_extent, expected_input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    auto selections = migraphx::find_all(migraphx::iterator_for(m),
                                         [](auto ins) { return ins->name() == "select_module"; });
    EXPECT(selections.size() == 1);
    EXPECT(migraphx::all_of(p.get_modules(), [&](auto* module) {
        if(module == p.get_main_module())
            return true;
        return migraphx::none_of(*module, [](const auto& ins) {
            return not migraphx::starts_with(ins.name(), "@") and ins.get_shape().dynamic();
        });
    }));
}

TEST_CASE(split_sym_dim_resolves_symbolic_shape_queries_without_model_compute)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto ids   = m.add_parameter("ids", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto table = m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 4}}));
    auto gathered = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), table, ids);
    auto dims =
        m.add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 2}}), gathered);
    m.add_return({dims});

    run_pass(p);

    migraphx::program expected;
    auto& expected_main = *expected.get_main_module();
    auto expected_ids =
        expected_main.add_parameter("ids", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto expected_dims = expected_main.add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(std::vector<se>{n, lit(4)})}}),
        expected_ids);
    expected_main.add_return({expected_dims});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_folds_constant_scalar_shape_projection_without_as_shape)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto input =
        m.add_parameter("input", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto dims = m.add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(std::vector<se>{n, lit(81)})}}),
        input);
    auto index = m.add_literal(
        migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}, {0}}, {int64_t{1}}});
    auto projection = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), dims, index);
    m.add_return({projection});

    run_pass(p);

    migraphx::program expected;
    auto& expected_main = *expected.get_main_module();
    expected_main.add_parameter("input",
                                migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto expected_output = expected_main.add_literal(
        migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}, {0}}, {int64_t{81}}});
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_resolves_eval_expr_from_intermediate_instruction)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto ids   = m.add_parameter("ids", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto table = m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {8, 4}}));
    auto gathered = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), table, ids);
    auto dims     = m.add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(std::vector<se>{n, lit(4)})}}),
        gathered);
    m.add_return({dims});

    run_pass(p);

    migraphx::program expected;
    auto& expected_main = *expected.get_main_module();
    auto expected_ids =
        expected_main.add_parameter("ids", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto expected_dims = expected_main.add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(std::vector<se>{n, lit(4)})}}),
        expected_ids);
    expected_main.add_return({expected_dims});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_preserves_shape_query_without_direct_root)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto input =
        m.add_parameter("input", migraphx::shape{migraphx::shape::float_type, {dd{n + 1}}});
    auto dims =
        m.add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 1}}), input);
    m.add_return({dims});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_applies_clone_cap_per_block)
{
    auto n     = var("n", {1, 4}, {2});
    auto m_dim = var("m", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x0 =
        m.add_parameter("x0", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto x1 = m.add_parameter(
        "x1", migraphx::shape{migraphx::shape::float_type, {dd{m_dim}, dd{lit(4)}}});
    auto y0 = m.add_instruction(migraphx::make_op("relu"), x0);
    auto y1 = m.add_instruction(migraphx::make_op("relu"), x1);
    m.add_return({y0, y1});

    run_pass(p, 4);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto n_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input =
            sm.add_parameter("x0",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        auto pad    = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto output = sm.add_instruction(migraphx::make_op("relu"), pad);
        sm.add_return({output});
    });
    auto m_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        auto input =
            sm.add_parameter("x1",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("m", {clone.min, clone.max})}, dd{lit(4)}}});
        auto pad    = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto output = sm.add_instruction(migraphx::make_op("relu"), pad);
        sm.add_return({output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x0    = expected_main.add_parameter(
        "x0", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto expected_x1 = expected_main.add_parameter(
        "x1", migraphx::shape{migraphx::shape::float_type, {dd{m_dim}, dd{lit(4)}}});

    auto select_n = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{n}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_x0},
        n_modules);
    auto output_n = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), select_n);

    auto select_m = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{m_dim}, dd{lit(4)}}, {lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_x1},
        m_modules);
    auto output_m = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), select_m);
    expected_main.add_return({output_n, output_m});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_mixed_range_parameter_is_noop)
{
    auto n = var("n", {1, 4}, {2, 4});
    migraphx::program p;
    auto& m       = *p.get_main_module();
    auto symbolic = m.add_parameter(
        "symbolic", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto ranged =
        m.add_parameter("ranged", migraphx::shape{migraphx::shape::float_type, {{1, 4}, {4, 4}}});
    auto y0 = m.add_instruction(migraphx::make_op("relu"), symbolic);
    auto y1 = m.add_instruction(migraphx::make_op("relu"), ranged);
    m.add_return({y0, y1});

    auto expected = p;
    run_pass(p);
    EXPECT(p == expected);
}

TEST_CASE(split_sym_dim_keeps_literals_in_clones)
{
    auto n = var("n", {1, 4}, {2, 4});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto input = m.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(1)}, dd{lit(5)}, dd{lit(5)}}});
    auto weights =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 3, 3}}));
    auto conv = m.add_instruction(migraphx::make_op("convolution"), input, weights);
    m.add_return({conv});
    run_pass(p);

    migraphx::program expected;
    migraphx::shape weights_shape{migraphx::shape::float_type, {1, 1, 3, 3}};
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_input = sm.add_parameter(
            "data",
            migraphx::shape{
                migraphx::shape::float_type,
                {dd{var("n", {clone.min, clone.max})}, dd{lit(1)}, dd{lit(5)}, dd{lit(5)}}});
        auto clone_weights = sm.add_literal(migraphx::generate_literal(weights_shape));
        auto pad =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto output = sm.add_instruction(migraphx::make_op("convolution"), pad, clone_weights);
        sm.add_return({output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(1)}, dd{lit(5)}, dd{lit(5)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{n}, dd{lit(1)}, dd{lit(3)}, dd{lit(3)}},
                                                {lit(9), lit(9), lit(3), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        modules);
    auto output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_coalesces_spatial_cnn)
{
    auto spatial = var("spatial", {8, 16}, {12});

    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter("image",
                              migraphx::shape{migraphx::shape::float_type,
                                              {dd{lit(1)}, dd{lit(3)}, dd{spatial}, dd{spatial}}});
    auto w0 =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {4, 3, 3, 3}}));
    auto w1 =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {6, 4, 3, 3}}));

    auto conv0 = m.add_instruction(migraphx::make_op("convolution"), x, w0);
    auto relu0 = m.add_instruction(migraphx::make_op("relu"), conv0);
    auto conv1 = m.add_instruction(migraphx::make_op("convolution"), relu0, w1);
    auto relu1 = m.add_instruction(migraphx::make_op("relu"), conv1);
    auto pool  = m.add_instruction(migraphx::make_op("pooling",
                                                     {{"mode", migraphx::op::pooling_mode::max},
                                                      {"padding", {0, 0}},
                                                      {"stride", {2, 2}},
                                                      {"lengths", {2, 2}}}),
                                   relu1);
    m.add_return({pool});

    run_pass(p);

    migraphx::program expected;
    migraphx::shape w0_shape{migraphx::shape::float_type, {4, 3, 3, 3}};
    migraphx::shape w1_shape{migraphx::shape::float_type, {6, 4, 3, 3}};
    std::vector<clone_spec> clones = {{8, 8}, {9, 12}, {13, 16}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_spatial = var("spatial", {clone.min, clone.max});
        auto input         = sm.add_parameter(
            "image",
            migraphx::shape{migraphx::shape::float_type,
                            {dd{lit(1)}, dd{lit(3)}, dd{clone_spatial}, dd{clone_spatial}}});
        auto clone_w0 = sm.add_literal(migraphx::generate_literal(w0_shape));
        auto clone_w1 = sm.add_literal(migraphx::generate_literal(w1_shape));
        auto pad   = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto conv0 = sm.add_instruction(migraphx::make_op("convolution"), pad, clone_w0);
        auto relu0 = sm.add_instruction(migraphx::make_op("relu"), conv0);
        auto conv1 = sm.add_instruction(migraphx::make_op("convolution"), relu0, clone_w1);
        auto relu1 = sm.add_instruction(migraphx::make_op("relu"), conv1);
        auto output =
            sm.add_instruction(migraphx::make_op("pooling",
                                                 {{"mode", migraphx::op::pooling_mode::max},
                                                  {"padding", {0, 0}},
                                                  {"stride", {2, 2}},
                                                  {"lengths", {2, 2}}}),
                               relu1);
        sm.add_return({output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "image",
        migraphx::shape{migraphx::shape::float_type,
                        {dd{lit(1)}, dd{lit(3)}, dd{spatial}, dd{spatial}}});
    auto target_spatial = var("split_sym_dim_spatial_target", {8, 16}, {8, 12, 16});
    auto output_extent  = (target_spatial - 6) / 2 + 1;
    auto real_extent    = (spatial - 6) / 2 + 1;
    auto select         = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type,
                                  {dd{lit(1)}, dd{lit(6)}, dd{real_extent}, dd{real_extent}},
                                  {lit(6) * output_extent * output_extent,
                                   output_extent * output_extent,
                                   output_extent,
                                   lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_preserves_compound_mask_extent)
{
    auto sequence = var("sequence", {4, 16}, {8});

    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{sequence}}});
    auto weights =
        m.add_literal(migraphx::generate_literal({migraphx::shape::float_type, {1, 1, 3}}));
    auto conv = m.add_instruction(
        migraphx::make_op("convolution", {{"padding", {0}}, {"stride", {1}}, {"dilation", {1}}}),
        x,
        weights);
    auto output = m.add_instruction(migraphx::make_op("softmax", {{"axis", 2}}), conv);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    migraphx::shape weights_shape{migraphx::shape::float_type, {1, 1, 3}};
    std::vector<clone_spec> clones = {{4, 4}, {5, 8}, {9, 16}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto negative_infinity =
            sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}},
                                             {-std::numeric_limits<float>::infinity()}});
        std::vector<int64_t> indices_data(clone.max - 2);
        std::iota(indices_data.begin(), indices_data.end(), 0);
        auto indices        = sm.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {clone.max - 2}}, indices_data});
        auto clone_sequence = var("sequence", {clone.min, clone.max});
        auto input =
            sm.add_parameter("x",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{lit(1)}, dd{clone_sequence}}});
        auto clone_weights = sm.add_literal(migraphx::generate_literal(weights_shape));
        auto pad = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto convolution = sm.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {0}}, {"stride", {1}}, {"dilation", {1}}}),
            pad,
            clone_weights);
        auto extent       = add_expected_clone_extent(sm, sequence - 2, sequence, clone, input);
        auto masked       = add_mask(sm, convolution, indices, extent, negative_infinity, 2);
        auto clone_output = sm.add_instruction(migraphx::make_op("softmax", {{"axis", 2}}), masked);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{sequence}}});
    auto target_sequence = var("split_sym_dim_sequence_target", {4, 16}, {4, 8, 16});
    auto target_extent   = target_sequence - 2;
    auto select          = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(1)}, dd{lit(1)}, dd{sequence - 2}},
                                                {target_extent, target_extent, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_freezes_fixed_roots_in_mask_extents)
{
    auto sequence = var("sequence", {4, 8}, {6});
    auto kernel   = var("kernel", {3, 3});
    migraphx::program p;
    auto& m    = *p.get_main_module();
    auto input = m.add_parameter(
        "input",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{sequence}}});
    auto weights = m.add_parameter(
        "weights",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{kernel}}});
    auto conv = m.add_instruction(
        migraphx::make_op("convolution", {{"padding", {0}}, {"stride", {1}}, {"dilation", {1}}}),
        input,
        weights);
    auto output = m.add_instruction(migraphx::make_op("softmax", {{"axis", 2}}), conv);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    migraphx::shape weights_shape{migraphx::shape::float_type, {1, 1, 3}};
    std::vector<clone_spec> clones = {{4, 4}, {5, 6}, {7, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto negative_infinity =
            sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}},
                                             {-std::numeric_limits<float>::infinity()}});
        std::vector<int64_t> indices_data(clone.max - 2);
        std::iota(indices_data.begin(), indices_data.end(), 0);
        auto indices        = sm.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {clone.max - 2}}, indices_data});
        auto clone_sequence = var("sequence", {clone.min, clone.max});
        auto clone_weights  = sm.add_parameter("weights", weights_shape);
        auto clone_input =
            sm.add_parameter("input",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{lit(1)}, dd{clone_sequence}}});
        auto padded_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto padded_weights =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_weights);
        auto convolution = sm.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {0}}, {"stride", {1}}, {"dilation", {1}}}),
            padded_input,
            padded_weights);

        migraphx::instruction_ref extent;
        if(clone.min == clone.max)
        {
            extent = sm.add_literal(migraphx::literal{
                migraphx::shape{migraphx::shape::int64_type, {1}}, {int64_t(clone.min - 2)}});
        }
        else
        {
            extent = sm.add_instruction(
                migraphx::make_op(
                    "eval_expr_from_shape",
                    {{"expressions", migraphx::to_value(std::vector<se>{sequence - 2})}}),
                clone_weights,
                clone_input);
        }
        auto masked       = add_mask(sm, convolution, indices, extent, negative_infinity, 2);
        auto clone_output = sm.add_instruction(migraphx::make_op("softmax", {{"axis", 2}}), masked);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "input",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{sequence}}});
    auto expected_weights = expected_main.add_parameter(
        "weights",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}, dd{kernel}}});
    auto target_sequence = var("split_sym_dim_sequence_target", {4, 8}, {4, 6, 8});
    auto target_extent   = target_sequence - 2;
    auto select          = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type,
                                  {dd{lit(1)}, dd{lit(1)}, dd{-kernel + sequence + 1}},
                                  {target_extent, target_extent, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input, expected_weights},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_specializes_transformer_core)
{
    auto sequence = var("sequence", {4, 16}, {8});
    auto c2       = lit(2);
    auto c8       = lit(8);

    migraphx::program p;
    auto& m = *p.get_main_module();
    auto q  = m.add_parameter(
        "query", migraphx::shape{migraphx::shape::float_type, {dd{c2}, dd{sequence}, dd{c8}}});
    auto kt = m.add_parameter(
        "key_transposed",
        migraphx::shape{migraphx::shape::float_type, {dd{c2}, dd{c8}, dd{sequence}}});
    auto v = m.add_parameter(
        "value", migraphx::shape{migraphx::shape::float_type, {dd{c2}, dd{sequence}, dd{c8}}});
    auto scores   = m.add_instruction(migraphx::make_op("dot"), q, kt);
    auto context  = m.add_instruction(migraphx::make_op("dot"), scores, v);
    auto residual = m.add_instruction(migraphx::make_op("add"), context, q);
    auto output   = m.add_instruction(migraphx::make_op("relu"), residual);
    m.add_return({output});
    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{4, 4}, {5, 8}, {9, 16}};
    auto modules        = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
        std::vector<int64_t> indices_data(clone.max);
        std::iota(indices_data.begin(), indices_data.end(), 0);
        auto indices        = sm.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {clone.max}}, indices_data});
        auto clone_sequence = var("sequence", {clone.min, clone.max});
        auto value =
            sm.add_parameter("value",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(2)}, dd{clone_sequence}, dd{lit(8)}}});
        auto query =
            sm.add_parameter("query",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(2)}, dd{clone_sequence}, dd{lit(8)}}});
        auto key = sm.add_parameter("key_transposed",
                                    migraphx::shape{migraphx::shape::float_type,
                                                    {dd{lit(2)}, dd{lit(8)}, dd{clone_sequence}}});

        auto padded_query =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), query);
        auto padded_key =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), key);
        auto scores = sm.add_instruction(migraphx::make_op("dot"), padded_query, padded_key);
        auto padded_value =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), value);
        auto extent        = add_expected_clone_extent(sm, sequence, sequence, clone, query);
        auto masked_scores = add_mask(sm, scores, indices, extent, zero, 2);
        auto masked_value  = add_mask(sm, padded_value, indices, extent, zero, 1);
        auto context  = sm.add_instruction(migraphx::make_op("dot"), masked_scores, masked_value);
        auto residual = sm.add_instruction(migraphx::make_op("add"), context, padded_query);
        auto output   = sm.add_instruction(migraphx::make_op("relu"), residual);
        sm.add_return({output});
    });
    auto& expected_main = *expected.get_main_module();
    auto query          = expected_main.add_parameter(
        "query",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(2)}, dd{sequence}, dd{lit(8)}}});
    auto key = expected_main.add_parameter(
        "key_transposed",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(2)}, dd{lit(8)}, dd{sequence}}});
    auto value = expected_main.add_parameter(
        "value",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(2)}, dd{sequence}, dd{lit(8)}}});
    auto target_sequence = var("split_sym_dim_sequence_target", {4, 16}, {4, 8, 16});
    auto select          = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(2)}, dd{sequence}, dd{lit(8)}},
                                                {target_sequence * 8, lit(8), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{key, query, value},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_specializes_transformer)
{
    auto sequence = var("sequence", {4, 16}, {8});
    auto c2       = lit(2);
    auto c8       = lit(8);

    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{c2}, dd{sequence}, dd{c8}}});
    migraphx::shape input_weight_shape{migraphx::shape::float_type, {2, 8, 8}};
    auto wq = m.add_literal(migraphx::generate_literal(input_weight_shape, 0));
    auto wk = m.add_literal(migraphx::generate_literal(input_weight_shape, 1));
    auto wv = m.add_literal(migraphx::generate_literal(input_weight_shape, 2));
    auto wo = m.add_literal(migraphx::generate_literal(input_weight_shape, 3));

    auto q  = m.add_instruction(migraphx::make_op("dot"), x, wq);
    auto k  = m.add_instruction(migraphx::make_op("dot"), x, wk);
    auto v  = m.add_instruction(migraphx::make_op("dot"), x, wv);
    auto kt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), k);
    auto scores  = m.add_instruction(migraphx::make_op("dot"), q, kt);
    auto probs   = m.add_instruction(migraphx::make_op("softmax", {{"axis", 2}}), scores);
    auto context = m.add_instruction(migraphx::make_op("dot"), probs, v);
    auto proj    = m.add_instruction(migraphx::make_op("dot"), context, wo);
    auto output  = m.add_instruction(migraphx::make_op("add"), proj, x);
    m.add_return({output});
    run_pass(p);

    migraphx::program expected;
    migraphx::shape weight_shape{migraphx::shape::float_type, {2, 8, 8}};
    std::vector<clone_spec> clones = {{4, 4}, {5, 8}, {9, 16}};
    auto modules        = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
        auto negative_infinity =
            sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}},
                                             {-std::numeric_limits<float>::infinity()}});
        std::vector<int64_t> indices_data(clone.max);
        std::iota(indices_data.begin(), indices_data.end(), 0);
        auto indices        = sm.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {clone.max}}, indices_data});
        auto clone_sequence = var("sequence", {clone.min, clone.max});
        auto input =
            sm.add_parameter("x",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(2)}, dd{clone_sequence}, dd{lit(8)}}});
        auto wq = sm.add_literal(migraphx::generate_literal(weight_shape, 0));
        auto wk = sm.add_literal(migraphx::generate_literal(weight_shape, 1));
        auto wv = sm.add_literal(migraphx::generate_literal(weight_shape, 2));
        auto wo = sm.add_literal(migraphx::generate_literal(weight_shape, 3));

        auto padded = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto query  = sm.add_instruction(migraphx::make_op("dot"), padded, wq);
        auto key    = sm.add_instruction(migraphx::make_op("dot"), padded, wk);
        auto value  = sm.add_instruction(migraphx::make_op("dot"), padded, wv);
        auto key_transposed =
            sm.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), key);
        auto scores        = sm.add_instruction(migraphx::make_op("dot"), query, key_transposed);
        auto extent        = add_expected_clone_extent(sm, sequence, sequence, clone, input);
        auto masked_scores = add_mask(sm, scores, indices, extent, negative_infinity, 2);
        auto probabilities =
            sm.add_instruction(migraphx::make_op("softmax", {{"axis", 2}}), masked_scores);
        auto masked_value = add_mask(sm, value, indices, extent, zero, 1);
        auto context    = sm.add_instruction(migraphx::make_op("dot"), probabilities, masked_value);
        auto projection = sm.add_instruction(migraphx::make_op("dot"), context, wo);
        auto output     = sm.add_instruction(migraphx::make_op("add"), projection, padded);
        sm.add_return({output});
    });
    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{lit(2)}, dd{sequence}, dd{lit(8)}}});
    auto target_sequence = var("split_sym_dim_sequence_target", {4, 16}, {4, 8, 16});
    auto select          = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(2)}, dd{sequence}, dd{lit(8)}},
                                                {target_sequence * 8, lit(8), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_masks_contraction_operands_independently)
{
    auto sequence = var("sequence", {1, 8}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto scores =
        m.add_parameter("scores",
                        migraphx::shape{migraphx::shape::float_type,
                                        {dd{lit(1)}, dd{lit(1)}, dd{sequence}, dd{sequence}}});
    auto a = m.add_parameter("a",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{lit(1)}, dd{sequence}, dd{lit(4)}}});
    auto b = m.add_parameter("b",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{lit(1)}, dd{sequence}, dd{lit(4)}}});
    auto probabilities = m.add_instruction(migraphx::make_op("softmax", {{"axis", 3}}), scores);
    auto values        = m.add_instruction(migraphx::make_op("div"), a, b);
    auto output        = m.add_instruction(migraphx::make_op("dot"), probabilities, values);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
        auto negative_infinity =
            sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}},
                                             {-std::numeric_limits<float>::infinity()}});
        std::vector<int64_t> indices_data(clone.max);
        std::iota(indices_data.begin(), indices_data.end(), 0);
        auto indices        = sm.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {clone.max}}, indices_data});
        auto clone_sequence = var("sequence", {clone.min, clone.max});
        auto clone_a        = sm.add_parameter(
            "a",
            migraphx::shape{migraphx::shape::float_type,
                            {dd{lit(1)}, dd{lit(1)}, dd{clone_sequence}, dd{lit(4)}}});
        auto clone_b = sm.add_parameter(
            "b",
            migraphx::shape{migraphx::shape::float_type,
                            {dd{lit(1)}, dd{lit(1)}, dd{clone_sequence}, dd{lit(4)}}});
        auto clone_scores = sm.add_parameter(
            "scores",
            migraphx::shape{migraphx::shape::float_type,
                            {dd{lit(1)}, dd{lit(1)}, dd{clone_sequence}, dd{clone_sequence}}});

        auto padded_scores =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_scores);
        auto extent        = add_expected_clone_extent(sm, sequence, sequence, clone, clone_scores);
        auto masked_scores = add_mask(sm, padded_scores, indices, extent, negative_infinity, 3);
        auto clone_probabilities =
            sm.add_instruction(migraphx::make_op("softmax", {{"axis", 3}}), masked_scores);
        auto padded_a =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_a);
        auto padded_b =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_b);
        auto clone_values  = sm.add_instruction(migraphx::make_op("div"), padded_a, padded_b);
        auto masked_values = add_mask(sm, clone_values, indices, extent, zero, 2);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("dot"), clone_probabilities, masked_values);
        sm.add_return({clone_output});
    });

    auto& expected_main  = *expected.get_main_module();
    auto expected_scores = expected_main.add_parameter(
        "scores",
        migraphx::shape{migraphx::shape::float_type,
                        {dd{lit(1)}, dd{lit(1)}, dd{sequence}, dd{sequence}}});
    auto expected_a = expected_main.add_parameter(
        "a",
        migraphx::shape{migraphx::shape::float_type,
                        {dd{lit(1)}, dd{lit(1)}, dd{sequence}, dd{lit(4)}}});
    auto expected_b = expected_main.add_parameter(
        "b",
        migraphx::shape{migraphx::shape::float_type,
                        {dd{lit(1)}, dd{lit(1)}, dd{sequence}, dd{lit(4)}}});
    auto target_sequence = var("split_sym_dim_sequence_target", {1, 8}, {1, 2, 8});
    auto select          = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type,
                                  {dd{lit(1)}, dd{lit(1)}, dd{sequence}, dd{lit(4)}},
                                  {target_sequence * 4, target_sequence * 4, lit(4), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_a, expected_b, expected_scores},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_keeps_softmax_mask_off_contract_axis)
{
    auto sequence = var("sequence", {4, 16}, {8});
    auto c2       = lit(2);
    auto c8       = lit(8);

    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{c2}, dd{sequence}, dd{sequence}}});
    auto value = m.add_parameter(
        "value", migraphx::shape{migraphx::shape::float_type, {dd{c2}, dd{sequence}, dd{c8}}});
    auto probs  = m.add_instruction(migraphx::make_op("softmax", {{"axis", 1}}), x);
    auto output = m.add_instruction(migraphx::make_op("dot"), probs, value);
    m.add_return({output});
    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{4, 4}, {5, 8}, {9, 16}};
    auto modules        = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {0.0f}});
        auto negative_infinity =
            sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}},
                                             {-std::numeric_limits<float>::infinity()}});
        std::vector<int64_t> indices_data(clone.max);
        std::iota(indices_data.begin(), indices_data.end(), 0);
        auto indices        = sm.add_literal(migraphx::literal{
            migraphx::shape{migraphx::shape::int64_type, {clone.max}}, indices_data});
        auto clone_sequence = var("sequence", {clone.min, clone.max});
        auto input =
            sm.add_parameter("x",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(2)}, dd{clone_sequence}, dd{clone_sequence}}});
        auto value =
            sm.add_parameter("value",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(2)}, dd{clone_sequence}, dd{lit(8)}}});

        auto padded_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto extent       = add_expected_clone_extent(sm, sequence, sequence, clone, input);
        auto masked_input = add_mask(sm, padded_input, indices, extent, negative_infinity, 1);
        auto probabilities =
            sm.add_instruction(migraphx::make_op("softmax", {{"axis", 1}}), masked_input);
        auto padded_value =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), value);
        auto masked_probabilities = add_mask(sm, probabilities, indices, extent, zero, 2);
        auto masked_value         = add_mask(sm, padded_value, indices, extent, zero, 1);
        auto output =
            sm.add_instruction(migraphx::make_op("dot"), masked_probabilities, masked_value);
        sm.add_return({output});
    });
    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "x",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(2)}, dd{sequence}, dd{sequence}}});
    auto expected_value = expected_main.add_parameter(
        "value",
        migraphx::shape{migraphx::shape::float_type, {dd{lit(2)}, dd{sequence}, dd{lit(8)}}});
    auto target_sequence = var("split_sym_dim_sequence_target", {4, 16}, {4, 8, 16});
    auto select          = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(2)}, dd{sequence}, dd{lit(8)}},
                                                {target_sequence * 8, lit(8), lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_value, input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_output_slice_uses_parameter_and_data_root_sources)
{
    auto width = var("width", {1, 2});
    auto count = var("count", {0, 2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{width}, dd{lit(1)}}});
    auto condition = m.add_parameter("condition", migraphx::shape{migraphx::shape::bool_type, {2}});
    auto nonzero   = m.add_instruction(migraphx::make_op("nonzero"), condition);
    auto indices = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
    auto num_nonzero =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
    auto starts =
        m.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
    auto selected_root = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
        indices,
        starts,
        num_nonzero);
    auto scalar =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}});
    auto output = m.add_instruction(
        migraphx::make_op(
            "multibroadcast",
            {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{width}, dd{count}})}}),
        scalar,
        selected_root,
        x);
    m.add_return({output});

    run_pass(p);

    struct mixed_clone_spec
    {
        std::size_t width;
        clone_spec count;
    };

    migraphx::program expected;
    std::vector<mixed_clone_spec> clones = {{1, {0, 1}}, {1, {2, 2}}, {2, {0, 1}}, {2, {2, 2}}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto scalar = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {1.0f}});
        migraphx::shape selected_shape;
        if(clone.count.min == clone.count.max)
        {
            selected_shape = {migraphx::shape::int64_type, {1, clone.count.max}, {2, 1}};
        }
        else
        {
            selected_shape = {migraphx::shape::int64_type,
                              {dd{lit(1)}, dd{var("count", {clone.count.min, clone.count.max})}},
                              {lit(2), lit(1)}};
        }
        sm.add_parameter("#split_sym_dim_input_0_1", selected_shape);
        sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {clone.width, 1}});
        auto clone_output = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.width, clone.count.max}}}),
            scalar);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x     = expected_main.add_parameter(
        "x", migraphx::shape{migraphx::shape::float_type, {dd{width}, dd{lit(1)}}});
    auto expected_condition =
        expected_main.add_parameter("condition", migraphx::shape{migraphx::shape::bool_type, {2}});
    auto expected_nonzero =
        expected_main.add_instruction(migraphx::make_op("nonzero"), expected_condition);
    auto expected_indices = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), expected_nonzero);
    auto expected_count = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 1}}), expected_nonzero);
    auto expected_starts = expected_main.add_literal(
        migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
    auto expected_selected = expected_main.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
        expected_indices,
        expected_starts,
        expected_count);
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{width}, dd{count}}, {lit(0), lit(0)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_selected, expected_x},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_submodule_reads_outer_value)
{
    auto count = var("nonzero_count", {0, 4});
    migraphx::shape si{migraphx::shape::int64_type, {1}};
    migraphx::shape sc{migraphx::shape::bool_type, {1}};
    migraphx::program p;
    {
        auto& m      = *p.get_main_module();
        auto data    = m.add_parameter("data", migraphx::shape{migraphx::shape::bool_type, {4}});
        auto b       = m.add_parameter("b", migraphx::shape{migraphx::shape::float_type, {4}});
        auto source  = m.add_instruction(migraphx::make_op("relu"), b);
        auto in_iter = m.add_literal(migraphx::literal(si, {2}));
        auto in_cond = m.add_literal(migraphx::literal(sc, {true}));

        auto* body = p.create_module("loop_body");
        body->add_parameter("iter_num", si);
        auto cond    = body->add_parameter("cond", sc);
        auto nonzero = body->add_instruction(migraphx::make_op("nonzero"), data);
        auto indices =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
        auto num_nonzero =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
        auto starts = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto selected = body->add_instruction(
            migraphx::make_op("dyn_slice",
                              {{"axes", {1}},
                               {"starts", {0}},
                               {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
            indices,
            starts,
            num_nonzero);
        auto idx = body->add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), selected);
        auto gathered =
            body->add_instruction(migraphx::make_op("gather", {{"axis", 0}}), source, idx);
        auto result =
            body->add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), gathered);
        body->add_return({cond, result});
        auto loop = m.add_instruction(
            migraphx::make_op("loop", {{"max_iterations", 2}}), {in_iter, in_cond}, {body});
        m.add_return(
            {m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), loop)});
    }
    run_pass(p);

    migraphx::program expected;
    {
        auto& m      = *expected.get_main_module();
        auto data    = m.add_parameter("data", migraphx::shape{migraphx::shape::bool_type, {4}});
        auto b       = m.add_parameter("b", migraphx::shape{migraphx::shape::float_type, {4}});
        auto source  = m.add_instruction(migraphx::make_op("relu"), b);
        auto in_iter = m.add_literal(migraphx::literal(si, {2}));
        auto in_cond = m.add_literal(migraphx::literal(sc, {true}));

        auto* body = expected.create_module("loop_body");
        body->add_parameter("iter_num", si);
        auto cond    = body->add_parameter("cond", sc);
        auto nonzero = body->add_instruction(migraphx::make_op("nonzero"), data);
        auto indices =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
        auto num_nonzero =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
        auto starts = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto selected = body->add_instruction(
            migraphx::make_op("dyn_slice",
                              {{"axes", {1}},
                               {"starts", {0}},
                               {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
            indices,
            starts,
            num_nonzero);
        migraphx::shape source_shape{migraphx::shape::float_type, {4}};
        migraphx::shape output_shape{migraphx::shape::float_type, {dd{count}}, {lit(1)}};
        std::vector<clone_spec> clones = {{0, 1}, {2, 4}};
        std::vector<migraphx::module_ref> modules;
        std::transform(
            clones.begin(), clones.end(), std::back_inserter(modules), [&](const auto& clone) {
                auto* sm          = expected.create_module("loop_body:split_sym_dim_0_" +
                                                           std::to_string(clone.min == 0 ? 0 : 1));
                auto clone_source = sm->add_parameter("#split_sym_dim_input_0_1", source_shape);
                auto clone_selected = sm->add_parameter(
                    "#split_sym_dim_input_0_0",
                    migraphx::shape{migraphx::shape::int64_type,
                                    {dd{lit(1)}, dd{var("nonzero_count", {clone.min, clone.max})}},
                                    {lit(4), lit(1)}});
                auto padded = sm->add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}),
                                                  clone_selected);
                auto idx =
                    sm->add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), padded);
                sm->add_return({sm->add_instruction(
                    migraphx::make_op("gather", {{"axis", 0}}), clone_source, idx)});
                return sm;
            });
        auto select = body->add_instruction(
            migraphx::make_op("select_module",
                              {{"output_dyn_shapes",
                                migraphx::to_value(
                                    migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
            {selected, source},
            modules);
        auto out =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
        auto result = body->add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), out);
        body->add_return({cond, result});
        auto loop = m.add_instruction(
            migraphx::make_op("loop", {{"max_iterations", 2}}), {in_iter, in_cond}, {body});
        m.add_return(
            {m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), loop)});
    }
    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_view_input_standard_parameter)
{
    auto count = var("nonzero_count", {0, 4});
    migraphx::shape si{migraphx::shape::int64_type, {1}};
    migraphx::shape sc{migraphx::shape::bool_type, {1}};
    migraphx::program p;
    {
        auto& m   = *p.get_main_module();
        auto data = m.add_parameter("data", migraphx::shape{migraphx::shape::bool_type, {4}});
        auto x    = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {4, 2}});
        auto source =
            m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
        auto in_iter = m.add_literal(migraphx::literal(si, {1}));
        auto in_cond = m.add_literal(migraphx::literal(sc, {true}));

        auto* body = p.create_module("loop_body");
        body->add_parameter("iter_num", si);
        auto cond    = body->add_parameter("cond", sc);
        auto nonzero = body->add_instruction(migraphx::make_op("nonzero"), data);
        auto indices =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
        auto num_nonzero =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
        auto starts = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto selected = body->add_instruction(
            migraphx::make_op("dyn_slice",
                              {{"axes", {1}},
                               {"starts", {0}},
                               {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
            indices,
            starts,
            num_nonzero);
        auto idx = body->add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), selected);
        auto gathered =
            body->add_instruction(migraphx::make_op("gather", {{"axis", 1}}), source, idx);
        auto result =
            body->add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), gathered);
        body->add_return({cond, result});
        auto loop = m.add_instruction(
            migraphx::make_op("loop", {{"max_iterations", 1}}), {in_iter, in_cond}, {body});
        m.add_return(
            {m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), loop)});
    }
    run_pass(p);

    migraphx::program expected;
    {
        auto& m   = *expected.get_main_module();
        auto data = m.add_parameter("data", migraphx::shape{migraphx::shape::bool_type, {4}});
        auto x    = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {4, 2}});
        auto source =
            m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
        auto in_iter = m.add_literal(migraphx::literal(si, {1}));
        auto in_cond = m.add_literal(migraphx::literal(sc, {true}));

        auto* body = expected.create_module("loop_body");
        body->add_parameter("iter_num", si);
        auto cond    = body->add_parameter("cond", sc);
        auto nonzero = body->add_instruction(migraphx::make_op("nonzero"), data);
        auto indices =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
        auto num_nonzero =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
        auto starts = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto selected = body->add_instruction(
            migraphx::make_op("dyn_slice",
                              {{"axes", {1}},
                               {"starts", {0}},
                               {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
            indices,
            starts,
            num_nonzero);
        auto contiguous = body->add_instruction(migraphx::make_op("contiguous"), source);
        migraphx::shape source_shape{migraphx::shape::float_type, {2, 4}};
        auto target = var("split_sym_dim_nonzero_count_target", {0, 4}, {1, 4});
        migraphx::shape output_shape{
            migraphx::shape::float_type, {dd{lit(2)}, dd{count}}, {target, lit(1)}};
        std::vector<clone_spec> clones = {{0, 1}, {2, 4}};
        std::vector<migraphx::module_ref> modules;
        std::transform(
            clones.begin(), clones.end(), std::back_inserter(modules), [&](const auto& clone) {
                auto* sm          = expected.create_module("loop_body:split_sym_dim_0_" +
                                                           std::to_string(clone.min == 0 ? 0 : 1));
                auto clone_source = sm->add_parameter("#split_sym_dim_input_0_1", source_shape);
                auto clone_selected = sm->add_parameter(
                    "#split_sym_dim_input_0_0",
                    migraphx::shape{migraphx::shape::int64_type,
                                    {dd{lit(1)}, dd{var("nonzero_count", {clone.min, clone.max})}},
                                    {lit(4), lit(1)}});
                auto padded = sm->add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}),
                                                  clone_selected);
                auto idx =
                    sm->add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), padded);
                sm->add_return({sm->add_instruction(
                    migraphx::make_op("gather", {{"axis", 1}}), clone_source, idx)});
                return sm;
            });
        auto select = body->add_instruction(
            migraphx::make_op("select_module",
                              {{"output_dyn_shapes",
                                migraphx::to_value(
                                    migraphx::shape{std::vector<migraphx::shape>{output_shape}})}}),
            {selected, contiguous},
            modules);
        auto out =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
        auto result = body->add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), out);
        body->add_return({cond, result});
        auto loop = m.add_instruction(
            migraphx::make_op("loop", {{"max_iterations", 1}}), {in_iter, in_cond}, {body});
        m.add_return(
            {m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), loop)});
    }
    EXPECT(matches_expected(p, expected));

    p.compile(migraphx::make_target("ref"));
    std::vector<char> mask{1, 0, 0, 1};
    migraphx::parameter_map args;
    args["data"] = migraphx::argument{{migraphx::shape::bool_type, {4}}, mask.data()};
    std::vector<float> values{1, 2, 3, 4, 5, 6, 7, 8};
    args["x"] = migraphx::argument{{migraphx::shape::float_type, {4, 2}}, values.data()};
    EXPECT(p.eval(args).front().to_vector<float>() == std::vector<float>{1, 7, 0, 0, 2, 8, 0, 0});
}

TEST_CASE(split_sym_dim_submodule_projects_outer_tuple)
{
    auto count = var("nonzero_count", {0, 4});
    migraphx::shape si{migraphx::shape::int64_type, {1}};
    migraphx::shape sc{migraphx::shape::bool_type, {1}};
    migraphx::program p;
    {
        auto& m     = *p.get_main_module();
        auto data   = m.add_parameter("data", migraphx::shape{migraphx::shape::bool_type, {4}});
        auto b      = m.add_parameter("b", migraphx::shape{migraphx::shape::float_type, {4}});
        auto ranked = m.add_instruction(
            migraphx::make_op("topk", {{"k", 4}, {"axis", 0}, {"largest", true}}), b);
        auto in_iter = m.add_literal(migraphx::literal(si, {1}));
        auto in_cond = m.add_literal(migraphx::literal(sc, {true}));

        auto* body = p.create_module("loop_body");
        body->add_parameter("iter_num", si);
        auto cond    = body->add_parameter("cond", sc);
        auto nonzero = body->add_instruction(migraphx::make_op("nonzero"), data);
        auto indices =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
        auto num_nonzero =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
        auto starts = body->add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto selected = body->add_instruction(
            migraphx::make_op("dyn_slice",
                              {{"axes", {1}},
                               {"starts", {0}},
                               {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
            indices,
            starts,
            num_nonzero);
        auto source =
            body->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), ranked);
        auto idx = body->add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), selected);
        auto gathered =
            body->add_instruction(migraphx::make_op("gather", {{"axis", 0}}), source, idx);
        auto result =
            body->add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), gathered);
        body->add_return({cond, result});
        auto loop = m.add_instruction(
            migraphx::make_op("loop", {{"max_iterations", 1}}), {in_iter, in_cond}, {body});
        m.add_return(
            {m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), loop)});
    }
    run_pass(p);

    p.compile(migraphx::make_target("ref"));
    std::vector<char> mask{1, 0, 0, 1};
    migraphx::parameter_map args;
    args["data"] = migraphx::argument{{migraphx::shape::bool_type, {4}}, mask.data()};
    std::vector<float> values{1, 4, 2, 3};
    args["b"] = migraphx::argument{{migraphx::shape::float_type, {4}}, values.data()};
    EXPECT(p.eval(args).front().to_vector<float>() == std::vector<float>{4, 1, 0, 0});
}

TEST_CASE(split_sym_dim_data_dependent_nonzero_root)
{
    auto count = var("nonzero_count", {0, 4});
    migraphx::program p;
    auto& m      = *p.get_main_module();
    auto data    = m.add_parameter("data", migraphx::shape{migraphx::shape::bool_type, {2, 2}});
    auto nonzero = m.add_instruction(migraphx::make_op("nonzero"), data);
    auto indices = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
    auto num_nonzero =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
    auto starts   = m.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    auto selected = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
        indices,
        starts,
        num_nonzero);
    auto converted = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), selected);
    auto output = m.add_instruction(migraphx::make_op("relu"), converted);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{0, 1}, {2, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_count = var("nonzero_count", {clone.min, clone.max});
        auto clone_input = sm.add_parameter("#split_sym_dim_input_0_0",
                                            migraphx::shape{migraphx::shape::int64_type,
                                                            {dd{lit(2)}, dd{clone_count}},
                                                            {lit(4), lit(1)}});
        auto padded =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_converted = sm.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), padded);
        auto clone_output = sm.add_instruction(migraphx::make_op("relu"), clone_converted);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::bool_type, {2, 2}});
    auto expected_nonzero =
        expected_main.add_instruction(migraphx::make_op("nonzero"), expected_data);
    auto expected_indices = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), expected_nonzero);
    auto expected_num_nonzero = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 1}}), expected_nonzero);
    auto expected_starts =
        expected_main.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    auto expected_selected = expected_main.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
        expected_indices,
        expected_starts,
        expected_num_nonzero);
    auto target_count = var("split_sym_dim_nonzero_count_target", {0, 4}, {1, 4});
    auto select       = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type,
                                                {dd{lit(2)}, dd{count}},
                                                {target_count, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_selected},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_flattens_nested_nonzero_output)
{
    auto width = var("width", {0, 1});
    auto count = var("count", {0, 2});

    migraphx::program p;
    auto& m      = *p.get_main_module();
    auto x       = m.add_parameter("x", {migraphx::shape::float_type, {dd{lit(2)}, dd{width}}});
    auto nonzero = m.add_instruction(migraphx::make_op("nonzero"), x);
    auto indices = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
    auto size    = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
    auto starts  = m.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});

    // The width-based slice pulls nonzero into the clone. The count-based slice still needs both
    // tuple elements in the caller.
    auto width_value = m.add_instruction(
        migraphx::make_op("eval_expr_from_shape",
                          {{"expressions", migraphx::to_value(std::vector<se>{width})}}),
        x);
    auto prefix = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(width)}}}),
        indices,
        starts,
        width_value);
    prefix = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), prefix);
    auto selected = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
        indices,
        starts,
        size);
    m.add_return({prefix, selected});

    run_pass(p);

    migraphx::program expected;
    auto* clone = expected.create_module("main:split_sym_dim_0_0");
    auto clone_x =
        clone->add_parameter("x", {migraphx::shape::float_type, {dd{lit(2)}, dd{width}}});
    auto clone_nonzero = clone->add_instruction(migraphx::make_op("nonzero"), clone_x);
    auto clone_indices =
        clone->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), clone_nonzero);
    auto clone_size =
        clone->add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), clone_nonzero);
    auto clone_prefix = clone->add_instruction(
        migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), clone_indices);
    clone_prefix = clone->add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), clone_prefix);
    clone->add_return({clone_prefix, clone_indices, clone_size});

    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", {migraphx::shape::float_type, {dd{lit(2)}, dd{width}}});
    auto expected_starts =
        expected_main.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    auto output_shapes = migraphx::shape{std::vector<migraphx::shape>{
        {migraphx::shape::float_type, {dd{lit(2)}, dd{width}}, {lit(2), lit(1)}},
        {migraphx::shape::int64_type, {2, 2}},
        {migraphx::shape::int64_type, {1}}}};
    auto select        = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes", migraphx::to_value(output_shapes)}}),
        std::vector<migraphx::instruction_ref>{expected_x},
        std::vector<migraphx::module_ref>{clone});
    auto expected_prefix =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto expected_indices =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), select);
    auto expected_size =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 2}}), select);
    auto expected_selected = expected_main.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
        expected_indices,
        expected_starts,
        expected_size);
    expected_main.add_return({expected_prefix, expected_selected});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_specializes_nonnegative_cross_root_gather)
{
    auto data_count  = var("gather_data_count", {0, 4});
    auto index_count = var("gather_index_count", {0, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data_condition =
        m.add_parameter("data_condition", migraphx::shape{migraphx::shape::bool_type, {4}});
    auto index_condition =
        m.add_parameter("index_condition", migraphx::shape{migraphx::shape::bool_type, {4}});
    auto starts =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});

    auto data_nonzero = m.add_instruction(migraphx::make_op("nonzero"), data_condition);
    auto data_indices =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), data_nonzero);
    auto data_size =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), data_nonzero);
    auto selected_data = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(data_count)}}}),
        data_indices,
        starts,
        data_size);
    selected_data = m.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), selected_data);
    auto data     = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
        selected_data);

    auto index_nonzero = m.add_instruction(migraphx::make_op("nonzero"), index_condition);
    auto indices =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), index_nonzero);
    auto index_size =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), index_nonzero);
    auto selected_indices = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(index_count)}}}),
        indices,
        starts,
        index_size);
    selected_indices =
        m.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), selected_indices);
    selected_indices = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}),
        selected_indices);

    auto gathered =
        m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, selected_indices);
    auto output = m.add_instruction(migraphx::make_op("relu"), gathered);
    m.add_return({output});

    run_pass(p);

    EXPECT(migraphx::none_of(m, [](const auto& ins) {
        return ins.get_shape().any_of_dynamic() and
               migraphx::contains({"convert", "gather", "relu"}, ins.name());
    }));
    EXPECT(migraphx::all_of(p.get_modules(), [&](auto* module) {
        if(module == p.get_main_module())
            return true;
        return migraphx::none_of(*module, [](const auto& ins) {
            return not migraphx::starts_with(ins.name(), "@") and ins.get_shape().any_of_dynamic();
        });
    }));
}

TEST_CASE(split_sym_dim_specializes_maybe_negative_cross_root_gather)
{
    auto data_count  = var("negative_gather_data_count", {1, 4});
    auto index_count = var("negative_gather_index_count", {1, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{data_count}}});
    auto indices =
        m.add_parameter("indices", migraphx::shape{migraphx::shape::int64_type, {dd{index_count}}});
    auto gathered = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
    m.add_return({gathered});

    run_pass(p);

    struct gather_clone_spec
    {
        clone_spec data;
        clone_spec indices;
    };

    migraphx::program expected;
    std::vector<gather_clone_spec> clones = {
        {{1, 1}, {1, 1}}, {{2, 4}, {1, 1}}, {{1, 1}, {2, 4}}, {{2, 4}, {2, 4}}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_data = sm.add_parameter(
            "data",
            migraphx::shape{
                migraphx::shape::float_type,
                {dd{var("negative_gather_data_count", {clone.data.min, clone.data.max})}}});
        auto clone_indices = sm.add_parameter(
            "indices",
            migraphx::shape{
                migraphx::shape::int64_type,
                {dd{var("negative_gather_index_count", {clone.indices.min, clone.indices.max})}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto padded_indices =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_indices);

        migraphx::instruction_ref runtime_extent;
        if(clone.data.min == clone.data.max)
        {
            runtime_extent =
                sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}},
                                                 {static_cast<int64_t>(clone.data.min)}});
        }
        else
        {
            runtime_extent = sm.add_instruction(
                migraphx::make_op(
                    "eval_expr_from_shape",
                    {{"expressions", migraphx::to_value(std::vector<se>{data_count})}}),
                clone_data,
                clone_indices);
        }
        runtime_extent = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.indices.max}}}),
            runtime_extent);
        auto zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
        zero = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.indices.max}}}), zero);
        auto negative = sm.add_instruction(migraphx::make_op("less"), padded_indices, zero);
        auto normalized =
            sm.add_instruction(migraphx::make_op("add"), padded_indices, runtime_extent);
        normalized =
            sm.add_instruction(migraphx::make_op("where"), negative, normalized, padded_indices);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), padded_data, normalized);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{data_count}}});
    auto expected_indices = expected_main.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{index_count}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{index_count}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_indices},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_dyn_concat_count_root)
{
    auto a            = var("a", {0, 2});
    auto b            = var("b", {0, 2});
    auto concat_count = var("concat_count", {0, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{a}, dd{lit(2)}}});
    auto y =
        m.add_parameter("y", migraphx::shape{migraphx::shape::float_type, {dd{b}, dd{lit(2)}}});
    auto counts = m.add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{a, b})}}),
        x,
        y);
    auto concat   = m.add_instruction(migraphx::make_op("dyn_concat", {{"axis", 0}}), counts, x, y);
    auto buffer   = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), concat);
    auto total    = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), concat);
    auto starts   = m.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    auto selected = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {0}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(concat_count)}}}),
        buffer,
        starts,
        total);
    auto output = m.add_instruction(migraphx::make_op("relu"), selected);
    m.add_return({output});

    run_pass(p);

    EXPECT(m.has_instruction(selected));
    auto selections = migraphx::find_all(migraphx::iterator_for(m),
                                         [](auto ins) { return ins->name() == "select_module"; });
    EXPECT(selections.size() == 1);
    if(selections.size() == 1)
    {
        EXPECT(migraphx::contains(selections.front()->inputs(), selected));
        EXPECT(not migraphx::contains(selections.front()->inputs(), x));
        EXPECT(not migraphx::contains(selections.front()->inputs(), y));
    }
}

TEST_CASE(split_sym_dim_keeps_unsupported_dependency_outside_clone)
{
    auto n = var("n", {1, 8}, {2});
    migraphx::program p;
    auto& m       = *p.get_main_module();
    auto x        = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto concat   = m.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, x);
    auto sum      = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), concat);
    auto expanded = m.add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
        std::vector<migraphx::instruction_ref>{sum, x});
    auto output = m.add_instruction(migraphx::make_op("sub"), x, expanded);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_x =
            sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        clone_x = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_x);
        auto clone_concat =
            sm.add_parameter("#split_sym_dim_input_0_0",
                             migraphx::shape{migraphx::shape::float_type, {dd{lit(2) * clone_n}}});
        clone_concat =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_concat);
        auto clone_sum =
            sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), clone_concat);
        auto clone_expanded = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_sum);
        auto clone_output = sm.add_instruction(migraphx::make_op("sub"), clone_x, clone_expanded);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto expected_concat = expected_main.add_instruction(
        migraphx::make_op("concat", {{"axis", 0}}), expected_x, expected_x);
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{n}}, {lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_concat, expected_x},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_rejects_reshape_with_unowned_root)
{
    auto source_n = var("source_n", {1, 4}, {2});
    auto output_n = var("output_n", {1, 4}, {3});
    migraphx::program p;
    auto& m     = *p.get_main_module();
    auto source = m.add_parameter(
        "source", migraphx::shape{migraphx::shape::float_type, {dd{source_n}, dd{lit(4)}}});
    auto target = m.add_parameter(
        "target", migraphx::shape{migraphx::shape::float_type, {dd{source_n}, dd{lit(4)}}});
    auto reshaped = m.add_instruction(migraphx::make_op("reshape"), source, target);
    auto output   = m.add_parameter(
        "output", migraphx::shape{migraphx::shape::float_type, {dd{output_n}, dd{lit(4)}}});
    auto mismatched = m.add_instruction(migraphx::make_op("add"), output, reshaped);
    m.add_return({mismatched});

    run_pass(p, 3);

    auto selections = migraphx::find_all(migraphx::iterator_for(m),
                                         [](auto ins) { return ins->name() == "select_module"; });
    EXPECT(selections.size() == 1);
    auto adds = migraphx::find_all(migraphx::iterator_for(m),
                                   [](auto ins) { return ins->name() == "add"; });
    EXPECT(adds.size() == 1);
    if(adds.size() == 1)
        EXPECT(adds.front()->inputs().back()->name() == "get_tuple_elem");
    EXPECT(migraphx::all_of(p.get_modules(), [](auto* module) {
        if(module->name() == "main")
            return true;
        auto reshapes = migraphx::find_all(migraphx::iterator_for(*module),
                                           [](auto ins) { return ins->name() == "reshape"; });
        return reshapes.size() == 1 and reshapes.front()->inputs().size() == 1;
    }));
}

TEST_CASE(split_sym_dim_preserves_original_output_expr)
{
    auto n = var("n", {1, 8}, {2, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto output = x;
    for(std::size_t i = 0; i < 5; ++i)
        output = m.add_instruction(migraphx::make_op("relu"), output);
    m.add_return({output});

    run_pass(p);

    EXPECT(m.get_returns().size() == 1);
    EXPECT(m.get_returns().front()->name() == "get_tuple_elem");
    EXPECT(m.get_returns().front()->get_shape() ==
           migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    EXPECT(m.get_returns().front()->inputs().front()->name() == "select_module");
}

TEST_CASE(split_sym_dim_materializes_bounded_prefix_dyn_slice)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto start =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
    auto count =
        m.add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 1}}), data);
    auto cap =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {1000}});
    auto extents  = m.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), cap, count);
    auto end      = m.add_instruction(migraphx::make_op("reduce_min", {{"axes", {0}}}), extents);
    auto end_expr = migraphx::sym::min(lit(1000), n);
    auto output   = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {0}},
                           {"starts", migraphx::to_value(std::vector<se>{lit(0)})},
                           {"ends", migraphx::to_value(std::vector<se>{end_expr})}}),
        data,
        start,
        end);
    m.add_return({m.add_instruction(migraphx::make_op("relu"), output)});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_data =
            sm.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        auto padded =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto sliced = sm.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {clone.max}}}),
            padded);
        auto clone_output = sm.add_instruction(migraphx::make_op("relu"), sliced);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{n}}, {lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_shared_replacement_memo)
{
    auto count = var("memo_count", {0, 4});
    migraphx::program p;
    auto& m        = *p.get_main_module();
    auto condition = m.add_parameter("condition", migraphx::shape{migraphx::shape::bool_type, {4}});
    auto values0 = m.add_parameter("values0", migraphx::shape{migraphx::shape::float_type, {4, 2}});
    auto values1 = m.add_parameter("values1", migraphx::shape{migraphx::shape::float_type, {4, 2}});
    auto starts  = m.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    auto nonzero = m.add_instruction(migraphx::make_op("nonzero"), condition);
    auto indices = m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
    auto num_nonzero =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
    auto selected = m.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
        indices,
        starts,
        num_nonzero);
    auto shared  = m.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), selected);
    auto branch0 = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), values0, shared);
    branch0      = m.add_instruction(migraphx::make_op("relu"), branch0);
    auto branch1 = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), values1, shared);
    branch1      = m.add_instruction(migraphx::make_op("sigmoid"), branch1);
    auto joined  = m.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), branch0, branch1);
    m.add_return({branch0, branch1, joined});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{0, 1}, {2, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_count = var("memo_count", {clone.min, clone.max});
        auto clone_values0 =
            sm.add_parameter("values0", migraphx::shape{migraphx::shape::float_type, {4, 2}});
        auto clone_values1 =
            sm.add_parameter("values1", migraphx::shape{migraphx::shape::float_type, {4, 2}});
        auto clone_indices = sm.add_parameter("#split_sym_dim_input_0_0",
                                              migraphx::shape{migraphx::shape::int64_type,
                                                              {dd{lit(1)}, dd{clone_count}},
                                                              {lit(4), lit(1)}});
        auto padded =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_indices);
        auto squeezed = sm.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), padded);
        auto clone_branch0 =
            sm.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), clone_values0, squeezed);
        clone_branch0 = sm.add_instruction(migraphx::make_op("relu"), clone_branch0);
        auto clone_branch1 =
            sm.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), clone_values1, squeezed);
        clone_branch1     = sm.add_instruction(migraphx::make_op("sigmoid"), clone_branch1);
        auto clone_joined = sm.add_instruction(
            migraphx::make_op("concat", {{"axis", 1}}), clone_branch0, clone_branch1);
        sm.add_return({clone_branch0, clone_branch1, clone_joined});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_condition =
        expected_main.add_parameter("condition", migraphx::shape{migraphx::shape::bool_type, {4}});
    auto expected_values0 = expected_main.add_parameter(
        "values0", migraphx::shape{migraphx::shape::float_type, {4, 2}});
    auto expected_values1 = expected_main.add_parameter(
        "values1", migraphx::shape{migraphx::shape::float_type, {4, 2}});
    auto expected_nonzero =
        expected_main.add_instruction(migraphx::make_op("nonzero"), expected_condition);
    auto expected_indices = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), expected_nonzero);
    auto expected_num_nonzero = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 1}}), expected_nonzero);
    auto expected_starts =
        expected_main.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
    auto expected_selected = expected_main.add_instruction(
        migraphx::make_op("dyn_slice",
                          {{"axes", {1}},
                           {"starts", {0}},
                           {"ends", migraphx::value::array{migraphx::to_value(count)}}}),
        expected_indices,
        expected_starts,
        expected_num_nonzero);
    auto output_shapes = std::vector<migraphx::shape>{
        migraphx::shape{migraphx::shape::float_type, {dd{count}, dd{lit(2)}}, {lit(2), lit(1)}},
        migraphx::shape{migraphx::shape::float_type, {dd{count}, dd{lit(2)}}, {lit(2), lit(1)}},
        migraphx::shape{migraphx::shape::float_type, {dd{count}, dd{lit(4)}}, {lit(4), lit(1)}}};
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes", migraphx::to_value(migraphx::shape{output_shapes})}}),
        std::vector<migraphx::instruction_ref>{
            expected_selected, expected_values0, expected_values1},
        modules);
    auto expected_branch0 =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto expected_branch1 =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), select);
    auto expected_joined =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 2}}), select);
    expected_main.add_return({expected_branch0, expected_branch1, expected_joined});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_memoizes_unchanged_shared_dependencies)
{
    auto n = var("n", {1, 8}, {2});
    migraphx::program p;
    auto& m          = *p.get_main_module();
    auto x           = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto output      = m.add_instruction(migraphx::make_op("relu"), x);
    auto static_path = m.add_parameter(
        "static_path", migraphx::shape{migraphx::shape::float_type, {std::size_t{4}}});
    static_path = add_residual_diamonds(m, static_path, 50);
    m.add_return({output, static_path});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 8}};
    auto modules        = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto input =
            sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        input       = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto result = sm.add_instruction(migraphx::make_op("relu"), input);
        sm.add_return({result});
    });
    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto expected_static_input = expected_main.add_parameter(
        "static_path", migraphx::shape{migraphx::shape::float_type, {std::size_t{4}}});
    auto expected_static_path = add_residual_diamonds(expected_main, expected_static_input, 50);
    auto select               = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{n}}, {lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_x},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output, expected_static_path});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_topk_static_sentinel_padding)
{
    auto n = var("topk_input_count", {1, 4});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto indices =
        m.add_parameter("indices", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto largest = m.add_instruction(
        migraphx::make_op("topk", {{"k", 4}, {"axis", 0}, {"largest", true}}), data, indices);
    auto largest_values =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), largest);
    auto largest_indices =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), largest);
    auto smallest = m.add_instruction(
        migraphx::make_op("topk", {{"k", 4}, {"axis", 0}, {"largest", false}}), data);
    auto smallest_values =
        m.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), smallest);
    m.add_return({largest_values, largest_indices, smallest_values});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("topk_input_count", {clone.min, clone.max});
        auto clone_data =
            sm.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        auto clone_indices = sm.add_parameter(
            "indices", migraphx::shape{migraphx::shape::int64_type, {dd{clone_n}}});
        auto largest_input = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", std::numeric_limits<float>::lowest()}}),
            clone_data);
        auto clone_largest = sm.add_instruction(
            migraphx::make_op("topk", {{"k", 4}, {"axis", 0}, {"largest", true}}),
            largest_input,
            clone_indices);
        auto clone_largest_values =
            sm.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), clone_largest);
        auto clone_largest_indices =
            sm.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), clone_largest);
        auto smallest_input = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", std::numeric_limits<float>::max()}}),
            clone_data);
        auto clone_smallest = sm.add_instruction(
            migraphx::make_op("topk", {{"k", 4}, {"axis", 0}, {"largest", false}}), smallest_input);
        auto clone_smallest_values =
            sm.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), clone_smallest);
        sm.add_return({clone_largest_values, clone_largest_indices, clone_smallest_values});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto expected_indices = expected_main.add_parameter(
        "indices", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto output_shapes = std::vector<migraphx::shape>{
        migraphx::shape{migraphx::shape::float_type, {dd{n}}, {lit(1)}},
        migraphx::shape{migraphx::shape::int64_type, {dd{n}}, {lit(1)}},
        migraphx::shape{migraphx::shape::float_type, {dd{n}}, {lit(1)}}};
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes", migraphx::to_value(migraphx::shape{output_shapes})}}),
        std::vector<migraphx::instruction_ref>{expected_data, expected_indices},
        modules);
    auto expected_largest_values =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto expected_largest_indices =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), select);
    auto expected_smallest_values =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 2}}), select);
    expected_main.add_return(
        {expected_largest_values, expected_largest_indices, expected_smallest_values});

    EXPECT(matches_expected(p, expected));
}

TEST_CASE(split_sym_dim_convolution_backwards)
{
    auto n = var("convolution_backwards_batch", {1, 4});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto data = m.add_parameter(
        "data",
        migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(2)}, dd{lit(3)}, dd{lit(3)}}});
    auto weights = m.add_literal(migraphx::literal{
        migraphx::shape{migraphx::shape::float_type, {2, 4, 2, 2}}, std::vector<float>(32, 1.0f)});
    auto result  = m.add_instruction(migraphx::make_op("convolution_backwards"), data, weights);
    m.add_return({result});

    run_pass(p);

    EXPECT(migraphx::none_of(
        m, [](const auto& ins) { return ins.name() == "convolution_backwards"; }));
    auto modules     = p.get_modules();
    auto specialized = std::find_if(modules.begin(), modules.end(), [](auto* mod) {
        return mod->name() != "main" and migraphx::any_of(*mod, [](const auto& ins) {
                   return ins.name() == "convolution_backwards" and
                          migraphx::none_of(ins.inputs(), [](auto input) {
                              return input->get_shape().dynamic();
                          });
               });
    });
    EXPECT(specialized != modules.end());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }

TEST_CASE(split_sym_dim_absorbs_gather_with_compound_data_extent)
{
    auto p_extent = var("p", {1, 5}, {1, 2, 3, 4, 5});
    auto s_extent = var("s", {1, 5}, {1, 2, 3, 4, 5});
    auto t_extent = var("t", {4, 8}, {4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    m.add_parameter("p_source", migraphx::shape{migraphx::shape::float_type, {dd{p_extent}}});
    m.add_parameter("s_source", migraphx::shape{migraphx::shape::float_type, {dd{s_extent}}});
    auto input =
        m.add_parameter("input",
                        migraphx::shape{migraphx::shape::float_type,
                                        {dd{lit(1)}, dd{lit(1)}, dd{t_extent}, dd{t_extent}}});
    auto weights = m.add_parameter(
        "weights",
        migraphx::shape{migraphx::shape::float_type,
                        {dd{p_extent + s_extent}, dd{lit(1)}, dd{lit(3)}, dd{lit(3)}}});
    auto index =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {-1}});
    auto gathered = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), weights, index);
    auto output =
        m.add_instruction(migraphx::make_op("convolution", {{"padding", {1, 1}}}), input, gathered);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{4, 4}, {5, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_t = var("t", {clone.min, clone.max});
        auto clone_input =
            sm.add_parameter("input",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{lit(1)}, dd{clone_t}, dd{clone_t}}});
        auto clone_p_source = sm.add_parameter(
            "p_source", migraphx::shape{migraphx::shape::float_type, {dd{p_extent}}});
        auto clone_s_source = sm.add_parameter(
            "s_source", migraphx::shape{migraphx::shape::float_type, {dd{s_extent}}});
        auto clone_weights = sm.add_parameter(
            "weights",
            migraphx::shape{migraphx::shape::float_type,
                            {dd{p_extent + s_extent}, dd{lit(1)}, dd{lit(3)}, dd{lit(3)}}});
        auto clone_index = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {-1}});
        auto runtime_extent = sm.add_instruction(
            migraphx::make_op(
                "eval_expr_from_shape",
                {{"expressions", migraphx::to_value(std::vector<se>{p_extent + s_extent})}}),
            clone_input,
            clone_p_source,
            clone_s_source);
        runtime_extent = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1}}}), runtime_extent);
        auto zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
        zero = sm.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1}}}), zero);
        auto negative   = sm.add_instruction(migraphx::make_op("less"), clone_index, zero);
        auto normalized = sm.add_instruction(migraphx::make_op("add"), clone_index, runtime_extent);
        normalized =
            sm.add_instruction(migraphx::make_op("where"), negative, normalized, clone_index);
        auto clone_gather = sm.add_instruction(
            migraphx::make_op("gather", {{"axis", 0}}), clone_weights, normalized);
        clone_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("convolution", {{"padding", {1, 1}}}), clone_input, clone_gather);
        sm.add_return({clone_output});
    });

    auto& expected_main    = *expected.get_main_module();
    auto expected_p_source = expected_main.add_parameter(
        "p_source", migraphx::shape{migraphx::shape::float_type, {dd{p_extent}}});
    auto expected_s_source = expected_main.add_parameter(
        "s_source", migraphx::shape{migraphx::shape::float_type, {dd{s_extent}}});
    auto expected_input = expected_main.add_parameter(
        "input",
        migraphx::shape{migraphx::shape::float_type,
                        {dd{lit(1)}, dd{lit(1)}, dd{t_extent}, dd{t_extent}}});
    auto expected_weights = expected_main.add_parameter(
        "weights",
        migraphx::shape{migraphx::shape::float_type,
                        {dd{p_extent + s_extent}, dd{lit(1)}, dd{lit(3)}, dd{lit(3)}}});
    auto target_t = var("split_sym_dim_t_target", {4, 8}, {4, 8});
    auto select   = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type,
                  {dd{lit(1)}, dd{lit(1)}, dd{t_extent}, dd{t_extent}},
                  {target_t * target_t, target_t * target_t, target_t, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{
            expected_input, expected_p_source, expected_s_source, expected_weights},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_accepts_derived_parameter_dimension)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    m.add_parameter("attention_mask",
                    migraphx::shape{migraphx::shape::int64_type, {dd{n + lit(16)}}});
    auto output = m.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1}}}), data);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        input = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1}}}), input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    expected_main.add_parameter("attention_mask",
                                migraphx::shape{migraphx::shape::int64_type, {dd{n + lit(16)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(1)}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_does_not_propagate_broadcast_padding_to_unmapped_axis)
{
    auto n = var("n", {1, 2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}}});
    auto dims =
        m.add_parameter("dims", migraphx::shape{migraphx::shape::int64_type, {std::size_t{2}}});
    auto output_dims = std::vector<dd>{dd{n}, dd{n}};
    auto broadcast =
        m.add_instruction(migraphx::make_op("broadcast_with_dims",
                                            {{"out_dyn_dims", migraphx::to_value(output_dims)}}),
                          std::vector<migraphx::instruction_ref>{data, dims});
    auto output = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), broadcast);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}};
    auto broadcast_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n    = var("n", {clone.min, clone.max});
        auto clone_data = sm.add_parameter(
            "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{clone_n}}});
        clone_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max, clone.max}}}),
            clone_data);
        sm.add_return({clone_output});
    });
    auto reduce_modules    = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        sm.add_parameter("data",
                         migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{clone_n}}});
        auto clone_input = sm.add_parameter(
            "#split_sym_dim_input_1_0",
            migraphx::shape{migraphx::shape::float_type, {clone.max, clone.max}, {0, 1}});
        clone_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), clone_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}}});
    expected_main.add_parameter("dims",
                                migraphx::shape{migraphx::shape::int64_type, {std::size_t{2}}});
    auto target_n = var("split_sym_dim_n_target", {1, 2}, {1, 2});
    migraphx::shape broadcast_output_shape{
        migraphx::shape::float_type, {dd{n}, dd{target_n}}, {lit(0), lit(1)}};
    auto broadcast_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{
                                std::vector<migraphx::shape>{broadcast_output_shape}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        broadcast_modules);
    auto broadcast_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), broadcast_select);
    auto reduce_select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{migraphx::shape{
                  migraphx::shape::float_type, {dd{lit(1)}, dd{n}}, {target_n, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{broadcast_output, expected_data},
        reduce_modules);
    auto expected_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), reduce_select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_keeps_multiple_variable_concat_outside_clone)
{
    auto n = var("n", {1, 8}, {2});
    migraphx::program p;
    auto& m       = *p.get_main_module();
    auto x        = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto concat   = m.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, x);
    auto sum      = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), concat);
    auto expanded = m.add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
        std::vector<migraphx::instruction_ref>{sum, x});
    auto output = m.add_instruction(migraphx::make_op("sub"), x, expanded);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_x =
            sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        clone_x = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_x);
        auto clone_concat =
            sm.add_parameter("#split_sym_dim_input_0_0",
                             migraphx::shape{migraphx::shape::float_type, {dd{lit(2) * clone_n}}});
        clone_concat =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_concat);
        auto clone_sum =
            sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), clone_concat);
        auto clone_expanded = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_sum);
        auto clone_output = sm.add_instruction(migraphx::make_op("sub"), clone_x, clone_expanded);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto expected_concat = expected_main.add_instruction(
        migraphx::make_op("concat", {{"axis", 0}}), expected_x, expected_x);
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {dd{n}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_concat, expected_x},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_keeps_single_nonlast_variable_concat_outside_clone)
{
    auto n = var("n", {1, 8}, {2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto x    = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto past = m.add_parameter("past", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}}});
    auto concat   = m.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, past);
    auto sum      = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), concat);
    auto expanded = m.add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
        std::vector<migraphx::instruction_ref>{sum, x});
    auto output = m.add_instruction(migraphx::make_op("sub"), x, expanded);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_x =
            sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        clone_x = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_x);
        auto clone_concat =
            sm.add_parameter("#split_sym_dim_input_0_0",
                             migraphx::shape{migraphx::shape::float_type, {dd{clone_n + lit(4)}}});
        clone_concat =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_concat);
        auto clone_sum =
            sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), clone_concat);
        auto clone_expanded = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_sum);
        auto clone_output = sm.add_instruction(migraphx::make_op("sub"), clone_x, clone_expanded);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto expected_past = expected_main.add_parameter(
        "past", migraphx::shape{migraphx::shape::float_type, {dd{lit(4)}}});
    auto expected_concat = expected_main.add_instruction(
        migraphx::make_op("concat", {{"axis", 0}}), expected_x, expected_past);
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {dd{n}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_concat, expected_x},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_meets_compatible_padding_requirements)
{
    auto n = var("n", {1, 2});
    migraphx::program p;
    auto& m     = *p.get_main_module();
    auto mask   = m.add_parameter("mask", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto shared = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}), mask);
    auto zero =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
    auto zeros = m.add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
        std::vector<migraphx::instruction_ref>{zero, mask});
    auto condition = m.add_instruction(migraphx::make_op("equal"), shared, zeros);
    condition      = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), condition);
    auto one =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {1}});
    auto ones = m.add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
        std::vector<migraphx::instruction_ref>{one, mask});
    auto selected = m.add_instruction(migraphx::make_op("where"), condition, ones, shared);
    auto selected_product =
        m.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {0}}}), selected);
    auto shared_product =
        m.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {0}}}), shared);
    m.add_return({selected_product, shared_product});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_mask =
            sm.add_parameter("mask", migraphx::shape{migraphx::shape::int64_type, {clone.max}});
        clone_mask =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 1.0f}}), clone_mask);
        auto clone_shared = sm.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}),
            clone_mask);
        auto clone_zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
        auto clone_zeros = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_zero);
        auto clone_condition =
            sm.add_instruction(migraphx::make_op("equal"), clone_shared, clone_zeros);
        clone_condition = sm.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
            clone_condition);
        auto clone_one = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {1}});
        auto clone_ones = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_one);
        auto clone_selected = sm.add_instruction(
            migraphx::make_op("where"), clone_condition, clone_ones, clone_shared);
        auto clone_selected_product =
            sm.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {0}}}), clone_selected);
        auto clone_shared_product =
            sm.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {0}}}), clone_shared);
        sm.add_return({clone_selected_product, clone_shared_product});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_mask =
        expected_main.add_parameter("mask", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::int64_type, {1}},
                                migraphx::shape{migraphx::shape::int64_type, {1}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_mask},
        modules);
    auto expected_selected_product =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    auto expected_shared_product =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), select);
    expected_main.add_return({expected_selected_product, expected_shared_product});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_propagates_min_neutral_padding_through_prefix_scan)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m     = *p.get_main_module();
    auto data   = m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto values = m.add_instruction(migraphx::make_op("prefix_scan_sum", {{"axis", 0}}), data);
    auto output = m.add_instruction(migraphx::make_op("reduce_min", {{"axes", {0}}}), values);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input = sm.add_parameter(
            "data",
            migraphx::shape{migraphx::shape::float_type, {dd{var("n", {clone.min, clone.max})}}});
        input = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 1.0f}}), input);
        auto clone_values =
            sm.add_instruction(migraphx::make_op("prefix_scan_sum", {{"axis", 0}}), input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_min", {{"axes", {0}}}), clone_values);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_propagates_padding_through_exp_and_squeeze)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}}});
    auto values = m.add_instruction(migraphx::make_op("exp"), data);
    values      = m.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), values);
    auto output = m.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), values);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{lit(1)}, dd{var("n", {clone.min, clone.max})}}});
        auto padded = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", -std::numeric_limits<float>::infinity()}}),
            input);
        auto clone_values = sm.add_instruction(migraphx::make_op("exp"), padded);
        clone_values =
            sm.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), clone_values);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), clone_values);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_propagates_padding_through_reduce)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(2)}}});
    auto values = m.add_instruction(migraphx::make_op("reduce_max", {{"axes", {1}}}), data);
    auto output = m.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), values);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(2)}}});
        input = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", std::numeric_limits<float>::lowest()}}),
            input);
        auto clone_values =
            sm.add_instruction(migraphx::make_op("reduce_max", {{"axes", {1}}}), input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), clone_values);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input          = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(2)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1, 1}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_propagates_sum_padding_through_exp)
{
    auto n = var("n", {1, 8}, {2});
    migraphx::program p;
    auto& m       = *p.get_main_module();
    auto x        = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto exp      = m.add_instruction(migraphx::make_op("exp"), x);
    auto sum      = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), exp);
    auto expanded = m.add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
        std::vector<migraphx::instruction_ref>{sum, x});
    auto output = m.add_instruction(migraphx::make_op("sub"), exp, expanded);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 8}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_n = var("n", {clone.min, clone.max});
        auto clone_x =
            sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{clone_n}}});
        auto padded_x = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", -std::numeric_limits<float>::infinity()}}),
            clone_x);
        auto clone_exp = sm.add_instruction(migraphx::make_op("exp"), padded_x);
        auto clone_sum =
            sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), clone_exp);
        auto clone_expanded = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_sum);
        auto clone_output = sm.add_instruction(migraphx::make_op("sub"), clone_exp, clone_expanded);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {dd{n}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_x},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_reapplies_propagated_padding_axis_at_boundary)
{
    auto s = var("s", {1, 4});
    auto t = var("t", {1, 4});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto input =
        m.add_parameter("input", migraphx::shape{migraphx::shape::float_type, {dd{s}, dd{t}}});
    auto exponential = m.add_instruction(migraphx::make_op("exp"), input);
    auto row_product =
        m.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {0}}}), exponential);
    auto column_product =
        m.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {1}}}), exponential);
    auto inner_sum =
        m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), exponential);
    auto outer_sum = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), inner_sum);
    m.add_return({row_product, column_product, outer_sum});

    run_pass(p);

    struct repad_clone_spec
    {
        std::size_t s_min;
        std::size_t s_max;
        std::size_t t_min;
        std::size_t t_max;
    };
    std::vector<repad_clone_spec> clones = {{1, 1, 1, 1}, {2, 4, 1, 1}, {1, 1, 2, 4}, {2, 4, 2, 4}};

    migraphx::program expected;
    auto first_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_s     = var("s", {clone.s_min, clone.s_max});
        auto clone_t     = var("t", {clone.t_min, clone.t_max});
        auto clone_input = sm.add_parameter(
            "input", migraphx::shape{migraphx::shape::float_type, {dd{clone_s}, dd{clone_t}}});
        auto pad =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto exp    = sm.add_instruction(migraphx::make_op("exp"), pad);
        auto row    = sm.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {0}}}), exp);
        auto column = sm.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {1}}}), exp);
        sm.add_return({row, column, exp});
    });

    auto target_t       = var("split_sym_dim_t_target", {1, 4}, {1, 4});
    auto second_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        auto clone_s = var("s", {clone.s_min, clone.s_max});
        auto clone_t = var("t", {clone.t_min, clone.t_max});
        sm.add_parameter("input",
                         migraphx::shape{migraphx::shape::float_type, {dd{clone_s}, dd{clone_t}}});
        auto boundary =
            sm.add_parameter("#split_sym_dim_input_1_0",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{migraphx::sym::min(clone_s, lit(clone.s_max))},
                                              dd{migraphx::sym::min(clone_t, lit(clone.t_max))}},
                                             {target_t, lit(1)}});
        auto pad = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), boundary);
        auto inner = sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), pad);
        auto outer = sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), inner);
        sm.add_return({outer});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_input = expected_main.add_parameter(
        "input", migraphx::shape{migraphx::shape::float_type, {dd{s}, dd{t}}});
    auto first_select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{
                      migraphx::shape::float_type, {dd{lit(1)}, dd{t}}, {target_t, lit(1)}},
                  migraphx::shape{
                      migraphx::shape::float_type, {dd{s}, dd{lit(1)}}, {lit(1), lit(1)}},
                  migraphx::shape{
                      migraphx::shape::float_type, {dd{s}, dd{t}}, {target_t, lit(1)}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_input},
        first_modules);

    auto expected_row = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), first_select);

    auto expected_column = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 1}}), first_select);

    auto expected_exp = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 2}}), first_select);

    auto second_select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{lit(1)}, dd{lit(1)}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_exp, expected_input},
        second_modules);
    auto expected_sum = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), second_select);
    expected_main.add_return({expected_row, expected_column, expected_sum});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_refuses_conflicting_padding_propagation)
{
    auto n = var("n", {1, 2});
    migraphx::program p;
    auto& m   = *p.get_main_module();
    auto x    = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto y    = m.add_instruction(migraphx::make_op("exp"), x);
    auto sum  = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), y);
    auto prod = m.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {0}}}), y);
    m.add_return({sum, prod});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}};
    auto sum_modules     = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_x =
            sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {clone.max}});
        clone_x = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", -std::numeric_limits<float>::infinity()}}),
            clone_x);
        auto clone_exp = sm.add_instruction(migraphx::make_op("exp"), clone_x);
        auto clone_sum =
            sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), clone_exp);
        sm.add_return({clone_sum, clone_exp});
    });
    auto product_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {clone.max}});
        auto clone_input = sm.add_parameter(
            "#split_sym_dim_input_1_0", migraphx::shape{migraphx::shape::float_type, {clone.max}});
        clone_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 1.0f}}), clone_input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_prod", {{"axes", {0}}}), clone_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto sum_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1}},
                                migraphx::shape{migraphx::shape::float_type, {dd{n}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_x},
        sum_modules);
    auto expected_sum = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), sum_select);
    auto expected_exp = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 1}}), sum_select);
    auto product_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_exp, expected_x},
        product_modules);
    auto expected_product = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), product_select);
    expected_main.add_return({expected_sum, expected_product});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_refuses_exclusive_prefix_scan_padding_propagation)
{
    auto n = var("n", {1, 2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto y  = m.add_instruction(
        migraphx::make_op("prefix_scan_sum", {{"axis", 0}, {"exclusive", true}}), x);
    auto output = m.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), y);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}};
    auto scan_modules   = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_x =
            sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {clone.max}});
        clone_x = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_x);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("prefix_scan_sum", {{"axis", 0}, {"exclusive", true}}), clone_x);
        sm.add_return({clone_output});
    });
    auto reduce_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {clone.max}});
        auto clone_input = sm.add_parameter(
            "#split_sym_dim_input_1_0", migraphx::shape{migraphx::shape::float_type, {clone.max}});
        clone_input = sm.add_instruction(
            migraphx::make_op("fixed_pad", {{"value", std::numeric_limits<float>::lowest()}}),
            clone_input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), clone_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto scan_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {dd{n}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_x},
        scan_modules);
    auto scan_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), scan_select);
    auto reduce_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1}}}})}}),
        std::vector<migraphx::instruction_ref>{scan_output, expected_x},
        reduce_modules);
    auto expected_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), reduce_select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_refuses_integer_subtraction_padding_propagation)
{
    auto check_type = [](auto type, auto scalar_value, const std::string& reduction) {
        auto n = var("n", {1, 2});
        migraphx::program p;
        auto& m      = *p.get_main_module();
        auto x       = m.add_parameter("x", migraphx::shape{type, {dd{n}}});
        auto scalar  = m.add_literal(migraphx::literal{
            migraphx::shape{type, {1}}, std::vector<decltype(scalar_value)>{scalar_value}});
        auto scalars = m.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
            std::vector<migraphx::instruction_ref>{scalar, x});
        auto difference = m.add_instruction(migraphx::make_op("sub"), x, scalars);
        auto output = m.add_instruction(migraphx::make_op(reduction, {{"axes", {0}}}), difference);
        m.add_return({output});

        run_pass(p);

        migraphx::program expected;
        std::vector<clone_spec> clones = {{1, 1}, {2, 2}};
        auto difference_modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
            auto clone_n       = var("n", {clone.min, clone.max});
            auto clone_scalar  = sm.add_literal(migraphx::literal{
                migraphx::shape{type, {1}}, std::vector<decltype(scalar_value)>{scalar_value}});
            auto clone_x       = sm.add_parameter("x", migraphx::shape{type, {dd{clone_n}}});
            auto clone_scalars = sm.add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_scalar);
            clone_x =
                sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_x);
            auto clone_difference =
                sm.add_instruction(migraphx::make_op("sub"), clone_x, clone_scalars);
            sm.add_return({clone_difference});
        });
        auto reduction_modules  = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
            auto clone_n = var("n", {clone.min, clone.max});
            sm.add_parameter("x", migraphx::shape{type, {dd{clone_n}}});
            auto clone_difference =
                sm.add_parameter("#split_sym_dim_input_1_0", migraphx::shape{type, {dd{clone_n}}});
            const auto fill  = reduction == "reduce_max" ? std::numeric_limits<float>::lowest()
                                                         : std::numeric_limits<float>::max();
            clone_difference = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", fill}}),
                                                  clone_difference);
            auto clone_output =
                sm.add_instruction(migraphx::make_op(reduction, {{"axes", {0}}}), clone_difference);
            sm.add_return({clone_output});
        });

        auto& expected_main    = *expected.get_main_module();
        auto expected_x        = expected_main.add_parameter("x", migraphx::shape{type, {dd{n}}});
        auto difference_select = expected_main.add_instruction(
            migraphx::make_op("select_module",
                              {{"output_dyn_shapes",
                                migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                    migraphx::shape{type, {dd{n}}}}})}}),
            std::vector<migraphx::instruction_ref>{expected_x},
            difference_modules);
        auto expected_difference = expected_main.add_instruction(
            migraphx::make_op("get_tuple_elem", {{"index", 0}}), difference_select);
        auto reduction_select = expected_main.add_instruction(
            migraphx::make_op("select_module",
                              {{"output_dyn_shapes",
                                migraphx::to_value(migraphx::shape{
                                    std::vector<migraphx::shape>{migraphx::shape{type, {1}}}})}}),
            std::vector<migraphx::instruction_ref>{expected_difference, expected_x},
            reduction_modules);
        auto expected_output = expected_main.add_instruction(
            migraphx::make_op("get_tuple_elem", {{"index", 0}}), reduction_select);
        expected_main.add_return({expected_output});

        EXPECT(p.sort() == expected.sort());
    };

    check_type(migraphx::shape::int64_type, int64_t{1}, "reduce_max");
    check_type(migraphx::shape::int64_type, int64_t{1}, "reduce_min");
    check_type(migraphx::shape::uint64_type, uint64_t{1}, "reduce_max");
    check_type(migraphx::shape::uint64_type, uint64_t{1}, "reduce_min");
}

TEST_CASE(split_sym_dim_refuses_reverse_prefix_scan_padding_propagation)
{
    auto n = var("n", {1, 2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto x  = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto y  = m.add_instruction(
        migraphx::make_op("prefix_scan_sum", {{"axis", 0}, {"reverse", true}}), x);
    auto output = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), y);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}};
    auto scan_modules   = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_x =
            sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {clone.max}});
        clone_x = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_x);
        auto clone_output = sm.add_instruction(
            migraphx::make_op("prefix_scan_sum", {{"axis", 0}, {"reverse", true}}), clone_x);
        sm.add_return({clone_output});
    });
    auto reduce_modules = add_clones(expected, 1, clones, [&](auto& sm, const auto& clone) {
        sm.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {clone.max}});
        auto clone_input = sm.add_parameter(
            "#split_sym_dim_input_1_0", migraphx::shape{migraphx::shape::float_type, {clone.max}});
        clone_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), clone_input);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_x =
        expected_main.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {dd{n}}});
    auto scan_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {dd{n}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_x},
        scan_modules);
    auto scan_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), scan_select);
    auto reduce_select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1}}}})}}),
        std::vector<migraphx::instruction_ref>{scan_output, expected_x},
        reduce_modules);
    auto expected_output = expected_main.add_instruction(
        migraphx::make_op("get_tuple_elem", {{"index", 0}}), reduce_select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_specializes_gather_data_axis)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m = *p.get_main_module();
    auto data =
        m.add_parameter("data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto index =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {-1}});
    auto output = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, index);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_index = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {-1}});
        auto clone_data =
            sm.add_parameter("data",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        auto padded_data =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_data);
        migraphx::instruction_ref extent;
        if(clone.min == clone.max)
        {
            extent =
                sm.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}},
                                                 {static_cast<int64_t>(clone.min)}});
        }
        else
        {
            extent = sm.add_instruction(
                migraphx::make_op("eval_expr_from_shape",
                                  {{"expressions", migraphx::to_value(std::vector<se>{n})}}),
                clone_data);
        }
        extent =
            sm.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1}}}), extent);
        auto zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
        zero = sm.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1}}}), zero);
        auto negative   = sm.add_instruction(migraphx::make_op("less"), clone_index, zero);
        auto normalized = sm.add_instruction(migraphx::make_op("add"), clone_index, extent);
        normalized =
            sm.add_instruction(migraphx::make_op("where"), negative, normalized, clone_index);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), padded_data, normalized);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_data  = expected_main.add_parameter(
        "data", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::float_type, {1, 4}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_data},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_specializes_prefix_scan)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m     = *p.get_main_module();
    auto data   = m.add_parameter("data", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto output = m.add_instruction(migraphx::make_op("prefix_scan_sum", {{"axis", 0}}), data);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input = sm.add_parameter(
            "data",
            migraphx::shape{migraphx::shape::int64_type, {dd{var("n", {clone.min, clone.max})}}});
        auto padded = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("prefix_scan_sum", {{"axis", 0}}), padded);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::int64_type, {dd{n}}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_uses_zero_padding_for_integral_prefix_scan)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m     = *p.get_main_module();
    auto data   = m.add_parameter("data", migraphx::shape{migraphx::shape::uint8_type, {dd{n}}});
    auto values = m.add_instruction(migraphx::make_op("prefix_scan_sum", {{"axis", 0}}), data);
    auto output = m.add_instruction(migraphx::make_op("reduce_min", {{"axes", {0}}}), values);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto input = sm.add_parameter(
            "data",
            migraphx::shape{migraphx::shape::uint8_type, {dd{var("n", {clone.min, clone.max})}}});
        input = sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), input);
        auto clone_values =
            sm.add_instruction(migraphx::make_op("prefix_scan_sum", {{"axis", 0}}), input);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_min", {{"axes", {0}}}), clone_values);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto input =
        expected_main.add_parameter("data", migraphx::shape{migraphx::shape::uint8_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::uint8_type, {1}}}})}}),
        std::vector<migraphx::instruction_ref>{input},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_specializes_static_prefix_concat)
{
    auto n = var("n", {1, 4}, {2});
    migraphx::program p;
    auto& m      = *p.get_main_module();
    auto past    = m.add_parameter("past", {migraphx::shape::float_type, {16, 4}});
    auto current = m.add_parameter(
        "current", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto joined = m.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), past, current);
    auto output = m.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1}}}), joined);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}, {3, 4}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_past = sm.add_parameter("past", {migraphx::shape::float_type, {16, 4}});
        auto clone_current =
            sm.add_parameter("current",
                             migraphx::shape{migraphx::shape::float_type,
                                             {dd{var("n", {clone.min, clone.max})}, dd{lit(4)}}});
        clone_current =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_current);
        auto clone_joined = sm.add_instruction(
            migraphx::make_op("concat", {{"axis", 0}}), clone_past, clone_current);
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1}}}), clone_joined);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_past =
        expected_main.add_parameter("past", {migraphx::shape::float_type, {16, 4}});
    auto expected_current = expected_main.add_parameter(
        "current", migraphx::shape{migraphx::shape::float_type, {dd{n}, dd{lit(4)}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op(
            "select_module",
            {{"output_dyn_shapes",
              migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                  migraphx::shape{migraphx::shape::float_type, {dd{n + lit(16)}, dd{lit(1)}}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_current, expected_past},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}

TEST_CASE(split_sym_dim_uses_edge_specific_padding_for_position_ids)
{
    auto n = var("n", {1, 2});
    migraphx::program p;
    auto& m     = *p.get_main_module();
    auto mask   = m.add_parameter("mask", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto shared = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}), mask);
    auto scan = m.add_instruction(migraphx::make_op("prefix_scan_sum", {{"axis", 0}}), shared);
    auto zero =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
    auto zeros = m.add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
        std::vector<migraphx::instruction_ref>{zero, mask});
    auto condition = m.add_instruction(migraphx::make_op("equal"), shared, zeros);
    condition      = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}), condition);
    auto one =
        m.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {1}});
    auto ones = m.add_instruction(
        migraphx::make_op("multibroadcast",
                          {{"out_dyn_dims", migraphx::to_value(std::vector<dd>{dd{n}})}}),
        std::vector<migraphx::instruction_ref>{one, mask});
    auto positions = m.add_instruction(migraphx::make_op("where"),
                                       condition,
                                       ones,
                                       m.add_instruction(migraphx::make_op("sub"), scan, ones));
    auto output    = m.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), positions);
    m.add_return({output});

    run_pass(p);

    migraphx::program expected;
    std::vector<clone_spec> clones = {{1, 1}, {2, 2}};
    auto modules = add_clones(expected, 0, clones, [&](auto& sm, const auto& clone) {
        auto clone_mask =
            sm.add_parameter("mask", migraphx::shape{migraphx::shape::int64_type, {clone.max}});
        auto clone_zero = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {0}});
        auto clone_zeros = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_zero);
        auto clone_one = sm.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::int64_type, {1}}, {1}});
        auto clone_ones = sm.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {clone.max}}}), clone_one);

        auto condition_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", -1.0f}}), clone_mask);
        condition_input = sm.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}),
            condition_input);
        auto clone_condition =
            sm.add_instruction(migraphx::make_op("equal"), condition_input, clone_zeros);
        clone_condition = sm.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::bool_type}}),
            clone_condition);

        auto scan_input =
            sm.add_instruction(migraphx::make_op("fixed_pad", {{"value", 0.0f}}), clone_mask);
        scan_input = sm.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}),
            scan_input);
        auto clone_scan =
            sm.add_instruction(migraphx::make_op("prefix_scan_sum", {{"axis", 0}}), scan_input);
        auto clone_positions = sm.add_instruction(
            migraphx::make_op("where"),
            clone_condition,
            clone_ones,
            sm.add_instruction(migraphx::make_op("sub"), clone_scan, clone_ones));
        auto clone_output =
            sm.add_instruction(migraphx::make_op("reduce_max", {{"axes", {0}}}), clone_positions);
        sm.add_return({clone_output});
    });

    auto& expected_main = *expected.get_main_module();
    auto expected_mask =
        expected_main.add_parameter("mask", migraphx::shape{migraphx::shape::int64_type, {dd{n}}});
    auto select = expected_main.add_instruction(
        migraphx::make_op("select_module",
                          {{"output_dyn_shapes",
                            migraphx::to_value(migraphx::shape{std::vector<migraphx::shape>{
                                migraphx::shape{migraphx::shape::int64_type, {1}}}})}}),
        std::vector<migraphx::instruction_ref>{expected_mask},
        modules);
    auto expected_output =
        expected_main.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), select);
    expected_main.add_return({expected_output});

    EXPECT(p.sort() == expected.sort());
}
