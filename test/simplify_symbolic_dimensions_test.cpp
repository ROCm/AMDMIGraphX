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
#include <migraphx/literal.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/program.hpp>
#include <migraphx/simplify_symbolic_dimensions.hpp>

#include "test.hpp"

static void run_pass(migraphx::module& m)
{
    migraphx::run_passes(
        m, {migraphx::simplify_symbolic_dimensions{}, migraphx::dead_code_elimination{}});
}

// A parameter-derived symbol can be the canonical expression, but the pass must preserve the
// parameter instruction and its externally visible shape.
TEST_CASE(simplify_symbolic_dimensions_preserve_parameter)
{
    using migraphx::sym::var;

    const auto parameter_count = var("parameter_count", {1, 8});
    const auto internal_count  = var("internal_count", {1, 8});
    const migraphx::shape parameter_shape{
        migraphx::shape::int64_type,
        std::vector<migraphx::shape::dynamic_dimension>{{parameter_count}}};

    migraphx::module m1;
    {
        auto parameter = m1.add_parameter("parameter", parameter_shape);
        auto start =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto range = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{internal_count})}}),
            start,
            limit,
            delta);
        // Putting the parameter first makes its expression canonical for the equivalent internal
        // range dimension.
        auto add = m1.add_instruction(migraphx::make_op("add"), parameter, range);
        m1.add_return({add});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto parameter = m2.add_parameter("parameter", parameter_shape);
        auto start =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto range = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{parameter_count})}}),
            start,
            limit,
            delta);
        auto add = m2.add_instruction(migraphx::make_op("add"), parameter, range);
        m2.add_return({add});
    }
    EXPECT(m1 == m2);
}

// Equivalent dimensions produced inside the graph should also canonicalize symbolic attributes
// that describe the same runtime extent.
TEST_CASE(simplify_symbolic_dimensions_shape_attributes)
{
    using migraphx::sym::var;

    const auto canonical_count = var("canonical_count", {1, 8});
    const auto alternate_count = var("alternate_count", {1, 8});

    migraphx::module m1;
    {
        auto indices = m1.add_parameter("indices", {migraphx::shape::int64_type, {1, 8}});
        auto start =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto canonical = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto alternate = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{alternate_count})}}),
            start,
            limit,
            delta);
        // This pointwise edge establishes canonical_count == alternate_count.
        auto add    = m1.add_instruction(migraphx::make_op("add"), canonical, alternate);
        auto sliced = m1.add_instruction(
            migraphx::make_op(
                "dyn_slice",
                {{"axes", {1}},
                 {"starts", {0}},
                 {"ends", migraphx::value::array{migraphx::to_value(alternate_count)}}}),
            indices,
            start,
            limit);
        auto squeezed  = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), sliced);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims",
                                migraphx::to_value(std::vector<migraphx::shape::dynamic_dimension>{
                                    {alternate_count}})}}),
            delta,
            squeezed);
        m1.add_return({add, broadcast});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto indices = m2.add_parameter("indices", {migraphx::shape::int64_type, {1, 8}});
        auto start =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto canonical = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto alternate = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto add    = m2.add_instruction(migraphx::make_op("add"), canonical, alternate);
        auto sliced = m2.add_instruction(
            migraphx::make_op(
                "dyn_slice",
                {{"axes", {1}},
                 {"starts", {0}},
                 {"ends", migraphx::value::array{migraphx::to_value(canonical_count)}}}),
            indices,
            start,
            limit);
        auto squeezed  = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), sliced);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims",
                                migraphx::to_value(std::vector<migraphx::shape::dynamic_dimension>{
                                    {canonical_count}})}}),
            delta,
            squeezed);
        m2.add_return({add, broadcast});
    }
    EXPECT(m1 == m2);
}

// Rebuild converging paths together so a strict consumer never sees one canonicalized input and
// one stale input while its shape is inferred.
TEST_CASE(simplify_symbolic_dimensions_converging_producers)
{
    using migraphx::sym::var;

    const auto canonical_count = var("canonical_count", {1, 8});
    const auto alternate_count = var("alternate_count", {1, 8});

    migraphx::module m1;
    {
        auto start =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto canonical = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto alternate = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{alternate_count})}}),
            start,
            limit,
            delta);
        auto merged = m1.add_instruction(migraphx::make_op("add"), canonical, alternate);
        auto first  = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{alternate_count})}}),
            start,
            limit,
            delta);
        auto second = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{alternate_count})}}),
            start,
            limit,
            delta);
        auto broadcast =
            m1.add_instruction(migraphx::make_op("broadcast", {{"axis", 0}}), first, second);
        m1.add_return({merged, broadcast});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto start =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto canonical = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto alternate = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto merged = m2.add_instruction(migraphx::make_op("add"), canonical, alternate);
        auto first  = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto second = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto broadcast =
            m2.add_instruction(migraphx::make_op("broadcast", {{"axis", 0}}), first, second);
        m2.add_return({merged, broadcast});
    }
    EXPECT(m1 == m2);
}

// Resolve replacement expressions through other equivalence classes before rebuilding the graph.
// Otherwise C -> 2*B remains stale after B -> A and a second pass changes it to 2*A.
TEST_CASE(simplify_symbolic_dimensions_nested_substitutions_idempotent)
{
    using migraphx::sym::var;

    const auto a = var("a", {1, 8});
    const auto b = var("b", {1, 8});
    const auto c = var("c", {2, 16});

    migraphx::module m1;
    {
        auto start =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto concat_limit =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{16}}});
        auto delta =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto a_range = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim", migraphx::to_value(migraphx::shape::dynamic_dimension{a})}}),
            start,
            limit,
            delta);
        auto b_range = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim", migraphx::to_value(migraphx::shape::dynamic_dimension{b})}}),
            start,
            limit,
            delta);
        auto ab = m1.add_instruction(migraphx::make_op("add"), a_range, b_range);
        auto twice_b =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), b_range, b_range);
        auto c_range = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 16},
                 {"output_dim", migraphx::to_value(migraphx::shape::dynamic_dimension{c})}}),
            start,
            concat_limit,
            delta);
        auto twice_b_c = m1.add_instruction(migraphx::make_op("add"), twice_b, c_range);
        m1.add_return({ab, twice_b_c});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto start =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto concat_limit =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{16}}});
        auto delta =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto a_range = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim", migraphx::to_value(migraphx::shape::dynamic_dimension{a})}}),
            start,
            limit,
            delta);
        auto b_range = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim", migraphx::to_value(migraphx::shape::dynamic_dimension{a})}}),
            start,
            limit,
            delta);
        auto ab = m2.add_instruction(migraphx::make_op("add"), a_range, b_range);
        auto twice_a =
            m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), b_range, b_range);
        auto c_range = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 16},
                 {"output_dim", migraphx::to_value(migraphx::shape::dynamic_dimension{2 * a})}}),
            start,
            concat_limit,
            delta);
        auto twice_a_c = m2.add_instruction(migraphx::make_op("add"), twice_a, c_range);
        m2.add_return({ab, twice_a_c});
    }
    EXPECT(m1 == m2);

    auto snapshot = m1;
    run_pass(m1);
    EXPECT(m1 == snapshot);
}

// An unrelated symbolic equality must not reinterpret range-based broadcast attributes as
// symbolic expressions.
TEST_CASE(simplify_symbolic_dimensions_preserve_range_broadcast_dimensions)
{
    using migraphx::sym::var;

    const auto canonical_count = var("canonical_count", {1, 8});
    const auto alternate_count = var("alternate_count", {1, 8});
    const std::vector<migraphx::shape::dynamic_dimension> broadcast_dims{{1, 4}, {6, 6}};

    migraphx::module m1;
    {
        auto data   = m1.add_parameter("data", {migraphx::shape::float_type, {1, 6}});
        auto target = m1.add_parameter("target", {migraphx::shape::float_type, broadcast_dims});
        auto start =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto canonical = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto alternate = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{alternate_count})}}),
            start,
            limit,
            delta);
        auto merged    = m1.add_instruction(migraphx::make_op("add"), canonical, alternate);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(broadcast_dims)}}),
            data,
            target);
        m1.add_return({merged, broadcast});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto data   = m2.add_parameter("data", {migraphx::shape::float_type, {1, 6}});
        auto target = m2.add_parameter("target", {migraphx::shape::float_type, broadcast_dims});
        auto start =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto canonical = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto alternate = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto merged    = m2.add_instruction(migraphx::make_op("add"), canonical, alternate);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast",
                              {{"out_dyn_dims", migraphx::to_value(broadcast_dims)}}),
            data,
            target);
        m2.add_return({merged, broadcast});
    }
    EXPECT(m1 == m2);
}

// Exercise the remaining mapped operation families with one shared equivalence class. The
// handlers must replace operation attributes while leaving unrelated parameter metadata intact.
TEST_CASE(simplify_symbolic_dimensions_operation_handlers)
{
    using migraphx::sym::var;

    const auto canonical_count = var("canonical_count", {1, 8});
    const auto alternate_count = var("alternate_count", {1, 8});
    const migraphx::shape alternate_shape{
        migraphx::shape::int64_type,
        std::vector<migraphx::shape::dynamic_dimension>{{alternate_count}}};
    const migraphx::shape canonical_shape{
        migraphx::shape::int64_type,
        std::vector<migraphx::shape::dynamic_dimension>{{canonical_count}}};

    migraphx::module m1;
    {
        auto start =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto canonical = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto alternate = m1.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{alternate_count})}}),
            start,
            limit,
            delta);
        // The first input chooses canonical_count for every alternate_count attribute below.
        auto add        = m1.add_instruction(migraphx::make_op("add"), canonical, alternate);
        auto allocation = m1.add_instruction(
            migraphx::make_op("allocate", {{"shape", migraphx::to_value(alternate_shape)}}));
        auto eval = m1.add_instruction(
            migraphx::make_op(
                "eval_expr_from_shape",
                {{"expressions",
                  migraphx::to_value(std::vector<migraphx::sym::expr>{alternate_count})},
                 {"input_shapes",
                  migraphx::to_value(std::vector<migraphx::shape>{alternate_shape})}}),
            alternate);
        auto reshape = m1.add_instruction(
            migraphx::make_op("reshape",
                              {{"dims",
                                migraphx::to_value(std::vector<migraphx::dim_like>{
                                    migraphx::shape::dynamic_dimension{alternate_count}})}}),
            alternate);
        m1.add_return({add, allocation, canonical, alternate, eval, reshape});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto start =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto limit =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{8}}});
        auto delta =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{1}}});
        auto canonical = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto alternate = m2.add_instruction(
            migraphx::make_op(
                "dynamic_range",
                {{"max_output", 8},
                 {"output_dim",
                  migraphx::to_value(migraphx::shape::dynamic_dimension{canonical_count})}}),
            start,
            limit,
            delta);
        auto add        = m2.add_instruction(migraphx::make_op("add"), canonical, alternate);
        auto allocation = m2.add_instruction(
            migraphx::make_op("allocate", {{"shape", migraphx::to_value(canonical_shape)}}));
        auto eval = m2.add_instruction(
            migraphx::make_op(
                "eval_expr_from_shape",
                {{"expressions",
                  migraphx::to_value(std::vector<migraphx::sym::expr>{canonical_count})},
                 {"input_shapes",
                  migraphx::to_value(std::vector<migraphx::shape>{canonical_shape})}}),
            alternate);
        auto reshape = m2.add_instruction(
            migraphx::make_op("reshape",
                              {{"dims",
                                migraphx::to_value(std::vector<migraphx::dim_like>{
                                    migraphx::shape::dynamic_dimension{canonical_count}})}}),
            alternate);
        m2.add_return({add, allocation, canonical, alternate, eval, reshape});
    }
    EXPECT(m1 == m2);
}

// Model the MaskRCNN post-processing pattern: NMS produces a runtime proposal count, TopK limits
// those proposals, and NonZero produces a separate count that later meets TopK at a pointwise op.
TEST_CASE(simplify_symbolic_dimensions_maskrcnn_postprocess)
{
    using migraphx::sym::lit;
    using migraphx::sym::resolve_min;
    using migraphx::sym::var;

    constexpr int64_t n_boxes = 6;
    constexpr int64_t k       = 4;
    const auto nms_count      = var("nms_count", {0, n_boxes});
    const auto nonzero_count  = var("nonzero_count", {0, k});
    const auto nms_extent     = migraphx::sym::min(nms_count, lit(n_boxes));
    const auto topk_count     = resolve_min(lit(k), nms_extent);

    migraphx::module m1;
    {
        auto boxes  = m1.add_parameter("boxes", {migraphx::shape::float_type, {1, n_boxes, 4}});
        auto scores = m1.add_parameter("scores", {migraphx::shape::float_type, {1, 1, n_boxes}});
        auto max_output    = m1.add_parameter("max_output", {migraphx::shape::int64_type, {1}});
        auto iou_threshold = m1.add_parameter("iou_threshold", {migraphx::shape::float_type, {1}});
        auto score_threshold =
            m1.add_parameter("score_threshold", {migraphx::shape::float_type, {1}});
        auto mask = m1.add_parameter("mask", {migraphx::shape::bool_type, {2, 2}});

        // Match the parser's NMS expansion: padded tuple outputs are trimmed to num_selected.
        auto nms =
            m1.add_instruction(migraphx::make_op("nonmaxsuppression", {{"center_point_box", true}}),
                               boxes,
                               scores,
                               max_output,
                               iou_threshold,
                               score_threshold);
        auto nms_indices =
            m1.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nms);
        auto num_selected =
            m1.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nms);
        auto zero =
            m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto nms_slice = m1.add_instruction(
            migraphx::make_op("dyn_slice",
                              {{"axes", {0}},
                               {"starts", {0}},
                               {"ends", migraphx::value::array{migraphx::to_value(nms_count)}}}),
            nms_indices,
            zero,
            num_selected);
        auto box_column = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), nms_slice);
        auto box_indices =
            m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), box_column);
        // Gather NMS-selected scores, then apply TopK so its output extent is min(k, nms_extent).
        auto flat_scores =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {n_boxes}}}), scores);
        auto gathered_scores = m1.add_instruction(
            migraphx::make_op("gather", {{"axis", 0}}), flat_scores, box_indices);
        auto topk = m1.add_instruction(
            migraphx::make_op("topk", {{"k", k}, {"axis", 0}, {"largest", true}}), gathered_scores);
        auto topk_values =
            m1.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), topk);

        // Match the parser's NonZero expansion and expose its runtime count as a rank-1 float
        // tensor.
        auto nonzero = m1.add_instruction(migraphx::make_op("nonzero"), mask);
        auto nonzero_indices =
            m1.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
        auto num_nonzero =
            m1.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
        auto nonzero_slice = m1.add_instruction(
            migraphx::make_op(
                "dyn_slice",
                {{"axes", {1}},
                 {"starts", {0}},
                 {"ends", migraphx::value::array{migraphx::to_value(nonzero_count)}}}),
            nonzero_indices,
            zero,
            num_nonzero);
        auto nonzero_row = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}),
            nonzero_slice);
        nonzero_row =
            m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), nonzero_row);
        auto nonzero_values = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
            nonzero_row);
        nonzero_values = m1.add_instruction(
            migraphx::make_op("reshape",
                              {{"dims",
                                migraphx::to_value(std::vector<migraphx::dim_like>{
                                    migraphx::shape::dynamic_dimension{nonzero_count}})}}),
            nonzero_values);

        // This is the symbolic collision: both inputs have the same runtime length but carry
        // independently created TopK and NonZero expressions.
        auto merged = m1.add_instruction(migraphx::make_op("add"), topk_values, nonzero_values);
        m1.add_return({merged, nms_slice, topk_values, nonzero_slice});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto boxes  = m2.add_parameter("boxes", {migraphx::shape::float_type, {1, n_boxes, 4}});
        auto scores = m2.add_parameter("scores", {migraphx::shape::float_type, {1, 1, n_boxes}});
        auto max_output    = m2.add_parameter("max_output", {migraphx::shape::int64_type, {1}});
        auto iou_threshold = m2.add_parameter("iou_threshold", {migraphx::shape::float_type, {1}});
        auto score_threshold =
            m2.add_parameter("score_threshold", {migraphx::shape::float_type, {1}});
        auto mask = m2.add_parameter("mask", {migraphx::shape::bool_type, {2, 2}});

        auto nms =
            m2.add_instruction(migraphx::make_op("nonmaxsuppression", {{"center_point_box", true}}),
                               boxes,
                               scores,
                               max_output,
                               iou_threshold,
                               score_threshold);
        auto nms_indices =
            m2.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nms);
        auto num_selected =
            m2.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nms);
        auto zero =
            m2.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {int64_t{0}}});
        auto nms_slice = m2.add_instruction(
            migraphx::make_op("dyn_slice",
                              {{"axes", {0}},
                               {"starts", {0}},
                               {"ends", migraphx::value::array{migraphx::to_value(nms_count)}}}),
            nms_indices,
            zero,
            num_selected);
        auto box_column = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), nms_slice);
        auto box_indices =
            m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), box_column);
        auto flat_scores =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {n_boxes}}}), scores);
        auto gathered_scores = m2.add_instruction(
            migraphx::make_op("gather", {{"axis", 0}}), flat_scores, box_indices);
        auto topk = m2.add_instruction(
            migraphx::make_op("topk", {{"k", k}, {"axis", 0}, {"largest", true}}), gathered_scores);
        auto topk_values =
            m2.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), topk);

        auto nonzero = m2.add_instruction(migraphx::make_op("nonzero"), mask);
        auto nonzero_indices =
            m2.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 0}}), nonzero);
        auto num_nonzero =
            m2.add_instruction(migraphx::make_op("get_tuple_elem", {{"index", 1}}), nonzero);
        auto nonzero_slice = m2.add_instruction(
            migraphx::make_op("dyn_slice",
                              {{"axes", {1}},
                               {"starts", {0}},
                               {"ends", migraphx::value::array{migraphx::to_value(topk_count)}}}),
            nonzero_indices,
            zero,
            num_nonzero);
        auto nonzero_row = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}),
            nonzero_slice);
        nonzero_row =
            m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), nonzero_row);
        auto nonzero_values = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
            nonzero_row);
        nonzero_values = m2.add_instruction(
            migraphx::make_op("reshape",
                              {{"dims",
                                migraphx::to_value(std::vector<migraphx::dim_like>{
                                    migraphx::shape::dynamic_dimension{topk_count}})}}),
            nonzero_values);
        auto merged = m2.add_instruction(migraphx::make_op("add"), topk_values, nonzero_values);
        m2.add_return({merged, nms_slice, topk_values, nonzero_slice});
    }
    EXPECT(m1 == m2);
}

// The same mask has a different length in each branch of a merged decoder.
TEST_CASE(simplify_symbolic_dimensions_if_shared_input)
{
    using dd         = migraphx::shape::dynamic_dimension;
    const auto seq   = migraphx::sym::var("seq", {1, 8});
    const auto total = migraphx::sym::var("total", {1, 12});
    const auto mask  = migraphx::sym::var("mask", {1, 12});
    const migraphx::shape seq_shape{migraphx::shape::float_type, {dd{seq}}};
    const migraphx::shape total_shape{migraphx::shape::float_type, {dd{total}}};
    const migraphx::shape mask_shape{migraphx::shape::float_type, {dd{mask}}};

    migraphx::program p;
    auto* mm     = p.get_main_module();
    auto cond    = mm->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type});
    auto other   = mm->add_parameter("other", migraphx::shape{migraphx::shape::bool_type});
    auto x       = mm->add_parameter("seq", seq_shape);
    auto z       = mm->add_parameter("total", total_shape);
    auto y       = mm->add_parameter("mask", mask_shape);
    auto* cached = p.create_module("cached");
    auto sum     = cached->add_instruction(migraphx::make_op("add"), z, y);
    auto read    = cached->add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{mask})}}),
        y);
    cached->add_return(
        {cached->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), sum), read});
    auto* plain = p.create_module("plain");
    auto add    = plain->add_instruction(migraphx::make_op("add"), x, y);
    auto length = plain->add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{mask})}}),
        y);
    plain->add_return(
        {plain->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), add), length});
    auto select = mm->add_instruction(migraphx::make_op("if"), {cond}, {cached, plain});
    auto again  = mm->add_instruction(migraphx::make_op("if"), {other}, {cached, plain});
    mm->add_return({select, again});

    migraphx::run_passes(
        p, {migraphx::simplify_symbolic_dimensions{}, migraphx::dead_code_elimination{}});

    migraphx::program expected;
    auto* main       = expected.get_main_module();
    auto first       = main->add_parameter("cond", migraphx::shape{migraphx::shape::bool_type});
    auto second      = main->add_parameter("other", migraphx::shape{migraphx::shape::bool_type});
    auto tokens      = main->add_parameter("seq", seq_shape);
    auto all         = main->add_parameter("total", total_shape);
    auto shared      = main->add_parameter("mask", mask_shape);
    auto* with_past  = expected.create_module("cached");
    auto full_mask   = with_past->add_parameter("x0", total_shape);
    auto full_sum    = with_past->add_instruction(migraphx::make_op("add"), all, full_mask);
    auto full_length = with_past->add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{total})}}),
        full_mask);
    with_past->add_return(
        {with_past->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), full_sum),
         full_length});
    auto* without_past = expected.create_module("plain");
    auto seq_mask      = without_past->add_parameter("x0", seq_shape);
    auto seq_sum       = without_past->add_instruction(migraphx::make_op("add"), tokens, seq_mask);
    auto seq_length    = without_past->add_instruction(
        migraphx::make_op(
            "eval_expr_from_shape",
            {{"expressions", migraphx::to_value(std::vector<migraphx::sym::expr>{seq})}}),
        seq_mask);
    without_past->add_return(
        {without_past->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), seq_sum),
         seq_length});
    auto a =
        main->add_instruction(migraphx::make_op("if"), {first, shared}, {with_past, without_past});
    auto b =
        main->add_instruction(migraphx::make_op("if"), {second, shared}, {with_past, without_past});
    main->add_return({a, b});
    EXPECT(p.sort() == expected.sort());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
