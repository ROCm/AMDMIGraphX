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

#include <limits>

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

// The number of elements of an 8-element x above 0.5: only known at run time, but at most 8
static migraphx::instruction_ref add_count_above_half(migraphx::module& m)
{
    auto x    = m.add_parameter("x", {migraphx::shape::float_type, {8}});
    auto half = m.add_literal(
        migraphx::literal{{migraphx::shape::float_type, {8}}, std::vector<float>(8, 0.5f)});
    auto above = m.add_instruction(migraphx::make_op("greater"), x, half);
    above      = m.add_instruction(
        migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}), above);
    auto count = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), above);
    return m.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), count);
}

// A range from `start` by `delta` up to `limit`, whose length is the symbol n up to `bound`
static migraphx::instruction_ref add_range(migraphx::module& m,
                                           migraphx::instruction_ref limit,
                                           migraphx::shape::type_t type,
                                           double start,
                                           std::size_t bound,
                                           double delta = 1)
{
    auto first = m.add_literal(migraphx::literal{migraphx::shape{type}, {start}});
    auto step  = m.add_literal(migraphx::literal{migraphx::shape{type}, {delta}});
    const migraphx::shape::dynamic_dimension length{
        migraphx::sym::var("n", {0, static_cast<int64_t>(bound)})};
    return m.add_instruction(
        migraphx::make_op("dynamic_range", {{"output_dim", migraphx::to_value(length)}}),
        first,
        limit,
        step);
}

static const std::size_t unbounded = std::numeric_limits<int>::max();

TEST_CASE(simplify_symbolic_dimensions_range_length_from_count)
{
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        m1.add_return({add_range(m1, count, migraphx::shape::int64_type, 0, unbounded)});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto count = add_count_above_half(m2);
        m2.add_return({add_range(m2, count, migraphx::shape::int64_type, 0, 8)});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_start_above_limit)
{
    // The start is above every value the limit can take, so the range is empty
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        m1.add_return({add_range(m1, count, migraphx::shape::int64_type, 10, unbounded)});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto count = add_count_above_half(m2);
        m2.add_return({add_range(m2, count, migraphx::shape::int64_type, 10, 0)});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_negative_start)
{
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        m1.add_return({add_range(m1, count, migraphx::shape::int64_type, -3, unbounded)});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto count = add_count_above_half(m2);
        m2.add_return({add_range(m2, count, migraphx::shape::int64_type, -3, 11)});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_delta_not_one)
{
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        m1.add_return({add_range(m1, count, migraphx::shape::int64_type, 0, unbounded, 2)});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_without_output_dim)
{
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        auto zero =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {0}});
        auto one =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {1}});
        m1.add_return({m1.add_instruction(migraphx::make_op("dynamic_range"), zero, count, one)});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_length_from_arith)
{
    // max(min((count + 1) * 2 - 1, 20), 3), or 5 when that is 20, cast to float and back: at most
    // 17
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        auto one =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {1}});
        auto two =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {2}});
        auto three =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {3}});
        auto five =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {5}});
        auto twenty =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {20}});
        auto a    = m1.add_instruction(migraphx::make_op("add"), count, one);
        auto b    = m1.add_instruction(migraphx::make_op("mul"), a, two);
        auto c    = m1.add_instruction(migraphx::make_op("sub"), b, one);
        auto d    = m1.add_instruction(migraphx::make_op("min"), c, twenty);
        auto e    = m1.add_instruction(migraphx::make_op("max"), d, three);
        auto cond = m1.add_instruction(migraphx::make_op("less"), e, twenty);
        auto f    = m1.add_instruction(migraphx::make_op("where"), cond, e, five);
        f         = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), f);
        f = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}), f);
        m1.add_return({add_range(m1, f, migraphx::shape::int64_type, 0, unbounded)});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto count = add_count_above_half(m2);
        auto one =
            m2.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {1}});
        auto two =
            m2.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {2}});
        auto three =
            m2.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {3}});
        auto five =
            m2.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {5}});
        auto twenty =
            m2.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {20}});
        auto a    = m2.add_instruction(migraphx::make_op("add"), count, one);
        auto b    = m2.add_instruction(migraphx::make_op("mul"), a, two);
        auto c    = m2.add_instruction(migraphx::make_op("sub"), b, one);
        auto d    = m2.add_instruction(migraphx::make_op("min"), c, twenty);
        auto e    = m2.add_instruction(migraphx::make_op("max"), d, three);
        auto cond = m2.add_instruction(migraphx::make_op("less"), e, twenty);
        auto f    = m2.add_instruction(migraphx::make_op("where"), cond, e, five);
        f         = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), f);
        f = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}), f);
        m2.add_return({add_range(m2, f, migraphx::shape::int64_type, 0, 17)});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_length_unbounded_input)
{
    // The limit adds an input without a known range
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        auto p     = m1.add_parameter("p", migraphx::shape{migraphx::shape::int64_type});
        auto limit = m1.add_instruction(migraphx::make_op("add"), count, p);
        m1.add_return({add_range(m1, limit, migraphx::shape::int64_type, 0, unbounded)});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_length_sentinel)
{
    // The limit is the count, or INT64_MAX as a no-limit value, cast to int32, which cannot hold
    // it
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        auto four =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {4}});
        auto big   = m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type},
                                                      {std::numeric_limits<int64_t>::max()}});
        auto cond  = m1.add_instruction(migraphx::make_op("less"), count, four);
        auto wide  = m1.add_instruction(migraphx::make_op("where"), cond, count, big);
        auto limit = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int32_type}}), wide);
        m1.add_return({add_range(m1, limit, migraphx::shape::int32_type, 0, unbounded)});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_length_wrap)
{
    // count - 1 is -1 when nothing is selected, which a uint8 wraps to 255
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        auto one =
            m1.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {1}});
        auto less_one = m1.add_instruction(migraphx::make_op("sub"), count, one);
        auto narrow   = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::uint8_type}}), less_one);
        auto limit = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::int64_type}}), narrow);
        m1.add_return({add_range(m1, limit, migraphx::shape::int64_type, 0, unbounded)});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_length_fraction_start)
{
    // Only a whole-number start is bounded
    migraphx::module m1;
    {
        auto count = add_count_above_half(m1);
        auto limit = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), count);
        m1.add_return({add_range(m1, limit, migraphx::shape::float_type, -0.5, unbounded)});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_length_in_consumers)
{
    // The narrowed length reaches the shapes and attributes computed from it
    using migraphx::sym::lit;
    using migraphx::sym::var;
    migraphx::module m1;
    {
        auto count  = add_count_above_half(m1);
        auto range  = add_range(m1, count, migraphx::shape::int64_type, 0, unbounded);
        auto column = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), range);
        const std::vector<migraphx::shape::dynamic_dimension> dims{{var("n", {0, unbounded})},
                                                                   {lit(3)}};
        m1.add_return({m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_dyn_dims", migraphx::to_value(dims)}}),
            column)});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto count  = add_count_above_half(m2);
        auto range  = add_range(m2, count, migraphx::shape::int64_type, 0, 8);
        auto column = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), range);
        const std::vector<migraphx::shape::dynamic_dimension> dims{{var("n", {0, 8})}, {lit(3)}};
        m2.add_return({m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_dyn_dims", migraphx::to_value(dims)}}),
            column)});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(simplify_symbolic_dimensions_range_length_in_equivalence_set)
{
    // A pointwise op makes the length equal to the symbol of a parameter, which stays as it is,
    // so the length takes that symbol instead of the inferred bound
    using migraphx::sym::var;
    const migraphx::shape p_shape{
        migraphx::shape::int64_type,
        std::vector<migraphx::shape::dynamic_dimension>{{var("m", {1, 20})}}};
    migraphx::module m1;
    {
        auto p     = m1.add_parameter("p", p_shape);
        auto count = add_count_above_half(m1);
        auto range = add_range(m1, count, migraphx::shape::int64_type, 0, unbounded);
        m1.add_return({m1.add_instruction(migraphx::make_op("add"), p, range)});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto p     = m2.add_parameter("p", p_shape);
        auto count = add_count_above_half(m2);
        auto first =
            m2.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {0}});
        auto step =
            m2.add_literal(migraphx::literal{migraphx::shape{migraphx::shape::int64_type}, {1}});
        const migraphx::shape::dynamic_dimension length{var("m", {1, 20})};
        auto range = m2.add_instruction(
            migraphx::make_op("dynamic_range", {{"output_dim", migraphx::to_value(length)}}),
            first,
            count,
            step);
        m2.add_return({m2.add_instruction(migraphx::make_op("add"), p, range)});
    }
    EXPECT(m1 == m2);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
