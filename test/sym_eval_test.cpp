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

#include <migraphx/common.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/program.hpp>
#include <migraphx/sym_argument.hpp>
#include <migraphx/value.hpp>
#include <limits>
#include "test.hpp"

using migraphx::shape;
using migraphx::sym::interval;
using migraphx::sym::lit;
using migraphx::sym::var;
using symbolic_tensor_value = std::vector<migraphx::sym::expr>;

symbolic_tensor_value sym_values(migraphx::instruction_ref ins)
{
    auto result = ins->sym_eval();
    if(result.empty())
        return {};
    return result.get().to_vector();
}

struct unsupported_symbolic_op
{
    std::string name() const { return "unsupported_symbolic_op"; }
    shape compute_shape(const std::vector<shape>& inputs) const { return inputs.front(); }
};

struct fallback_identity_op
{
    std::string name() const { return "fallback_identity_op"; }
    shape compute_shape(const std::vector<shape>& inputs) const { return inputs.front(); }
    migraphx::argument compute(const shape&, std::vector<migraphx::argument> args) const
    {
        return args.front();
    }
};

struct const_fold_before_symbolic_op
{
    std::string name() const { return "const_fold_before_symbolic_op"; }
    shape compute_shape(const std::vector<shape>& inputs) const { return inputs.front(); }
    migraphx::argument compute(const shape&, std::vector<migraphx::argument> args) const
    {
        return args.front();
    }
    migraphx::sym_argument symbolic_compute(const shape& output_shape,
                                            const std::vector<migraphx::sym_argument>&) const
    {
        return {{lit(99)}, output_shape};
    }
};

struct wrong_count_symbolic_op
{
    std::string name() const { return "wrong_count_symbolic_op"; }
    shape compute_shape(const std::vector<shape>&) const { return {shape::int64_type, {2}}; }
    migraphx::sym_argument symbolic_compute(const shape& output_shape,
                                            const std::vector<migraphx::sym_argument>&) const
    {
        return migraphx::sym_argument{{lit(1)}, output_shape};
    }
};

struct incomplete_symbolic_op
{
    std::string name() const { return "incomplete_symbolic_op"; }
    shape compute_shape(const std::vector<shape>&) const { return {shape::int64_type, {2}}; }
    migraphx::sym_argument symbolic_compute(const shape& output_shape,
                                            const std::vector<migraphx::sym_argument>&) const
    {
        return migraphx::sym_argument{{lit(1), {}}, output_shape};
    }
};

static std::size_t& symbolic_identity_calls()
{
    static std::size_t result = 0;
    return result;
}

struct counting_symbolic_identity
{
    std::string name() const { return "counting_symbolic_identity"; }
    shape compute_shape(const std::vector<shape>& inputs) const { return inputs.front(); }
    migraphx::sym_argument symbolic_compute(const shape& output_shape,
                                            const std::vector<migraphx::sym_argument>& args) const
    {
        ++symbolic_identity_calls();
        if(args.size() != 1)
            return {};
        return args[0].reshape(output_shape);
    }
};

TEST_CASE(sym_eval_literal)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_literal(
        migraphx::literal{shape{shape::int64_type, {3}}, std::vector<int64_t>{-1, 2, 3}});
    EXPECT(sym_values(x) == symbolic_tensor_value{lit(-1), lit(2), lit(3)});
}

TEST_CASE(sym_eval_float_literal)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_literal(
        migraphx::literal{shape{shape::float_type, {3}}, std::vector<float>{-1.5, 2.25, 3.0}});
    EXPECT(sym_values(x) == symbolic_tensor_value{lit(-1.5), lit(2.25), lit(3.0)});
}

TEST_CASE(sym_eval_float_arithmetic_fallback_preserves_rounding)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_literal(
        migraphx::literal{shape{shape::float_type, {1}}, std::vector<float>{16777216.0}});
    auto y =
        mm->add_literal(migraphx::literal{shape{shape::float_type, {1}}, std::vector<float>{1.0}});
    auto result = mm->add_instruction(migraphx::make_op("add"), x, y);
    EXPECT(sym_values(result) == symbolic_tensor_value{lit(16777216.0)});
}

TEST_CASE(sym_eval_literal_preserves_layout)
{
    migraphx::program p;
    auto* mm           = p.get_main_module();
    const shape layout = {shape::int64_type, {2, 2}, {1, 2}};
    auto x = mm->add_literal(migraphx::literal{layout, std::vector<int64_t>{1, 2, 3, 4}});
    const auto result = x->sym_eval();
    EXPECT(not result.empty());
    EXPECT(result.get_shape() == layout);
    EXPECT(result.m_data.size() == layout.element_space());
    EXPECT(result.get().to_vector() == symbolic_tensor_value{lit(1), lit(2), lit(3), lit(4)});
}

TEST_CASE(sym_eval_reshape_materializes_layout)
{
    migraphx::program p;
    auto* mm           = p.get_main_module();
    const shape layout = {shape::int64_type, {2, 2}, {1, 2}};
    auto x       = mm->add_literal(migraphx::literal{layout, std::vector<int64_t>{1, 2, 3, 4}});
    auto reshape = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {4}}}), x);
    const auto result = reshape->sym_eval();
    const shape expected_shape{shape::int64_type, {4}};
    EXPECT(not result.empty());
    EXPECT(result.get_shape() == expected_shape);
    EXPECT(result.get().to_vector() == symbolic_tensor_value{lit(1), lit(2), lit(3), lit(4)});
}

TEST_CASE(sym_eval_dimensions_of)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter(
        "x",
        shape{shape::float_type, {shape::dynamic_dimension{lit(1)}, shape::dynamic_dimension{s}}});
    auto dims =
        mm->add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 2}}), x);
    EXPECT(sym_values(dims) == symbolic_tensor_value{lit(1), s});
}

TEST_CASE(sym_eval_slice_reverse_singleton_axis)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter(
        "x",
        shape{shape::float_type, {shape::dynamic_dimension{s}, shape::dynamic_dimension{lit(4)}}});
    auto dims =
        mm->add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 2}}), x);
    auto row  = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2}}}), dims);
    auto full = mm->add_instruction(
        migraphx::make_op("slice", {{"axes", {-2}}, {"starts", {-1}}, {"ends", {1}}}), row);
    auto rev = mm->add_instruction(migraphx::make_op("reverse", {{"axes", {-2}}}), full);
    EXPECT(sym_values(full) == symbolic_tensor_value{s, lit(4)});
    EXPECT(sym_values(rev) == symbolic_tensor_value{s, lit(4)});

    auto crop = mm->add_instruction(
        migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), row);
    auto mixed = mm->add_instruction(migraphx::make_op("reverse", {{"axes", {0, 1}}}), row);
    EXPECT(crop->sym_eval().empty());
    EXPECT(mixed->sym_eval().empty());
}

TEST_CASE(sym_eval_eval_expr_from_shape)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter(
        "x",
        shape{shape::float_type, {shape::dynamic_dimension{lit(1)}, shape::dynamic_dimension{s}}});
    const symbolic_tensor_value expressions = {lit(1), s + lit(1)};
    auto result =
        mm->add_instruction(migraphx::make_op("eval_expr_from_shape",
                                              {{"expressions", migraphx::to_value(expressions)}}),
                            x);
    EXPECT(sym_values(result) == expressions);
}

TEST_CASE(sym_eval_recursive)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter(
        "x",
        shape{shape::float_type, {shape::dynamic_dimension{lit(1)}, shape::dynamic_dimension{s}}});
    auto dims =
        mm->add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 2}}), x);
    auto one =
        mm->add_literal(migraphx::literal{shape{shape::int64_type, {1}}, std::vector<int64_t>{1}});
    auto broadcast_one =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2}}}), one);
    auto result = mm->add_instruction(migraphx::make_op("add"), dims, broadcast_one);
    EXPECT(sym_values(result) == symbolic_tensor_value{lit(2), s + lit(1)});
}

TEST_CASE(sym_eval_broadcast_view)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto one =
        mm->add_literal(migraphx::literal{shape{shape::int64_type, {1}}, std::vector<int64_t>{1}});
    auto broadcast_one =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2}}}), one);
    const auto result = broadcast_one->sym_eval();
    const shape expected_shape{shape::int64_type, {2}, {0}};
    EXPECT(not result.empty());
    EXPECT(result.get_shape() == expected_shape);
    EXPECT(result.m_data.size() == 1);
    EXPECT(result.get().to_vector() == symbolic_tensor_value{lit(1), lit(1)});
}

TEST_CASE(sym_eval_broadcast_eval_fallback)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto one =
        mm->add_literal(migraphx::literal{shape{shape::int64_type, {1}}, std::vector<int64_t>{1}});
    auto broadcast_one =
        mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2}}}), one);
    auto fallback     = mm->add_instruction(fallback_identity_op{}, broadcast_one);
    const auto result = fallback->sym_eval();
    const shape expected_shape{shape::int64_type, {2}, {0}};
    EXPECT(not result.empty());
    EXPECT(result.get_shape() == expected_shape);
    EXPECT(result.m_data.size() == 1);
    EXPECT(result.get().to_vector() == symbolic_tensor_value{lit(1), lit(1)});
}

TEST_CASE(sym_eval_diamond_memoized)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_literal(
        migraphx::literal{shape{shape::int64_type, {2}}, std::vector<int64_t>{1, 2}});
    symbolic_identity_calls() = 0;
    auto shared               = mm->add_instruction(counting_symbolic_identity{}, x);
    auto result               = mm->add_instruction(migraphx::make_op("add"), shared, shared);
    EXPECT(sym_values(result) == symbolic_tensor_value{lit(2), lit(4)});
    EXPECT(symbolic_identity_calls() == 1);
}

TEST_CASE(sym_eval_static_eval_fallback)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_literal(
        migraphx::literal{shape{shape::int64_type, {2}}, std::vector<int64_t>{1, -2}});
    auto result = mm->add_instruction(migraphx::make_op("neg"), x);
    EXPECT(sym_values(result) == symbolic_tensor_value{lit(-1), lit(2)});
}

TEST_CASE(sym_eval_const_folds_before_symbolic_compute)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x =
        mm->add_literal(migraphx::literal{shape{shape::int64_type, {1}}, std::vector<int64_t>{7}});
    auto result = mm->add_instruction(const_fold_before_symbolic_op{}, x);
    EXPECT(sym_values(result) == symbolic_tensor_value{lit(7)});
}

TEST_CASE(sym_eval_unsupported)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", shape{shape::int64_type, {2}});
    auto result = mm->add_instruction(unsupported_symbolic_op{}, x);
    EXPECT(result->sym_eval().empty());
}

TEST_CASE(sym_eval_unsigned_clamps)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_literal(
        migraphx::literal{shape{shape::uint64_type, {1}},
                          std::vector<uint64_t>{std::numeric_limits<uint64_t>::max()}});
    EXPECT(sym_values(x) == symbolic_tensor_value{lit(std::numeric_limits<int64_t>::max())});
}

TEST_CASE(sym_eval_rejects_incomplete_value)
{
    migraphx::program p;
    auto result = p.get_main_module()->add_instruction(incomplete_symbolic_op{},
                                                       std::vector<migraphx::instruction_ref>{});
    EXPECT(result->sym_eval().empty());
}

TEST_CASE(sym_eval_rejects_wrong_element_count)
{
    migraphx::program p;
    auto result = p.get_main_module()->add_instruction(wrong_count_symbolic_op{},
                                                       std::vector<migraphx::instruction_ref>{});
    EXPECT(result->sym_eval().empty());
}

TEST_CASE(sym_eval_symbolic_reduce_min_with_integral_converts)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 1210400});
    auto data = mm->add_parameter("data", shape{shape::float_type, {shape::dynamic_dimension{s}}});
    auto count =
        mm->add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 1}}), data);
    auto cap = mm->add_literal(
        migraphx::literal{shape{shape::int64_type, {1}}, std::vector<int64_t>{200}});
    auto values = mm->add_instruction(migraphx::make_op("concat", {{"axis", 0}}), cap, count);
    values = mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::int32_type}}),
                                 values);
    auto result = mm->add_instruction(migraphx::make_op("reduce_min", {{"axes", {0}}}), values);
    result = mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::int64_type}}),
                                 result);

    auto expected = migraphx::sym::min(lit(200), s);
    EXPECT(sym_values(result) == symbolic_tensor_value{expected});
    EXPECT(expected.eval_interval_default().max == migraphx::sym::scalar{int64_t{200}});
}

TEST_CASE(sym_eval_rejects_unsafe_integral_narrowing)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {0, int64_t{1} + std::numeric_limits<int32_t>::max()});
    auto data = mm->add_parameter("data", shape{shape::float_type, {shape::dynamic_dimension{s}}});
    auto count =
        mm->add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 1}}), data);
    auto narrowed = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::int32_type}}), count);
    EXPECT(narrowed->sym_eval().empty());
}

static migraphx::instruction_ref add_int64(migraphx::module& m, int64_t value)
{
    return m.add_literal(
        migraphx::literal{shape{shape::int64_type, {1}}, std::vector<int64_t>{value}});
}

// A comparison with a bool result, as the ONNX parser adds it
static migraphx::instruction_ref add_compare(migraphx::module& m,
                                             const std::string& name,
                                             migraphx::instruction_ref x,
                                             migraphx::instruction_ref y)
{
    auto result = m.add_instruction(migraphx::make_op(name), x, y);
    return m.add_instruction(migraphx::make_op("convert", {{"target_type", shape::bool_type}}),
                             result);
}

// The number of elements of mask that are set
static migraphx::instruction_ref add_count(migraphx::module& m, migraphx::instruction_ref mask)
{
    auto flags =
        m.add_instruction(migraphx::make_op("convert", {{"target_type", shape::int64_type}}), mask);
    return m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), flags);
}

// The number of elements of x above 0.5, which is only known at run time
static migraphx::instruction_ref add_count_above(migraphx::module& m, migraphx::instruction_ref x)
{
    auto half =
        m.add_literal(migraphx::literal{shape{shape::float_type, {1}}, std::vector<float>{0.5}});
    half = m.add_instruction(
        migraphx::make_op("multibroadcast", {{"out_lens", x->get_shape().lens()}}), half);
    return add_count(m, add_compare(m, "greater", x, half));
}

TEST_CASE(sym_eval_bounds_literal)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_literal(
        migraphx::literal{shape{shape::int64_type, {3}}, std::vector<int64_t>{-1, 2, 3}});
    EXPECT(x->sym_eval_bounds() == interval{-1, 3});
}

TEST_CASE(sym_eval_bounds_symbolic_dimension)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter(
        "x",
        shape{shape::float_type, {shape::dynamic_dimension{lit(1)}, shape::dynamic_dimension{s}}});
    auto dims =
        mm->add_instruction(migraphx::make_op("dimensions_of", {{"start", 1}, {"end", 2}}), x);
    auto result = mm->add_instruction(migraphx::make_op("add"), dims, add_int64(*mm, 1));
    EXPECT(result->sym_eval_bounds() == interval{2, 17});
}

TEST_CASE(sym_eval_bounds_count)
{
    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto x     = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto count = add_count_above(*mm, x);
    EXPECT(count->sym_eval().empty());
    EXPECT(count->sym_eval_bounds() == interval{0, 8});
}

TEST_CASE(sym_eval_bounds_count_per_row)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", shape{shape::float_type, {2, 3}});
    auto y   = mm->add_parameter("y", shape{shape::float_type, {2, 3}});
    auto flags =
        mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::int64_type}}),
                            add_compare(*mm, "greater", x, y));
    auto rows    = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), flags);
    auto columns = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), flags);
    auto all     = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 1}}}), flags);
    EXPECT(rows->sym_eval_bounds() == interval{0, 3});
    EXPECT(columns->sym_eval_bounds() == interval{0, 2});
    EXPECT(all->sym_eval_bounds() == interval{0, 6});
}

TEST_CASE(sym_eval_bounds_sum_of_dimensions)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter(
        "x",
        shape{shape::float_type, {shape::dynamic_dimension{s}, shape::dynamic_dimension{lit(4)}}});
    auto dims =
        mm->add_instruction(migraphx::make_op("dimensions_of", {{"start", 0}, {"end", 2}}), x);
    auto result = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), dims);
    EXPECT(result->sym_eval_bounds() == interval{5, 20});
}

TEST_CASE(sym_eval_bounds_arithmetic)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto result = add_count_above(*mm, x);
    result      = mm->add_instruction(migraphx::make_op("add"), result, add_int64(*mm, 1));
    result      = mm->add_instruction(migraphx::make_op("mul"), result, add_int64(*mm, 2));
    result      = mm->add_instruction(migraphx::make_op("sub"), result, add_int64(*mm, 1));
    EXPECT(result->sym_eval_bounds() == interval{1, 17});
    auto capped = mm->add_instruction(migraphx::make_op("min"), result, add_int64(*mm, 9));
    EXPECT(capped->sym_eval_bounds() == interval{1, 9});
    auto raised = mm->add_instruction(migraphx::make_op("max"), result, add_int64(*mm, 3));
    EXPECT(raised->sym_eval_bounds() == interval{3, 17});
}

TEST_CASE(sym_eval_bounds_same_unknown)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto count  = add_count_above(*mm, x);
    auto result = mm->add_instruction(migraphx::make_op("sub"), count, count);
    EXPECT(result->sym_eval_bounds() == interval{0, 0});
}

TEST_CASE(sym_eval_bounds_different_unknowns)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto y      = mm->add_parameter("y", shape{shape::float_type, {4}});
    auto result = mm->add_instruction(
        migraphx::make_op("sub"), add_count_above(*mm, x), add_count_above(*mm, y));
    EXPECT(result->sym_eval_bounds() == interval{-4, 8});
}

TEST_CASE(sym_eval_bounds_logical)
{
    migraphx::program p;
    auto* mm  = p.get_main_module();
    auto x    = mm->add_parameter("x", shape{shape::bool_type, {4}});
    auto y    = mm->add_parameter("y", shape{shape::bool_type, {4}});
    auto flip = mm->add_instruction(migraphx::make_op("not"), x);
    auto both = mm->add_instruction(migraphx::make_op("logical_and"), flip, y);
    auto any  = mm->add_instruction(migraphx::make_op("logical_or"), x, y);
    auto one  = mm->add_instruction(migraphx::make_op("logical_xor"), x, y);
    EXPECT(add_count(*mm, flip)->sym_eval_bounds() == interval{0, 4});
    EXPECT(add_count(*mm, both)->sym_eval_bounds() == interval{0, 4});
    EXPECT(add_count(*mm, any)->sym_eval_bounds() == interval{0, 4});
    EXPECT(add_count(*mm, one)->sym_eval_bounds() == interval{0, 4});
}

TEST_CASE(sym_eval_bounds_integer_comparison)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", shape{shape::int64_type, {6}});
    auto y   = mm->add_parameter("y", shape{shape::int64_type, {6}});
    EXPECT(add_count(*mm, add_compare(*mm, "equal", x, y))->sym_eval_bounds() == interval{0, 6});
    EXPECT(add_count(*mm, add_compare(*mm, "less", x, y))->sym_eval_bounds() == interval{0, 6});
}

TEST_CASE(sym_eval_bounds_convert_to_bool)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", shape{shape::float_type, {4}});
    auto flags =
        mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::bool_type}}), x);
    flags = mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::int32_type}}),
                                flags);
    EXPECT(flags->sym_eval_bounds() == interval{0, 1});
}

TEST_CASE(sym_eval_bounds_where)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto count  = add_count_above(*mm, x);
    auto small  = add_compare(*mm, "less", count, add_int64(*mm, 4));
    auto result = mm->add_instruction(migraphx::make_op("where"), small, count, add_int64(*mm, 20));
    EXPECT(result->sym_eval().empty());
    EXPECT(result->sym_eval_bounds() == interval{0, 20});
}

TEST_CASE(sym_eval_bounds_where_unknown_branch)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto y      = mm->add_parameter("y", shape{shape::int64_type, {1}});
    auto count  = add_count_above(*mm, x);
    auto small  = add_compare(*mm, "less", count, add_int64(*mm, 4));
    auto result = mm->add_instruction(migraphx::make_op("where"), small, count, y);
    EXPECT(not result->sym_eval_bounds().has_value());
}

TEST_CASE(sym_eval_bounds_unknown)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto y      = mm->add_parameter("y", shape{shape::int64_type, {1}});
    auto result = mm->add_instruction(migraphx::make_op("add"), add_count_above(*mm, x), y);
    auto sum    = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), y);
    EXPECT(not y->sym_eval_bounds().has_value());
    EXPECT(not result->sym_eval_bounds().has_value());
    EXPECT(not sum->sym_eval_bounds().has_value());
}

TEST_CASE(sym_eval_bounds_rejects_unsafe_integral_narrowing)
{
    migraphx::program p;
    auto* mm      = p.get_main_module();
    auto x        = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto count    = add_count_above(*mm, x);
    auto small    = add_compare(*mm, "less", count, add_int64(*mm, 4));
    auto wide     = mm->add_instruction(migraphx::make_op("where"),
                                        small,
                                        count,
                                        add_int64(*mm, std::numeric_limits<int64_t>::max()));
    auto narrowed = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::int32_type}}), wide);
    EXPECT(wide->sym_eval_bounds() == interval{0, std::numeric_limits<int64_t>::max()});
    EXPECT(not narrowed->sym_eval_bounds().has_value());
}

TEST_CASE(sym_eval_bounds_dynamic_shape)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter("x", shape{shape::float_type, {shape::dynamic_dimension{s}}});
    auto above =
        mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::bool_type}}), x);
    EXPECT(not above->sym_eval_bounds().has_value());
}

// The elements of x above 0.5 as 0 or 1, where x has a dynamic shape
static migraphx::instruction_ref add_dynamic_flags(migraphx::module& m, migraphx::instruction_ref x)
{
    auto half =
        m.add_literal(migraphx::literal{shape{shape::float_type, {1}}, std::vector<float>{0.5}});
    auto above = migraphx::add_common_op(m, migraphx::make_op("greater"), {x, half});
    above =
        m.add_instruction(migraphx::make_op("convert", {{"target_type", shape::bool_type}}), above);
    return m.add_instruction(migraphx::make_op("convert", {{"target_type", shape::int64_type}}),
                             above);
}

// The scalar sum of x along its only dimension, which is dynamic
static migraphx::instruction_ref add_dynamic_sum(migraphx::module& m, migraphx::instruction_ref x)
{
    auto sum = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), x);
    return m.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), sum);
}

TEST_CASE(sym_eval_bounds_count_over_symbolic_dimension)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter("x", shape{shape::float_type, {shape::dynamic_dimension{s}}});
    auto count   = add_dynamic_sum(*mm, add_dynamic_flags(*mm, x));
    EXPECT(count->sym_eval().empty());
    EXPECT(count->sym_eval_bounds() == interval{0, 16});
}

TEST_CASE(sym_eval_bounds_dynamic_where)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter("x", shape{shape::float_type, {shape::dynamic_dimension{s}}});
    auto mask =
        mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::bool_type}}),
                            add_dynamic_flags(*mm, x));
    migraphx::common_options options;
    options.common_type = false;
    auto selected       = migraphx::add_common_op(
        *mm, migraphx::make_op("where"), {mask, add_int64(*mm, 3), add_int64(*mm, -1)}, options);
    EXPECT(add_dynamic_sum(*mm, selected)->sym_eval_bounds() == interval{-16, 48});
}

TEST_CASE(sym_eval_bounds_dynamic_arithmetic)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter("x", shape{shape::float_type, {shape::dynamic_dimension{s}}});
    auto doubled = migraphx::add_common_op(
        *mm, migraphx::make_op("mul"), {add_dynamic_flags(*mm, x), add_int64(*mm, 2)});
    EXPECT(add_dynamic_sum(*mm, doubled)->sym_eval_bounds() == interval{0, 32});
}

TEST_CASE(sym_eval_bounds_dynamic_view)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter("x", shape{shape::float_type, {shape::dynamic_dimension{s}}});
    auto flags   = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}),
                                       add_dynamic_flags(*mm, x));
    auto count   = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0}}}), flags);
    count        = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 1}}}), count);
    EXPECT(count->sym_eval_bounds() == interval{0, 16});

    auto columns =
        mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), flags);
    count = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), columns);
    count = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 1}}}), count);
    EXPECT(count->sym_eval_bounds() == interval{0, 16});

    auto index = mm->add_literal(migraphx::literal{shape{shape::int64_type}, {0}});
    auto first = mm->add_instruction(
        migraphx::make_op("gather", {{"axis", 0}}), add_dynamic_flags(*mm, x), index);
    EXPECT(first->sym_eval_bounds() == interval{0, 1});
}

// The scalar sum of x along its two dimensions
static migraphx::instruction_ref add_matrix_sum(migraphx::module& m, migraphx::instruction_ref x)
{
    auto sum = m.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 1}}}), x);
    return m.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 1}}}), sum);
}

TEST_CASE(sym_eval_bounds_dynamic_view_of_matrix)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter(
        "x",
        shape{shape::float_type, {shape::dynamic_dimension{s}, shape::dynamic_dimension{lit(4)}}});
    auto flags = add_dynamic_flags(*mm, x);
    // Each sum counts the flags that a view of them holds
    auto identity = mm->add_instruction(migraphx::make_op("identity"), flags);
    EXPECT(add_matrix_sum(*mm, identity)->sym_eval_bounds() == interval{0, 64});
    auto contiguous = mm->add_instruction(migraphx::make_op("contiguous"), flags);
    EXPECT(add_matrix_sum(*mm, contiguous)->sym_eval_bounds() == interval{0, 64});
    auto flatten = mm->add_instruction(migraphx::make_op("flatten", {{"axis", 1}}), flags);
    EXPECT(add_matrix_sum(*mm, flatten)->sym_eval_bounds() == interval{0, 64});
    auto reshape = mm->add_instruction(migraphx::make_op("reshape", {{"dims", {-1, 2}}}), flags);
    EXPECT(add_matrix_sum(*mm, reshape)->sym_eval_bounds() == interval{0, 64});
    auto slice = mm->add_instruction(
        migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), flags);
    EXPECT(add_matrix_sum(*mm, slice)->sym_eval_bounds() == interval{0, 32});

    auto y    = mm->add_parameter("y", shape{shape::float_type, {shape::dynamic_dimension{s}}});
    auto rows = mm->add_instruction(
        migraphx::make_op("broadcast", {{"axis", 0}}), add_dynamic_flags(*mm, y), x);
    EXPECT(add_matrix_sum(*mm, rows)->sym_eval_bounds() == interval{0, 64});
}

TEST_CASE(sym_eval_bounds_dynamic_same_unknown)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter("x", shape{shape::float_type, {shape::dynamic_dimension{s}}});
    auto flags   = add_dynamic_flags(*mm, x);
    auto result  = mm->add_instruction(migraphx::make_op("sub"), flags, flags);
    EXPECT(add_dynamic_sum(*mm, result)->sym_eval_bounds() == interval{0, 0});
}

TEST_CASE(sym_eval_bounds_reduce_sum_variable_axes)
{
    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto axes  = mm->add_parameter("axes", shape{shape::int64_type, {1}});
    auto index = mm->add_literal(migraphx::literal{shape{shape::int64_type}, {0}});
    // The first element of a sum of flags along axes that are only known at run time
    auto x = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto x_flags =
        mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::bool_type}}), x);
    x_flags = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::int64_type}}), x_flags);
    auto x_sum   = mm->add_instruction(migraphx::make_op("reduce_sum"), x_flags, axes);
    auto x_first = mm->add_instruction(migraphx::make_op("gather", {{"axis", 0}}), x_sum, index);
    EXPECT(not x_first->sym_eval_bounds().has_value());

    auto y = mm->add_parameter("y", shape{shape::float_type, {shape::dynamic_dimension{1, 16}}});
    auto y_flags =
        mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::bool_type}}), y);
    y_flags = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::int64_type}}), y_flags);
    auto y_sum   = mm->add_instruction(migraphx::make_op("reduce_sum"), y_flags, axes);
    auto y_first = mm->add_instruction(migraphx::make_op("gather", {{"axis", 0}}), y_sum, index);
    EXPECT(not y_first->sym_eval_bounds().has_value());
}

TEST_CASE(sym_eval_bounds_view)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x   = mm->add_parameter("x", shape{shape::float_type, {2, 3}});
    auto y   = mm->add_parameter("y", shape{shape::float_type, {2, 3}});
    auto flags =
        mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::int64_type}}),
                            add_compare(*mm, "greater", x, y));
    auto rows = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), flags);
    // None of these operators computes symbolically
    auto result =
        mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), rows);
    result = mm->add_instruction(migraphx::make_op("contiguous"), result);
    EXPECT(result->sym_eval_bounds() == interval{0, 3});
    result = mm->add_instruction(migraphx::make_op("flatten", {{"axis", 0}}), result);
    result = mm->add_instruction(migraphx::make_op("reshape_lazy", {{"dims", {2}}}), result);
    EXPECT(result->sym_eval_bounds() == interval{0, 3});

    auto unknown = mm->add_instruction(migraphx::make_op("contiguous"), x);
    EXPECT(not unknown->sym_eval_bounds().has_value());
}

TEST_CASE(sym_eval_bounds_dynamic_unknown)
{
    migraphx::program p;
    auto* mm     = p.get_main_module();
    const auto s = var("S", {1, 16});
    auto x       = mm->add_parameter("x", shape{shape::int64_type, {shape::dynamic_dimension{s}}});
    auto y       = mm->add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), x);
    y            = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), y);
    EXPECT(not add_dynamic_sum(*mm, x)->sym_eval_bounds().has_value());
    EXPECT(not add_dynamic_sum(*mm, y)->sym_eval_bounds().has_value());
}

TEST_CASE(sym_eval_bounds_convert_to_float)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto count  = add_count_above(*mm, x);
    auto result = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::float_type}}), count);
    EXPECT(result->sym_eval_bounds() == interval{0, 8});
    result = mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::int64_type}}),
                                 result);
    EXPECT(result->sym_eval_bounds() == interval{0, 8});
    result = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::double_type}}), count);
    EXPECT(result->sym_eval_bounds() == interval{0, 8});
}

TEST_CASE(sym_eval_bounds_convert_fraction)
{
    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto x     = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto small = add_compare(*mm, "less", add_count_above(*mm, x), add_int64(*mm, 4));
    const shape scalar{shape::float_type, {1}};
    auto low      = mm->add_literal(migraphx::literal{scalar, std::vector<float>{-2.5}});
    auto high     = mm->add_literal(migraphx::literal{scalar, std::vector<float>{7.5}});
    auto fraction = mm->add_instruction(migraphx::make_op("where"), small, low, high);
    auto result   = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::int64_type}}), fraction);
    // The bounds are rounded outwards, to the whole numbers that hold -2.5 and 7.5
    EXPECT(fraction->sym_eval_bounds() == interval{-3.0, 8.0});
    EXPECT(result->sym_eval_bounds() == interval{-3.0, 8.0});
}

TEST_CASE(sym_eval_bounds_convert_rejects_wrap)
{
    migraphx::program p;
    auto* mm    = p.get_main_module();
    auto x      = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto count  = add_count_above(*mm, x);
    auto result = mm->add_instruction(migraphx::make_op("sub"), count, add_int64(*mm, 1));
    result = mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::uint8_type}}),
                                 result);
    EXPECT(count->sym_eval_bounds() == interval{0, 8});
    EXPECT(not result->sym_eval_bounds().has_value());
}

TEST_CASE(sym_eval_bounds_convert_rejects_inexact_float)
{
    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto x     = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto small = add_compare(*mm, "less", add_count_above(*mm, x), add_int64(*mm, 4));
    // A float does not hold every whole number up to 2^24 + 2
    auto wide = mm->add_instruction(migraphx::make_op("where"),
                                    small,
                                    add_int64(*mm, 0),
                                    add_int64(*mm, (int64_t{1} << 24) + 2));
    wide = mm->add_instruction(migraphx::make_op("convert", {{"target_type", shape::uint32_type}}),
                               wide);
    EXPECT(wide->sym_eval_bounds() == interval{0, (int64_t{1} << 24) + 2});
    auto result = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::float_type}}), wide);
    EXPECT(not result->sym_eval_bounds().has_value());
    auto half = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::half_type}}), small);
    EXPECT(not half->sym_eval_bounds().has_value());
    // A double holds them
    result = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::double_type}}), wide);
    EXPECT(result->sym_eval_bounds() == interval{0, (int64_t{1} << 24) + 2});
    // convert gives an int64 its symbolic value as a double, which keeps the bounds past 2^53
    auto wider = mm->add_instruction(migraphx::make_op("where"),
                                     small,
                                     add_int64(*mm, 0),
                                     add_int64(*mm, (int64_t{1} << 53) + 2));
    result     = mm->add_instruction(
        migraphx::make_op("convert", {{"target_type", shape::double_type}}), wider);
    EXPECT(wider->sym_eval_bounds() == interval{0, (int64_t{1} << 53) + 2});
    EXPECT(result->sym_eval_bounds() == interval{0, (int64_t{1} << 53) + 2});
}

TEST_CASE(sym_eval_bounds_nan)
{
    migraphx::program p;
    auto* mm   = p.get_main_module();
    auto x     = mm->add_parameter("x", shape{shape::float_type, {8}});
    auto small = add_compare(*mm, "less", add_count_above(*mm, x), add_int64(*mm, 4));
    auto one =
        mm->add_literal(migraphx::literal{shape{shape::float_type, {1}}, std::vector<float>{1}});
    auto nan    = mm->add_literal(migraphx::literal{shape{shape::float_type, {1}},
                                                    {std::numeric_limits<float>::quiet_NaN()}});
    auto result = mm->add_instruction(migraphx::make_op("where"), small, one, nan);
    EXPECT(not result->sym_eval_bounds().has_value());
}

TEST_CASE(sym_eval_bounds_no_elements)
{
    migraphx::program p;
    auto* mm = p.get_main_module();
    auto x =
        mm->add_literal(migraphx::literal{shape{shape::int64_type, {1}}, std::vector<int64_t>{1}});
    auto none = mm->add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {0}}}), x);
    EXPECT(not none->sym_eval_bounds().has_value());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
