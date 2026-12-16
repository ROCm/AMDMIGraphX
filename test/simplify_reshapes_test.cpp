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
#include <migraphx/simplify_reshapes.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/eliminate_common_subexpression.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <basic_ops.hpp>
#include <pointwise.hpp>
#include <migraphx/make_op.hpp>

#include <migraphx/serialize.hpp>

#include <test.hpp>

#include <algorithm>

static void run_pass(migraphx::module& m)
{
    migraphx::run_passes(m,
                         {
                             migraphx::simplify_reshapes{.enable_op_shape_transform_op = true,
                                                         .enable_gather_rewrite        = true},
                             migraphx::eliminate_common_subexpression{},
                             migraphx::dead_code_elimination{},
                         });
}

inline static std::vector<std::vector<std::size_t>>
to_lens(const std::vector<migraphx::shape>& shapes)
{
    std::vector<std::vector<std::size_t>> result;
    std::transform(shapes.begin(), shapes.end(), std::back_inserter(result), [&](const auto& s) {
        return s.lens();
    });
    return result;
}

static migraphx::module make_concat_multibroadcast(const std::vector<size_t>& in_lens,
                                                   const std::vector<size_t>& mbcast_lens,
                                                   const int axis)
{
    migraphx::module m;
    auto s = migraphx::shape{migraphx::shape::float_type, in_lens};
    auto x = m.add_parameter("x", s);
    auto y = m.add_parameter("y", s);
    auto z = m.add_parameter("z", s);
    auto xm =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mbcast_lens}}), x);
    auto ym =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mbcast_lens}}), y);
    auto zm =
        m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mbcast_lens}}), z);
    auto concat = m.add_instruction(migraphx::make_op("concat", {{"axis", axis}}), xm, ym, zm);
    m.add_return({concat});
    return m;
}

TEST_CASE(broadcast_transpose)
{
    migraphx::module m1;
    {
        auto l = m1.add_parameter("x", {migraphx::shape::float_type, {5}});
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 5}}}), l);
        auto t1 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {2, 0, 1}}}), mb);
        m1.add_return({t1});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto l = m2.add_parameter("x", {migraphx::shape::float_type, {5}});
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {5, 2, 3}}}), l);
        m2.add_return({b});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(broadcast_transpose_opt)
{
    // extra transpose from transformation will be optimized out
    migraphx::module m1;
    {
        auto l = m1.add_parameter("x", {migraphx::shape::float_type, {5}});
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 5}}}), l);
        auto t1 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}), mb);
        m1.add_return({t1});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto l = m2.add_parameter("x", {migraphx::shape::float_type, {5}});
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", {3, 2, 5}}}), l);
        m2.add_return({b});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(broadcast_transpose_scalar)
{
    migraphx::module m1;
    {
        auto l = m1.add_parameter("x", {migraphx::shape::float_type, {1}, {0}});
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3}}}), l);
        auto t1 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), mb);
        m1.add_return({t1});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto l = m2.add_parameter("x", {migraphx::shape::float_type, {1}, {0}});
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 2}}}), l);
        m2.add_return({mb});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(broadcast_transpose_scalar_multi_use)
{
    // multibroadcast used more than once
    migraphx::module m1;
    {
        auto l = m1.add_parameter("x", {migraphx::shape::float_type, {1}, {0}});
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3}}}), l);
        auto t1 = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), mb);
        auto id = m1.add_instruction(migraphx::make_op("identity"), mb);
        m1.add_return({t1, id});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto l = m2.add_parameter("x", {migraphx::shape::float_type, {1}, {0}});
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 2}}}), l);
        auto mb2 =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3}}}), l);
        auto id = m2.add_instruction(migraphx::make_op("identity"), mb2);
        m2.add_return({mb, id});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(double_contig)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto l  = mm->add_literal(get_2x2());
    auto t1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), l);
    auto c1 = mm->add_instruction(migraphx::make_op("contiguous"), t1);
    auto c2 = mm->add_instruction(migraphx::make_op("contiguous"), c1);
    mm->add_return({c2});
    EXPECT(mm->get_output_shapes().back().standard());
    EXPECT(not mm->get_output_shapes().back().transposed());
    run_pass(*mm);
    EXPECT(mm->get_output_shapes().back().standard());
    EXPECT(not mm->get_output_shapes().back().transposed());
    EXPECT(std::distance(mm->begin(), mm->end()) == 4);
    auto result = p.eval({}).back();
    EXPECT(result != get_2x2());
}

TEST_CASE(double_transpose)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto l  = mm->add_literal(get_2x2());
    auto t1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), l);
    auto t2 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), t1);
    mm->add_return({t2});
    EXPECT(mm->get_output_shapes().back().standard());
    EXPECT(not mm->get_output_shapes().back().transposed());
    run_pass(*mm);
    EXPECT(mm->get_output_shapes().back().standard());
    EXPECT(not mm->get_output_shapes().back().transposed());
    EXPECT(std::distance(mm->begin(), mm->end()) == 2);
    auto result = p.eval({}).back();
    EXPECT(result == get_2x2());
}

TEST_CASE(double_transpose_contig)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto l  = mm->add_literal(get_2x2());
    auto t1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), l);
    auto c1 = mm->add_instruction(migraphx::make_op("contiguous"), t1);
    auto t2 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), c1);
    auto c2 = mm->add_instruction(migraphx::make_op("contiguous"), t2);
    mm->add_return({c2});
    EXPECT(mm->get_output_shapes().back().standard());
    EXPECT(not mm->get_output_shapes().back().transposed());
    run_pass(*mm);
    EXPECT(mm->get_output_shapes().back().standard());
    EXPECT(not mm->get_output_shapes().back().transposed());
    EXPECT(std::distance(mm->begin(), mm->end()) == 2);
    auto result = p.eval({}).back();
    EXPECT(result == get_2x2());
}

TEST_CASE(single_transpose)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto l  = mm->add_literal(get_2x2());
    auto t1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), l);
    mm->add_return({t1});
    EXPECT(not mm->get_output_shapes().back().standard());
    EXPECT(mm->get_output_shapes().back().transposed());
    run_pass(*mm);
    EXPECT(not mm->get_output_shapes().back().standard());
    EXPECT(mm->get_output_shapes().back().transposed());
    EXPECT(std::distance(mm->begin(), mm->end()) == 3);
    auto result = p.eval({}).back();
    EXPECT(result != get_2x2());
}

TEST_CASE(double_transpose_sin_pass)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto l  = mm->add_literal(get_2x2());
    auto t1 = mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), l);
    mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), t1);
    EXPECT(mm->get_output_shapes().back().standard());
    EXPECT(not mm->get_output_shapes().back().transposed());
    run_pass(*mm);
    EXPECT(mm->get_output_shapes().back().standard());
    EXPECT(not mm->get_output_shapes().back().transposed());
    // TODO: Fix this
    // EXPECT(std::distance(mm->begin(), mm->end()) == 1);
    auto result = p.eval({}).back();
    EXPECT(result == get_2x2());
}

TEST_CASE(single_transpose_sin_pass)
{
    migraphx::program p;
    auto* mm = p.get_main_module();

    auto l = mm->add_literal(get_2x2());
    mm->add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), l);
    EXPECT(not mm->get_output_shapes().back().standard());
    EXPECT(mm->get_output_shapes().back().transposed());
    run_pass(*mm);
    EXPECT(not mm->get_output_shapes().back().standard());
    EXPECT(mm->get_output_shapes().back().transposed());
    EXPECT(std::distance(mm->begin(), mm->end()) == 2);
    auto result = p.eval({}).back();
    EXPECT(result != get_2x2());
}

TEST_CASE(reshape_transpose)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {1, 112, 56, 56}};
    auto x  = m.add_parameter("x", s);
    auto r1 = m.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 28, 56, 56}}}), x);
    auto t =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3, 4}}}), r1);
    auto r2 = m.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 112, 56, 56}}}), t);
    m.add_return({r2});
    EXPECT(m.get_output_shapes().back() == s);
    auto n = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == s);
    EXPECT(std::distance(m.begin(), m.end()) == n);
}

TEST_CASE(transpose_contiguous)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {4, 4}};
    auto x  = m.add_parameter("x", s);
    auto t  = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
    auto c1 = m.add_instruction(migraphx::make_op("contiguous"), t);
    m.add_return({c1});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == out_shape);
    EXPECT(std::distance(m.begin(), m.end()) == n);
}

TEST_CASE(transpose_double_contiguous)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {4, 4}};
    auto x  = m.add_parameter("x", s);
    auto t  = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
    auto c1 = m.add_instruction(migraphx::make_op("contiguous"), t);
    auto c2 = m.add_instruction(migraphx::make_op("contiguous"), c1);
    m.add_return({c2});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == out_shape);
    EXPECT(std::distance(m.begin(), m.end()) == n - 1);
    EXPECT(m.has_instruction(t));
}

TEST_CASE(transpose_partial1)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
    auto x  = m.add_parameter("x", s);
    auto t1 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}), x);
    auto t2 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 2, 0}}}), t1);
    m.add_return({t2});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == out_shape);
    EXPECT(std::distance(m.begin(), m.end()) == n - 1);
}

TEST_CASE(transpose_partial2)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
    auto x  = m.add_parameter("x", s);
    auto t1 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}), x);
    auto t2 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 2, 0}}}), t1);
    auto t3 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}), t2);
    m.add_return({t3});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == out_shape);
    EXPECT(std::distance(m.begin(), m.end()) == n - 2);
}

TEST_CASE(transpose_partial3)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
    auto x  = m.add_parameter("x", s);
    auto t1 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}), x);
    auto t2 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 2, 0}}}), t1);
    auto t3 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}), t2);
    auto t4 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}), t3);
    m.add_return({t4});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == out_shape);
    EXPECT(std::distance(m.begin(), m.end()) == n - 3);
}

TEST_CASE(nop_transpose1)
{
    migraphx::module m;

    auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
    auto x = m.add_parameter("x", s);
    auto t = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 2}}}), x);
    m.add_return({t});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == out_shape);
    EXPECT(std::distance(m.begin(), m.end()) == n - 1);
}

TEST_CASE(nop_transpose2)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
    auto x  = m.add_parameter("x", s);
    auto t1 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 2}}}), x);
    auto t2 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 2}}}), t1);
    auto t3 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 2}}}), t2);
    auto t4 = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 2}}}), t3);
    m.add_instruction(pass_op{}, t4);
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == out_shape);
    EXPECT(std::distance(m.begin(), m.end()) == n - 4);
}

TEST_CASE(nop_transpose3)
{
    migraphx::module m;

    auto s      = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4}};
    auto x      = m.add_parameter("x", s);
    auto y      = m.add_parameter("y", s);
    auto concat = m.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), x, y);
    auto t1 =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 3}}}), concat);
    auto t2 =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), t1);
    m.add_return({t2});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == out_shape);
    EXPECT(std::distance(m.begin(), m.end()) == n - 1);
}

TEST_CASE(nop_convert)
{
    migraphx::module m;

    auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3}};
    auto x = m.add_parameter("x", s);
    auto t = m.add_instruction(
        migraphx::make_op("convert",
                          {{"target_type", migraphx::to_value(migraphx::shape::float_type)}}),
        x);
    m.add_return({t});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back() == out_shape);
    EXPECT(std::distance(m.begin(), m.end()) == n - 1);
}

TEST_CASE(nested_reshape)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4, 5, 6, 7}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto rshp1 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 3, 4, 5, 42}}}), x);
        auto rshp2 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 12, 5, 42}}}), rshp1);
        auto rshp3 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 12, 5, 42}}}), rshp2);
        auto rshp4 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 60, 42}}}), rshp3);
        auto rshp5 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {120, 42}}}), rshp4);
        auto rshp6 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {5040}}}), rshp5);
        m1.add_return({rshp6});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", s);
        auto rshp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {5040}}}), x);
        m2.add_return({rshp});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(nested_reshape_contiguous)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4, 5, 6, 7}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto rshp1 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 3, 4, 5, 42}}}), x);
        auto c1 = m1.add_instruction(migraphx::make_op("contiguous"), rshp1);
        auto rshp2 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 12, 5, 42}}}), c1);
        auto c2 = m1.add_instruction(migraphx::make_op("contiguous"), rshp2);
        auto rshp3 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 12, 5, 42}}}), c2);
        auto c3    = m1.add_instruction(migraphx::make_op("contiguous"), rshp3);
        auto rshp4 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 60, 42}}}), c3);
        auto c4    = m1.add_instruction(migraphx::make_op("contiguous"), rshp4);
        auto rshp5 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {120, 42}}}), c4);
        auto c5    = m1.add_instruction(migraphx::make_op("contiguous"), rshp5);
        auto rshp6 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {5040}}}), c5);
        m1.add_return({rshp6});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", s);
        auto rshp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {5040}}}), x);
        m2.add_return({rshp});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(nested_reshape_squeeze)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s);
        auto rshp    = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 12}}}), x);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), rshp);
        m1.add_return({squeeze});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", s);
        auto rshp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 12}}}), x);
        m2.add_return({rshp});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(nested_squeeze_reshape)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), x);
        auto rshp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 12}}}), squeeze);
        m1.add_return({rshp});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", s);
        auto rshp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 12}}}), x);
        m2.add_return({rshp});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(squeeze_unsqueeze_scalar)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), x);
        auto unsqueeze =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), squeeze);
        m1.add_return({unsqueeze});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        m2.add_return({x});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(unsqueeze_broadcast_single)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1}};
    migraphx::module m1;
    {
        auto x         = m1.add_parameter("x", s);
        auto unsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 8}}}), unsqueeze);
        m1.add_return({broadcast});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        auto broadcast =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 8}}}), x);
        m2.add_return({broadcast});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(squeeze_multibroadcast_single_element)
{
    auto s = migraphx::shape{migraphx::shape::half_type, {1, 1, 1, 1, 1}};
    migraphx::module m1;
    {
        auto x         = m1.add_parameter("x", s);
        auto squeeze   = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {2, 3}}}), x);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 8, 1, 1}}}), squeeze);
        m1.add_return({broadcast});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x         = m2.add_parameter("x", s);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 8, 1, 1}}}), x);
        m2.add_return({broadcast});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(squeeze_multibroadcast_single_element_lower_rank)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 1, 1}};
    migraphx::module m1;
    {
        auto x         = m1.add_parameter("x", s);
        auto squeeze   = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), x);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 8}}}), squeeze);
        m1.add_return({broadcast});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x         = m2.add_parameter("x", s);
        auto reshape   = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1}}}), x);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 8}}}), reshape);
        m2.add_return({broadcast});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(reduce_squeeze_unary_multibroadcast)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 1, 8, 1, 1}};
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s);
        auto sq  = m1.add_instruction(migraphx::make_op("mul"), x, x);
        auto sum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4}}}), sq);
        auto squeeze   = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {2, 3}}}), sum);
        auto rsqrt     = m1.add_instruction(migraphx::make_op("rsqrt"), squeeze);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), rsqrt);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), x, broadcast);
        m1.add_return({mul});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", s);
        auto sq    = m2.add_instruction(migraphx::make_op("mul"), x, x);
        auto sum   = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4}}}), sq);
        auto rsqrt = m2.add_instruction(migraphx::make_op("rsqrt"), sum);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s.lens()}}), rsqrt);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), x, broadcast);
        m2.add_return({mul});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_slice_different_axis_1)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 160}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), concat);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), concat);
        auto add = m1.add_instruction(migraphx::make_op("add"), slice1, slice2);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_slice_different_axis_2)
{
    // two slices, one with same axis but other with different
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 160}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), concat);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {160}}, {"ends", {320}}}),
            concat);
        auto add = m1.add_instruction(migraphx::make_op("add"), x, slice2);
        m1.add_return({slice1, add});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto slice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), concat);
        auto add = m2.add_instruction(migraphx::make_op("add"), x, y);
        m2.add_return({slice1, add});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_slice_in_same_order)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 160}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {160}}}), concat);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {160}}, {"ends", {320}}}),
            concat);
        auto add = m1.add_instruction(migraphx::make_op("add"), slice1, slice2);
        m1.add_return({add});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", s);
        auto y   = m2.add_parameter("y", s);
        auto add = m2.add_instruction(migraphx::make_op("add"), x, y);
        m2.add_return({add});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_slice_in_reverse_order)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 160}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {160}}, {"ends", {320}}}),
            concat);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {160}}}), concat);
        auto add = m1.add_instruction(migraphx::make_op("add"), slice1, slice2);
        m1.add_return({add});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", s);
        auto y   = m2.add_parameter("y", s);
        auto add = m2.add_instruction(migraphx::make_op("add"), y, x);
        m2.add_return({add});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_slice_inorder_with_empty_slice)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 160}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {160}}}), concat);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {160}}, {"ends", {320}}}),
            concat);
        auto slice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {320}}, {"ends", {360}}}),
            concat);
        auto add = m1.add_instruction(migraphx::make_op("add"), slice1, slice2);
        m1.add_return({add, slice3});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto slice3 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {320}}, {"ends", {360}}}),
            concat);
        auto add = m2.add_instruction(migraphx::make_op("add"), x, y);
        m2.add_return({add, slice3});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_slice_uneven_len_1)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 160}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto z      = m1.add_parameter("z", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y, z);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {100}}}), concat);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {100}}, {"ends", {160}}}),
            concat);
        auto slice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {160}}, {"ends", {320}}}),
            concat);
        auto slice4 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {320}}, {"ends", {420}}}),
            concat);
        auto slice5 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {420}}, {"ends", {480}}}),
            concat);
        auto add1 = m1.add_instruction(migraphx::make_op("add"), slice1, slice4);
        auto add2 = m1.add_instruction(migraphx::make_op("add"), slice2, slice5);
        auto add3 = m1.add_instruction(migraphx::make_op("add"), slice3, z);
        m1.add_return({add1, add2, add3});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto z      = m2.add_parameter("z", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y, z);
        auto slice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {100}}}), concat);
        auto slice2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {100}}, {"ends", {160}}}),
            concat);
        auto slice4 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {320}}, {"ends", {420}}}),
            concat);
        auto slice5 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {420}}, {"ends", {480}}}),
            concat);
        auto add1 = m2.add_instruction(migraphx::make_op("add"), slice1, slice4);
        auto add2 = m2.add_instruction(migraphx::make_op("add"), slice2, slice5);
        auto add3 = m2.add_instruction(migraphx::make_op("add"), y, z);
        m2.add_return({add1, add2, add3});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_slice_uneven_len_2)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 160}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {150}}}), concat);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {150}}, {"ends", {300}}}),
            concat);
        auto slice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {300}}, {"ends", {320}}}),
            concat);
        auto add = m1.add_instruction(migraphx::make_op("add"), slice1, slice2);
        m1.add_return({add, slice3});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_slice_multiple_slice_use)
{
    // multiple use for slice1 and slice3, single use for slice2
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 160}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto y      = m1.add_parameter("y", s);
        auto z      = m1.add_parameter("z", s);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y, z);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {160}}}), concat);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {160}}, {"ends", {320}}}),
            concat);
        auto slice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {320}}, {"ends", {480}}}),
            concat);
        auto add1 = m1.add_instruction(migraphx::make_op("add"), slice1, z);
        auto add2 = m1.add_instruction(migraphx::make_op("add"), slice3, x);
        auto sub1 = m1.add_instruction(migraphx::make_op("sub"), slice1, z);
        auto sub2 = m1.add_instruction(migraphx::make_op("sub"), slice3, x);
        auto add3 = m1.add_instruction(migraphx::make_op("add"), sub1, sub2);
        auto sub3 = m1.add_instruction(migraphx::make_op("sub"), add3, slice2);
        m1.add_return({add1, add2, sub3});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", s);
        auto y    = m2.add_parameter("y", s);
        auto z    = m2.add_parameter("z", s);
        auto add1 = m2.add_instruction(migraphx::make_op("add"), x, z);
        auto add2 = m2.add_instruction(migraphx::make_op("add"), z, x);
        auto sub1 = m2.add_instruction(migraphx::make_op("sub"), x, z);
        auto sub2 = m2.add_instruction(migraphx::make_op("sub"), z, x);
        auto add3 = m2.add_instruction(migraphx::make_op("add"), sub1, sub2);
        auto sub3 = m2.add_instruction(migraphx::make_op("sub"), add3, y);
        m2.add_return({add1, add2, sub3});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_slice_with_multiple_concat_outs)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 160}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 480}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s1);
        auto y      = m1.add_parameter("y", s1);
        auto z      = m1.add_parameter("z", s1);
        auto w      = m1.add_parameter("w", s2);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y, z);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {160}}, {"ends", {320}}}),
            concat);
        auto add1 = m1.add_instruction(migraphx::make_op("add"), concat, w);
        auto add2 = m1.add_instruction(migraphx::make_op("add"), slice1, z);
        m1.add_return({add1, add2});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s1);
        auto y      = m2.add_parameter("y", s1);
        auto z      = m2.add_parameter("z", s1);
        auto w      = m2.add_parameter("w", s2);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y, z);
        auto add1   = m2.add_instruction(migraphx::make_op("add"), concat, w);
        auto add2   = m2.add_instruction(migraphx::make_op("add"), y, z);
        m2.add_return({add1, add2});
    }
    EXPECT(m1 == m2);
}

static std::vector<std::vector<float>> eval_ref(const migraphx::module& m,
                                                const migraphx::argument& x)
{
    migraphx::program p{m};
    p.compile(migraphx::make_target("ref"));
    std::vector<std::vector<float>> outputs;
    for(const auto& result : p.eval({{"x", x}}))
    {
        std::vector<float> v;
        result.visit([&](auto r) { v.assign(r.begin(), r.end()); });
        outputs.push_back(std::move(v));
    }
    return outputs;
}

TEST_CASE(concat_slice_layout_transpose)
{
    // Concat on axis 0 of equal slices taken along axis 1
    auto s = migraphx::shape{migraphx::shape::float_type, {4, 24}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> slices;
        slices.reserve(3);
        for(int64_t i = 0; i < 3; ++i)
        {
            slices.push_back(m1.add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {1}}, {"starts", {8 * i}}, {"ends", {8 * i + 8}}}),
                x));
        }
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), slices);
        m1.add_return({concat});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(
        std::none_of(m2.begin(), m2.end(), [](const auto& ins) { return ins.name() == "concat"; }));
    EXPECT(
        std::none_of(m2.begin(), m2.end(), [](const auto& ins) { return ins.name() == "slice"; }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_slice_layout_partial_cover)
{
    // The slices cover only the first 32 of 34 columns; the rest is a separate gate slice
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 3, 34}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> slices;
        slices.reserve(4);
        for(int64_t i = 0; i < 4; ++i)
        {
            slices.push_back(m1.add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {2}}, {"starts", {8 * i}}, {"ends", {8 * i + 8}}}),
                x));
        }
        auto gate = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {32}}, {"ends", {34}}}), x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), slices);
        m1.add_return({concat, gate});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(
        std::none_of(m2.begin(), m2.end(), [](const auto& ins) { return ins.name() == "concat"; }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_slice_layout_view_chain)
{
    // slice on axis 0, then unsqueeze/squeeze, then concat on axis 2 is a transpose
    auto s = migraphx::shape{migraphx::shape::float_type, {3, 2, 4, 5}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> inputs;
        for(int64_t i = 0; i < 3; ++i)
        {
            auto sl = m1.add_instruction(
                migraphx::make_op("slice", {{"axes", {0}}, {"starts", {i}}, {"ends", {i + 1}}}), x);
            auto u = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), sl);
            inputs.push_back(m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), u));
        }
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), inputs);
        m1.add_return({concat});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(
        std::none_of(m2.begin(), m2.end(), [](const auto& ins) { return ins.name() == "concat"; }));
    EXPECT(std::any_of(
        m2.begin(), m2.end(), [](const auto& ins) { return ins.name() == "transpose"; }));
    EXPECT(std::none_of(
        m2.begin(), m2.end(), [](const auto& ins) { return ins.name() == "reshape"; }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_slice_layout_equivalent_chains)
{
    // unsqueeze and reshape spell the same view, so the chains still match
    auto s = migraphx::shape{migraphx::shape::float_type, {4, 24}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> inputs;
        for(int64_t i = 0; i < 3; ++i)
        {
            auto sl = m1.add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {1}}, {"starts", {8 * i}}, {"ends", {8 * i + 8}}}),
                x);
            auto view = i == 1 ? migraphx::make_op("reshape", {{"dims", {4, 1, 8}}})
                               : migraphx::make_op("unsqueeze", {{"axes", {1}}});
            inputs.push_back(m1.add_instruction(view, sl));
        }
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), inputs);
        m1.add_return({concat});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(
        std::none_of(m2.begin(), m2.end(), [](const auto& ins) { return ins.name() == "concat"; }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_slice_layout_flatten)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 12, 5}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> inputs;
        for(int64_t i = 0; i < 3; ++i)
        {
            auto sl = m1.add_instruction(
                migraphx::make_op("slice",
                                  {{"axes", {1}}, {"starts", {4 * i}}, {"ends", {4 * i + 4}}}),
                x);
            inputs.push_back(m1.add_instruction(migraphx::make_op("flatten", {{"axis", 1}}), sl));
        }
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inputs);
        m1.add_return({concat});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(
        std::none_of(m2.begin(), m2.end(), [](const auto& ins) { return ins.name() == "concat"; }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_slice_layout_gap_unchanged)
{
    // The slices are not consecutive, so the concat is not a layout change
    auto s = migraphx::shape{migraphx::shape::float_type, {4, 24}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {8}}}), x);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {16}}, {"ends", {24}}}), x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), s1, s2);
        m1.add_return({concat});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_broadcast_axis_stacked_weights)
{
    // Stacking weights that are broadcast across the batch, as dot_horizontal_fusion does
    auto s  = migraphx::shape{migraphx::shape::float_type, {3, 2, 8, 5}};
    auto ws = migraphx::shape{migraphx::shape::float_type, {8, 5}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> stacked;
        for(int i = 0; i < 3; ++i)
        {
            auto w  = m1.add_literal(migraphx::generate_literal(ws, i));
            auto wb = m1.add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 5}}}), w);
            stacked.push_back(
                m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), wb));
        }
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), stacked);
        auto add    = m1.add_instruction(migraphx::make_op("add"), x, concat);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(std::none_of(m2.begin(), m2.end(), [&](const auto& ins) {
        return ins.name() == "concat" and ins.get_shape().elements() == s.elements();
    }));
    EXPECT(std::any_of(m2.begin(), m2.end(), [&](const auto& ins) {
        return ins.name() == "concat" and ins.get_shape().elements() == 3 * ws.elements();
    }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_broadcast_axis_transposed_weights)
{
    auto s  = migraphx::shape{migraphx::shape::float_type, {3, 2, 8, 5}};
    auto ws = migraphx::shape{migraphx::shape::float_type, {5, 8}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> stacked;
        for(int i = 0; i < 3; ++i)
        {
            auto w = m1.add_literal(migraphx::generate_literal(ws, i));
            auto wt =
                m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), w);
            auto wb = m1.add_instruction(
                migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 5}}}), wt);
            stacked.push_back(
                m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), wb));
        }
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), stacked);
        auto add    = m1.add_instruction(migraphx::make_op("add"), x, concat);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(std::none_of(m2.begin(), m2.end(), [&](const auto& ins) {
        return ins.name() == "concat" and ins.get_shape().elements() == s.elements();
    }));
    EXPECT(std::any_of(m2.begin(), m2.end(), [&](const auto& ins) {
        return ins.name() == "concat" and ins.get_shape().elements() == 3 * ws.elements();
    }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_broadcast_axis_bias)
{
    auto s  = migraphx::shape{migraphx::shape::float_type, {4, 2, 3}};
    auto bs = migraphx::shape{migraphx::shape::float_type, {3}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> biases;
        for(int i = 0; i < 4; ++i)
        {
            auto b = m1.add_literal(migraphx::generate_literal(bs, i));
            biases.push_back(m1.add_instruction(
                migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", {1, 2, 3}}}), b));
        }
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), biases);
        auto add    = m1.add_instruction(migraphx::make_op("add"), x, concat);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(std::none_of(m2.begin(), m2.end(), [&](const auto& ins) {
        return ins.name() == "concat" and ins.get_shape().elements() == s.elements();
    }));
    EXPECT(std::any_of(m2.begin(), m2.end(), [&](const auto& ins) {
        return ins.name() == "concat" and ins.get_shape().elements() == 4 * bs.elements();
    }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_broadcast_axis_negative_axis)
{
    auto s  = migraphx::shape{migraphx::shape::float_type, {4, 2, 3}};
    auto bs = migraphx::shape{migraphx::shape::float_type, {3}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        std::vector<migraphx::instruction_ref> biases;
        for(int i = 0; i < 4; ++i)
        {
            auto b = m1.add_literal(migraphx::generate_literal(bs, i));
            biases.push_back(m1.add_instruction(
                migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", {1, 2, 3}}}), b));
        }
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", -3}}), biases);
        auto add    = m1.add_instruction(migraphx::make_op("add"), x, concat);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(std::none_of(m2.begin(), m2.end(), [&](const auto& ins) {
        return ins.name() == "concat" and ins.get_shape().elements() == s.elements();
    }));
    EXPECT(std::any_of(m2.begin(), m2.end(), [&](const auto& ins) {
        return ins.name() == "concat" and ins.get_shape().elements() == 4 * bs.elements();
    }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_broadcast_axis_falls_back_to_concat_reshape)
{
    // The concat axis is broadcast by the parameter's layout rather than by a broadcast op, so
    // there is no broadcast to remove; find_concat_reshape still moves the unsqueeze after the
    // concat
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 3}, {0, 1}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s);
        auto u1     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto u2     = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), u1, u2);
        m1.add_return({concat});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(std::none_of(m2.begin(), m2.end(), [](const auto& ins) {
        return ins.name() == "concat" and
               std::any_of(ins.inputs().begin(), ins.inputs().end(), [](auto input) {
                   return input->name() == "unsqueeze";
               });
    }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_broadcast_axis_mixed_unchanged)
{
    // a also broadcasts axis 1 but b doesn't, so their compact shapes differ and the concat is
    // kept
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 2, 3}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto a = m1.add_literal(
            migraphx::generate_literal(migraphx::shape{migraphx::shape::float_type, {3}}, 0));
        auto b = m1.add_literal(
            migraphx::generate_literal(migraphx::shape{migraphx::shape::float_type, {2, 3}}, 1));
        auto ab = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", {1, 2, 3}}}), a);
        auto bb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 3}}}), b);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), ab, bb);
        auto add    = m1.add_instruction(migraphx::make_op("add"), x, concat);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m2);
    EXPECT(std::any_of(m2.begin(), m2.end(), [&](const auto& ins) {
        return ins.name() == "concat" and ins.get_shape().elements() == s.elements();
    }));
    auto x = migraphx::generate_argument(s);
    EXPECT(eval_ref(m1, x) == eval_ref(m2, x));
}

TEST_CASE(concat_multibroadcasts1)
{
    // Broadcasted batch dim, new axis < old axis
    std::vector<std::size_t> in_lens     = {3, 4};
    std::vector<std::size_t> mbcast_lens = {2, 3, 4};
    const int axis                       = 2;
    auto m                               = make_concat_multibroadcast(in_lens, mbcast_lens, axis);
    auto out_shape                       = m.get_output_shapes().back();
    auto n                               = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back().lens() == out_shape.lens());
    EXPECT(std::distance(m.begin(), m.end()) == n - 2);
    auto new_concat =
        std::find_if(m.begin(), m.end(), [](const auto& ins) { return ins.name() == "concat"; });
    EXPECT(new_concat != m.end());
    auto cd     = std::distance(m.begin(), new_concat);
    auto new_mb = std::find_if(
        m.begin(), m.end(), [](const auto& ins) { return ins.name() == "multibroadcast"; });
    auto md = std::distance(m.begin(), new_mb);
    EXPECT(cd == md - 1);
    EXPECT(new_concat->get_operator().to_value()["axis"].to<int>() == 1);
}

TEST_CASE(concat_multibroadcasts2)
{
    // Broadcasted middle dim, new axis == old axis
    std::vector<std::size_t> in_lens     = {3, 1, 4};
    std::vector<std::size_t> mbcast_lens = {3, 2, 4};
    const int axis                       = 0;
    auto m                               = make_concat_multibroadcast(in_lens, mbcast_lens, axis);
    auto out_shape                       = m.get_output_shapes().back();
    auto n                               = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back().lens() == out_shape.lens());
    EXPECT(std::distance(m.begin(), m.end()) == n - 2);
    auto new_concat =
        std::find_if(m.begin(), m.end(), [](const auto& ins) { return ins.name() == "concat"; });
    EXPECT(new_concat != m.end());
    auto cd     = std::distance(m.begin(), new_concat);
    auto new_mb = std::find_if(
        m.begin(), m.end(), [](const auto& ins) { return ins.name() == "multibroadcast"; });
    auto md = std::distance(m.begin(), new_mb);
    EXPECT(cd == md - 1);
    EXPECT(new_concat->get_operator().to_value()["axis"].to<int>() == 0);
}

TEST_CASE(concat_multibroadcasts3)
{
    // Broadcasted middle dim, new axis == old axis
    std::vector<std::size_t> in_lens     = {3, 1, 4};
    std::vector<std::size_t> mbcast_lens = {3, 2, 4};
    const int axis                       = 2;
    auto m                               = make_concat_multibroadcast(in_lens, mbcast_lens, axis);
    auto out_shape                       = m.get_output_shapes().back();
    auto n                               = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back().lens() == out_shape.lens());
    EXPECT(std::distance(m.begin(), m.end()) == n - 2);
    auto new_concat =
        std::find_if(m.begin(), m.end(), [](const auto& ins) { return ins.name() == "concat"; });
    EXPECT(new_concat != m.end());
    auto cd     = std::distance(m.begin(), new_concat);
    auto new_mb = std::find_if(
        m.begin(), m.end(), [](const auto& ins) { return ins.name() == "multibroadcast"; });
    auto md = std::distance(m.begin(), new_mb);
    EXPECT(cd == md - 1);
    EXPECT(new_concat->get_operator().to_value()["axis"].to<int>() == 2);
}

// Broadcasted batch dim, axis is broadcasted dim
// matched by find_concat_multibroadcasts but it skips this case
TEST_CASE(concat_multibroadcasts4)
{
    std::vector<std::size_t> in_lens     = {3, 4};
    std::vector<std::size_t> mbcast_lens = {2, 3, 4};
    const int axis                       = 0;
    auto m                               = make_concat_multibroadcast(in_lens, mbcast_lens, axis);
    auto m1                              = m;
    run_pass(m);
    EXPECT(m1 == m);
}

// Scalar broadcasts with more axes than the concat output concatenate
// beneath the broadcast once an extra unit axis is squeezed away
TEST_CASE(concat_multibroadcasts_scalar_lower_rank)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 1, 1, 2}, {0, 0, 0, 0}};
    migraphx::module m1;
    {
        auto x1 = m1.add_parameter("x1", xs);
        auto x2 = m1.add_parameter("x2", xs);
        auto mb1 =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2}}}), x1);
        auto mb2 =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2}}}), x2);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), mb1, mb2);
        m1.add_return({concat});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", xs);
        auto x2     = m2.add_parameter("x2", xs);
        auto sq1    = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), x1);
        auto sq2    = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), x2);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), sq1, sq2);
        auto mb = m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 2}}}),
                                     concat);
        m2.add_return({mb});
    }
    EXPECT(m1 == m2);
}

// The leading unit axes a multibroadcast drops offset the concat axis on
// its inputs
TEST_CASE(concat_multibroadcasts_unit_leading_axes)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 1, 3, 4}};
    migraphx::module m1;
    {
        auto x1 = m1.add_parameter("x1", xs);
        auto x2 = m1.add_parameter("x2", xs);
        auto mb1 =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 4}}}), x1);
        auto mb2 =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 4}}}), x2);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), mb1, mb2);
        m1.add_return({concat});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x1     = m2.add_parameter("x1", xs);
        auto x2     = m2.add_parameter("x2", xs);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), x1, x2);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 8}}}), concat);
        m2.add_return({mb});
    }
    EXPECT(m1 == m2);
}

// Matched by find_concat_multibroadcasts but skipped because dimensions other than concat axis do
// not match
TEST_CASE(concat_multibroadcasts5)
{
    migraphx::module m;
    auto s0 = migraphx::shape{migraphx::shape::float_type, {1, 1, 1, 1, 64}};
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 1, 60, 64, 192}};
    auto x  = m.add_parameter("x", s0);
    auto y  = m.add_parameter("y", s1);
    std::vector<std::size_t> mb_lens0 = {1, 12, 60, 64, 64};
    std::vector<std::size_t> mb_lens1 = {1, 12, 60, 64, 192};
    auto mb_x = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens0}}), x);
    auto mb_y = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens1}}), y);
    auto concat_xy = m.add_instruction(migraphx::make_op("concat", {{"axis", 4}}), mb_x, mb_y);
    m.add_return({concat_xy});
    auto m_original = m;
    run_pass(m);
    EXPECT(m == m_original);
}

// Matched by find_concat_multibroadcasts but skipped because parameter inputs are not the same
// rank.
TEST_CASE(concat_multibroadcasts6)
{
    migraphx::module m;
    auto s0                           = migraphx::shape{migraphx::shape::float_type, {64}};
    auto s1                           = migraphx::shape{migraphx::shape::float_type, {60, 64, 192}};
    auto x                            = m.add_parameter("x", s0);
    auto y                            = m.add_parameter("y", s1);
    std::vector<std::size_t> mb_lens0 = {12, 60, 64, 64};
    std::vector<std::size_t> mb_lens1 = {12, 60, 64, 192};
    auto mb_x = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens0}}), x);
    auto mb_y = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens1}}), y);
    auto concat_xy = m.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), mb_x, mb_y);
    m.add_return({concat_xy});
    auto m_original = m;
    run_pass(m);
    EXPECT(m == m_original);
}

// Concat axis moved to 2 because rank(in_dims) < rank(out_dims)
// Matched by find_concat_multibroadcasts but skipped because the dimensions
// other than the concat axis are not the same.
// TODO: has common broadcast axes, so can be simplified by moving multibroadcast up to have a
// smaller concat.
TEST_CASE(concat_multibroadcasts7)
{
    migraphx::module m;
    auto s0                           = migraphx::shape{migraphx::shape::float_type, {1, 1, 64}};
    auto s1                           = migraphx::shape{migraphx::shape::float_type, {60, 64, 192}};
    auto x                            = m.add_parameter("x", s0);
    auto y                            = m.add_parameter("y", s1);
    std::vector<std::size_t> mb_lens0 = {1, 12, 60, 64, 64};
    std::vector<std::size_t> mb_lens1 = {1, 12, 60, 64, 192};
    auto mb_x = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens0}}), x);
    auto mb_y = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens1}}), y);
    auto concat_xy = m.add_instruction(migraphx::make_op("concat", {{"axis", 4}}), mb_x, mb_y);
    m.add_return({concat_xy});
    auto m_original = m;
    run_pass(m);
    EXPECT(m == m_original);
}

// Shape of inputs to multibroadcasts do not have the same rank.
// Matched by find_concat_multibroadcasts but skipped.
// TODO: has a common broadcast axis, so can be simplified by moving multibroadcast up to have a
// smaller concat.
TEST_CASE(concat_multibroadcasts8)
{
    migraphx::module m;
    auto s0                           = migraphx::shape{migraphx::shape::float_type, {64, 64}};
    auto s1                           = migraphx::shape{migraphx::shape::float_type, {60, 1, 192}};
    auto x                            = m.add_parameter("x", s0);
    auto y                            = m.add_parameter("y", s1);
    std::vector<std::size_t> mb_lens0 = {60, 64, 64};
    std::vector<std::size_t> mb_lens1 = {60, 64, 192};
    auto mb_x = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens0}}), x);
    auto mb_y = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens1}}), y);
    auto concat_xy = m.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), mb_x, mb_y);
    m.add_return({concat_xy});
    auto m_original = m;
    run_pass(m);
    EXPECT(m == m_original);
}

// Shape of inputs to multibroadcasts do not have a common broadcast axis.
// Matched by find_concat_multibroadcasts, but skipped because the dimensions other than
// the concat axis are not the same.
TEST_CASE(concat_multibroadcasts9)
{
    migraphx::module m;
    auto s0                           = migraphx::shape{migraphx::shape::float_type, {1, 64, 64}};
    auto s1                           = migraphx::shape{migraphx::shape::float_type, {60, 1, 192}};
    auto x                            = m.add_parameter("x", s0);
    auto y                            = m.add_parameter("y", s1);
    std::vector<std::size_t> mb_lens0 = {60, 64, 64};
    std::vector<std::size_t> mb_lens1 = {60, 64, 192};
    auto mb_x = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens0}}), x);
    auto mb_y = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", mb_lens1}}), y);
    auto concat_xy = m.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), mb_x, mb_y);
    m.add_return({concat_xy});
    auto m_original = m;
    run_pass(m);
    EXPECT(m == m_original);
}

TEST_CASE(concat_broadcast1)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1024, 1024}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto y  = m1.add_parameter("y", s);
        auto xb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {8, 1024, 1024}}}), x);
        auto yb = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {8, 1024, 1024}}}), y);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), xb, yb);
        m1.add_return({concat});
    }
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
        auto b      = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {8, 1024, 2048}}}), concat);
        m2.add_return({b});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_transpose1)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4}};
    auto x  = m.add_parameter("x", s);
    auto y  = m.add_parameter("y", s);
    auto xt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), x);
    auto yt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), y);
    auto concat = m.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), xt, yt);
    auto t =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), concat);
    m.add_return({t});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back().lens() == out_shape.lens());
    EXPECT(std::distance(m.begin(), m.end()) == n - 3);
    auto new_concat =
        std::find_if(m.begin(), m.end(), [](const auto& ins) { return ins.name() == "concat"; });
    EXPECT(new_concat != m.end());
    EXPECT(new_concat->get_operator().to_value()["axis"].to<int>() == 3);
}

TEST_CASE(concat_transpose2)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4}};
    auto x  = m.add_parameter("x", s);
    auto y  = m.add_parameter("y", s);
    auto xt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), x);
    auto yt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), y);
    auto concat = m.add_instruction(migraphx::make_op("concat", {{"axis", -1}}), xt, yt);
    auto t =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), concat);
    m.add_return({t});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back().lens() == out_shape.lens());
    EXPECT(std::distance(m.begin(), m.end()) == n - 2);
    auto new_concat =
        std::find_if(m.begin(), m.end(), [](const auto& ins) { return ins.name() == "concat"; });
    EXPECT(new_concat != m.end());
    EXPECT(new_concat->get_operator().to_value()["axis"].to<int>() == 1);
}

TEST_CASE(concat_transpose3)
{
    migraphx::module m;

    auto s  = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4}};
    auto x  = m.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4}});
    auto y  = m.add_parameter("y", migraphx::shape{migraphx::shape::float_type, {1, 5, 3, 4}});
    auto xt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), x);
    auto yt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), y);
    auto concat = m.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), xt, yt);
    auto t =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), concat);
    m.add_return({t});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back().lens() == out_shape.lens());
    EXPECT(std::distance(m.begin(), m.end()) == n - 2);
    auto new_concat =
        std::find_if(m.begin(), m.end(), [](const auto& ins) { return ins.name() == "concat"; });
    EXPECT(new_concat != m.end());
    EXPECT(new_concat->get_operator().to_value()["axis"].to<int>() == 1);
}

TEST_CASE(concat_transpose4)
{
    migraphx::module m;
    auto sx = migraphx::shape{migraphx::shape::float_type, {1, 1, 12, 64}};
    auto sy = migraphx::shape{migraphx::shape::float_type, {1, 12, 1, 64}};
    auto x  = m.add_parameter("x", sx);
    auto y  = m.add_parameter("y", sy);
    auto xt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), x);
    auto yt = m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), y);
    auto concat = m.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), xt, yt);
    auto t =
        m.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), concat);
    m.add_return({t});

    migraphx::module m1 = m;
    run_pass(m);

    EXPECT(m1 == m);
}

TEST_CASE(concat_transpose_to_standard)
{
    // The transposes undo the layout of their inputs, so their output shapes are standard and
    // the permutation cannot be recovered from the strides of those shapes.
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 4, 3}, {24, 12, 1, 4}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto y = m1.add_parameter("y", s);
        auto xt =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), x);
        auto yt =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), y);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), xt, yt);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), x, y);
        auto t = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}),
                                    concat);
        m2.add_return({t});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_transpose_to_standard_negative_axis)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {1, 3, 4, 2}, {24, 4, 1, 12}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto y = m1.add_parameter("y", s);
        auto xt =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), x);
        auto yt =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), y);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", -1}}), xt, yt);
        m1.add_return({concat});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), x, y);
        auto t = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}),
                                    concat);
        m2.add_return({t});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(concat_transpose_to_standard_different_permutation)
{
    // Both transposes produce a standard shape, but they are not the same permutation, so the
    // transpose cannot be moved past the concat.
    auto sx = migraphx::shape{migraphx::shape::float_type, {1, 2, 4, 3}, {24, 12, 1, 4}};
    auto sy = migraphx::shape{migraphx::shape::float_type, {1, 3, 2, 4}, {24, 4, 12, 1}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", sx);
        auto y = m1.add_parameter("y", sy);
        auto xt =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), x);
        auto yt =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), y);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), xt, yt);
        m1.add_return({concat});
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1 == m2);
}

TEST_CASE(concat_unsqueeze)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {11008, 4096}};
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", s);
        auto y          = m1.add_parameter("y", s);
        auto xunsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto yunsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), xunsqueeze, yunsqueeze);
        m1.add_return({concat});
    }
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto unsqueeze =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 22016, 4096}}}), concat);
        m2.add_return({unsqueeze});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_unsqueeze_same_axis)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {11008, 4096}};
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", s);
        auto y          = m1.add_parameter("y", s);
        auto xunsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), x);
        auto yunsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), xunsqueeze, yunsqueeze);
        m1.add_return({concat});
    }
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 11008, 4096}}}), concat);
        m2.add_return({reshape});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_reshape)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {11008, 32, 128}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto y = m1.add_parameter("y", s);
        auto xreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {11008, 4096}}}), x);
        auto yreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {11008, 4096}}}), y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), xreshape, yreshape);
        m1.add_return({concat});
    }
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {22016, 4096}}}), concat);
        m2.add_return({reshape});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_reshape_change_axis)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 256, 1280}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto y = m1.add_parameter("y", s);
        auto xreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 16, 16, 1280}}}), x);
        auto yreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 16, 16, 1280}}}), y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), xreshape, yreshape);
        m1.add_return({concat});
    }
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s);
        auto y      = m2.add_parameter("y", s);
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), x, y);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 16, 16, 2560}}}), concat);
        m2.add_return({reshape});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_reshape_different_axis_dims)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {3072, 96, 32}});
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {1024, 96, 32}});
        auto xreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {3072, 3072}}}), x);
        auto yreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1024, 3072}}}), y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), xreshape, yreshape);
        m1.add_return({concat});
    }
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", {migraphx::shape::float_type, {3072, 96, 32}});
        auto y      = m2.add_parameter("y", {migraphx::shape::float_type, {1024, 96, 32}});
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4096, 3072}}}), concat);
        m2.add_return({reshape});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_reshape_different_axis_dims_mismatch)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {3072, 96, 32}});
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {96, 1024, 32}});
        auto xreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {3072, 3072}}}), x);
        auto yreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1024, 3072}}}), y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), xreshape, yreshape);
        m1.add_return({concat});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_reshape_different_axis_dims_nonaxis_mismatch)
{
    // Non-axis dims differ (96x32 vs 64x48) but have the same product, so the
    // pre-reshape inputs cannot be concatenated directly
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {3072, 96, 32}});
        auto y = m1.add_parameter("y", {migraphx::shape::float_type, {1024, 64, 48}});
        auto xreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {3072, 3072}}}), x);
        auto yreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1024, 3072}}}), y);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), xreshape, yreshape);
        m1.add_return({concat});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(concat_reshape_broadcast)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {11008, 32, 1}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", s);
        auto y  = m1.add_parameter("y", s);
        auto xb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {11008, 32, 128}}}), x);
        auto yb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {11008, 32, 128}}}), y);
        auto xreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {11008, 4096}}}), xb);
        auto yreshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {11008, 4096}}}), yb);
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), xreshape, yreshape);
        m1.add_return({concat});
    }
    migraphx::module m2;
    {
        auto x         = m2.add_parameter("x", s);
        auto y         = m2.add_parameter("y", s);
        auto concat    = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), x, y);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {22016, 32, 128}}}), concat);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {22016, 4096}}}), broadcast);
        m2.add_return({reshape});
    }
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(nested_concat)
{
    migraphx::module m;

    auto s       = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4}};
    auto x       = m.add_parameter("x", s);
    auto y       = m.add_parameter("y", s);
    auto concat1 = m.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
    auto concat2 = m.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), y, x);
    auto concat3 = m.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), concat1, concat2);
    m.add_return({concat3});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back().lens() == out_shape.lens());
    EXPECT(std::distance(m.begin(), m.end()) == n - 2);
    EXPECT(std::count_if(m.begin(), m.end(), [](auto ins) { return ins.name() == "concat"; }) == 1);
}

TEST_CASE(nested_concat_partial)
{
    migraphx::module m;

    auto s = migraphx::shape{migraphx::shape::float_type, {1, 2, 3, 4}};
    auto x = m.add_parameter("x", s);
    auto y = m.add_parameter("y", s);
    auto l = m.add_literal(
        migraphx::generate_literal(migraphx::shape{migraphx::shape::float_type, {1, 4, 3, 4}}));
    auto concat1 = m.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), x, y);
    auto concat2 = m.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), y, x);
    auto concat3 =
        m.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), concat1, concat2, l);
    m.add_return({concat3});
    auto out_shape = m.get_output_shapes().back();
    auto n         = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(m.get_output_shapes().back().lens() == out_shape.lens());
    EXPECT(std::distance(m.begin(), m.end()) == n - 2);
    EXPECT(std::count_if(m.begin(), m.end(), [](auto ins) { return ins.name() == "concat"; }) == 1);
}

TEST_CASE(multibroadcast_simplify)
{
    migraphx::module m;

    std::vector<size_t> s_lens{1, 2, 3, 4};
    auto s = migraphx::shape{migraphx::shape::float_type, s_lens};
    auto x = m.add_parameter("x", s);
    auto y = m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s_lens}}), x);
    m.add_instruction(migraphx::make_op("mul"), y, y);
    auto n = std::distance(m.begin(), m.end());
    run_pass(m);
    EXPECT(std::distance(m.begin(), m.end()) == n - 1);
}

TEST_CASE(multibroadcast_unsqueeze_scalar)
{
    migraphx::module m1;
    {
        auto l   = m1.add_parameter("x", {migraphx::shape::float_type, {1}, {0}});
        auto mb  = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2}}}), l);
        auto t1  = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), mb);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), t1, t1);
        m1.add_return({mul});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto l = m2.add_parameter("x", {migraphx::shape::float_type, {1}, {0}});
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 1}}}), l);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), mb, mb);
        m2.add_return({mul});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(multibroadcast_unsqueeze_cont_scalar)
{
    migraphx::module m1;
    {
        auto l   = m1.add_parameter("x", {migraphx::shape::float_type, {1}, {0}});
        auto mb  = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2}}}), l);
        auto cnt = m1.add_instruction(migraphx::make_op("contiguous"), mb);
        auto t1  = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), cnt);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), t1, t1);
        m1.add_return({mul});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto l = m2.add_parameter("x", {migraphx::shape::float_type, {1}, {0}});
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 1}}}), l);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), mb, mb);
        m2.add_return({mul});
    }

    EXPECT(m1 == m2);
}

// A broadcast scalar can carry more axes than the output and still
// broadcasts to it directly
TEST_CASE(multibroadcast_reshape_broadcast_scalar_axes)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 1, 1, 2}, {0, 0, 0, 0}};
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", xs);
        auto rs = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 2}}}), x);
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2}}}), rs);
        m1.add_return({mb});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", xs);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2}}}), x);
        m2.add_return({mb});
    }
    EXPECT(m1 == m2);
}

// A scalar view with a non-unit leading axis beyond the output rank cannot
// be broadcast to the output directly
TEST_CASE(multibroadcast_reshape_broadcast_scalar_nonunit_axes)
{
    auto create_module = [] {
        migraphx::module m;
        auto x  = m.add_parameter("x", {migraphx::shape::float_type, {3, 1, 1, 1}, {0, 0, 0, 0}});
        auto sq = m.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), x);
        auto mb =
            m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 2, 2}}}), sq);
        auto rs = m.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 6}}}), mb);
        m.add_return({rs});
        return m;
    };
    auto m = create_module();
    run_pass(m);
    EXPECT(m == create_module());
}

// A scalar view of the same rank as the output still has to line up with it
TEST_CASE(multibroadcast_reshape_broadcast_scalar_nonunit_same_rank)
{
    auto create_module = [] {
        migraphx::module m;
        auto x = m.add_parameter("x", {migraphx::shape::float_type, {3, 1, 1}, {0, 0, 0}});
        auto mb =
            m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 2, 2}}}), x);
        auto rs = m.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 6, 1}}}), mb);
        m.add_return({rs});
        return m;
    };
    auto m = create_module();
    run_pass(m);
    EXPECT(m == create_module());
}

TEST_CASE(double_slice1)
{
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", {migraphx::shape::int32_type, {256}});
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {32}}, {"ends", {256}}}), x);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {32}}, {"ends", {64}}}), slice1);
        m1.add_return({slice2});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", {migraphx::shape::int32_type, {256}});
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {64}}, {"ends", {96}}}), x);
        m2.add_return({slice});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(double_slice2)
{
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", {migraphx::shape::int32_type, {256}});
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {32}}, {"ends", {128}}}), x);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {32}}}), slice1);
        m1.add_return({slice2});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", {migraphx::shape::int32_type, {256}});
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {32}}, {"ends", {64}}}), x);
        m2.add_return({slice});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(double_slice_multi_axes)
{
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", {migraphx::shape::int32_type, {256, 128}});
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {32}}, {"ends", {128}}}), x);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {32}}}), slice1);
        m1.add_return({slice2});
    }
    run_pass(m1);

    migraphx::module m2;

    {
        auto x     = m2.add_parameter("x", {migraphx::shape::int32_type, {256, 128}});
        auto slice = m2.add_instruction(
            migraphx::make_op("slice",
                              {{"axes", {0, 1}}, {"starts", {32, 0}}, {"ends", {128, 32}}}),
            x);
        m2.add_return({slice});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(optimize_resize)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 1, 2, 2}};
    auto create_resize_module = [&] {
        migraphx::module m;
        auto inx = m.add_parameter("X", sx);

        migraphx::shape si{migraphx::shape::int32_type, {1, 2, 4, 6}};
        std::vector<int> ind = {0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3,
                                3, 3, 2, 2, 2, 3, 3, 3, 0, 0, 0, 1, 1, 1, 0, 0,
                                0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 2, 3, 3, 3};
        auto li              = m.add_literal(migraphx::literal(si, ind));

        auto lrsp = m.add_instruction(migraphx::make_op("reshape", {{"dims", {4}}}), inx);
        auto gr   = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), lrsp, li);
        auto r    = m.add_instruction(migraphx::make_op("softmax", {{"axis", 1}}), gr);
        m.add_return({r});

        return m;
    };

    auto m1 = create_resize_module();
    run_pass(m1);

    auto create_optimized_module = [&] {
        migraphx::module m;
        auto inx  = m.add_parameter("X", sx);
        auto rspx = m.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3, 5}}}), inx);
        auto mbx  = m.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 2, 2, 2, 3}}}), rspx);
        auto rmb  = m.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 4, 6}}}), mbx);
        auto rmbb = m.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 2, 4, 6}}}), rmb);
        auto r = m.add_instruction(migraphx::make_op("softmax", {{"axis", 1}}), rmbb);
        m.add_return({r});

        return m;
    };

    EXPECT(m1 == create_optimized_module());
}

TEST_CASE(optimize_resize_flatten)
{
    migraphx::shape sx{migraphx::shape::float_type, {4}};
    auto create_resize_module = [&] {
        migraphx::module m;
        auto inx = m.add_parameter("X", sx);

        migraphx::shape si{migraphx::shape::int32_type, {48}};
        std::vector<int> ind = {0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3,
                                3, 3, 2, 2, 2, 3, 3, 3, 0, 0, 0, 1, 1, 1, 0, 0,
                                0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 2, 3, 3, 3};
        auto li              = m.add_literal(migraphx::literal(si, ind));

        auto gr = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), inx, li);
        auto r  = m.add_instruction(migraphx::make_op("softmax", {{"axis", 0}}), gr);
        m.add_return({r});

        return m;
    };

    auto m1 = create_resize_module();
    run_pass(m1);

    auto create_optimized_module = [&] {
        migraphx::module m;
        auto inx = m.add_parameter("X", sx);
        auto rspx =
            m.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 1, 2, 1}}}), inx);
        auto mbx = m.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 2, 2, 3}}}), rspx);

        auto rmb = m.add_instruction(migraphx::make_op("reshape", {{"dims", {48}}}), mbx);
        auto r   = m.add_instruction(migraphx::make_op("softmax", {{"axis", 0}}), rmb);
        m.add_return({r});

        return m;
    };

    EXPECT(m1 == create_optimized_module());
}

TEST_CASE(optimize_resize_ind_not_apply)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 1, 2, 2}};
    auto create_resize_module = [&] {
        migraphx::module m;
        auto inx = m.add_parameter("X", sx);

        migraphx::shape si{migraphx::shape::int32_type, {1, 2, 4, 6}};
        std::vector<int> ind = {0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 2, 2, 2, 3,
                                3, 3, 2, 2, 2, 3, 3, 3, 0, 0, 0, 1, 1, 1, 0, 0,
                                0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 2, 3, 3, 3};
        auto li              = m.add_literal(migraphx::literal(si, ind));

        auto lrsp = m.add_instruction(migraphx::make_op("reshape", {{"dims", {4}}}), inx);
        auto gr   = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), lrsp, li);
        auto r    = m.add_instruction(migraphx::make_op("softmax", {{"axis", 1}}), gr);
        m.add_return({r});

        return m;
    };

    auto m1 = create_resize_module();
    run_pass(m1);
    EXPECT(m1 == create_resize_module());
}

TEST_CASE(optimize_resize_rsp_dim_1)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 1, 2, 2}};
    auto create_resize_module = [&] {
        migraphx::module m;
        auto inx = m.add_parameter("X", sx);

        migraphx::shape si{migraphx::shape::int32_type, {1, 1, 4, 3, 2}};
        std::vector<int> ind = {0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1,
                                2, 2, 2, 3, 3, 3, 2, 2, 2, 3, 3, 3};
        auto li              = m.add_literal(migraphx::literal(si, ind));

        auto lrsp = m.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2}}}), inx);
        auto r    = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), lrsp, li);
        m.add_return({r});

        return m;
    };

    auto m = create_resize_module();
    run_pass(m);
    EXPECT(m == create_resize_module());
}

TEST_CASE(optimize_resize_ndims_unequal)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 1, 2, 2}};
    migraphx::shape sy{migraphx::shape::float_type, {1, 1, 4, 3, 2}};

    migraphx::module m1;
    {
        auto inx = m1.add_parameter("X", sx);
        auto iny = m1.add_parameter("Y", sy);

        migraphx::shape si{migraphx::shape::int32_type, {1, 1, 4, 3, 2}};
        std::vector<int> ind = {0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1,
                                2, 2, 2, 3, 3, 3, 2, 2, 2, 3, 3, 3};
        auto li              = m1.add_literal(migraphx::literal(si, ind));

        auto lrsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4}}}), inx);
        auto gr   = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), lrsp, li);
        auto r    = m1.add_instruction(migraphx::make_op("sub"), iny, gr);
        m1.add_return({r});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto inx = m2.add_parameter("X", sx);
        auto iny = m2.add_parameter("Y", sy);

        auto rsp_x = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4}}}), inx);
        auto rsp_x2 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 2, 1}}}), rsp_x);
        auto mb = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 2, 3}}}), rsp_x2);
        auto rsp_mb =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 4, 3, 2}}}), mb);
        auto sub = m2.add_instruction(migraphx::make_op("sub"), iny, rsp_mb);
        m2.add_return({sub});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(optimize_resize_ind_non_brcst)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 1, 3, 2}};
    migraphx::shape sy{migraphx::shape::float_type, {1, 1, 4, 6}};

    migraphx::module m1;
    {
        auto inx = m1.add_parameter("X", sx);
        auto iny = m1.add_parameter("Y", sy);

        migraphx::shape si{migraphx::shape::int32_type, {1, 1, 4, 6}};
        std::vector<int> ind = {0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1,
                                2, 2, 2, 3, 3, 3, 2, 2, 2, 3, 3, 3};
        auto li              = m1.add_literal(migraphx::literal(si, ind));

        auto lrsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {6}}}), inx);
        auto gr   = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), lrsp, li);
        auto r    = m1.add_instruction(migraphx::make_op("sub"), iny, gr);
        m1.add_return({r});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto inx = m2.add_parameter("X", sx);
        auto iny = m2.add_parameter("Y", sy);

        auto rsp1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {6}}}), inx);
        auto slc  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {4}}}), rsp1);
        auto rsp2 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 2, 1, 2, 1}}}), slc);
        auto mb = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 2, 2, 2, 3}}}), rsp2);
        auto rsp_y =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 2, 2, 2, 3}}}), iny);
        auto sub  = m2.add_instruction(migraphx::make_op("sub"), rsp_y, mb);
        auto rsp3 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 4, 6}}}), sub);
        m2.add_return({rsp3});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(optimize_resize_ind_non_const)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 1, 3, 2}};
    migraphx::shape sy{migraphx::shape::float_type, {1, 1, 4, 6}};
    auto create_resize_module = [&] {
        migraphx::module m;
        auto inx = m.add_parameter("X", sx);
        auto iny = m.add_parameter("Y", sy);

        migraphx::shape si{migraphx::shape::int32_type, {1, 1, 4, 6}};
        auto li   = m.add_parameter("ind", si);
        auto lrsp = m.add_instruction(migraphx::make_op("reshape", {{"dims", {6}}}), inx);
        auto gr   = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), lrsp, li);
        auto r    = m.add_instruction(migraphx::make_op("sub"), iny, gr);
        m.add_return({r});

        return m;
    };

    auto m = create_resize_module();
    run_pass(m);
    EXPECT(m == create_resize_module());
}

TEST_CASE(optimize_where_true)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 1, 3, 2}};
    auto create_where_module = [&](bool cond) {
        migraphx::module m;
        auto inx = m.add_parameter("X", s);
        auto iny = m.add_parameter("Y", s);

        migraphx::shape si{migraphx::shape::bool_type, {1, 1, 3, 2}};
        std::vector<char> idata(si.elements(), static_cast<char>(cond));
        auto li     = m.add_literal(migraphx::literal(si, idata));
        auto data   = m.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inx, iny);
        auto data_1 = m.add_instruction(migraphx::make_op("reshape", {{"dims", {12}}}), data);
        auto r      = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data_1, li);
        m.add_return({r});
        return m;
    };

    auto create_expected = [&](bool cond) {
        migraphx::module m;
        auto inx = m.add_parameter("X", s);
        auto iny = m.add_parameter("Y", s);

        auto data = m.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inx, iny);
        auto rsp  = m.add_instruction(migraphx::make_op("reshape", {{"dims", {12}}}), data);
        auto bc   = m.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {12, 1, 3, 2}}}), rsp);
        int64_t start = cond ? 1 : 0;
        int64_t end   = cond ? 2 : 1;
        auto slc      = m.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {start}}, {"ends", {end}}}), bc);
        m.add_return({slc});
        return m;
    };

    auto m = create_where_module(true);
    run_pass(m);
    auto expected = create_expected(true);
    EXPECT(m.sort() == expected.sort());

    auto m1 = create_where_module(false);
    run_pass(m1);
    auto expected1 = create_expected(false);
    EXPECT(m1.sort() == expected1.sort());
}

TEST_CASE(where_different_cond_values)
{
    auto create_where_module = [] {
        migraphx::module m;
        migraphx::shape s{migraphx::shape::float_type, {1, 1, 3, 2}};
        auto inx = m.add_parameter("X", s);
        auto iny = m.add_parameter("Y", s);

        migraphx::shape si{migraphx::shape::bool_type, {1, 1, 3, 2}};
        std::vector<char> idata = {1, 1, 0, 1, 0, 1};
        auto li                 = m.add_literal(migraphx::literal(si, idata));
        auto data   = m.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inx, iny);
        auto data_1 = m.add_instruction(migraphx::make_op("reshape", {{"dims", {12}}}), data);
        auto r      = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data_1, li);
        m.add_return({r});
        return m;
    };

    auto m = create_where_module();
    run_pass(m);
    EXPECT(m == create_where_module());
}

TEST_CASE(where_axis_nonzero)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 1, 3, 2}};

    migraphx::module m1;
    {
        auto inx = m1.add_parameter("X", s);
        auto iny = m1.add_parameter("Y", s);

        migraphx::shape si{migraphx::shape::bool_type, {1, 1, 3, 2}};
        std::vector<char> idata(6, 1);
        auto li     = m1.add_literal(migraphx::literal(si, idata));
        auto data   = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), inx, iny);
        auto data_1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {12}}}), data);
        auto r      = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data_1, li);
        m1.add_return({r});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto inx = m2.add_parameter("X", s);
        auto iny = m2.add_parameter("Y", s);

        auto data = m2.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), inx, iny);
        auto tr   = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 2, 3, 0}}}), data);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {12, 1}}}), tr);
        auto bc  = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {12, 1, 3, 2}}}), rsp);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), bc);
        m2.add_return({slc});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(where_three_concat_inputs)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 1, 3, 2}};

    migraphx::module m1;
    {
        auto inx = m1.add_parameter("X", s);
        auto iny = m1.add_parameter("Y", s);

        migraphx::shape si{migraphx::shape::bool_type, {1, 1, 3, 2}};
        std::vector<char> idata(6, 1);
        auto li     = m1.add_literal(migraphx::literal(si, idata));
        auto data   = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inx, iny, inx);
        auto data_1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {18}}}), data);
        auto r      = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data_1, li);
        m1.add_return({r});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto inx = m2.add_parameter("X", s);
        auto iny = m2.add_parameter("Y", s);

        auto data = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inx, iny, inx);
        auto rsp  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {18}}}), data);
        auto bc   = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {18, 1, 3, 2}}}), rsp);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), bc);
        m2.add_return({slc});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(where_three_inputs_diff_shapes)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 1, 3, 2}};
    migraphx::shape sy{migraphx::shape::float_type, {2, 1, 3, 2}};

    migraphx::module m1;
    {
        auto inx = m1.add_parameter("X", sx);
        auto iny = m1.add_parameter("Y", sy);

        migraphx::shape si{migraphx::shape::bool_type, {1, 1, 3, 2}};
        std::vector<char> idata(6, 1);
        auto li     = m1.add_literal(migraphx::literal(si, idata));
        auto data   = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inx, iny);
        auto data_1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {18}}}), data);
        auto r      = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data_1, li);
        m1.add_return({r});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto inx = m2.add_parameter("X", sx);
        auto iny = m2.add_parameter("Y", sy);

        auto data = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inx, iny);
        auto rsp  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {18}}}), data);
        auto bc   = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {18, 1, 3, 2}}}), rsp);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), bc);
        m2.add_return({slc});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(where_three_lens_diff)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 1, 3, 2}};
    migraphx::shape sy{migraphx::shape::float_type, {1, 1, 3, 2}};

    migraphx::module m1;
    {
        auto inx = m1.add_parameter("X", sx);
        auto iny = m1.add_parameter("Y", sy);

        migraphx::shape si{migraphx::shape::bool_type, {1, 1, 6}};
        std::vector<char> idata(6, 1);
        auto li     = m1.add_literal(migraphx::literal(si, idata));
        auto data   = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inx, iny);
        auto data_1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {12}}}), data);
        auto r      = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data_1, li);
        m1.add_return({r});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto inx = m2.add_parameter("X", sx);
        auto iny = m2.add_parameter("Y", sy);

        auto data = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), inx, iny);
        auto rsp  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {12}}}), data);
        auto bc   = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {12, 1, 6}}}), rsp);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), bc);
        m2.add_return({slc});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_1d_nd_indices)
{
    migraphx::module m;
    auto x = m.add_parameter("x", {migraphx::shape::float_type, {6}});
    migraphx::shape si{migraphx::shape::int32_type, {2, 3}};
    std::vector<int> indices = {0, 1, 2, 3, 4, 5};
    auto li                  = m.add_literal(migraphx::literal(si, indices));
    auto g                   = m.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), x, li);
    m.add_return({g});

    run_pass(m);

    migraphx::module expected;
    auto xe       = expected.add_parameter("x", {migraphx::shape::float_type, {6}});
    auto reshaped = expected.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 3}}}), xe);
    expected.add_return({reshaped});

    EXPECT(m == expected);
}

TEST_CASE(gather_axis_slice_broadcast)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {2, 4}});
        migraphx::shape si{migraphx::shape::int32_type, {2, 3}};
        std::vector<int> indices = {1, 1, 1, 2, 2, 2};
        auto li                  = m1.add_literal(migraphx::literal(si, indices));
        auto g = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), x, li);
        m1.add_return({g});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::float_type, {2, 4}});
        auto br = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {2, 4, 3}}}), x);
        auto sliced = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {3}}}), br);
        m2.add_return({sliced});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_single_index)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {3, 4, 5}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {1}};
        auto indices = m1.add_literal(migraphx::literal{si, {2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s        = migraphx::shape{migraphx::shape::float_type, {3, 4, 5}};
        auto data     = m2.add_parameter("data", s);
        auto reshaped = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 20}}}), data);
        auto sliced   = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {10}}, {"ends", {15}}}),
            reshaped);
        auto unsqueezed =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), sliced);
        m2.add_return({unsqueezed});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(gather_dynamic_data_constant_indices)
{
    // Only the gathered axis of data is dynamic, so the gather output is static, but the index
    // arithmetic needs fixed data lengths and the gather is left alone.
    migraphx::module m1;
    {
        auto data = m1.add_parameter(
            "data", migraphx::shape{migraphx::shape::float_type, {{1, 4}, {4, 4}}});
        auto indices = m1.add_literal(migraphx::literal{{migraphx::shape::int64_type, {1}}, {0}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(gather_multi_axis_stride)
{
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("X", {migraphx::shape::float_type, {1, 3, 4, 4}});
        auto flatten = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {48}}}), x);

        migraphx::shape indices_shape{migraphx::shape::int32_type, {2, 3, 1, 4}};
        std::vector<int32_t> indices = {0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35,
                                        4, 5, 6, 7, 20, 21, 22, 23, 36, 37, 38, 39};
        auto li                      = m1.add_literal(migraphx::literal{indices_shape, indices});
        auto gather                  = m1.add_instruction(migraphx::make_op("gather"), flatten, li);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x    = m2.add_parameter("X", {migraphx::shape::float_type, {1, 3, 4, 4}});
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), x);
        auto tr   = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {2, 0, 1, 3, 4}}}), unsq);
        auto sq     = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), tr);
        auto sliced = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), sq);
        m2.add_return({sliced});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_flatten_multi_axis_stride)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("X", {migraphx::shape::float_type, {48}});

        migraphx::shape indices_shape{migraphx::shape::int32_type, {24}};
        std::vector<int32_t> indices = {0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35,
                                        4, 5, 6, 7, 20, 21, 22, 23, 36, 37, 38, 39};
        auto li                      = m1.add_literal(migraphx::literal{indices_shape, indices});
        auto gather                  = m1.add_instruction(migraphx::make_op("gather"), x, li);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("X", {migraphx::shape::float_type, {48}});
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 4, 4}}}), x);
        auto tr =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0, 2}}}), rsp);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), tr);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {24}}}), slc);
        m2.add_return({rsp2});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_same_indices)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {3, 4, 5}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {3}};
        auto indices = m1.add_literal(migraphx::literal{si, {1, 1, 1}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {3, 4, 5}};
        auto data = m2.add_parameter("data", s);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), data);
        auto rsp1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 1, 20}}}), unsq);
        auto mb   = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {3, 3, 20}}}), rsp1);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), mb);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 4, 5}}}), slc);
        auto sq   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), rsp2);
        m2.add_return({sq});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_same_indices_1d)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {12}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {3}};
        auto indices = m1.add_literal(migraphx::literal{si, {1, 1, 1}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        auto unsqueeze =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), gather);
        m1.add_return({unsqueeze});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {12}};
        auto data = m2.add_parameter("data", s);
        auto bc   = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {12, 3}}}), data);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), bc);
        m2.add_return({slc});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_sequential_indices)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {5, 6}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {3}};
        auto indices = m1.add_literal(migraphx::literal{si, {1, 2, 3}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {5, 6}};
        auto data = m2.add_parameter("data", s);
        auto rsp1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {30}}}), data);
        auto slc  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {6}}, {"ends", {24}}}), rsp1);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 6}}}), slc);
        m2.add_return({rsp2});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_sequential_indices_1d)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {30}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {3}};
        auto indices = m1.add_literal(migraphx::literal{si, {1, 2, 3}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {30}};
        auto data = m2.add_parameter("data", s);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), data);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 30}}}), unsq);
        auto rsp1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {60}}}), mb);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {31}}}), rsp1);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {10, 3}}}), slc1);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), rsp2);
        auto sq = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), slc2);
        m2.add_return({sq});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_stride_indices_1d)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {30}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {3}};
        auto indices = m1.add_literal(migraphx::literal{si, {1, 5, 9}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {30}};
        auto data = m2.add_parameter("data", s);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {24}}}), data);
        auto rsp  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 3, 4}}}), slc1);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 2}}, {"starts", {0, 1}}, {"ends", {1, 2}}}),
            rsp);
        auto sq = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 2}}}), slc2);
        m2.add_return({sq});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_stride_divisible_indices_1d)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {30}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {3}};
        auto indices = m1.add_literal(migraphx::literal{si, {0, 5, 10}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {30}};
        auto data = m2.add_parameter("data", s);
        auto rsp  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 3, 5}}}), data);
        auto slc  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 2}}, {"starts", {0, 0}}, {"ends", {1, 1}}}),
            rsp);
        auto sq = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 2}}}), slc);
        m2.add_return({sq});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_stride_divisible_indices_window_1d)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {30}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {3}};
        auto indices = m1.add_literal(migraphx::literal{si, {5, 10, 15}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {30}};
        auto data = m2.add_parameter("data", s);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), data);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 30}}}), unsq);
        auto rsp1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {60}}}), mb);
        auto slc1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {5}}, {"ends", {35}}}), rsp1);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 3, 5}}}), slc1);
        auto slc2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 2}}, {"starts", {0, 0}}, {"ends", {1, 1}}}),
            rsp2);
        auto sq = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 2}}}), slc2);
        m2.add_return({sq});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_stride_divisible_both_indices_1d)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {15}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {3}};
        auto indices = m1.add_literal(migraphx::literal{si, {0, 5, 10}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {15}};
        auto data = m2.add_parameter("data", s);
        auto rsp  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 5}}}), data);
        auto slc  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), rsp);
        auto sq = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), slc);
        m2.add_return({sq});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_sequential_stride_rtr_1d)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {8}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {8}};
        auto indices = m1.add_literal(migraphx::literal{si, {0, 4, 1, 5, 2, 6, 3, 7}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s        = migraphx::shape{migraphx::shape::float_type, {8}};
        auto data     = m2.add_parameter("data", s);
        auto reshape1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4}}}), data);
        auto transpose =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), reshape1);
        auto reshape2 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8}}}), transpose);
        m2.add_return({reshape2});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_sequential_stride_rtr_window_1d)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {12}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {8}};
        auto indices = m1.add_literal(migraphx::literal{si, {1, 4, 7, 10, 2, 5, 8, 11}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {12}};
        auto data = m2.add_parameter("data", s);
        auto rsp1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 3}}}), data);
        auto tr =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), rsp1);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {3}}}), tr);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8}}}), slc);
        m2.add_return({rsp2});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_axis0_half_split_concat)
{
    // This pattern is not optimized - gather remains
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {4, 3}});
        migraphx::shape si{migraphx::shape::int32_type, {4}};
        std::vector<int32_t> indices = {2, 3, 0, 1};
        auto li                      = m1.add_literal(migraphx::literal(si, indices));
        auto g = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), x, li);
        m1.add_return({g});
    }
    auto m2 = m1;
    run_pass(m1);

    // Verify output shape is correct: {4, 3}
    auto result =
        std::find_if(m1.begin(), m1.end(), [](const auto& ins) { return ins.name() == "@return"; });
    EXPECT(result != m1.end());
    EXPECT(result->inputs().front()->get_shape().lens() == std::vector<std::size_t>{4, 3});

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_axis1_same_stride_diff_base)
{
    // This pattern is not optimized - gather remains
    migraphx::module m1;
    {
        migraphx::shape si{migraphx::shape::int32_type, {2, 2}};
        std::vector<int32_t> indices = {1, 1, 0, 2};
        auto x                       = m1.add_parameter("x", {migraphx::shape::float_type, {3, 3}});
        auto tx  = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
        auto ind = m1.add_literal(migraphx::literal{si, indices});
        auto tind =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), ind);
        auto g = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), tx, tind);
        m1.add_return({g});
    }
    auto m2 = m1;
    // Verify there is no hang
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_axis1_transposed)
{
    migraphx::module m1;
    {
        migraphx::shape si{migraphx::shape::int32_type, {1}};
        std::vector<int32_t> indices = {1};
        auto x                       = m1.add_parameter("x", {migraphx::shape::float_type, {2, 3}});
        auto tx  = m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), x);
        auto ind = m1.add_literal(migraphx::literal{si, indices});
        auto g   = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), tx, ind);
        m1.add_return({g});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x         = m2.add_parameter("x", {migraphx::shape::float_type, {2, 3}});
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), x);
        auto transpose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1}}}), unsqueeze);
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), transpose);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), slice);
        m2.add_return({squeeze});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_flatten_stride_slice)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("X", {migraphx::shape::float_type, {8}});
        migraphx::shape si{migraphx::shape::int32_type, {4}};
        std::vector<int32_t> indices = {1, 5, 2, 6};
        auto li                      = m1.add_literal(migraphx::literal{si, indices});
        auto g                       = m1.add_instruction(migraphx::make_op("gather"), x, li);
        m1.add_return({g});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("X", {migraphx::shape::float_type, {8}});
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4}}}), x);
        auto tr =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), rsp);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {3}}}), tr);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4}}}), slc);
        m2.add_return({rsp2});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_flatten_stride_first)
{
    migraphx::module m;
    auto x = m.add_parameter("X", {migraphx::shape::float_type, {8}});
    migraphx::shape si{migraphx::shape::int32_type, {4}};
    std::vector<int32_t> indices = {0, 2, 4, 6};
    auto li                      = m.add_literal(migraphx::literal{si, indices});
    auto g                       = m.add_instruction(migraphx::make_op("gather"), x, li);
    m.add_return({g});

    run_pass(m);

    migraphx::module expected;
    auto xe = expected.add_parameter("X", {migraphx::shape::float_type, {8}});
    auto reshape_block =
        expected.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 2}}}), xe);
    auto slice = expected.add_instruction(
        migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), reshape_block);
    auto result = expected.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), slice);
    expected.add_return({result});

    EXPECT(m == expected);
}

TEST_CASE(gather_flatten_stride_offset)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("X", {migraphx::shape::float_type, {16}});
        migraphx::shape si{migraphx::shape::int32_type, {1, 4}};
        std::vector<int32_t> indices = {1, 5, 9, 13};
        auto li                      = m1.add_literal(migraphx::literal{si, indices});
        auto g                       = m1.add_instruction(migraphx::make_op("gather"), x, li);
        m1.add_return({g});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("X", {migraphx::shape::float_type, {16}});
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 4}}}), x);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), rsp);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), slc);
        auto sq   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), unsq);
        m2.add_return({sq});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_flatten_stride_grid)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("X", {migraphx::shape::float_type, {768}});
        migraphx::shape si{migraphx::shape::int32_type, {48}};
        std::vector<int32_t> indices = {17,  21,  25,  29,  81,  85,  89,  93,  145, 149, 153, 157,
                                        209, 213, 217, 221, 273, 277, 281, 285, 337, 341, 345, 349,
                                        401, 405, 409, 413, 465, 469, 473, 477, 529, 533, 537, 541,
                                        593, 597, 601, 605, 657, 661, 665, 669, 721, 725, 729, 733};
        auto li                      = m1.add_literal(migraphx::literal{si, indices});
        auto g                       = m1.add_instruction(migraphx::make_op("gather"), x, li);
        m1.add_return({g});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("X", {migraphx::shape::float_type, {768}});
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {12, 16, 4}}}), x);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1, 2}}, {"starts", {4, 1}}, {"ends", {8, 2}}}),
            rsp);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {48}}}), slc);
        m2.add_return({rsp2});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_flatten_permutation)
{
    migraphx::module m;
    auto x = m.add_parameter("X", {migraphx::shape::float_type, {16}});
    migraphx::shape si{migraphx::shape::int32_type, {16}};
    std::vector<int32_t> indices = {0, 2, 8, 10, 4, 6, 12, 14, 1, 3, 9, 11, 5, 7, 13, 15};
    auto li                      = m.add_literal(migraphx::literal{si, indices});
    auto g                       = m.add_instruction(migraphx::make_op("gather"), x, li);
    m.add_return({g});

    run_pass(m);

    migraphx::module expected;
    auto xe = expected.add_parameter("X", {migraphx::shape::float_type, {16}});
    auto reshape_perm =
        expected.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2}}}), xe);
    auto transpose = expected.add_instruction(
        migraphx::make_op("transpose", {{"permutation", {3, 1, 0, 2}}}), reshape_perm);
    auto reshape_out =
        expected.add_instruction(migraphx::make_op("reshape", {{"dims", {16}}}), transpose);
    expected.add_return({reshape_out});

    EXPECT(m == expected);
}

TEST_CASE(gather_flatten_channel_patch)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("X", {migraphx::shape::float_type, {48}});
        migraphx::shape si{migraphx::shape::int32_type, {12}};
        std::vector<int32_t> indices = {5, 21, 37, 9, 25, 41, 6, 22, 38, 10, 26, 42};
        auto li                      = m1.add_literal(migraphx::literal{si, indices});
        auto g                       = m1.add_instruction(migraphx::make_op("gather"), x, li);
        m1.add_return({g});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("X", {migraphx::shape::float_type, {48}});
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 4, 4}}}), x);
        auto tr =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {2, 1, 0}}}), rsp);
        auto slc = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0, 1}}, {"starts", {1, 1}}, {"ends", {3, 3}}}),
            tr);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {12}}}), slc);
        m2.add_return({rsp2});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_flatten_channel_parity_permutation)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("X", {migraphx::shape::float_type, {48}});
        migraphx::shape si{migraphx::shape::int32_type, {48}};
        std::vector<int32_t> indices = {0, 2, 8,  10, 16, 18, 24, 26, 32, 34, 40, 42,
                                        4, 6, 12, 14, 20, 22, 28, 30, 36, 38, 44, 46,
                                        1, 3, 9,  11, 17, 19, 25, 27, 33, 35, 41, 43,
                                        5, 7, 13, 15, 21, 23, 29, 31, 37, 39, 45, 47};
        auto li                      = m1.add_literal(migraphx::literal{si, indices});
        auto g                       = m1.add_instruction(migraphx::make_op("gather"), x, li);
        m1.add_return({g});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto x   = m2.add_parameter("X", {migraphx::shape::float_type, {48}});
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {6, 2, 2, 2}}}), x);
        auto tr  = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {3, 1, 0, 2}}}), rsp);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {48}}}), tr);
        m2.add_return({rsp2});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_axis1_factorized_grid_const)
{
    migraphx::module m1;
    {
        auto data = m1.add_parameter("data", {migraphx::shape::float_type, {3, 8, 5}});
        migraphx::shape si{migraphx::shape::int32_type, {2, 2, 1}};
        std::vector<int32_t> indices = {1, 3, 5, 7};
        auto li                      = m1.add_literal(migraphx::literal{si, indices});
        auto g = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, li);
        m1.add_return({g});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto data = m2.add_parameter("data", {migraphx::shape::float_type, {3, 8, 5}});
        auto rsp1 = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", std::vector<int64_t>{3, 4, 2, 5}}}), data);
        auto rsp2 = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", std::vector<int64_t>{12, 10}}}), rsp1);
        auto slc  = m2.add_instruction(migraphx::make_op("slice",
                                                         {{"axes", std::vector<int64_t>{1}},
                                                          {"starts", std::vector<int64_t>{5}},
                                                          {"ends", std::vector<int64_t>{10}}}),
                                      rsp2);
        auto rsp3 = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", std::vector<int64_t>{3, 2, 2, 1, 5}}}), slc);
        m2.add_return({rsp3});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_axis1_factorized_grid_multi_const)
{
    migraphx::module m1;
    {
        auto data = m1.add_parameter("data", {migraphx::shape::float_type, {2, 27, 4}});
        migraphx::shape si{migraphx::shape::int32_type, {3, 1}};
        std::vector<int32_t> indices = {5, 14, 23};
        auto li                      = m1.add_literal(migraphx::literal{si, indices});
        auto g = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, li);
        m1.add_return({g});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto data = m2.add_parameter("data", {migraphx::shape::float_type, {2, 27, 4}});
        auto rsp1 = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", std::vector<int64_t>{2, 3, 9, 4}}}), data);
        auto rsp2 = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", std::vector<int64_t>{6, 36}}}), rsp1);
        auto slc  = m2.add_instruction(migraphx::make_op("slice",
                                                         {{"axes", std::vector<int64_t>{1}},
                                                          {"starts", std::vector<int64_t>{20}},
                                                          {"ends", std::vector<int64_t>{24}}}),
                                      rsp2);
        auto rsp3 = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", std::vector<int64_t>{2, 3, 1, 4}}}), slc);
        m2.add_return({rsp3});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_scalar_index)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {3, 4}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type};
        auto indices = m1.add_literal(migraphx::literal{si, {2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s     = migraphx::shape{migraphx::shape::float_type, {3, 4}};
        auto data  = m2.add_parameter("data", s);
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), data);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), slice);
        m2.add_return({squeeze});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_scalar_index_axis2)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {8, 32, 19}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type};
        auto indices = m1.add_literal(migraphx::literal{si, {0}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 2}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {8, 32, 19}};
        auto data = m2.add_parameter("data", s);
        auto reshape1 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {256, 19}}}), data);
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), reshape1);
        auto reshape2 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8, 32, 1}}}), slice);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {2}}}), reshape2);
        m2.add_return({squeeze});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_scalar_index_single_dim)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {4}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type};
        auto indices = m1.add_literal(migraphx::literal{si, {2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s         = migraphx::shape{migraphx::shape::float_type, {4}};
        auto data      = m2.add_parameter("data", s);
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), data);
        auto slice     = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), unsqueeze);
        auto reshape = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1}}}), slice);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), reshape);
        m2.add_return({squeeze});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_constant_negative_index)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {3, 4}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {1}};
        auto indices = m1.add_literal(migraphx::literal{si, {-1}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s     = migraphx::shape{migraphx::shape::float_type, {3, 4}};
        auto data  = m2.add_parameter("data", s);
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), data);
        m2.add_return({slice});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_non_constant_indices)
{
    // Should not be transformed
    migraphx::module m1;
    {
        auto s       = migraphx::shape{migraphx::shape::float_type, {3, 4}};
        auto si      = migraphx::shape{migraphx::shape::int32_type, {2}};
        auto data    = m1.add_parameter("data", s);
        auto indices = m1.add_parameter("indices", si);
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        m1.add_return({gather});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(gather_axis_1)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {2, 5, 3}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {2}};
        auto indices = m1.add_literal(migraphx::literal{si, {0, 1}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        m1.add_return({gather});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {2, 5, 3}};
        auto data = m2.add_parameter("data", s);
        auto rsp1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 15}}}), data);
        auto slc  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {6}}}), rsp1);
        auto rsp2 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 3}}}), slc);
        m2.add_return({rsp2});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_onnx_axis_one_ex)
{
    migraphx::module m1;
    {
        auto s    = migraphx::shape{migraphx::shape::float_type, {3, 3}};
        auto data = m1.add_parameter("data", s);
        migraphx::shape si{migraphx::shape::int32_type, {2, 1}};
        auto indices = m1.add_literal(migraphx::literal{si, {0, 2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        m1.add_return({gather});
    }
    migraphx::module m2 = m1;
    run_pass(m1);

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_cont)
{
    auto create_module = [] {
        migraphx::module m;
        migraphx::shape sx{migraphx::shape::float_type, {1, 4, 1}};
        migraphx::shape sy{migraphx::shape::float_type, {2, 2, 2, 6}};

        auto inx = m.add_parameter("x", sx);
        auto iny = m.add_parameter("y", sy);
        auto mb_inx =
            m.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 6}}}), inx);
        auto std_inx = m.add_instruction(migraphx::make_op("contiguous"), mb_inx);
        auto rsp =
            m.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 6}}}), std_inx);
        auto r = m.add_instruction(migraphx::make_op("add"), rsp, iny);
        m.add_return({r});

        return m;
    };

    auto m1 = create_module();
    run_pass(m1);

    auto create_opt_module = [] {
        migraphx::module m;
        migraphx::shape sx{migraphx::shape::float_type, {1, 4, 1}};
        migraphx::shape sy{migraphx::shape::float_type, {2, 2, 2, 6}};

        auto inx = m.add_parameter("x", sx);
        auto iny = m.add_parameter("y", sy);
        auto rsp = m.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 2, 1}}}), inx);
        auto mb_inx = m.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 2, 6}}}), rsp);
        auto r = m.add_instruction(migraphx::make_op("add"), mb_inx, iny);
        m.add_return({r});

        return m;
    };
    auto m2 = create_opt_module();

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_input_non_std)
{
    migraphx::shape sx{migraphx::shape::float_type, {1, 4, 1}};
    migraphx::shape sy{migraphx::shape::float_type, {2, 6, 2, 2}};
    migraphx::module m1;
    {
        auto inx = m1.add_parameter("x", sx);
        auto iny = m1.add_parameter("y", sy);
        auto mb_inx =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 6}}}), inx);
        auto std_inx = m1.add_instruction(migraphx::make_op("contiguous"), mb_inx);
        auto rsp =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 6}}}), std_inx);
        auto ty = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), iny);
        auto r = m1.add_instruction(migraphx::make_op("add"), rsp, ty);
        m1.add_return({r});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto inx = m2.add_parameter("x", sx);
        auto iny = m2.add_parameter("y", sy);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 2, 1}}}), inx);
        auto mb_inx = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 2, 6}}}), rsp);
        auto ty = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), iny);
        auto r = m2.add_instruction(migraphx::make_op("add"), mb_inx, ty);
        m2.add_return({r});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(reshape_cont_nonpw)
{
    migraphx::module m1;
    {
        migraphx::shape sx{migraphx::shape::float_type, {1, 4, 1}};
        migraphx::shape sy{migraphx::shape::float_type, {2, 2, 2, 6}};

        auto inx = m1.add_parameter("x", sx);
        auto iny = m1.add_parameter("y", sy);
        auto mb_inx =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 4, 6}}}), inx);
        auto std_inx = m1.add_instruction(migraphx::make_op("contiguous"), mb_inx);
        auto rsp =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 6}}}), std_inx);
        auto r = m1.add_instruction(migraphx::make_op("convolution"), rsp, iny);
        m1.add_return({r});
    }

    run_pass(m1);

    migraphx::module m2;
    {
        migraphx::shape sx{migraphx::shape::float_type, {1, 4, 1}};
        migraphx::shape sy{migraphx::shape::float_type, {2, 2, 2, 6}};

        auto inx = m2.add_parameter("x", sx);
        auto iny = m2.add_parameter("y", sy);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 2, 2, 1}}}), inx);
        auto mb_inx = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 2, 2, 6}}}), rsp);
        auto r = m2.add_instruction(migraphx::make_op("convolution"), mb_inx, iny);
        m2.add_return({r});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(reshape_unary_transpose)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 8, 5, 5}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto reshape_ins =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), x);
        auto relu      = m1.add_instruction(migraphx::make_op("relu"), reshape_ins);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 4, 1, 5, 2}}}), relu);
        m1.add_instruction(pass_op{}, transpose);
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", s);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), x);
        auto reshape_ins =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), relu);
        auto transpose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 4, 1, 5, 2}}}), reshape_ins);
        m2.add_instruction(pass_op{}, transpose);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(reshape_unary_last)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 8, 5, 5}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto reshape_ins =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), x);
        m1.add_instruction(migraphx::make_op("relu"), reshape_ins);
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(pointwise_reshape_unary_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 8, 5, 5}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 2, 2, 2, 5, 5}};
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s1);
        auto y   = m1.add_parameter("y", s1);
        auto z   = m1.add_parameter("z", s2);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto reshape_ins =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), mul);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), reshape_ins);
        auto pw   = m1.add_instruction(migraphx::make_op("add"), z, relu);
        m1.add_instruction(pass_op{}, pw);
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s1);
        auto z = m2.add_parameter("z", s2);
        auto reshape_x =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), x);
        auto reshape_y =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), y);
        auto mul  = m2.add_instruction(migraphx::make_op("mul"), reshape_x, reshape_y);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), mul);
        auto pw   = m2.add_instruction(migraphx::make_op("add"), z, relu);
        m2.add_instruction(pass_op{}, pw);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(pointwise_reshape_unary_pointwise_multi_use)
{
    migraphx::shape s1{migraphx::shape::half_type, {2, 32, 10, 64, 64}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 32, 40960}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s1);
        auto y = m1.add_parameter("y", s1);
        auto z = m1.add_parameter("z", s2);

        auto add = m1.add_instruction(migraphx::make_op("add"), x, y);
        auto reshape1 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 32, 40960}}}), add);
        auto convert2 = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), reshape1);
        auto div  = m1.add_instruction(migraphx::make_op("div"), convert2, z);
        auto sqrt = m1.add_instruction(migraphx::make_op("sqrt"), add);
        auto reshape2 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 32, 40960}}}), sqrt);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        auto reshape3 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 32, 40960}}}), relu);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), reshape2, reshape3);
        m1.add_return({div, mul});
    }

    auto output_shapes = m1.get_output_shapes();
    run_pass(m1);

    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s1);
        auto z = m2.add_parameter("z", s2);

        auto add      = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto convert2 = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), add);
        auto zreshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 32, 10, 64, 64}}}), z);
        auto div = m2.add_instruction(migraphx::make_op("div"), convert2, zreshape);
        auto reshape2 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 32, 40960}}}), div);
        auto sqrt = m2.add_instruction(migraphx::make_op("sqrt"), add);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
        auto mul  = m2.add_instruction(migraphx::make_op("mul"), sqrt, relu);
        auto reshape3 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 32, 40960}}}), mul);
        m2.add_return({reshape2, reshape3});
    }

    EXPECT(m1.get_output_shapes() == output_shapes);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(literal_reshape_unary_transpose_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 8, 5, 5}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 2, 5, 2, 5, 2}};
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s2);
        auto one = m1.add_literal(migraphx::generate_literal(s1));
        auto reshape_ins =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), one);
        auto relu      = m1.add_instruction(migraphx::make_op("relu"), reshape_ins);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 4, 1, 5, 2}}}), relu);
        auto pw = m1.add_instruction(migraphx::make_op("add"), x, transpose);
        m1.add_instruction(pass_op{}, pw);
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", s2);
        auto one = m2.add_literal(migraphx::generate_literal(s1));
        auto reshape_ins =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), one);
        auto transpose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 4, 1, 5, 2}}}), reshape_ins);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), transpose);
        auto pw   = m2.add_instruction(migraphx::make_op("add"), x, relu);
        m2.add_instruction(pass_op{}, pw);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(reshape_unary_transpose_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 8, 5, 5}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 2, 5, 2, 5, 2}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s1);
        auto y = m1.add_parameter("y", s2);
        auto reshape_ins =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), x);
        auto relu      = m1.add_instruction(migraphx::make_op("relu"), reshape_ins);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 4, 1, 5, 2}}}), relu);
        auto add = m1.add_instruction(migraphx::make_op("add"), transpose, y);
        m1.add_instruction(pass_op{}, add);
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s2);
        auto reshape_ins =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), x);
        auto transpose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 4, 1, 5, 2}}}), reshape_ins);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), transpose);
        auto add  = m2.add_instruction(migraphx::make_op("add"), relu, y);
        m2.add_instruction(pass_op{}, add);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(pointwise_reshape_unary)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 8, 5, 5}};
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s);
        auto y   = m1.add_parameter("y", s);
        auto add = m1.add_instruction(migraphx::make_op("add"), x, y);
        auto reshape_ins =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), add);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), reshape_ins);
        m1.add_instruction(pass_op{}, relu);
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x    = m2.add_parameter("x", s);
        auto y    = m2.add_parameter("y", s);
        auto add  = m2.add_instruction(migraphx::make_op("add"), x, y);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
        auto reshape_ins =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2, 2, 2, 5, 5}}}), relu);
        m2.add_instruction(pass_op{}, reshape_ins);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(pointwise_reshape_unary_reduce)
{
    // The unary between the pointwise and the reduce moves up to the
    // pointwise, so the reduce is rewritten in the pointwise's dimensions
    migraphx::shape s{migraphx::shape::half_type, {2, 4, 8}};
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s);
        auto y   = m1.add_parameter("y", s);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto reshape_ins =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 32}}}), mul);
        auto convert = m1.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}),
            reshape_ins);
        auto rsum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), convert);
        m1.add_return({rsum});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x       = m2.add_parameter("x", s);
        auto y       = m2.add_parameter("y", s);
        auto mul     = m2.add_instruction(migraphx::make_op("mul"), x, y);
        auto convert = m2.add_instruction(
            migraphx::make_op("convert", {{"target_type", migraphx::shape::float_type}}), mul);
        auto rsum =
            m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1, 2}}}), convert);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), rsum);
        m2.add_return({squeeze});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(pointwise_module_reshape_unary)
{
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 8}};
    migraphx::program p1;
    {
        auto* mm  = p1.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto sq   = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), rsum);
        auto relu = add_pointwise(p1, "main:pointwise0", {sq}, single_pointwise("relu"));
        mm->add_return({relu});
    }
    run_pass(*p1.get_main_module());
    migraphx::program p2;
    {
        auto* mm  = p2.get_main_module();
        auto x    = mm->add_parameter("x", s);
        auto rsum = mm->add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto relu = add_pointwise(p2, "main:pointwise0", {rsum}, single_pointwise("relu"));
        auto sq   = mm->add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), relu);
        mm->add_return({sq});
    }
    EXPECT(p1.sort() == p2.sort());
}

TEST_CASE(pointwise_reshape_layout_convolution)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 32, 10, 64, 64}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {640, 320, 1, 1}};
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", s1);
        auto y   = m1.add_parameter("y", s1);
        auto w   = m1.add_parameter("w", s2);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto reshape_ins =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 320, 64, 64}}}), mul);
        auto layout = m1.add_instruction(
            migraphx::make_op("layout", {{"permutation", {0, 2, 3, 1}}}), reshape_ins);
        auto conv = m1.add_instruction(migraphx::make_op("convolution"), layout, w);
        m1.add_instruction(pass_op{}, conv);
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s1);
        auto y      = m2.add_parameter("y", s1);
        auto w      = m2.add_parameter("w", s2);
        auto mul    = m2.add_instruction(migraphx::make_op("mul"), x, y);
        auto layout = m2.add_instruction(
            migraphx::make_op("layout", {{"permutation", {0, 3, 4, 1, 2}}}), mul);
        auto reshape_ins =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 320, 64, 64}}}), layout);
        auto conv = m2.add_instruction(migraphx::make_op("convolution"), reshape_ins, w);
        m2.add_instruction(pass_op{}, conv);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(pointwise_transpose_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 64, 4, 4}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 4, 4, 64}};
    migraphx::module m1;
    {
        auto x         = m1.add_parameter("x", s1);
        auto y         = m1.add_parameter("y", s1);
        auto z         = m1.add_parameter("z", s2);
        auto mul       = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), mul);
        auto add  = m1.add_instruction(migraphx::make_op("add"), transpose, z);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s1);
        auto z = m2.add_parameter("z", s2);
        auto transposex =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), x);
        auto transposey =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), y);
        auto mul  = m2.add_instruction(migraphx::make_op("mul"), transposex, transposey);
        auto add  = m2.add_instruction(migraphx::make_op("add"), mul, z);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(pointwise_squeeze_1x1_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 1}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s1);
        auto y       = m1.add_parameter("y", s1);
        auto z       = m1.add_parameter("z", s2);
        auto mul     = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), mul);
        auto add     = m1.add_instruction(migraphx::make_op("add"), squeeze, z);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x          = m2.add_parameter("x", s1);
        auto y          = m2.add_parameter("y", s1);
        auto z          = m2.add_parameter("z", s2);
        auto unsqueezez = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), z);
        auto mul        = m2.add_instruction(migraphx::make_op("mul"), x, y);
        auto add        = m2.add_instruction(migraphx::make_op("add"), mul, unsqueezez);
        auto relu       = m2.add_instruction(migraphx::make_op("relu"), add);
        auto squeeze    = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), relu);
        m2.add_return({squeeze});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(scalar_pointwise_unsqueeze_1x1_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1}};
    auto s3 = migraphx::shape{migraphx::shape::float_type, {1, 1}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s1);
        auto y       = m1.add_parameter("y", s2);
        auto z       = m1.add_parameter("z", s3);
        auto mul     = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto squeeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), mul);
        auto add     = m1.add_instruction(migraphx::make_op("add"), squeeze, z);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s2);
        auto z = m2.add_parameter("z", s3);
        auto broadcastx =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 1}}}), x);
        auto unsqueezey = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), y);
        auto mul        = m2.add_instruction(migraphx::make_op("mul"), broadcastx, unsqueezey);
        auto add        = m2.add_instruction(migraphx::make_op("add"), mul, z);
        auto relu       = m2.add_instruction(migraphx::make_op("relu"), add);
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(pointwise_transpose_pointwise_used_twice1)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 64, 4, 4}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 4, 4, 64}};
    migraphx::module m1;
    {
        auto x         = m1.add_parameter("x", s1);
        auto y         = m1.add_parameter("y", s1);
        auto z         = m1.add_parameter("z", s2);
        auto mul       = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), mul);
        auto add  = m1.add_instruction(migraphx::make_op("add"), transpose, z);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu, mul});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s1);
        auto z = m2.add_parameter("z", s2);
        auto transposex =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), x);
        auto transposey =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), y);
        auto mul          = m2.add_instruction(migraphx::make_op("mul"), transposex, transposey);
        auto transposemul = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), mul);
        auto add  = m2.add_instruction(migraphx::make_op("add"), mul, z);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
        m2.add_return({relu, transposemul});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(pointwise_transpose_pointwise_used_twice2)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 64, 4, 4}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 4, 4, 64}};
    migraphx::module m1;
    {
        auto x         = m1.add_parameter("x", s1);
        auto y         = m1.add_parameter("y", s1);
        auto z         = m1.add_parameter("z", s2);
        auto mul       = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), mul);
        auto add1 = m1.add_instruction(migraphx::make_op("add"), transpose, z);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add1);
        auto add2 = m1.add_instruction(migraphx::make_op("add"), x, mul);
        m1.add_return({relu, add2});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(pointwise_squeeze_scalar_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1}, {0}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s1);
        auto y       = m1.add_parameter("y", s1);
        auto z       = m1.add_parameter("z", s2);
        auto mul     = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), mul);
        auto add     = m1.add_instruction(migraphx::make_op("add"), squeeze, z);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    // TODO: Enable a rewrite for this case. For now just check that we dont crash
    // {
    //     auto x        = m2.add_parameter("x", s1);
    //     auto y        = m2.add_parameter("y", s1);
    //     auto z        = m2.add_parameter("z", s2);
    //     auto squeezex = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), x);
    //     auto squeezey = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), y);
    //     auto mul      = m2.add_instruction(migraphx::make_op("mul"), squeezex, squeezey);
    //     auto add      = m2.add_instruction(migraphx::make_op("add"), mul, z);
    //     auto relu     = m2.add_instruction(migraphx::make_op("relu"), add);
    //     m2.add_return({relu});
    // }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(pointwise_unsqueeze_broadcast_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {64, 1, 1}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {64, 3, 7, 7}};
    migraphx::module m1;
    {
        auto x         = m1.add_parameter("x", s1);
        auto y         = m1.add_parameter("y", s1);
        auto z         = m1.add_parameter("z", s2);
        auto mul       = m1.add_instruction(migraphx::make_op("mul"), x, y);
        auto unsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), mul);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {64, 3, 7, 7}}}), unsqueeze);
        auto add  = m1.add_instruction(migraphx::make_op("add"), broadcast, z);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(split_pointwise_reshape_transpose_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 77, 1536}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1, 77, 768}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s1);
        auto y      = m1.add_parameter("y", s2);
        auto z      = m1.add_parameter("z", s2);
        auto split1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {768}}}), x);
        auto split2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {768}}, {"ends", {1536}}}), x);
        auto add1 = m1.add_instruction(migraphx::make_op("add"), split1, y);
        auto reshape1 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 77, 12, 64}}}), add1);
        auto transpose1 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), reshape1);
        auto scale1  = m1.add_literal(0.5f);
        auto scaleb1 = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 77, 64}}}), scale1);
        auto mul1 = m1.add_instruction(migraphx::make_op("mul"), transpose1, scaleb1);

        auto add2 = m1.add_instruction(migraphx::make_op("add"), split2, z);
        auto reshape2 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 77, 12, 64}}}), add2);
        auto transpose2 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), reshape2);
        auto scale2  = m1.add_literal(0.6f);
        auto scaleb2 = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 64, 77}}}), scale2);
        auto mul2 = m1.add_instruction(migraphx::make_op("mul"), transpose2, scaleb2);

        auto dot = m1.add_instruction(migraphx::make_op("dot"), mul1, mul2);
        m1.add_return({dot});
    }
    // For now we dont rewrite since it prevents horizontal fusion
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_unsqueeze_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 32, 40960}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 32, 1, 1, 1}};
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", s1);
        auto y          = m1.add_parameter("y", s2);
        auto reduce_sum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), x);
        auto unsqueeze =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3, 4}}}), reduce_sum);
        auto add  = m1.add_instruction(migraphx::make_op("add"), unsqueeze, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    // TODO:  Enable a rewrite for this case. For now just check that we dont crash
    migraphx::module m2 = m1;
    // {
    //     auto x          = m2.add_parameter("x", s1);
    //     auto y          = m2.add_parameter("y", s2);
    //     auto unsqueeze =
    //         m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3, 4}}}), x);
    //     auto reduce_sum = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3,
    //     4}}}), unsqueeze); auto add  = m2.add_instruction(migraphx::make_op("add"), reduce_sum,
    //     y); auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
    //     m2.add_return({relu});
    // }
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_squeeze_pointwise1)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 8, 1024, 1280}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1, 1024, 1280}};
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", s1);
        auto y          = m1.add_parameter("y", s2);
        auto reduce_sum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto squeeze =
            m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), reduce_sum);
        auto add  = m1.add_instruction(migraphx::make_op("add"), squeeze, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x          = m2.add_parameter("x", s1);
        auto y          = m2.add_parameter("y", s2);
        auto reduce_sum = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto unsqueeze  = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), y);
        auto add        = m2.add_instruction(migraphx::make_op("add"), reduce_sum, unsqueeze);
        auto relu       = m2.add_instruction(migraphx::make_op("relu"), add);
        auto squeeze    = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), relu);
        m2.add_return({squeeze});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_squeeze_pointwise2)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 1024, 1024, 1280}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1, 1024, 1280}};
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", s1);
        auto y          = m1.add_parameter("y", s2);
        auto reduce_sum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto squeeze =
            m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), reduce_sum);
        auto add  = m1.add_instruction(migraphx::make_op("add"), squeeze, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x          = m2.add_parameter("x", s1);
        auto y          = m2.add_parameter("y", s2);
        auto reduce_sum = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto unsqueeze  = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), y);
        auto add        = m2.add_instruction(migraphx::make_op("add"), reduce_sum, unsqueeze);
        auto relu       = m2.add_instruction(migraphx::make_op("relu"), add);
        auto squeeze    = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), relu);
        m2.add_return({squeeze});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_squeeze_pointwise3)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 32, 10, 64, 64}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 32, 1}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s1);
        auto y = m1.add_parameter("y", s2);
        auto reduce_sum =
            m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4}}}), x);
        auto squeeze =
            m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {2, 3}}}), reduce_sum);
        auto add  = m1.add_instruction(migraphx::make_op("add"), squeeze, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s2);
        auto reduce_sum =
            m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4}}}), x);
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3, 4}}}), y);
        auto add       = m2.add_instruction(migraphx::make_op("add"), reduce_sum, unsqueeze);
        auto relu      = m2.add_instruction(migraphx::make_op("relu"), add);
        auto squeeze   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {2, 3}}}), relu);
        m2.add_return({squeeze});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_squeeze_pointwise4)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 3}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1}};
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", s1);
        auto y          = m1.add_parameter("y", s2);
        auto reduce_sum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto squeeze =
            m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), reduce_sum);
        auto add  = m1.add_instruction(migraphx::make_op("add"), squeeze, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x          = m2.add_parameter("x", s1);
        auto y          = m2.add_parameter("y", s2);
        auto reduce_sum = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto unsqueeze  = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), y);
        auto add        = m2.add_instruction(migraphx::make_op("add"), reduce_sum, unsqueeze);
        auto relu       = m2.add_instruction(migraphx::make_op("relu"), add);
        auto squeeze    = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), relu);
        m2.add_return({squeeze});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_squeeze_pointwise5)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 3}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1}, {0}};
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", s1);
        auto y          = m1.add_parameter("y", s2);
        auto reduce_sum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto squeeze =
            m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), reduce_sum);
        auto add  = m1.add_instruction(migraphx::make_op("add"), squeeze, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x          = m2.add_parameter("x", s1);
        auto y          = m2.add_parameter("y", s2);
        auto reduce_sum = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto unsqueeze =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 1}}}), y);
        auto add     = m2.add_instruction(migraphx::make_op("add"), reduce_sum, unsqueeze);
        auto relu    = m2.add_instruction(migraphx::make_op("relu"), add);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), relu);
        m2.add_return({squeeze});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_squeeze_broadcast_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 32, 10, 64, 64}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 32, 40960}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s1);
        auto y = m1.add_parameter("y", s2);
        auto reduce_sum =
            m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4}}}), x);
        auto squeeze =
            m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {3, 4}}}), reduce_sum);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), squeeze);
        auto add  = m1.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s2);
        auto reduce_sum =
            m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4}}}), x);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), reduce_sum);
        auto reshape1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", s1.lens()}}), y);
        auto add      = m2.add_instruction(migraphx::make_op("add"), broadcast, reshape1);
        auto relu     = m2.add_instruction(migraphx::make_op("relu"), add);
        auto reshape2 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), relu);
        m2.add_return({reshape2});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_broadcast_reshape_pointwise1)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {64, 4}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {8, 8, 2, 2}};
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", s1);
        auto y          = m1.add_parameter("y", s2);
        auto reduce_sum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), x);
        auto broadcast  = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), reduce_sum);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), broadcast);
        auto add  = m1.add_instruction(migraphx::make_op("add"), reshape, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x        = m2.add_parameter("x", s1);
        auto y        = m2.add_parameter("y", s2);
        auto reshapex = m2.add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), x);
        auto reduce_sum =
            m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3}}}), reshapex);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), reduce_sum);
        auto add  = m2.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_broadcast_reshape_pointwise2)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 32, 40960}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {2, 320, 64, 64}};
    auto s3 = migraphx::shape{migraphx::shape::float_type, {2, 32, 10, 64, 64}};
    migraphx::module m1;
    {
        auto x          = m1.add_parameter("x", s1);
        auto y          = m1.add_parameter("y", s2);
        auto reduce_sum = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), x);
        auto broadcast  = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s1.lens()}}), reduce_sum);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), broadcast);
        auto add  = m1.add_instruction(migraphx::make_op("add"), reshape, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x        = m2.add_parameter("x", s1);
        auto y        = m2.add_parameter("y", s2);
        auto reshapex = m2.add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), x);
        auto reduce_sum =
            m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4}}}), reshapex);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s3.lens()}}), reduce_sum);
        auto reshape1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", s3.lens()}}), y);
        auto add      = m2.add_instruction(migraphx::make_op("add"), broadcast, reshape1);
        auto relu     = m2.add_instruction(migraphx::make_op("relu"), add);
        auto reshape2 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), relu);
        m2.add_return({reshape2});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_transpose_broadcast_pointwise_diff_size)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 128, 128, 3}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1, 3, 256, 256}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s1);
        auto y = m1.add_parameter("y", s2);
        auto reduce_sum =
            m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1, 2}}}), x);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), reduce_sum);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), transpose);
        auto add  = m1.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s2);
        auto transpose =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), x);
        auto reduce_sum =
            m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3}}}), transpose);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), reduce_sum);
        auto add  = m2.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_unsqueeze_broadcast_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 3, 512, 512}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1, 3, 256, 2, 256, 2}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s1);
        auto y = m1.add_parameter("y", s2);
        auto reduce_sum =
            m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3}}}), x);
        auto unsqueeze =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3, 5}}}), reduce_sum);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), unsqueeze);
        auto add  = m1.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x        = m2.add_parameter("x", s1);
        auto y        = m2.add_parameter("y", s2);
        auto xreshape = m2.add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), x);
        auto reduce_sum =
            m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4, 5}}}), xreshape);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), reduce_sum);
        auto add  = m2.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_unsqueeze_broadcast_transpose_pointwise1)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 512, 512, 3}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1, 3, 256, 2, 256, 2}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s1);
        auto y = m1.add_parameter("y", s2);
        auto reduce_sum =
            m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1, 2}}}), x);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), reduce_sum);
        auto unsqueeze =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3, 5}}}), transpose);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), unsqueeze);
        auto add  = m1.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s2);
        auto xreshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 256, 2, 256, 2, 3}}}), x);
        auto xtranspose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 5, 1, 2, 3, 4}}}), xreshape);
        auto reduce_sum = m2.add_instruction(
            migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4, 5}}}), xtranspose);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), reduce_sum);
        auto add  = m2.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
        m2.add_return({relu});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reduce_unsqueeze_broadcast_transpose_pointwise2)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 512, 512, 3}};
    auto s2 = migraphx::shape{migraphx::shape::float_type, {1, 3, 256, 2, 256, 2}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s1);
        auto y = m1.add_parameter("y", s2);
        auto reduce_sum =
            m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1, 2}}}), x);
        auto transpose1 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), reduce_sum);
        auto unsqueeze =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3, 5}}}), transpose1);
        auto broadcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), unsqueeze);
        auto add  = m1.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m1.add_instruction(migraphx::make_op("relu"), add);
        auto transpose2 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 3, 1, 2}}}), x);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", s2.lens()}}), transpose2);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), relu, reshape);
        m1.add_return({mul});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s1);
        auto y = m2.add_parameter("y", s2);
        auto xreshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 256, 2, 256, 2, 3}}}), x);
        auto xtranspose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 5, 1, 2, 3, 4}}}), xreshape);
        auto reduce_sum = m2.add_instruction(
            migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4, 5}}}), xtranspose);
        auto broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}), reduce_sum);
        auto add  = m2.add_instruction(migraphx::make_op("add"), broadcast, y);
        auto relu = m2.add_instruction(migraphx::make_op("relu"), add);
        auto mul  = m2.add_instruction(migraphx::make_op("mul"), relu, xtranspose);
        m2.add_return({mul});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(transpose_contiguous_reshape_binary_packed)
{
    migraphx::module m1;
    {
        auto x  = m1.add_parameter("x", {migraphx::shape::float_type, {2, 128, 28, 28}});
        auto w1 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
        auto conv1 = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {0, 0}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w1); // (2, 256, 28, 28)
        auto w2 = m1.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {512, 256, 1, 1}}));
        auto conv2 = m1.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {0, 0}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            conv1,
            w2); // (2, 512, 14, 14)

        auto conv2_rsp1 = m1.add_instruction(
            migraphx::make_op("reshape", {{"dims", {2, 2, 2, 128, 14, 14}}}), conv2);
        auto conv2_trans = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 4, 1, 5, 2}}}), conv2_rsp1);
        auto conv2_cont = m1.add_instruction(migraphx::make_op("contiguous"), conv2_trans);
        auto conv2_rsp2 = m1.add_instruction(
            migraphx::make_op("reshape", {{"dims", {2, 128, 28, 28}}}), conv2_cont);
        auto add_ins = m1.add_instruction(migraphx::make_op("add"), conv2_rsp2, x);
        m1.add_instruction(pass_op{}, add_ins);
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x  = m2.add_parameter("x", {migraphx::shape::float_type, {2, 128, 28, 28}});
        auto w1 = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {256, 128, 1, 1}}));
        auto conv1 = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {0, 0}}, {"stride", {1, 1}}, {"dilation", {1, 1}}}),
            x,
            w1); // (2, 256, 28, 28)
        auto w2 = m2.add_literal(
            migraphx::generate_literal({migraphx::shape::float_type, {512, 256, 1, 1}}));
        auto conv2 = m2.add_instruction(
            migraphx::make_op("convolution",
                              {{"padding", {0, 0}}, {"stride", {2, 2}}, {"dilation", {1, 1}}}),
            conv1,
            w2); // (2, 512, 14, 14)

        auto conv2_rsp = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", {2, 2, 2, 128, 14, 14}}}), conv2);
        auto conv2_trans = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 4, 1, 5, 2}}}), conv2_rsp);
        auto x_rsp =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 128, 14, 2, 14, 2}}}), x);
        auto add_ins = m2.add_instruction(migraphx::make_op("add"), conv2_trans, x_rsp);
        auto add_rsp =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 128, 28, 28}}}), add_ins);
        m2.add_instruction(pass_op{}, add_rsp);
    }
    EXPECT(m1 == m2);
}

TEST_CASE(transpose_contiguous_reshape_binary_broadcast)
{
    migraphx::module m1;
    {
        migraphx::shape sx{migraphx::shape::float_type, {4}};
        migraphx::shape sy{migraphx::shape::float_type, {2, 6, 2, 2}};

        auto x       = m1.add_parameter("x", sx);
        auto y       = m1.add_parameter("y", sy);
        auto x_brcst = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 4, 6}}}), x);
        auto y_trans =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), y);
        auto y_rsp =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4, 6}}}), y_trans);
        auto r = m1.add_instruction(migraphx::make_op("add"), y_rsp, x_brcst);
        m1.add_return({r});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        migraphx::shape sx{migraphx::shape::float_type, {4}};
        migraphx::shape sy{migraphx::shape::float_type, {2, 6, 2, 2}};

        auto x = m2.add_parameter("x", sx);
        auto y = m2.add_parameter("y", sy);
        auto y_trans =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), y);
        auto x_rsp   = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 2}}}), x);
        auto x_brcst = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 2, 2, 6}}}), x_rsp);
        auto add_ins = m2.add_instruction(migraphx::make_op("add"), y_trans, x_brcst);
        auto r = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4, 6}}}), add_ins);
        m2.add_return({r});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(transpose_unsqueeze_concat)
{
    migraphx::module m1;
    {
        auto l0 = m1.add_parameter("0", migraphx::shape{migraphx::shape::float_type, {1, 2, 1, 1}});
        auto lt0 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), l0);
        auto l1 = m1.add_parameter("1", migraphx::shape{migraphx::shape::float_type, {1, 2, 1, 1}});
        auto lt1 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), l1);
        auto l2 = m1.add_parameter("2", migraphx::shape{migraphx::shape::float_type, {1, 2, 1, 1}});
        auto lt2 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), l2);
        std::vector<migraphx::instruction_ref> args{lt0, lt1, lt2};
        std::vector<migraphx::instruction_ref> unsqueezed_args;
        int64_t axis = 3;

        std::transform(args.begin(),
                       args.end(),
                       std::back_inserter(unsqueezed_args),
                       [&](migraphx::instruction_ref arg) {
                           return m1.add_instruction(
                               migraphx::make_op("unsqueeze", {{"axes", {axis}}}), arg);
                       });
        auto concat =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", axis}}), unsqueezed_args);
        m1.add_return({concat});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto l0 = m2.add_parameter("0", migraphx::shape{migraphx::shape::float_type, {1, 2, 1, 1}});
        auto l1 = m2.add_parameter("1", migraphx::shape{migraphx::shape::float_type, {1, 2, 1, 1}});
        auto l2 = m2.add_parameter("2", migraphx::shape{migraphx::shape::float_type, {1, 2, 1, 1}});
        std::vector<migraphx::instruction_ref> args{l0, l1, l2};
        std::vector<migraphx::instruction_ref> unsqueezed_args;
        int64_t axis = 1;

        std::transform(args.begin(),
                       args.end(),
                       std::back_inserter(unsqueezed_args),
                       [&](migraphx::instruction_ref arg) {
                           return m2.add_instruction(
                               migraphx::make_op("unsqueeze", {{"axes", {axis}}}), arg);
                       });
        auto concat =
            m2.add_instruction(migraphx::make_op("concat", {{"axis", axis}}), unsqueezed_args);
        auto transpose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 3, 4, 1, 2}}}), concat);
        m2.add_return({transpose});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(transpose_slice)
{
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", {migraphx::shape::float_type, {1, 384, 36, 64}});
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {12}}}), x);
        auto transpose1 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), slice1);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {12}}, {"ends", {24}}}), x);
        auto transpose2 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), slice2);
        auto slice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {24}}, {"ends", {36}}}), x);
        auto transpose3 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), slice3);
        m1.add_return({transpose1, transpose2, transpose3});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {1, 384, 36, 64}});
        auto transpose =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), x);
        auto slice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {12}}}),
            transpose);
        auto slice2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {12}}, {"ends", {24}}}),
            transpose);
        auto slice3 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {24}}, {"ends", {36}}}),
            transpose);
        m2.add_return({slice1, slice2, slice3});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(transpose_slice_unsqueeze)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {4, 1024, 96, 64}});
        auto transpose1 =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), x);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {8}}}),
            transpose1);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {16}}, {"ends", {24}}}),
            transpose1);
        auto slice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {32}}, {"ends", {40}}}),
            transpose1);
        m1.add_return({slice1, slice2, slice3});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {4, 1024, 96, 64}});
        auto unsq =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 1024, 12, 8, 64}}}), x);
        auto transpose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {2, 0, 3, 4, 1}}}), unsq);
        auto slice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), transpose);
        auto sq1    = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), slice1);
        auto slice2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), transpose);
        auto sq2    = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), slice2);
        auto slice3 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {4}}, {"ends", {5}}}), transpose);
        auto sq3 = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), slice3);
        m2.add_return({sq1, sq2, sq3});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(transpose_slice_diff_perm)
{
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", {migraphx::shape::float_type, {1, 384, 36, 64}});
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {12}}}), x);
        auto transpose1 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), slice1);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {12}}, {"ends", {24}}}), x);
        auto transpose2 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), slice2);
        auto slice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {24}}, {"ends", {36}}}), x);
        auto transpose3 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), slice3);
        m1.add_return({transpose1, transpose2, transpose3});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {1, 384, 36, 64}});
        auto transpose =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), x);
        auto slice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {12}}}),
            transpose);
        auto slice2 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {12}}, {"ends", {24}}}),
            transpose);
        auto transpose2 = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), slice2);
        auto slice3 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {24}}, {"ends", {36}}}),
            transpose);
        m2.add_return({slice1, transpose2, slice3});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(transpose_slice_single_transpose)
{
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", {migraphx::shape::float_type, {1, 384, 36, 64}});
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {0}}, {"ends", {12}}}), x);
        auto sqrt1  = m1.add_instruction(migraphx::make_op("sqrt"), slice1);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {12}}, {"ends", {24}}}), x);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), slice2);
        auto slice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {2}}, {"starts", {24}}, {"ends", {36}}}), x);
        auto sqrt3 = m1.add_instruction(migraphx::make_op("sqrt"), slice3);
        m1.add_return({sqrt1, transpose, sqrt3});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(transpose_slice_non_packed_axis)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {2, 384, 36, 64}});
        auto transpose =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), x);
        auto slice = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {12}}}),
            transpose);
        auto sqrt = m1.add_instruction(migraphx::make_op("sqrt"), slice);
        m1.add_return({sqrt});
    }
    auto output_shapes = m1.get_output_shapes();
    run_pass(m1);
    EXPECT(m1.get_output_shapes() == output_shapes);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {2, 384, 36, 64}});
        auto unsqueeze =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 384, 3, 12, 64}}}), x);
        auto transpose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {2, 0, 3, 1, 4}}}), unsqueeze);
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), transpose);
        auto sqrt    = m2.add_instruction(migraphx::make_op("sqrt"), slice);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), sqrt);
        m2.add_return({squeeze});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(transpose_slice_non_packed_multi_axis)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {2, 384, 36, 64}});
        auto transpose =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), x);
        auto slice1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {12}}}),
            transpose);
        auto slice2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {12}}, {"ends", {24}}}),
            transpose);
        auto transpose2 = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 3, 2}}}), slice2);
        auto slice3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {24}}, {"ends", {36}}}),
            transpose);
        m1.add_return({slice1, transpose2, slice3});
    }
    auto output_shapes = m1.get_output_shapes();
    run_pass(m1);
    EXPECT(to_lens(m1.get_output_shapes()) == to_lens(output_shapes));
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {2, 384, 36, 64}});
        auto unsqueeze =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 384, 3, 12, 64}}}), x);
        auto transpose = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {2, 0, 3, 1, 4}}}), unsqueeze);
        auto slice1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), transpose);
        auto squeeze1 = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), slice1);
        auto slice2   = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), transpose);
        auto transpose2 = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 1, 2, 4, 3}}}), slice2);
        auto squeeze2 =
            m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), transpose2);
        auto slice3 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), transpose);
        auto squeeze3 = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), slice3);
        m2.add_return({squeeze1, squeeze2, squeeze3});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_reshape_dot)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 10, 32, 16}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 10, 16, 32}};
    migraphx::module m1;
    {
        auto a     = m1.add_literal(migraphx::generate_literal(as));
        auto b     = m1.add_parameter("input", bs);
        auto a_rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {20, 32, 16}}}), a);
        auto b_rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {20, 16, 32}}}), b);

        auto dot = m1.add_instruction(migraphx::make_op("dot"), a_rsp, b_rsp);
        auto dot_rsp =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 10, 32, 32}}}), dot);
        m1.add_return({dot_rsp});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto a   = m2.add_literal(migraphx::generate_literal(as));
        auto b   = m2.add_parameter("input", bs);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), a, b);
        m2.add_return({dot});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_reshape_dot_gemm_axis)
{
    migraphx::shape as{migraphx::shape::float_type, {2, 10, 512}};
    migraphx::shape bs{migraphx::shape::float_type, {2, 10, 512}};
    migraphx::module m1;
    {
        auto a     = m1.add_literal(migraphx::generate_literal(as));
        auto b     = m1.add_parameter("input", bs);
        auto a_rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {20, 32, 16}}}), a);
        auto b_rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {20, 16, 32}}}), b);

        auto dot = m1.add_instruction(migraphx::make_op("dot"), a_rsp, b_rsp);
        auto dot_rsp =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 10, 1024}}}), dot);
        m1.add_return({dot_rsp});
    };
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_dot)
{
    migraphx::shape s_inp{migraphx::shape::float_type, {2, 8, 8, 32}};
    migraphx::shape s_w{migraphx::shape::float_type, {32, 32}};

    migraphx::module m1;
    {
        auto inp = m1.add_parameter("inp", s_inp);
        auto rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64, 32}}}), inp);
        auto w   = m1.add_literal(migraphx::generate_literal(s_w));
        auto w_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 32}}}), w);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), rsp, w_bc);
        m1.add_return({dot});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto inp  = m2.add_parameter("inp", s_inp);
        auto w    = m2.add_literal(migraphx::generate_literal(s_w));
        auto w_bc = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 32, 32}}}), w);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), inp, w_bc);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64, 32}}}), dot);
        m2.add_return({rsp});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_dot_flipped)
{
    migraphx::shape s_inp{migraphx::shape::float_type, {2, 8, 8, 32}};
    migraphx::shape s_w{migraphx::shape::float_type, {16, 8}};

    migraphx::module m1;
    {
        auto inp = m1.add_parameter("inp", s_inp);
        auto rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {16, 8, 32}}}), inp);
        auto w   = m1.add_literal(migraphx::generate_literal(s_w));
        auto w_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {16, 16, 8}}}), w);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), w_bc, rsp);
        m1.add_return({dot});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto inp  = m2.add_parameter("inp", s_inp);
        auto w    = m2.add_literal(migraphx::generate_literal(s_w));
        auto w_bc = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 16, 8}}}), w);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), w_bc, inp);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {16, 16, 32}}}), dot);
        m2.add_return({rsp});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_dot_dot_axis)
{
    migraphx::shape s_inp{migraphx::shape::float_type, {2, 8, 8, 4}};
    migraphx::shape s_w{migraphx::shape::float_type, {32, 32}};

    migraphx::module m1;
    {
        auto inp = m1.add_parameter("inp", s_inp);
        auto rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 8, 32}}}), inp);
        auto w   = m1.add_literal(migraphx::generate_literal(s_w));
        auto w_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 32}}}), w);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), rsp, w_bc);
        m1.add_return({dot});
    };

    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_dot_flipped_dot_axis)
{
    migraphx::shape s_inp{migraphx::shape::float_type, {2, 8, 8, 32}};
    migraphx::shape s_w{migraphx::shape::float_type, {8, 64}};

    migraphx::module m1;
    {
        auto inp = m1.add_parameter("inp", s_inp);
        auto rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64, 32}}}), inp);
        auto w   = m1.add_literal(migraphx::generate_literal(s_w));
        auto w_bc =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 64}}}), w);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), w_bc, rsp);
        m1.add_return({dot});
    };

    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_dot_broadcast)
{
    migraphx::shape s_inp{migraphx::shape::float_type, {2, 8, 8, 32}};
    migraphx::shape s_w{migraphx::shape::float_type, {32}};

    migraphx::module m1;
    {
        auto inp  = m1.add_parameter("inp", s_inp);
        auto rsp  = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64, 32}}}), inp);
        auto w    = m1.add_literal(migraphx::generate_literal(s_w));
        auto w_bc = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 32, 32}}}), w);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), rsp, w_bc);
        m1.add_return({dot});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto inp  = m2.add_parameter("inp", s_inp);
        auto w    = m2.add_literal(migraphx::generate_literal(s_w));
        auto w_bc = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", {2, 8, 32, 32}}}), w);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), inp, w_bc);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 64, 32}}}), dot);
        m2.add_return({rsp});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(reshape_dot_broadcast_2)
{
    migraphx::shape s_inp{migraphx::shape::float_type, {2, 8, 8, 32}};
    migraphx::shape s_w{migraphx::shape::float_type, {32}};

    migraphx::module m1;
    {
        auto inp  = m1.add_parameter("inp", s_inp);
        auto rsp  = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {128, 32}}}), inp);
        auto w    = m1.add_literal(migraphx::generate_literal(s_w));
        auto w_bc = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {32, 32}}}), w);
        auto dot = m1.add_instruction(migraphx::make_op("dot"), rsp, w_bc);
        m1.add_return({dot});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto inp  = m2.add_parameter("inp", s_inp);
        auto w    = m2.add_literal(migraphx::generate_literal(s_w));
        auto w_bc = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 3}, {"out_lens", {2, 8, 32, 32}}}), w);
        auto dot = m2.add_instruction(migraphx::make_op("dot"), inp, w_bc);
        auto rsp = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {128, 32}}}), dot);
        m2.add_return({rsp});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(mul_transpose)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 32, 64, 64}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 64, 32, 32}};
    migraphx::module m1;
    {
        auto inp   = m1.add_parameter("input", s);
        auto c1    = m1.add_literal(migraphx::generate_literal(s));
        auto mul   = m1.add_instruction(migraphx::make_op("mul"), inp, c1);
        auto trans = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), mul);

        auto c3  = m1.add_literal(migraphx::generate_literal(s2));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), trans, c3);
        m1.add_return({dot});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto inp       = m2.add_parameter("input", s);
        auto inp_trans = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), inp);
        auto c1 = m2.add_literal(migraphx::generate_literal(s));
        auto c1_trans =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), c1);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), inp_trans, c1_trans);
        auto c3  = m2.add_literal(migraphx::generate_literal(s2));
        auto dot = m2.add_instruction(migraphx::make_op("dot"), mul, c3);
        m2.add_return({dot});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(add_transpose)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 32, 64, 64}};
    migraphx::shape s2{migraphx::shape::float_type, {2, 64, 32, 32}};
    migraphx::module m1;
    {
        auto inp   = m1.add_parameter("input", s);
        auto c1    = m1.add_literal(migraphx::generate_literal(s));
        auto mul   = m1.add_instruction(migraphx::make_op("add"), inp, c1);
        auto trans = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), mul);

        auto c3  = m1.add_literal(migraphx::generate_literal(s2));
        auto dot = m1.add_instruction(migraphx::make_op("dot"), trans, c3);
        m1.add_return({dot});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto inp       = m2.add_parameter("input", s);
        auto inp_trans = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), inp);
        auto c1 = m2.add_literal(migraphx::generate_literal(s));
        auto c1_trans =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {0, 2, 3, 1}}}), c1);
        auto mul = m2.add_instruction(migraphx::make_op("add"), inp_trans, c1_trans);
        auto c3  = m2.add_literal(migraphx::generate_literal(s2));
        auto dot = m2.add_instruction(migraphx::make_op("dot"), mul, c3);
        m2.add_return({dot});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_unsqueeze)
{
    migraphx::shape s{migraphx::shape::float_type, {12, 6, 1}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto slice = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), x);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 2}}}), slice);
        auto unsqueeze =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0, 1}}}), squeeze);
        m1.add_return({unsqueeze});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto x         = m2.add_parameter("x", s);
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), x);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {3}}}), unsqueeze);
        auto slice   = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), squeeze);
        m2.add_return({slice});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshape_reshape)
{
    migraphx::shape s{migraphx::shape::float_type, {3, 3, 20}};
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", s);
        auto slice = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), x);
        auto reshape1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {60}}}), slice);
        auto reshape2 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 4, 5}}}), reshape1);
        m1.add_return({reshape2});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", s);
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), x);
        auto reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 3, 4, 5}}}), slice);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), reshape);
        m2.add_return({squeeze});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(flatten)
{
    migraphx::shape s{migraphx::shape::float_type, {4608, 8, 2}};

    migraphx::module m1;
    {
        auto inp  = m1.add_parameter("input", s);
        auto flat = m1.add_instruction(migraphx::make_op("flatten", {{"axis", 1}}), inp);
        m1.add_return({flat});
    };
    run_pass(m1);

    migraphx::module m2;
    {
        auto inp  = m2.add_parameter("input", s);
        auto flat = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4608, 16}}}), inp);
        m2.add_return({flat});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(conv_add_layernorm_conv)
{
    migraphx::module m1;
    {
        auto p_x =
            m1.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {2, 4, 64, 64}});
        auto p_w1 =
            m1.add_parameter("w1", migraphx::shape{migraphx::shape::float_type, {320, 4, 3, 3}});
        auto p_w2 =
            m1.add_parameter("w2", migraphx::shape{migraphx::shape::float_type, {4, 320, 3, 3}});
        auto p_y0 = m1.add_parameter("y0", migraphx::shape{migraphx::shape::float_type, {320}});
        auto p_scale =
            m1.add_parameter("scale", migraphx::shape{migraphx::shape::float_type, {40960}});
        auto p_bias =
            m1.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {40960}});
        auto p_y1  = m1.add_parameter("y1", migraphx::shape{migraphx::shape::float_type, {1}});
        auto p_y2  = m1.add_parameter("y2", migraphx::shape{migraphx::shape::float_type, {1}});
        auto p_y3  = m1.add_parameter("y3", migraphx::shape{migraphx::shape::float_type, {1}});
        auto conv1 = m1.add_instruction(migraphx::make_op("convolution",
                                                          {{"dilation", {1, 1}},
                                                           {"group", 1},
                                                           {"padding", {1, 1, 1, 1}},
                                                           {"padding_mode", 0},
                                                           {"stride", {1, 1}}}),
                                        p_x,
                                        p_w1);
        auto p_y0b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 320, 64, 64}}}), p_y0);
        auto add1 = m1.add_instruction(migraphx::make_op("add"), conv1, p_y0b);
        auto reshape1 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {0, 32, -1}}}), add1);
        auto p_y2b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 40960}}}), p_y2);
        auto div1 = m1.add_instruction(migraphx::make_op("div"), reshape1, p_y2b);
        auto reduce_sum1 =
            m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), div1);
        auto reduce_sum1b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 40960}}}), reduce_sum1);
        auto sub1  = m1.add_instruction(migraphx::make_op("sub"), reshape1, reduce_sum1b);
        auto mul1  = m1.add_instruction(migraphx::make_op("mul"), reshape1, reshape1);
        auto p_y3b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 40960}}}), p_y3);
        auto div2 = m1.add_instruction(migraphx::make_op("div"), mul1, p_y3b);
        auto reduce_sum2 =
            m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), div2);
        auto mul2  = m1.add_instruction(migraphx::make_op("mul"), reduce_sum1, reduce_sum1);
        auto sub2  = m1.add_instruction(migraphx::make_op("sub"), reduce_sum2, mul2);
        auto p_y1b = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 1}}}), p_y1);
        auto add2  = m1.add_instruction(migraphx::make_op("add"), sub2, p_y1b);
        auto sqrt  = m1.add_instruction(migraphx::make_op("sqrt"), add2);
        auto sqrtb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 40960}}}), sqrt);
        auto div3     = m1.add_instruction(migraphx::make_op("div"), sub1, sqrtb);
        auto p_scaleb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 40960}}}), p_scale);
        auto mul3    = m1.add_instruction(migraphx::make_op("mul"), div3, p_scaleb);
        auto p_biasb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 40960}}}), p_bias);
        auto add3 = m1.add_instruction(migraphx::make_op("add"), mul3, p_biasb);
        auto reshape2 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {0, 320, 64, 64}}}), add3);
        auto conv2 = m1.add_instruction(migraphx::make_op("convolution",
                                                          {{"dilation", {1, 1}},
                                                           {"group", 1},
                                                           {"padding", {1, 1, 1, 1}},
                                                           {"padding_mode", 0},
                                                           {"stride", {1, 1}}}),
                                        reshape2,
                                        p_w2);
        m1.add_return({conv2});
    };
    run_pass(m1);
    migraphx::module m2;
    {
        auto p_y3 = m2.add_parameter("y3", migraphx::shape{migraphx::shape::float_type, {1}});
        auto p_y2 = m2.add_parameter("y2", migraphx::shape{migraphx::shape::float_type, {1}});
        auto p_y1 = m2.add_parameter("y1", migraphx::shape{migraphx::shape::float_type, {1}});
        auto p_bias =
            m2.add_parameter("bias", migraphx::shape{migraphx::shape::float_type, {40960}});
        auto p_scale =
            m2.add_parameter("scale", migraphx::shape{migraphx::shape::float_type, {40960}});
        auto p_y0 = m2.add_parameter("y0", migraphx::shape{migraphx::shape::float_type, {320}});
        auto p_w2 =
            m2.add_parameter("w2", migraphx::shape{migraphx::shape::float_type, {4, 320, 3, 3}});
        auto p_w1 =
            m2.add_parameter("w1", migraphx::shape{migraphx::shape::float_type, {320, 4, 3, 3}});
        auto p_x =
            m2.add_parameter("x", migraphx::shape{migraphx::shape::float_type, {2, 4, 64, 64}});
        auto conv1    = m2.add_instruction(migraphx::make_op("convolution",
                                                             {{"dilation", {1, 1}},
                                                              {"group", 1},
                                                              {"padding", {1, 1, 1, 1}},
                                                              {"padding_mode", 0},
                                                              {"stride", {1, 1}}}),
                                        p_x,
                                        p_w1);
        auto reshape1 = m2.add_instruction(
            migraphx::make_op("reshape", {{"dims", {2, 32, 10, 64, 64}}}), conv1);
        auto reshape2 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {32, 10}}}), p_y0);
        auto reshape2b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 32, 10, 64, 64}}}),
            reshape2);
        auto add1           = m2.add_instruction(migraphx::make_op("add"), reshape1, reshape2b);
        auto p_y2b          = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 10, 64, 64}}}), p_y2);
        auto div1 = m2.add_instruction(migraphx::make_op("div"), add1, p_y2b);
        auto reduce_sum1 =
            m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4}}}), div1);
        auto reduce_sum1b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 10, 64, 64}}}), reduce_sum1);
        auto sub1           = m2.add_instruction(migraphx::make_op("sub"), add1, reduce_sum1b);
        auto mul1           = m2.add_instruction(migraphx::make_op("mul"), add1, add1);
        auto p_y3b          = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 10, 64, 64}}}), p_y3);
        auto div2 = m2.add_instruction(migraphx::make_op("div"), mul1, p_y3b);
        auto reduce_sum2 =
            m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2, 3, 4}}}), div2);
        auto mul2 = m2.add_instruction(migraphx::make_op("mul"), reduce_sum1, reduce_sum1);
        auto sub2 = m2.add_instruction(migraphx::make_op("sub"), reduce_sum2, mul2);
        auto p_y1b = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 1, 1, 1}}}), p_y1);
        auto add2  = m2.add_instruction(migraphx::make_op("add"), sub2, p_y1b);
        auto sqrt  = m2.add_instruction(migraphx::make_op("sqrt"), add2);
        auto sqrtb = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {2, 32, 10, 64, 64}}}), sqrt);
        auto div3 = m2.add_instruction(migraphx::make_op("div"), sub1, sqrtb);
        auto reshape6 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {10, 64, 64}}}), p_scale);
        auto reshape6b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", {2, 32, 10, 64, 64}}}),
            reshape6);
        auto mul3 = m2.add_instruction(migraphx::make_op("mul"), div3, reshape6b);
        auto reshape7 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {10, 64, 64}}}), p_bias);
        auto reshape7b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 2}, {"out_lens", {2, 32, 10, 64, 64}}}),
            reshape7);
        auto add3 = m2.add_instruction(migraphx::make_op("add"), mul3, reshape7b);
        auto reshape8 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 320, 64, 64}}}), add3);
        auto conv2 = m2.add_instruction(migraphx::make_op("convolution",
                                                          {{"dilation", {1, 1}},
                                                           {"group", 1},
                                                           {"padding", {1, 1, 1, 1}},
                                                           {"padding_mode", 0},
                                                           {"stride", {1, 1}}}),
                                        reshape8,
                                        p_w2);
        m2.add_return({conv2});
    };

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(argmin_reshape_unsqueeze)
{
    // Test that argmin followed by reshape to add dimension gets simplified to unsqueeze
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 12}};
    auto s2 = migraphx::shape{migraphx::shape::int64_type, {2, 3, 4}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s1);
        auto y      = m1.add_parameter("y", s2);
        auto argmin = m1.add_instruction(migraphx::make_op("argmin", {{"axis", 1}}), x);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 1, 1}}}), argmin);
        auto bc = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                     reshape);
        auto add = m1.add_instruction(migraphx::make_op("add"), bc, y);
        m1.add_return({add});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s1);
        auto y      = m2.add_parameter("y", s2);
        auto argmin = m2.add_instruction(migraphx::make_op("argmin", {{"axis", 1}}), x);
        auto unsqueeze =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), argmin);
        auto bc = m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                     unsqueeze);
        auto add = m2.add_instruction(migraphx::make_op("add"), bc, y);
        m2.add_return({add});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(argmax_reshape_unsqueeze)
{
    // Test that argmax followed by reshape to add dimension gets simplified to unsqueeze
    auto s1 = migraphx::shape{migraphx::shape::float_type, {3, 8}};
    auto s2 = migraphx::shape{migraphx::shape::int64_type, {3, 2, 4}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s1);
        auto y      = m1.add_parameter("y", s2);
        auto argmax = m1.add_instruction(migraphx::make_op("argmax", {{"axis", 1}}), x);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 1, 1}}}), argmax);
        auto bc = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                     reshape);
        auto add = m1.add_instruction(migraphx::make_op("add"), bc, y);
        m1.add_return({add});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s1);
        auto y      = m2.add_parameter("y", s2);
        auto argmax = m2.add_instruction(migraphx::make_op("argmax", {{"axis", 1}}), x);
        auto unsqueeze =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), argmax);
        auto bc = m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                     unsqueeze);
        auto add = m2.add_instruction(migraphx::make_op("add"), bc, y);
        m2.add_return({add});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(argmin_negative_axis_reshape)
{
    // Test that argmin with negative axis followed by reshape works correctly
    auto s1 = migraphx::shape{migraphx::shape::float_type, {2, 3, 4}};
    auto s2 = migraphx::shape{migraphx::shape::int64_type, {2, 3, 2, 2}};
    migraphx::module m1;
    {
        auto x      = m1.add_parameter("x", s1);
        auto y      = m1.add_parameter("y", s2);
        auto argmin = m1.add_instruction(migraphx::make_op("argmin", {{"axis", -1}}), x);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 3, 1, 1}}}), argmin);
        auto bc = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                     reshape);
        auto add = m1.add_instruction(migraphx::make_op("add"), bc, y);
        m1.add_return({add});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x      = m2.add_parameter("x", s1);
        auto y      = m2.add_parameter("y", s2);
        auto argmin = m2.add_instruction(migraphx::make_op("argmin", {{"axis", -1}}), x);
        auto unsqueeze =
            m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), argmin);
        auto bc = m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", s2.lens()}}),
                                     unsqueeze);
        auto add = m2.add_instruction(migraphx::make_op("add"), bc, y);
        m2.add_return({add});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(argmin_squeeze_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 8, 1024, 1280}};
    auto s2 = migraphx::shape{migraphx::shape::int64_type, {1, 1024, 1280}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s1);
        auto y       = m1.add_parameter("y", s2);
        auto argmin  = m1.add_instruction(migraphx::make_op("argmin", {{"axis", 1}}), x);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), argmin);
        auto add     = m1.add_instruction(migraphx::make_op("add"), squeeze, y);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.get_output_shapes() == m2.get_output_shapes());
}

TEST_CASE(argmax_squeeze_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 8, 512, 640}};
    auto s2 = migraphx::shape{migraphx::shape::int64_type, {1, 512, 640}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s1);
        auto y       = m1.add_parameter("y", s2);
        auto argmax  = m1.add_instruction(migraphx::make_op("argmax", {{"axis", 1}}), x);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), argmax);
        auto add     = m1.add_instruction(migraphx::make_op("add"), squeeze, y);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.get_output_shapes() == m2.get_output_shapes());
}

TEST_CASE(argmin_negative_axis_squeeze_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 8, 256, 320}};
    auto s2 = migraphx::shape{migraphx::shape::int64_type, {1, 256, 320}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s1);
        auto y       = m1.add_parameter("y", s2);
        auto argmin  = m1.add_instruction(migraphx::make_op("argmin", {{"axis", -3}}), x);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), argmin);
        auto add     = m1.add_instruction(migraphx::make_op("add"), squeeze, y);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.get_output_shapes() == m2.get_output_shapes());
}

TEST_CASE(argmax_negative_axis_squeeze_pointwise)
{
    auto s1 = migraphx::shape{migraphx::shape::float_type, {1, 4, 128, 160}};
    auto s2 = migraphx::shape{migraphx::shape::int64_type, {1, 128, 160}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s1);
        auto y       = m1.add_parameter("y", s2);
        auto argmax  = m1.add_instruction(migraphx::make_op("argmax", {{"axis", -3}}), x);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), argmax);
        auto add     = m1.add_instruction(migraphx::make_op("add"), squeeze, y);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), add);
        m1.add_return({relu});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.get_output_shapes() == m2.get_output_shapes());
}

TEST_CASE(argmax_reshape_splits_reduction_axis)
{
    // reshape splits the argmax reduction axis; rewriting would squeeze on a non-1 axis
    auto s = migraphx::shape{migraphx::shape::float_type, {2, 3, 4}};
    migraphx::module m1;
    {
        auto x       = m1.add_parameter("x", s);
        auto relu    = m1.add_instruction(migraphx::make_op("relu"), x);
        auto reshape = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {6, 4}}}), relu);
        auto argmax  = m1.add_instruction(migraphx::make_op("argmax", {{"axis", 0}}), reshape);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), argmax);
        m1.add_return({squeeze});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_strided_view_elements_mismatch)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {12}});
        migraphx::shape si{migraphx::shape::int32_type, {6}};
        std::vector<int32_t> indices = {0, 2, 5, 7, 9, 11};
        auto li                      = m1.add_literal(migraphx::literal{si, indices});
        auto g = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), x, li);
        m1.add_return({g});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1.get_output_shapes() == m2.get_output_shapes());
}

TEST_CASE(slice_squeeze_reduce_sum)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 4, 8}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto sl    = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto sq  = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), sl);
        auto red = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1}}}), sq);
        m1.add_return({red});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto input = m2.add_parameter("input", s);
        auto sl    = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto red = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {2}}}), sl);
        auto sq  = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), red);
        m2.add_return({sq});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_reduce_sum_all_axes)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 4, 8}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto sl    = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto sq  = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), sl);
        auto red = m1.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {0, 1}}}), sq);
        m1.add_return({red});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto input = m2.add_parameter("input", s);
        auto sl    = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto red = m2.add_instruction(migraphx::make_op("reduce_sum", {{"axes", {1, 2}}}), sl);
        auto sq  = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), red);
        m2.add_return({sq});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_argmin)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 4, 8}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto sl    = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto sq     = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), sl);
        auto argmin = m1.add_instruction(migraphx::make_op("argmin", {{"axis", 1}}), sq);
        m1.add_return({argmin});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto input = m2.add_parameter("input", s);
        auto sl    = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto argmin = m2.add_instruction(migraphx::make_op("argmin", {{"axis", 2}}), sl);
        auto sq     = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), argmin);
        m2.add_return({sq});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_multibroadcast_higher_rank)
{
    // The last element of a shape vector broadcast to {1, 12, 1, 1}: the input of length 4 is
    // broadcast to {4, 12, 1, 1} and sliced after
    migraphx::module m1;
    {
        auto dims = m1.add_parameter("dims", {migraphx::shape::int32_type, {4}});
        auto y    = m1.add_parameter("y", {migraphx::shape::int32_type, {1, 12, 1, 1}});
        auto sl   = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {3}}, {"ends", {4}}}), dims);
        auto bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 12, 1, 1}}}), sl);
        m1.add_return({m1.add_instruction(migraphx::make_op("add"), bcast, y)});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto dims  = m2.add_parameter("dims", {migraphx::shape::int32_type, {4}});
        auto y     = m2.add_parameter("y", {migraphx::shape::int32_type, {1, 12, 1, 1}});
        auto bcast = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {4, 12, 1, 1}}}), dims);
        auto sl = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {3}}, {"ends", {4}}}), bcast);
        m2.add_return({m2.add_instruction(migraphx::make_op("add"), sl, y)});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_axis_mismatch)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 2, 4}};
    migraphx::shape bs{migraphx::shape::float_type, {1, 4}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto bias  = m1.add_parameter("bias", bs);
        auto sl    = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto sq  = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), sl);
        auto add = m1.add_instruction(migraphx::make_op("add"), sq, bias);
        m1.add_return({add});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto input = m2.add_parameter("input", s);
        auto bias  = m2.add_parameter("bias", bs);
        auto sl    = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto unsq = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), bias);
        auto add  = m2.add_instruction(migraphx::make_op("add"), sl, unsq);
        auto sq   = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), add);
        m2.add_return({sq});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_multi_axis)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 3, 1}};
    migraphx::shape bs{migraphx::shape::float_type, {3}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto bias  = m1.add_parameter("bias", bs);
        auto sl    = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto sq  = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0, 2}}}), sl);
        auto add = m1.add_instruction(migraphx::make_op("add"), sq, bias);
        m1.add_return({add});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_binary_two_inputs)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 4}};
    migraphx::module m1;
    {
        auto input = m1.add_parameter("input", s);
        auto s0    = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto sq0 = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), s0);
        auto s1  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto sq1 = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), s1);
        auto add = m1.add_instruction(migraphx::make_op("add"), sq0, sq1);
        m1.add_return({add});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto input = m2.add_parameter("input", s);
        auto s0    = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto s1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), input);
        auto add = m2.add_instruction(migraphx::make_op("add"), s0, s1);
        auto sq  = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), add);
        m2.add_return({sq});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_clip_broadcasted_scalar)
{
    // GridSample-style pattern: slice/squeeze on the last axis, then clip with literals
    // already multibroadcast to the squeezed rank by add_common_op.
    migraphx::shape grid_s{migraphx::shape::float_type, {1, 2, 4, 2}};
    migraphx::shape squeezed_s{migraphx::shape::float_type, {1, 2, 4}};
    migraphx::module m1;
    {
        auto grid  = m1.add_parameter("grid", grid_s);
        auto zero  = m1.add_literal(0.0f);
        auto max   = m1.add_literal(3.0f);
        auto slice = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {1}}}), grid);
        auto squeeze    = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {3}}}), slice);
        auto zero_bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", squeezed_s.lens()}}), zero);
        auto max_bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", squeezed_s.lens()}}), max);
        auto clip = m1.add_instruction(migraphx::make_op("clip"), squeeze, zero_bcast, max_bcast);
        m1.add_return({clip});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto grid  = m2.add_parameter("grid", grid_s);
        auto zero  = m2.add_literal(0.0f);
        auto max   = m2.add_literal(3.0f);
        auto slice = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {3}}, {"starts", {0}}, {"ends", {1}}}), grid);
        auto zero_bcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", slice->get_shape().lens()}}), zero);
        auto max_bcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", slice->get_shape().lens()}}), max);
        auto clip    = m2.add_instruction(migraphx::make_op("clip"), slice, zero_bcast, max_bcast);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {3}}}), clip);
        m2.add_return({squeeze});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_to_scalar_binary)
{
    // The squeeze turns a one-element slice into a scalar of the same rank, so nothing changes
    migraphx::shape s{migraphx::shape::float_type, {4}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto y = m1.add_parameter("y", s);
        auto a = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), x);
        auto b = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), y);
        b        = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), b);
        auto sub = m1.add_instruction(migraphx::make_op("sub"), a, b);
        m1.add_return({sub});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_binary_scalar)
{
    migraphx::shape s{migraphx::shape::float_type, {1, 8}};
    migraphx::module m1;
    {
        auto input  = m1.add_parameter("input", s);
        auto scalar = m1.add_literal(0.5f);
        auto slice  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto squeeze = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), slice);
        auto mul     = m1.add_instruction(migraphx::make_op("mul"), squeeze, scalar);
        // Keep another use of the slice input so find_slice_shape_transforms cannot
        // preempt the find_slice_squeeze matcher exercised by this test.
        m1.add_return({mul, input});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto input  = m2.add_parameter("input", s);
        auto scalar = m2.add_literal(0.5f);
        auto slice  = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), input);
        auto scalar_broadcast = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", slice->get_shape().lens()}}), scalar);
        auto mul     = m2.add_instruction(migraphx::make_op("mul"), slice, scalar_broadcast);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {1}}}), mul);
        m2.add_return({squeeze, input});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_squeeze_binary_different_inputs)
{
    migraphx::shape s{migraphx::shape::float_type, {2, 4}};
    migraphx::module m1;
    {
        auto a  = m1.add_parameter("a", s);
        auto b  = m1.add_parameter("b", s);
        auto s0 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), a);
        auto sq0 = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), s0);
        auto s1  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), b);
        auto sq1 = m1.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), s1);
        auto add = m1.add_instruction(migraphx::make_op("add"), sq0, sq1);
        m1.add_return({add});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto a  = m2.add_parameter("a", s);
        auto b  = m2.add_parameter("b", s);
        auto s0 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), a);
        auto s1 = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), b);
        auto add = m2.add_instruction(migraphx::make_op("add"), s0, s1);
        auto sq  = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {0}}}), add);
        m2.add_return({sq});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshape_multibroadcast_rebase_axis)
{
    migraphx::module m1;
    {
        auto x        = m1.add_parameter("x", {migraphx::shape::float_type, {1, 3, 8, 8}});
        auto reshape1 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 64}}}), x);
        auto slice    = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), reshape1);
        auto reshape2 =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 8, 8}}}), slice);
        auto mb = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 8, 8}}}), reshape2);
        m1.add_return({mb});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(to_lens(m1.get_output_shapes()) == to_lens(m2.get_output_shapes()));
}

// The gather_slice_concat tests below use parameter indices (rather than
// literals) so that find_gather (enabled in run_pass via enable_gather_rewrite)
// cannot rewrite the gather before find_gather_slice_concat gets a chance to
// match - find_gather requires constant indices.

TEST_CASE(gather_slice_concat_full_rewrite)
{
    // Four consecutive slice-of-gather inputs that all share the same gather
    // instruction, slice on the gather axis with width 1, and feed a concat
    // whose axis is gather_axis + indices_ndim. The whole concat must collapse
    // into a single rewritten gather + reshape.
    //
    //   data[3,5,7] indices[4,2]
    //          \      /
    //        gather(axis=1) -> [3,4,2,7]
    //        /   |   |   \
    //   slice slice slice slice   (axis=1, width 1) -> each [3,1,2,7]
    //   [0:1] [1:2] [2:3] [3:4]
    //        \   |   |   /
    //        concat(axis=3) -> [3,1,2,28]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        auto s0     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto s3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), s0, s1, s2, s3);
        m1.add_return({c});
    }
    run_pass(m1);

    // Expected rewrite: the concat order {0,1,2,3} becomes a perm literal that
    // selects/reorders the gather indices, which are transposed and flattened
    // (batch_stride * num_rows = 2 * 4 = 8) into a single gather, then reshaped
    // back to the original concat output shape [3,1,2,28].
    migraphx::module m2;
    {
        auto data    = m2.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m2.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto perm =
            m2.add_literal(migraphx::literal{{migraphx::shape::int32_type, {4}}, {0, 1, 2, 3}});
        auto idx_subset =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), indices, perm);
        auto idx_transposed = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 0}}}), idx_subset);
        auto idx_flat =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8}}}), idx_transposed);
        auto new_gather =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, idx_flat);
        auto reshaped =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 1, 2, 28}}}), new_gather);
        m2.add_return({reshaped});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_slice_concat_dynamic_data)
{
    // The gather output is static while its data is dynamic, so the row reorder is left alone.
    migraphx::module m1;
    {
        auto data = m1.add_parameter(
            "data", migraphx::shape{migraphx::shape::float_type, {{1, 8}, {3, 3}}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), data, indices);
        auto s0     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {3}}, {"ends", {4}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto s3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), s0, s1, s2, s3);
        m1.add_return({c});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(gather_slice_concat_permuted_rows)
{
    // Slices visit gather rows out of order ({3,1,0,2}). The synthesized perm
    // literal must capture the exact concat order so the rewritten gather pulls
    // rows in the same sequence the concat would have.
    //
    //   data[3,5,7] indices[4,2]
    //          \      /
    //        gather(axis=1) -> [3,4,2,7]
    //        /   |   |   \
    //   slice slice slice slice   (axis=1, width 1) -> each [3,1,2,7]
    //   [3:4] [1:2] [0:1] [2:3]
    //        \   |   |   /
    //        concat(axis=3) -> [3,1,2,28]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        auto s3     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto s0 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), s3, s1, s0, s2);
        m1.add_return({c});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto data    = m2.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m2.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto perm =
            m2.add_literal(migraphx::literal{{migraphx::shape::int32_type, {4}}, {3, 1, 0, 2}});
        auto idx_subset =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), indices, perm);
        auto idx_transposed = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 0}}}), idx_subset);
        auto idx_flat =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8}}}), idx_transposed);
        auto new_gather =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, idx_flat);
        auto reshaped =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 1, 2, 28}}}), new_gather);
        m2.add_return({reshaped});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_slice_concat_mixed_run_with_passthrough)
{
    // A run of four slice-of-gather inputs followed by an unrelated parameter.
    // The run fuses into a single rewritten input; the trailing parameter
    // stays verbatim in the new concat. Exercises the new_inputs.size() != 1
    // branch of the rewrite (single-output concat fallback is not taken).
    //
    //   gather(axis=1)[3,4,2,7]                 extra[3,1,2,5]
    //   /   |   |   \                               |
    //  s0  s1  s2  s3  (axis=1, width 1)            |
    //   \   |   |   /                               |
    //    concat(axis=3, [s0,s1,s2,s3,extra]) -> [3,1,2,33]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto extra   = m1.add_parameter("extra", {migraphx::shape::float_type, {3, 1, 2, 5}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        auto s0     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto s3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), gather);
        auto c =
            m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), s0, s1, s2, s3, extra);
        m1.add_return({c});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto data    = m2.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m2.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto extra   = m2.add_parameter("extra", {migraphx::shape::float_type, {3, 1, 2, 5}});
        auto perm =
            m2.add_literal(migraphx::literal{{migraphx::shape::int32_type, {4}}, {0, 1, 2, 3}});
        auto idx_subset =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), indices, perm);
        auto idx_transposed = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 0}}}), idx_subset);
        auto idx_flat =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8}}}), idx_transposed);
        auto new_gather =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, idx_flat);
        auto reshaped =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 1, 2, 28}}}), new_gather);
        auto c = m2.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), reshaped, extra);
        m2.add_return({c});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_slice_concat_two_runs)
{
    // Two separate runs of four slice-of-gather inputs each, separated by an
    // unrelated parameter. Each run is rewritten independently with its own
    // perm literal and gather/transpose/reshape/gather/reshape chain. The
    // final concat has three inputs: [run0, extra, run1]. Exercises the
    // multi-iteration path of the for-each-run loop.
    //
    //   run0 = slices{0,1,2,3}   extra[3,1,2,5]   run1 = slices{3,2,1,0}
    //                       \          |          /
    //                concat(axis=3, [run0..., extra, run1...]) -> [3,1,2,61]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto extra   = m1.add_parameter("extra", {migraphx::shape::float_type, {3, 1, 2, 5}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        // run0: rows {0, 1, 2, 3}
        auto r0a = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto r0b = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto r0c = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto r0d = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), gather);
        // run1: rows {3, 2, 1, 0}
        auto r1a = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), gather);
        auto r1b = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto r1c = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto r1d = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}),
                                    r0a,
                                    r0b,
                                    r0c,
                                    r0d,
                                    extra,
                                    r1a,
                                    r1b,
                                    r1c,
                                    r1d);
        m1.add_return({c});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto data    = m2.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m2.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto extra   = m2.add_parameter("extra", {migraphx::shape::float_type, {3, 1, 2, 5}});
        // run0 rewrite: perm {0, 1, 2, 3}
        auto perm0 =
            m2.add_literal(migraphx::literal{{migraphx::shape::int32_type, {4}}, {0, 1, 2, 3}});
        auto idx_subset0 =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), indices, perm0);
        auto idx_transposed0 = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 0}}}), idx_subset0);
        auto idx_flat0 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8}}}), idx_transposed0);
        auto new_gather0 =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, idx_flat0);
        auto reshape0 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 1, 2, 28}}}),
                                           new_gather0);
        // run1 rewrite: perm {3, 2, 1, 0}
        auto perm1 =
            m2.add_literal(migraphx::literal{{migraphx::shape::int32_type, {4}}, {3, 2, 1, 0}});
        auto idx_subset1 =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 0}}), indices, perm1);
        auto idx_transposed1 = m2.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {1, 0}}}), idx_subset1);
        auto idx_flat1 =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {8}}}), idx_transposed1);
        auto new_gather1 =
            m2.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, idx_flat1);
        auto reshape1 = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 1, 2, 28}}}),
                                           new_gather1);
        auto c        = m2.add_instruction(
            migraphx::make_op("concat", {{"axis", 3}}), reshape0, extra, reshape1);
        m2.add_return({c});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_slice_concat_below_min_run_no_rewrite)
{
    // Only three slice-of-gather inputs - below find_gather_slice_concat's min_run
    // of 4. The matcher still fires on the concat but apply() forms no qualifying
    // run and leaves the IR untouched.
    //
    //   gather(axis=1)[3,4,2,7]
    //      /    |    \
    //    s0    s1    s2   (axis=1, width 1)
    //      \    |    /
    //     concat(axis=3) -> [3,1,2,21]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        auto s0     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), s0, s1, s2);
        m1.add_return({c});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_slice_concat_slice_axis_mismatch_no_rewrite)
{
    // Slices are taken on a different axis than the gather axis. The
    // representative-slice scan picks slice_axis = 1 from the first slice;
    // gather_axis = 2 after tune_axis, so apply() bails on
    // slice_axis != gather_axis.
    //
    //   gather(axis=2)[3,5,4,2]
    //      /   |   |   \
    //    s0  s1  s2  s3   (axis=1, width 1) -> each [3,1,4,2]
    //      \   |   |   /
    //     concat(axis=1) -> [3,4,4,2]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 2}}), data, indices);
        auto s0     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto s3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), s0, s1, s2, s3);
        m1.add_return({c});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_slice_concat_concat_axis_mismatch_no_rewrite)
{
    // slice_axis == gather_axis == 1, but the concat axis is 2 instead of the
    // required gather_axis + indices_ndim = 3. apply() bails on the
    // concat_axis check.
    //
    //   gather(axis=1)[3,4,2,7]
    //      /   |   |   \
    //    s0  s1  s2  s3   (axis=1, width 1) -> each [3,1,2,7]
    //      \   |   |   /
    //     concat(axis=2) -> [3,1,8,7]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        auto s0     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto s3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), s0, s1, s2, s3);
        m1.add_return({c});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_slice_concat_slice_width_gt_one_no_rewrite)
{
    // Every slice has width 2 (ends - starts != 1), so the representative-
    // slice scan in apply() rejects every slice and slice_axis stays at -1,
    // leading to an early return without any rewrite. Slice operators are
    // kept distinct to avoid ECS merging them (which would itself change the
    // module structure). Indices are sized so the gather output's axis-1 has
    // 5 rows, giving us four distinct contiguous width-2 slices.
    //
    //   gather(axis=1)[3,5,2,7]
    //      /     |     |     \
    //   [0:2] [1:3] [2:4] [3:5]   (axis=1, width 2) -> each [3,2,2,7]
    //      \     |     |     /
    //         concat(axis=3) -> [3,2,2,28]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {5, 2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        auto s0     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {2}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {3}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), gather);
        auto s3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {5}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), s0, s1, s2, s3);
        m1.add_return({c});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_slice_concat_indices_1d_no_rewrite)
{
    // Gather is called with rank-1 indices. The matcher itself still matches
    // (just looks at op names), and the gather/slice axes line up, but
    // apply() bails on indices_ndim < 2.
    //
    //   data[3,5,7] indices[4]
    //          \      /
    //        gather(axis=1) -> [3,4,7]
    //        /   |   |   \
    //    s0  s1  s2  s3   (axis=1, width 1) -> each [3,1,7]
    //        \   |   |   /
    //     concat(axis=2) -> [3,1,28]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 5, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        auto s0     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto s3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), s0, s1, s2, s3);
        m1.add_return({c});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(gather_slice_concat_large_table_no_rewrite)
{
    // The gathered data buffer has 200 rows while the concat only reorders
    // num_rows = 4. Since 200 > max_table_ratio (32) * 4 = 128, apply() treats
    // the buffer as a horizontally-fused table and skips the rewrite to avoid
    // turning the batched gather back into a sparse re-gather (batch-1 regression).
    //
    //   data[3,200,7] indices[4,2]
    //          \      /
    //        gather(axis=1) -> [3,4,2,7]
    //        /   |   |   \
    //   slice slice slice slice   (axis=1, width 1) -> each [3,1,2,7]
    //   [0:1] [1:2] [2:3] [3:4]
    //        \   |   |   /
    //        concat(axis=3) -> [3,1,2,28]
    migraphx::module m1;
    {
        auto data    = m1.add_parameter("data", {migraphx::shape::float_type, {3, 200, 7}});
        auto indices = m1.add_parameter("indices", {migraphx::shape::int32_type, {4, 2}});
        auto gather = m1.add_instruction(migraphx::make_op("gather", {{"axis", 1}}), data, indices);
        auto s0     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {1}}}), gather);
        auto s1 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {1}}, {"ends", {2}}}), gather);
        auto s2 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {3}}}), gather);
        auto s3 = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), gather);
        auto c = m1.add_instruction(migraphx::make_op("concat", {{"axis", 3}}), s0, s1, s2, s3);
        m1.add_return({c});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_multibroadcast_over_sliced_axis)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {2, 4, 6}});
        // TODO: this reshape+slice+reshape chain could be simplified to
        //       reshape[2, 4, 6] -> slice[axes=0, starts=1, ends=2].
        auto rsp = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 24}}}), x);
        auto sl  = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), rsp);
        auto rsp2 = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 4, 6}}}), sl);
        auto mb = m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {3, 4, 6}}}),
                                     rsp2);
        auto bias = m1.add_parameter("bias", {migraphx::shape::float_type, {3, 4, 6}});
        auto sum  = m1.add_instruction(migraphx::make_op("add"), mb, bias);
        m1.add_return({sum});
    }
    auto m2 = m1;
    run_pass(m1);
    EXPECT(m1.get_output_shapes() == m2.get_output_shapes());
}

TEST_CASE(broadcast_nop_reduce_mean)
{
    migraphx::module m1;
    {
        auto lit = m1.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {42}});
        auto bcast = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {1, 1, 8}}}), lit);
        auto reduce_mean =
            m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {0}}}), bcast);
        m1.add_return({reduce_mean});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto lit = m2.add_literal(
            migraphx::literal{migraphx::shape{migraphx::shape::float_type, {1}}, {42}});
        auto bcast = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {1, 1, 8}}}), lit);
        m2.add_return({bcast});
    }

    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshaped_concat)
{
    migraphx::module m1;
    {
        auto a       = m1.add_parameter("a", {migraphx::shape::float_type, {6}});
        auto b       = m1.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto c       = m1.add_parameter("c", {migraphx::shape::float_type, {2}});
        auto concat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b, c);
        auto reshape = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {5, 2}}}), concat);
        auto transpose =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), reshape);
        auto sa = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {3}}}), transpose);
        auto sb = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {3}}, {"ends", {4}}}), transpose);
        auto sc = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {5}}}), transpose);
        m1.add_return({sa, sb, sc});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a  = m2.add_parameter("a", {migraphx::shape::float_type, {6}});
        auto b  = m2.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto c  = m2.add_parameter("c", {migraphx::shape::float_type, {2}});
        auto ra = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {3, 2}}}), a);
        auto ta = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), ra);
        auto rb = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), b);
        auto rc = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), c);
        m2.add_return({ta, rb, rc});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshaped_concat_segment_run)
{
    migraphx::module m1;
    {
        auto a       = m1.add_parameter("a", {migraphx::shape::float_type, {6}});
        auto b       = m1.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto c       = m1.add_parameter("c", {migraphx::shape::float_type, {2}});
        auto concat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b, c);
        auto reshape = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {5, 2}}}), concat);
        auto transpose =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), reshape);
        // The first slice reads the segments of a and b, the second reads c
        auto sab = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), transpose);
        auto sc = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {5}}}), transpose);
        m1.add_return({sab, sc});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a      = m2.add_parameter("a", {migraphx::shape::float_type, {6}});
        auto b      = m2.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto c      = m2.add_parameter("c", {migraphx::shape::float_type, {2}});
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto rab    = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 2}}}), concat);
        auto tab =
            m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), rab);
        auto rc = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {1}}}), c);
        m2.add_return({tab, rc});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshaped_concat_segment_run_only)
{
    migraphx::module m1;
    {
        auto a       = m1.add_parameter("a", {migraphx::shape::float_type, {6}});
        auto b       = m1.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto c       = m1.add_parameter("c", {migraphx::shape::float_type, {2}});
        auto concat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b, c);
        auto reshape = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {5, 2}}}), concat);
        // Nothing reads the segment of c through the concat
        auto sab = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {4}}}), reshape);
        m1.add_return({sab});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a      = m2.add_parameter("a", {migraphx::shape::float_type, {6}});
        auto b      = m2.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto rab    = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 2}}}), concat);
        m2.add_parameter("c", {migraphx::shape::float_type, {2}});
        m2.add_return({rab});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshaped_concat_segment_runs)
{
    migraphx::module m1;
    {
        auto a       = m1.add_parameter("a", {migraphx::shape::float_type, {2}});
        auto b       = m1.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto c       = m1.add_parameter("c", {migraphx::shape::float_type, {2}});
        auto d       = m1.add_parameter("d", {migraphx::shape::float_type, {2}});
        auto concat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b, c, d);
        auto reshape = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 2}}}), concat);
        auto sab     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {2}}}), reshape);
        auto scd = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {2}}, {"ends", {4}}}), reshape);
        m1.add_return({sab, scd});
    }

    // Forwarding both runs would replace one concat with two
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshaped_concat_segment_run_shared)
{
    migraphx::module m1;
    {
        auto a       = m1.add_parameter("a", {migraphx::shape::float_type, {6}});
        auto b       = m1.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto c       = m1.add_parameter("c", {migraphx::shape::float_type, {2}});
        auto concat  = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b, c);
        auto reshape = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {5, 2}}}), concat);
        auto sab     = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {4}}}), reshape);
        auto sc = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {4}}, {"ends", {5}}}), reshape);
        m1.add_return({sab, sc, reshape});
    }
    run_pass(m1);

    // The reshape is also returned, so the full concat stays and a concat of
    // a and b would be an extra copy. The single segment of c is read directly.
    migraphx::module m2;
    {
        auto a       = m2.add_parameter("a", {migraphx::shape::float_type, {6}});
        auto b       = m2.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto c       = m2.add_parameter("c", {migraphx::shape::float_type, {2}});
        auto concat  = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b, c);
        auto reshape = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {5, 2}}}), concat);
        auto sab     = m2.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {4}}}), reshape);
        auto rc = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), c);
        m2.add_return({sab, rc, reshape});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshaped_concat_segment_run_overlap)
{
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", {migraphx::shape::float_type, {2}});
        auto b      = m1.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto c      = m1.add_parameter("c", {migraphx::shape::float_type, {2}});
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b, c);
        auto unsqueeze =
            m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), concat);
        auto sab = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), unsqueeze);
        auto sb = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {2}}, {"ends", {4}}}), unsqueeze);
        m1.add_return({sab, sb});
    }
    run_pass(m1);

    // b is read directly and as part of the run of a and b; there is still
    // only one concat, so the run is forwarded
    migraphx::module m2;
    {
        auto a      = m2.add_parameter("a", {migraphx::shape::float_type, {2}});
        auto b      = m2.add_parameter("b", {migraphx::shape::float_type, {2}});
        auto concat = m2.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto uab    = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), concat);
        auto ub     = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), b);
        m2.add_parameter("c", {migraphx::shape::float_type, {2}});
        m2.add_return({uab, ub});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshaped_concat_misaligned)
{
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", {migraphx::shape::float_type, {1, 1, 6}});
        auto b      = m1.add_parameter("b", {migraphx::shape::float_type, {1, 1, 4}});
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 2}}), a, b);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {1, 1, 5, 2}}}), concat);
        auto transpose = m1.add_instruction(
            migraphx::make_op("transpose", {{"permutation", {0, 2, 1, 3}}}), reshape);
        // The slice crosses the segment boundary between a and b
        auto sa = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {0}}, {"ends", {4}}}), transpose);
        auto sb = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {1}}, {"starts", {4}}, {"ends", {5}}}), transpose);
        m1.add_return({sa, sb});
    }

    // The slices do not align with the segment boundary, so nothing is simplified
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshaped_concat_leading_dims)
{
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", {migraphx::shape::float_type, {2, 6}});
        auto b      = m1.add_parameter("b", {migraphx::shape::float_type, {2, 4}});
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 1}}), a, b);
        auto transpose =
            m1.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), concat);
        auto sa = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {6}}}), transpose);
        auto sb = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {6}}, {"ends", {10}}}),
            transpose);
        m1.add_return({sa, sb});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a  = m2.add_parameter("a", {migraphx::shape::float_type, {2, 6}});
        auto b  = m2.add_parameter("b", {migraphx::shape::float_type, {2, 4}});
        auto ta = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), a);
        auto tb = m2.add_instruction(migraphx::make_op("transpose", {{"permutation", {1, 0}}}), b);
        m2.add_return({ta, tb});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(slice_reshaped_concat_nonstandard)
{
    // The concat output preserves the permuted layout of its inputs, so it is
    // not a standard shape
    migraphx::shape ps{migraphx::shape::float_type, {4, 3}, {1, 4}};
    migraphx::module m1;
    {
        auto a      = m1.add_parameter("a", ps);
        auto b      = m1.add_parameter("b", ps);
        auto concat = m1.add_instruction(migraphx::make_op("concat", {{"axis", 0}}), a, b);
        auto reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 4, 3}}}), concat);
        auto sa = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}), reshape);
        auto sb = m1.add_instruction(
            migraphx::make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}), reshape);
        m1.add_return({sa, sb});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto a  = m2.add_parameter("a", ps);
        auto b  = m2.add_parameter("b", ps);
        auto ua = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), a);
        auto ub = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {0}}}), b);
        m2.add_return({ua, ub});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(layout_broadcast)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {8, 4}});
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 4}}}), x);
        auto l = m1.add_instruction(migraphx::make_op("layout", {{"permutation", {0, 2, 1}}}), mb);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {8, 4}});
        auto l = m2.add_instruction(migraphx::make_op("layout", {{"permutation", {1, 0}}}), x);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 4}}}), l);
        m2.add_return({mb});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(layout_broadcast_axis)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {8, 4}});
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 8, 4, 3}}}), x);
        auto l =
            m1.add_instruction(migraphx::make_op("layout", {{"permutation", {0, 3, 2, 1}}}), b);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {8, 4}});
        auto l = m2.add_instruction(migraphx::make_op("layout", {{"permutation", {1, 0}}}), x);
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 8, 4, 3}}}), l);
        m2.add_return({b});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(layout_broadcast_axis_leading)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {8, 4}});
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {8, 4, 2}}}), x);
        auto l = m1.add_instruction(migraphx::make_op("layout", {{"permutation", {1, 0, 2}}}), b);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {8, 4}});
        auto l = m2.add_instruction(migraphx::make_op("layout", {{"permutation", {1, 0}}}), x);
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {8, 4, 2}}}), l);
        m2.add_return({b});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(layout_broadcast_1d)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {16}});
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 16, 4, 8}}}), x);
        auto l =
            m1.add_instruction(migraphx::make_op("layout", {{"permutation", {0, 2, 3, 1}}}), b);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {16}});
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 16, 4, 8}}}), x);
        m2.add_return({b});
    }

    EXPECT(m1 == m2);
}

// A scalar broadcast can carry more axes than the layout and has nothing
// to lay out, so the layout is dropped
TEST_CASE(layout_broadcast_scalar_lower_rank)
{
    migraphx::shape xs{migraphx::shape::float_type, {1, 1, 1, 2}, {0, 0, 0, 0}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", xs);
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2}}}), x);
        auto l = m1.add_instruction(migraphx::make_op("layout", {{"permutation", {0, 2, 1}}}), mb);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", xs);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {1, 3, 2}}}), x);
        m2.add_return({mb});
    }
    EXPECT(m1 == m2);
}

// The leading unit axes a multibroadcast drops keep their place in the
// layout moved onto its input
TEST_CASE(layout_broadcast_unit_leading_axes)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {1, 1, 8, 4}});
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 4}}}), x);
        auto l = m1.add_instruction(migraphx::make_op("layout", {{"permutation", {0, 2, 1}}}), mb);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {1, 1, 8, 4}});
        auto l =
            m2.add_instruction(migraphx::make_op("layout", {{"permutation", {0, 1, 3, 2}}}), x);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 4}}}), l);
        m2.add_return({mb});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(layout_broadcast_1d_last_axis)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {8}});
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 3}, {"out_lens", {2, 3, 4, 8}}}), x);
        auto l =
            m1.add_instruction(migraphx::make_op("layout", {{"permutation", {0, 2, 3, 1}}}), b);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {8}});
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 3}, {"out_lens", {2, 3, 4, 8}}}), x);
        m2.add_return({b});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(layout_broadcast_nonstandard_input)
{
    // identity inner permutation, but the input is transposed so the inner
    // layout is still needed to materialize it
    migraphx::shape s{migraphx::shape::float_type, {8, 4}, {1, 8}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 4}}}), x);
        auto l = m1.add_instruction(migraphx::make_op("layout", {{"permutation", {1, 2, 0}}}), mb);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        auto l = m2.add_instruction(migraphx::make_op("layout", {{"permutation", {0, 1}}}), x);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 8, 4}}}), l);
        m2.add_return({mb});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(layout_broadcast_axis_nonstandard_input)
{
    migraphx::shape s{migraphx::shape::float_type, {8, 4}, {1, 8}};
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", s);
        auto b = m1.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 8, 4, 3}}}), x);
        auto l =
            m1.add_instruction(migraphx::make_op("layout", {{"permutation", {3, 1, 2, 0}}}), b);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", s);
        auto l = m2.add_instruction(migraphx::make_op("layout", {{"permutation", {0, 1}}}), x);
        auto b = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 1}, {"out_lens", {2, 8, 4, 3}}}), l);
        m2.add_return({b});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(layout_broadcast_middle_axis)
{
    migraphx::module m1;
    {
        auto x = m1.add_parameter("x", {migraphx::shape::float_type, {8, 1, 4}});
        auto mb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 3, 4}}}), x);
        auto l = m1.add_instruction(migraphx::make_op("layout", {{"permutation", {2, 0, 1}}}), mb);
        m1.add_return({l});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x = m2.add_parameter("x", {migraphx::shape::float_type, {8, 1, 4}});
        auto l = m2.add_instruction(migraphx::make_op("layout", {{"permutation", {2, 0, 1}}}), x);
        auto mb =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {8, 3, 4}}}), l);
        m2.add_return({mb});
    }

    EXPECT(m1 == m2);
}

TEST_CASE(dequantizelinear_entry_shape_transform)
{
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", {migraphx::shape::uint8_type, {4, 6}});
        auto scale = m1.add_parameter("scale", {migraphx::shape::float_type, {12}});
        auto scale_reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 3, 1}}}), scale);
        auto scale_bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 3, 2}}}), scale_reshape);
        auto scale_flat =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 6}}}), scale_bcast);
        auto dq = m1.add_instruction(migraphx::make_op("dequantizelinear"), x, scale_flat);
        m1.add_return({dq});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", {migraphx::shape::uint8_type, {4, 6}});
        auto scale = m2.add_parameter("scale", {migraphx::shape::float_type, {12}});
        auto scale_reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 3}}}), scale);
        auto scale_bcast = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {4, 3, 2}}}), scale_reshape);
        auto x_reshape = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 3, 2}}}), x);
        auto dq = m2.add_instruction(migraphx::make_op("dequantizelinear"), x_reshape, scale_bcast);
        auto dq_flat = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 6}}}), dq);
        m2.add_return({dq_flat});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(dequantizelinear_entry_shape_transform_zero_point)
{
    migraphx::module m1;
    {
        auto x     = m1.add_parameter("x", {migraphx::shape::uint8_type, {4, 6}});
        auto scale = m1.add_parameter("scale", {migraphx::shape::float_type, {12}});
        auto zp    = m1.add_parameter("zp", {migraphx::shape::uint8_type, {1}});
        auto scale_reshape =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 3, 1}}}), scale);
        auto scale_bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 3, 2}}}), scale_reshape);
        auto scale_flat =
            m1.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 6}}}), scale_bcast);
        auto zp_bcast =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 6}}}), zp);
        auto dq =
            m1.add_instruction(migraphx::make_op("dequantizelinear"), x, scale_flat, zp_bcast);
        m1.add_return({dq});
    }
    run_pass(m1);
    migraphx::module m2;
    {
        auto x     = m2.add_parameter("x", {migraphx::shape::uint8_type, {4, 6}});
        auto scale = m2.add_parameter("scale", {migraphx::shape::float_type, {12}});
        auto zp    = m2.add_parameter("zp", {migraphx::shape::uint8_type, {1}});
        auto scale_reshape =
            m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 3}}}), scale);
        auto scale_bcast = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {4, 3, 2}}}), scale_reshape);
        auto x_reshape = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 3, 2}}}), x);
        auto zp_bcast =
            m2.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {4, 3, 2}}}), zp);
        auto dq = m2.add_instruction(
            migraphx::make_op("dequantizelinear"), x_reshape, scale_bcast, zp_bcast);
        auto dq_flat = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {4, 6}}}), dq);
        m2.add_return({dq_flat});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(dequantizelinear_entry_shape_transform_none)
{
    migraphx::module m1;
    {
        auto x           = m1.add_parameter("x", {migraphx::shape::uint8_type, {4, 3, 2}});
        auto scale       = m1.add_parameter("scale", {migraphx::shape::float_type, {4, 3, 1}});
        auto scale_bcast = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {4, 3, 2}}}), scale);
        auto dq = m1.add_instruction(migraphx::make_op("dequantizelinear"), x, scale_bcast);
        m1.add_return({dq});
    }
    migraphx::module m2 = m1;
    run_pass(m1);
    EXPECT(m1 == m2);
}

TEST_CASE(op_shape_transform_shadowed_broadcast)
{
    migraphx::module m1;
    {
        auto x   = m1.add_parameter("x", {migraphx::shape::float_type, {2, 3}});
        auto w   = m1.add_parameter("w", {migraphx::shape::float_type, {6, 4}});
        auto sq  = m1.add_instruction(migraphx::make_op("sqrt"), x);
        auto squ = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {2}}}), sq);
        auto sqb =
            m1.add_instruction(migraphx::make_op("multibroadcast", {{"out_lens", {2, 3, 4}}}), squ);
        auto ex  = m1.add_instruction(migraphx::make_op("exp"), w);
        auto exr = m1.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 3, 4}}}), ex);
        auto sum = m1.add_instruction(migraphx::make_op("add"), sqb, exr);
        m1.add_return({sum});
    }
    run_pass(m1);

    // The x chain broadcasts to a different element count so it cant be
    // rewritten; it must not shadow the rewritable reshape chain on the w
    // input
    migraphx::module m2;
    {
        auto x   = m2.add_parameter("x", {migraphx::shape::float_type, {2, 3}});
        auto w   = m2.add_parameter("w", {migraphx::shape::float_type, {6, 4}});
        auto sq  = m2.add_instruction(migraphx::make_op("sqrt"), x);
        auto sqb = m2.add_instruction(
            migraphx::make_op("broadcast", {{"axis", 0}, {"out_lens", {2, 3, 4}}}), sq);
        auto wr  = m2.add_instruction(migraphx::make_op("reshape", {{"dims", {2, 3, 4}}}), w);
        auto ex  = m2.add_instruction(migraphx::make_op("exp"), wr);
        auto sum = m2.add_instruction(migraphx::make_op("add"), sqb, ex);
        m2.add_return({sum});
    }
    EXPECT(m1 == m2);
}

TEST_CASE(op_shape_transform_reduce_expanding_chain)
{
    migraphx::module m1;
    {
        auto image = m1.add_parameter("image", {migraphx::shape::float_type, {1, 384, 480, 3}});
        auto scale = m1.add_parameter("scale", {migraphx::shape::float_type, {1, 1, 1, 2, 3}});
        auto mean = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1, 2}}}), image);
        auto unsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), mean);
        auto expanded  = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 1, 2, 3}}}), unsqueeze);
        auto mul = m1.add_instruction(migraphx::make_op("mul"), expanded, scale);
        m1.add_return({mul});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto image     = m2.add_parameter("image", {migraphx::shape::float_type, {1, 384, 480, 3}});
        auto scale     = m2.add_parameter("scale", {migraphx::shape::float_type, {1, 1, 1, 2, 3}});
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), image);
        auto expanded  = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 384, 480, 2, 3}}}), unsqueeze);
        auto mean =
            m2.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1, 2}}}), expanded);
        auto mul = m2.add_instruction(migraphx::make_op("mul"), mean, scale);
        m2.add_return({mul});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(op_shape_transform_shared_reduce_element_preserving_chain)
{
    migraphx::module m1;
    {
        auto image = m1.add_parameter("image", {migraphx::shape::float_type, {1, 384, 480, 3}});
        auto scale = m1.add_parameter("scale", {migraphx::shape::float_type, {1, 1, 1, 1, 3}});
        auto mean = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1, 2}}}), image);
        auto unsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), mean);
        auto mul       = m1.add_instruction(migraphx::make_op("mul"), unsqueeze, scale);
        auto shared    = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 384, 480, 3}}}), mean);
        m1.add_return({mul, shared});
    }
    run_pass(m1);

    migraphx::module m2;
    {
        auto image     = m2.add_parameter("image", {migraphx::shape::float_type, {1, 384, 480, 3}});
        auto scale     = m2.add_parameter("scale", {migraphx::shape::float_type, {1, 1, 1, 1, 3}});
        auto unsqueeze = m2.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), image);
        auto mean =
            m2.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1, 2}}}), unsqueeze);
        auto squeeze = m2.add_instruction(migraphx::make_op("squeeze", {{"axes", {3}}}), mean);
        auto mul     = m2.add_instruction(migraphx::make_op("mul"), mean, scale);
        auto shared  = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 384, 480, 3}}}), squeeze);
        m2.add_return({mul, shared});
    }
    EXPECT(m1.sort() == m2.sort());
}

TEST_CASE(op_shape_transform_shared_reduce_expanding_chain)
{
    migraphx::module m1;
    {
        auto image = m1.add_parameter("image", {migraphx::shape::float_type, {1, 384, 480, 3}});
        auto scale = m1.add_parameter("scale", {migraphx::shape::float_type, {1, 1, 1, 2, 3}});
        auto mean = m1.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1, 2}}}), image);
        auto unsqueeze = m1.add_instruction(migraphx::make_op("unsqueeze", {{"axes", {3}}}), mean);
        auto expanded  = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 1, 2, 3}}}), unsqueeze);
        auto mul    = m1.add_instruction(migraphx::make_op("mul"), expanded, scale);
        auto shared = m1.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 384, 480, 3}}}), mean);
        m1.add_return({mul, shared});
    }
    run_pass(m1);

    // The shared reduce cant be moved, so only the unsqueeze folds into the broadcast
    migraphx::module m2;
    {
        auto image = m2.add_parameter("image", {migraphx::shape::float_type, {1, 384, 480, 3}});
        auto scale = m2.add_parameter("scale", {migraphx::shape::float_type, {1, 1, 1, 2, 3}});
        auto mean = m2.add_instruction(migraphx::make_op("reduce_mean", {{"axes", {1, 2}}}), image);
        auto expanded = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 1, 1, 2, 3}}}), mean);
        auto mul    = m2.add_instruction(migraphx::make_op("mul"), expanded, scale);
        auto shared = m2.add_instruction(
            migraphx::make_op("multibroadcast", {{"out_lens", {1, 384, 480, 3}}}), mean);
        m2.add_return({mul, shared});
    }
    EXPECT(m1.sort() == m2.sort());
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
