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

#include <onnx_test.hpp>
#include <limits>

// The dyn_slice that `model` parses to, for x of shape {n, 91}
static migraphx::instruction parsed_slice(const std::string& model, const migraphx::sym::expr& n)
{
    const migraphx::shape x_shape{migraphx::shape::float_type,
                                  sym_dims({n, migraphx::sym::lit(91)})};
    migraphx::onnx_options options;
    options.map_dyn_input_dims["x"] = x_shape.dyn_dims();
    options.use_symbolic_shapes     = true;
    auto p                          = read_onnx(model, options);
    auto* mm                        = p.get_main_module();
    auto slice                      = std::find_if(
        mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "dyn_slice"; });
    EXPECT(slice != mm->end());
    return *slice;
}

static std::vector<migraphx::sym::expr> slice_ends(const migraphx::instruction& slice)
{
    return migraphx::from_value<std::vector<migraphx::sym::expr>>(
        slice.get_operator().to_value().at("ends"));
}

// The TF pad_or_clip of an axis of length n: the Slice end resolves to min(n, 100)
static void check_pad_or_clip(const migraphx::sym::expr& n)
{
    using migraphx::sym::lit;
    auto slice = parsed_slice("slice_pad_or_clip_symbolic_test.onnx", n);
    // The ends resolve to the clipped length of axis 0 and to the end of axis 1, with no new
    // symbol
    auto ends = slice_ends(slice);
    EXPECT(ends.size() == 2);
    if(ends.size() != 2)
        return;
    EXPECT(ends[0] == migraphx::sym::min(n, lit(100)));
    EXPECT(ends[1] == lit(2147483646));
    EXPECT(slice.get_shape() ==
           migraphx::shape{migraphx::shape::float_type,
                           sym_dims({migraphx::sym::min(n, lit(100)), lit(91)})});
}

TEST_CASE(slice_pad_or_clip_symbolic_test) { check_pad_or_clip(migraphx::sym::var("N", {1, 300})); }

TEST_CASE(slice_pad_or_clip_unbounded_test)
{
    // A length up to max int, as a Range whose limit is only known at run time gives, cannot be
    // enumerated; the end still resolves from the lengths where its extent changes
    check_pad_or_clip(migraphx::sym::var("N", {1, int64_t{std::numeric_limits<int>::max()}}));
}

TEST_CASE(slice_clip_length_unbounded_test)
{
    // `n > 100 ? 100 : n` over a length up to max int: a branch that is the length itself
    using migraphx::sym::lit;
    const auto n = migraphx::sym::var("N", {1, int64_t{std::numeric_limits<int>::max()}});
    auto slice   = parsed_slice("slice_clip_length_symbolic_test.onnx", n);
    EXPECT(slice_ends(slice) == std::vector<migraphx::sym::expr>{migraphx::sym::min(n, lit(100))});
    EXPECT(slice.get_shape() ==
           migraphx::shape{migraphx::shape::float_type,
                           sym_dims({migraphx::sym::min(n, lit(100)), lit(91)})});
}

TEST_CASE(slice_clip_square_symbolic_test)
{
    // `n > 100 ? 100 : n * n`: the branch is not affine in the length. A range that can be
    // enumerated still resolves to min(n, 100); one that cannot gets a run-time symbol
    using migraphx::sym::lit;
    using migraphx::sym::var;
    const auto small = var("N", {1, 300});
    EXPECT(slice_ends(parsed_slice("slice_clip_square_symbolic_test.onnx", small)) ==
           std::vector<migraphx::sym::expr>{migraphx::sym::min(small, lit(100))});
    const auto large = var("N", {1, int64_t{std::numeric_limits<int>::max()}});
    EXPECT(slice_ends(parsed_slice("slice_clip_square_symbolic_test.onnx", large)) ==
           std::vector<migraphx::sym::expr>{
               var("main_Slice_21_end0", {0, int64_t{std::numeric_limits<int>::max()}})});
}
