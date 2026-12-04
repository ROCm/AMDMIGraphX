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

// The TF pad_or_clip of an axis of length n: the Slice end resolves to min(n, 100)
static void check_pad_or_clip(const migraphx::sym::expr& n)
{
    using migraphx::sym::lit;
    const migraphx::shape x_shape{migraphx::shape::float_type, sym_dims({n, lit(91)})};

    migraphx::onnx_options options;
    options.map_dyn_input_dims["x"] = x_shape.dyn_dims();
    options.use_symbolic_shapes     = true;
    auto p                          = read_onnx("slice_pad_or_clip_symbolic_test.onnx", options);
    auto* mm                        = p.get_main_module();
    auto slice                      = std::find_if(
        mm->begin(), mm->end(), [](const auto& ins) { return ins.name() == "dyn_slice"; });
    EXPECT(slice != mm->end());
    if(slice == mm->end())
        return;
    // The ends resolve to the clipped length of axis 0 and to the end of axis 1, with no new
    // symbol
    auto ends = migraphx::from_value<std::vector<migraphx::sym::expr>>(
        slice->get_operator().to_value().at("ends"));
    EXPECT(ends.size() == 2);
    if(ends.size() != 2)
        return;
    EXPECT(ends[0] == migraphx::sym::min(n, lit(100)));
    EXPECT(ends[1] == lit(2147483646));
    EXPECT(slice->get_shape() ==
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
