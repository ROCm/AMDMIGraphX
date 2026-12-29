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
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/hip.hpp>
#include <migraphx/argument.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/shape.hpp>
#include <test.hpp>

namespace gpu = migraphx::gpu;

// A kernel launch of no threads is an error in HIP, but an empty tensor has no work to do.
TEST_CASE(contiguous_packed_empty)
{
    migraphx::shape s{migraphx::shape::float_type, {0, 4}};
    gpu::context ctx;
    migraphx::context any_ctx{ctx};
    auto arg = gpu::allocate_gpu(s);
    auto out = gpu::allocate_gpu(s);
    auto op  = migraphx::make_op("gpu::contiguous");
    op.finalize(any_ctx, s, {s, s});
    op.compute(any_ctx, s, {arg, out});
    gpu::gpu_sync(ctx);
}

TEST_CASE(contiguous_nonstandard_empty)
{
    migraphx::shape in_s{migraphx::shape::float_type, {0, 4}, {1, 0}};
    migraphx::shape out_s{migraphx::shape::float_type, {0, 4}};
    gpu::context ctx;
    migraphx::context any_ctx{ctx};
    auto arg = gpu::allocate_gpu(in_s);
    auto out = gpu::allocate_gpu(out_s);
    auto op  = migraphx::make_op("gpu::contiguous");
    op.finalize(any_ctx, out_s, {in_s, out_s});
    op.compute(any_ctx, out_s, {arg, out});
    gpu::gpu_sync(ctx);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
