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
#include <iostream>
#include <vector>
#include <migraphx/verify.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/context.hpp>
#include "test.hpp"

TEST_CASE(gpu_context_serialize)
{
    migraphx::context ctx = migraphx::gpu::context{0, 3};

    auto v = ctx.to_value();
    EXPECT(v.size() == 2);

    EXPECT(v.contains("events"));
    EXPECT(v.at("events").without_key().to<std::size_t>() == 0);

    EXPECT(v.contains("streams"));
    EXPECT(v.at("streams").without_key().to<std::size_t>() == 3);

    migraphx::gpu::context g_ctx;
    g_ctx.from_value(v);

    auto v1 = g_ctx.to_value();
    EXPECT(v == v1);
}

// A loaded dynamic model compiles kernels at run time with the deserialized context, so the
// accumulation mode must survive a save and load. Programs without it keep the old format.
TEST_CASE(gpu_context_serialize_float16_accumulation)
{
    migraphx::gpu::context ctx{0, 1};
    EXPECT(not ctx.to_value().contains("mlir_float16_accumulation"));

    ctx.set_mlir_float16_accumulation(true);
    auto v = ctx.to_value();
    EXPECT(v.contains("mlir_float16_accumulation"));

    migraphx::gpu::context loaded;
    loaded.from_value(v);
    EXPECT(loaded.get_mlir_float16_accumulation());

    loaded.from_value(migraphx::gpu::context{0, 1}.to_value());
    EXPECT(not loaded.get_mlir_float16_accumulation());
}

// The same for the LDS carveout. 0 is a real request, so it is saved too; only unset is not.
TEST_CASE(gpu_context_serialize_lds_carveout)
{
    migraphx::gpu::context ctx{0, 1};
    EXPECT(not ctx.to_value().contains("lds_carveout"));

    ctx.set_lds_carveout(50);
    auto v = ctx.to_value();
    EXPECT(v.contains("lds_carveout"));

    migraphx::gpu::context loaded;
    loaded.from_value(v);
    EXPECT(loaded.get_lds_carveout() == 50);

    ctx.set_lds_carveout(0);
    loaded.from_value(ctx.to_value());
    EXPECT(loaded.get_lds_carveout() == 0);

    loaded.from_value(migraphx::gpu::context{0, 1}.to_value());
    EXPECT(loaded.get_lds_carveout() == -1);
}

// And for the numCTAs and warp-specialization requests, which are saved only when not the default
TEST_CASE(gpu_context_serialize_mlir_requests)
{
    using migraphx::gpu::warp_specialize_mode;
    migraphx::gpu::context ctx{0, 1};
    EXPECT(not ctx.to_value().contains("mlir_num_ctas"));
    EXPECT(not ctx.to_value().contains("mlir_warp_specialize"));

    ctx.set_mlir_num_ctas(4);
    ctx.set_mlir_warp_specialize(warp_specialize_mode::force);
    auto v = ctx.to_value();
    EXPECT(v.contains("mlir_num_ctas"));
    EXPECT(v.contains("mlir_warp_specialize"));

    migraphx::gpu::context loaded;
    loaded.from_value(v);
    EXPECT(loaded.get_mlir_num_ctas() == 4);
    EXPECT(loaded.get_mlir_warp_specialize() == warp_specialize_mode::force);

    // 0 is a request too (leave the cluster sizes to rocMLIR), unlike the default of 1
    ctx.set_mlir_num_ctas(0);
    loaded.from_value(ctx.to_value());
    EXPECT(loaded.get_mlir_num_ctas() == 0);

    loaded.from_value(migraphx::gpu::context{0, 1}.to_value());
    EXPECT(loaded.get_mlir_num_ctas() == 1);
    EXPECT(loaded.get_mlir_warp_specialize() == warp_specialize_mode::off);
}

TEST_CASE(gpu_context_create_streams)
{
    migraphx::gpu::context ctx{0, 1};
    ctx.create_streams(2);
    EXPECT(ctx.get_current_device().nstreams() == 3);
    ctx.create_streams(0);
    EXPECT(ctx.get_current_device().nstreams() == 3);
}

TEST_CASE(context_queue)
{
    migraphx::context ctx = migraphx::gpu::context{0, 3};
    // unsafe_get() avoids a type-mismatch throw if MIGRAPHX_ENABLE_NULL_STREAM
    // is set: context::get_queue() returns an untyped any_ptr when the bound
    // stream is nullptr, so get<hipStream_t>() would not yield "false".
    EXPECT(ctx.get_queue().unsafe_get() != nullptr);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
