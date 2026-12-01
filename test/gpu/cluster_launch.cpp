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
// code_object_op's cluster_size accessors, modeled on lds_carveout.cpp. These do not need a GPU.
#include <migraphx/gpu/code_object_op.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/stringutils.hpp>
#include <sstream>
#include <test.hpp>

namespace {
std::string print(const migraphx::gpu::code_object_op& op)
{
    std::stringstream ss;
    ss << op;
    return ss.str();
}
} // namespace

TEST_CASE(cluster_size_default)
{
    migraphx::gpu::code_object_op op;
    EXPECT(op.cluster_size == 1);
    EXPECT(not migraphx::contains(print(op), "cluster_size"));
}

// 1 (no cluster) is the default and records nothing, matching lds_carveout's -1
TEST_CASE(cluster_size_one_records_nothing)
{
    migraphx::gpu::code_object_op op;
    op.cluster_size = 1;
    EXPECT(op.cluster_size == 1);
}

TEST_CASE(cluster_size_set)
{
    migraphx::gpu::code_object_op op;
    op.cluster_size = 4;
    EXPECT(op.cluster_size == 4);
    EXPECT(migraphx::contains(print(op), "cluster_size"));
}

TEST_CASE(cluster_size_round_trip)
{
    migraphx::gpu::code_object_op op;
    op.symbol_name  = "kernel";
    op.cluster_size = 8;
    auto loaded     = migraphx::from_value<migraphx::gpu::code_object_op>(migraphx::to_value(op));
    EXPECT(loaded.cluster_size == 8);
    EXPECT(loaded.symbol_name == "kernel");

    migraphx::gpu::code_object_op unset;
    unset.symbol_name = "kernel";
    auto loaded_unset =
        migraphx::from_value<migraphx::gpu::code_object_op>(migraphx::to_value(unset));
    EXPECT(loaded_unset.cluster_size == 1);
}

// Both fields coexist and survive a round trip together, e.g. a clustered kernel with a carveout.
TEST_CASE(cluster_size_and_lds_carveout_together)
{
    migraphx::gpu::code_object_op op;
    op.cluster_size = 2;
    op.lds_carveout = 100;
    auto loaded     = migraphx::from_value<migraphx::gpu::code_object_op>(migraphx::to_value(op));
    EXPECT(loaded.cluster_size == 2);
    EXPECT(loaded.lds_carveout == 100);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
