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

#include <migraphx/register_target.hpp>
#include <migraphx/verify.hpp>
#include <onnx_test.hpp>

// The unrolled loop of loop_unroll_test.onnx runs 3 times, each adds the iteration number and one
// to the carried value and scans out its double. From 1 the carried value is 2, 4, 7.
TEST_CASE(loop_unroll_test)
{
    auto p = read_onnx("loop_unroll_test.onnx");
    p.compile(migraphx::make_target("ref"));

    migraphx::shape s{migraphx::shape::float_type, {1}};
    std::vector<float> acc_init{1.0f};
    migraphx::parameter_map pp;
    pp["acc_init"] = migraphx::argument(s, acc_init.data());
    auto results   = p.eval(pp);

    std::vector<float> carried;
    std::vector<float> scan;
    results.at(0).visit([&](auto v) { carried.assign(v.begin(), v.end()); });
    results.at(1).visit([&](auto v) { scan.assign(v.begin(), v.end()); });
    EXPECT(results.size() == 2);
    EXPECT(migraphx::verify::verify_rms_range(carried, std::vector<float>{7}));
    EXPECT(migraphx::verify::verify_rms_range(scan, std::vector<float>{4, 8, 14}));
}

TEST_CASE(loop_unroll_single_iteration_test)
{
    auto p = read_onnx("loop_unroll_single_iteration_test.onnx");
    p.compile(migraphx::make_target("ref"));

    migraphx::shape s{migraphx::shape::float_type, {1}};
    std::vector<float> acc_init{1.0f};
    migraphx::parameter_map pp;
    pp["acc_init"] = migraphx::argument(s, acc_init.data());
    auto results   = p.eval(pp);

    std::vector<float> carried;
    std::vector<float> scan;
    results.at(0).visit([&](auto v) { carried.assign(v.begin(), v.end()); });
    results.at(1).visit([&](auto v) { scan.assign(v.begin(), v.end()); });
    EXPECT(results.size() == 2);
    EXPECT(migraphx::verify::verify_rms_range(carried, std::vector<float>{2}));
    EXPECT(migraphx::verify::verify_rms_range(scan, std::vector<float>{4}));
}

// The same loop with its 3 iterations given as the trip count is run by the loop operator
TEST_CASE(loop_unroll_matches_trip_count_test)
{
    auto unrolled = read_onnx("loop_unroll_test.onnx");
    unrolled.compile(migraphx::make_target("ref"));
    auto counted = read_onnx("loop_unroll_trip_count_test.onnx");
    counted.compile(migraphx::make_target("ref"));

    migraphx::shape s{migraphx::shape::float_type, {1}};
    for(float value : {-3.0f, 0.0f, 1.0f, 2.5f})
    {
        std::vector<float> acc_init{value};
        migraphx::parameter_map pp;
        pp["acc_init"] = migraphx::argument(s, acc_init.data());
        auto a         = unrolled.eval(pp);
        auto b         = counted.eval(pp);

        EXPECT(a.size() == b.size());
        std::vector<float> a_carried;
        std::vector<float> b_carried;
        std::vector<float> a_scan;
        std::vector<float> b_scan;
        a.at(0).visit([&](auto v) { a_carried.assign(v.begin(), v.end()); });
        b.at(0).visit([&](auto v) { b_carried.assign(v.begin(), v.end()); });
        a.at(1).visit([&](auto v) { a_scan.assign(v.begin(), v.end()); });
        b.at(1).visit([&](auto v) { b_scan.assign(v.begin(), v.end()); });
        EXPECT(migraphx::verify::verify_rms_range(a_carried, b_carried));
        EXPECT(migraphx::verify::verify_rms_range(a_scan, b_scan));
    }
}

// The loop that is not unrolled has its scan output sized for the trip count cap, so it is only
// compared for the carried value, which does not depend on the cap.
TEST_CASE(loop_unroll_fallback_runs_test)
{
    auto p = read_onnx("loop_unroll_over_limit_test.onnx");
    p.compile(migraphx::make_target("ref"));

    migraphx::shape s{migraphx::shape::float_type, {1}};
    std::vector<float> acc_init{0.0f};
    migraphx::parameter_map pp;
    pp["acc_init"] = migraphx::argument(s, acc_init.data());
    auto results   = p.eval(pp);

    // 101 iterations: the value is the sum of (i + 1) for i in 0..100
    std::vector<float> carried;
    results.at(0).visit([&](auto v) { carried.assign(v.begin(), v.end()); });
    EXPECT(results.size() == 2);
    EXPECT(migraphx::verify::verify_rms_range(carried, std::vector<float>{5151}));
}
