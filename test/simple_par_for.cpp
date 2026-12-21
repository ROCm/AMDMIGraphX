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
#include <migraphx/par_for.hpp>
#include <migraphx/errors.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <numeric>
#include <vector>

#include <test.hpp>

TEST_CASE(par_for_runs_all)
{
    std::vector<int> data(64, 0);
    migraphx::par_for(data.size(), 1, [&](std::size_t i) { data[i] = 1; });
    EXPECT(std::all_of(data.begin(), data.end(), [](int x) { return x == 1; }));
}

TEST_CASE(par_for_exception_propagates)
{
    EXPECT(test::throws<migraphx::exception>(
        [] {
            migraphx::par_for(64, 1, [](std::size_t i) {
                if(i % 2 == 0)
                    MIGRAPHX_THROW("par_for_error");
            });
        },
        "par_for_error"));
}

TEST_CASE(par_for_exception_propagates_serial)
{
    EXPECT(test::throws<migraphx::exception>(
        [] {
            migraphx::par_for(4, 100, [](std::size_t i) {
                if(i == 2)
                    MIGRAPHX_THROW("par_for_error");
            });
        },
        "par_for_error"));
}

// How many times each index is run
static std::vector<int> count_dynamic_runs(std::size_t n, std::size_t threads)
{
    std::vector<std::atomic<int>> counts(n);
    migraphx::simple_par_for_dynamic_impl(n, threads, [&](std::size_t i) { counts[i]++; });
    return {counts.begin(), counts.end()};
}

TEST_CASE(par_for_dynamic_runs_each_index_once)
{
    EXPECT(count_dynamic_runs(1000, 4) == std::vector<int>(1000, 1));
    EXPECT(count_dynamic_runs(1000, 1) == std::vector<int>(1000, 1));
}

TEST_CASE(par_for_dynamic_fewer_indices_than_threads)
{
    EXPECT(count_dynamic_runs(3, 8) == std::vector<int>(3, 1));
    EXPECT(count_dynamic_runs(1, 8) == std::vector<int>(1, 1));
    EXPECT(count_dynamic_runs(0, 8).empty());
}

TEST_CASE(par_for_dynamic_runs_all)
{
    std::vector<int> data(64, 0);
    migraphx::simple_par_for_dynamic(data.size(), [&](std::size_t i) { data[i] = 1; });
    EXPECT(std::all_of(data.begin(), data.end(), [](int x) { return x == 1; }));
    // No threads are needed for no indices
    migraphx::simple_par_for_dynamic(0, [&](std::size_t i) { data[i] = 0; });
    EXPECT(std::all_of(data.begin(), data.end(), [](int x) { return x == 1; }));
}

TEST_CASE(par_for_dynamic_passes_thread_id)
{
    const std::size_t threads = 4;
    std::vector<std::atomic<int>> counts(threads);
    std::atomic<bool> valid{true};
    migraphx::simple_par_for_dynamic_impl(1000, threads, [&](std::size_t, std::size_t tid) {
        if(tid < threads)
            counts[tid]++;
        else
            valid = false;
    });
    EXPECT(valid);
    EXPECT(std::accumulate(counts.begin(), counts.end(), 0) == 1000);
}

TEST_CASE(par_for_dynamic_does_not_wait_for_busy_thread)
{
    // The first index does not return until the others are done, so its thread cannot have
    // been given any of them up front
    const std::size_t n = 16;
    std::mutex m;
    std::condition_variable cv;
    std::size_t done = 0;
    bool finished    = false;
    migraphx::simple_par_for_dynamic_impl(n, 4, [&](std::size_t i) {
        std::unique_lock<std::mutex> lock(m);
        if(i == 0)
            finished = cv.wait_for(lock, std::chrono::seconds(60), [&] { return done == n - 1; });
        else
            done++;
        cv.notify_all();
    });
    EXPECT(finished);
    EXPECT(done == n - 1);
}

TEST_CASE(par_for_dynamic_exception_propagates)
{
    EXPECT(test::throws<migraphx::exception>(
        [] {
            migraphx::simple_par_for_dynamic_impl(64, 4, [](std::size_t i) {
                if(i % 2 == 0)
                    MIGRAPHX_THROW("par_for_error");
            });
        },
        "par_for_error"));
}

TEST_CASE(par_for_dynamic_exception_propagates_serial)
{
    EXPECT(test::throws<migraphx::exception>(
        [] {
            migraphx::simple_par_for_dynamic_impl(4, 1, [](std::size_t i) {
                if(i == 2)
                    MIGRAPHX_THROW("par_for_error");
            });
        },
        "par_for_error"));
}

TEST_CASE(par_for_dynamic_exception_stops_serial)
{
    // Nothing after the index that throws is run
    std::vector<int> data(8, 0);
    EXPECT(test::throws<migraphx::exception>(
        [&] {
            migraphx::simple_par_for_dynamic_impl(data.size(), 1, [&](std::size_t i) {
                if(i == 3)
                    MIGRAPHX_THROW("par_for_error");
                data[i] = 1;
            });
        },
        "par_for_error"));
    EXPECT(data == std::vector<int>{1, 1, 1, 0, 0, 0, 0, 0});
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
