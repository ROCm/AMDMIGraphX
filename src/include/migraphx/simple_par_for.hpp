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
#ifndef MIGRAPHX_GUARD_RTGLIB_SIMPLE_PAR_FOR_HPP
#define MIGRAPHX_GUARD_RTGLIB_SIMPLE_PAR_FOR_HPP

#include <thread>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <vector>
#include <cassert>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct joinable_thread : std::thread
{
    template <class... Xs>
    joinable_thread(Xs&&... xs) : std::thread(std::forward<Xs>(xs)...) // NOLINT
    {
    }

    joinable_thread& operator=(joinable_thread&& other) = default;
    joinable_thread(joinable_thread&& other)            = default;

    ~joinable_thread()
    {
        if(this->joinable())
            this->join();
    }
};

template <class F>
auto thread_invoke(std::size_t i, std::size_t tid, F f) -> decltype(f(i, tid))
{
    f(i, tid);
}

template <class F>
auto thread_invoke(std::size_t i, std::size_t, F f) -> decltype(f(i))
{
    f(i);
}

// Runs f over [start, last), capturing the first exception thrown
template <class F>
void thread_invoke_range(std::size_t start,
                         std::size_t last,
                         std::size_t tid,
                         const F& f,
                         std::exception_ptr& eptr,
                         std::mutex& eptr_mutex)
{
    try
    {
        for(std::size_t i = start; i < last; i++)
        {
            thread_invoke(i, tid, f);
        }
    }
    catch(...)
    {
        std::lock_guard<std::mutex> lock(eptr_mutex);
        if(eptr == nullptr)
            eptr = std::current_exception();
    }
}

// Runs f over [0, n) on the given number of threads. An exception thrown on a
// worker thread is captured and returned after all threads are joined.
template <class F>
std::exception_ptr simple_par_for_threads(std::size_t n, std::size_t threadsize, F f)
{
    std::exception_ptr eptr;
    std::mutex eptr_mutex;
    {
        std::vector<joinable_thread> threads(threadsize);
// Using const here causes gcc 5 to ICE
#if(!defined(__GNUC__) || __GNUC__ != 5)
        const
#endif
            std::size_t grainsize = std::ceil(static_cast<double>(n) / threads.size());

        std::size_t work = 0;
        std::size_t tid  = 0;
        std::generate(threads.begin(), threads.end(), [=, &work, &tid, &eptr, &eptr_mutex] {
            auto result = joinable_thread([=, &eptr, &eptr_mutex] {
                thread_invoke_range(work, std::min(n, work + grainsize), tid, f, eptr, eptr_mutex);
            });
            work += grainsize;
            ++tid;
            return result;
        });
        assert(work >= n);
    }
    return eptr;
}

template <class F>
void simple_par_for_impl(std::size_t n, std::size_t threadsize, F f)
{
    if(threadsize <= 1)
    {
        for(std::size_t i = 0; i < n; i++)
            thread_invoke(i, 0, f);
    }
    else
    {
        auto eptr = simple_par_for_threads(n, threadsize, f);
        if(eptr)
            std::rethrow_exception(eptr);
    }
}

template <class F>
void simple_par_for(std::size_t n, std::size_t min_grain, F f)
{
    const auto threadsize = std::min<std::size_t>(std::thread::hardware_concurrency(),
                                                  n / std::max<std::size_t>(1, min_grain));
    simple_par_for_impl(n, threadsize, f);
}

template <class F>
void simple_par_for(std::size_t n, F f)
{
    const int min_grain = 8;
    simple_par_for(n, min_grain, f);
}

template <class F>
void simple_par_for_dynamic_impl(std::size_t n, std::size_t threadsize, F f)
{
    assert(threadsize > 0);
    std::atomic<std::size_t> next{0};
    // One index for each thread, which runs until no thread has indices left to take
    simple_par_for_impl(threadsize, threadsize, [&](std::size_t, std::size_t tid) {
        try
        {
            for(auto i = next++; i < n; i = next++)
                thread_invoke(i, tid, f);
        }
        catch(...)
        {
            // Leaves nothing for the other threads to take, so they stop as well
            next = n;
            throw;
        }
    });
}

// Runs f over [0, n) like simple_par_for, but a thread takes the next index each time it
// finishes one, where simple_par_for gives every thread an equal share up front. Use it when
// the indices take different amounts of time and each is long enough to outweigh an atomic
// update.
template <class F>
void simple_par_for_dynamic(std::size_t n, F f)
{
    const auto threadsize = std::min<std::size_t>(std::thread::hardware_concurrency(), n);
    simple_par_for_dynamic_impl(n, std::max<std::size_t>(1, threadsize), f);
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
