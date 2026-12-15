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
#include <migraphx/dynamic_loader.hpp>
#include "test.hpp"

#ifndef _WIN32
#include <dlfcn.h>

// The helper library's constructor does a failed dlsym() lookup while it is being loaded, which
// leaves a stale dlerror() message pending after a successful dlopen(). That is not a load
// failure, so dynamic_loader must not throw (this is what happens when a HIP library is loaded
// while rocprofiler-register finds no profiler tool). The helper is next to the test executable,
// in the build tree and in the installed tests, so it is found relative to the executable.
TEST_CASE(load_ignores_stale_dlerror)
{
    auto lib = migraphx::dynamic_loader::try_load(
        migraphx::fs::canonical("/proc/self/exe").parent_path() / MIGRAPHX_TEST_STALE_DLERROR_LIB);
    EXPECT(bool{lib});
    EXPECT(lib->get_symbol("migraphx_test_stale_dlerror_marker") != nullptr);
}

TEST_CASE(load_clears_stale_dlerror)
{
    auto lib = migraphx::dynamic_loader::try_load(
        migraphx::fs::canonical("/proc/self/exe").parent_path() / MIGRAPHX_TEST_STALE_DLERROR_LIB);
    EXPECT(bool{lib});
    EXPECT(dlerror() == nullptr);
}

TEST_CASE(load_missing_library_throws)
{
    EXPECT(test::throws([] { migraphx::dynamic_loader{"libmigraphx_not_a_library.so"}; }));
}

TEST_CASE(get_missing_symbol_throws)
{
    auto lib = migraphx::dynamic_loader::try_load(
        migraphx::fs::canonical("/proc/self/exe").parent_path() / MIGRAPHX_TEST_STALE_DLERROR_LIB);
    EXPECT(bool{lib});
    EXPECT(test::throws([&] { lib->get_symbol("migraphx_symbol_that_does_not_exist"); }));
}
#endif

int main(int argc, const char* argv[]) { test::run(argc, argv); }
