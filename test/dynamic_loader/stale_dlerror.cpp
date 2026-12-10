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
#include <dlfcn.h>

namespace {

// Mimics rocprofiler-register, which is pulled in when a HIP library is loaded: it looks up the
// optional rocprofiler_configure symbol with dlsym(), and the failed lookup leaves an error
// message pending in dlerror() even though the dlopen() of this library succeeds.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wglobal-constructors"
#endif
__attribute__((constructor)) void lookup_missing_symbol()
{
    // Keep the result so dlsym() is not a tail call, glibc uses the return address to find the
    // calling object.
    const void* const symbol = dlsym(RTLD_DEFAULT, "migraphx_symbol_that_does_not_exist");
    asm volatile("" : : "r"(symbol) : "memory");
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif

} // namespace

extern "C" __attribute__((visibility("default"))) int migraphx_test_stale_dlerror_marker()
{
    return 1;
}
