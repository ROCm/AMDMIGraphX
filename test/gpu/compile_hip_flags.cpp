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

#include <test.hpp>
#include <migraphx/gpu/compile_hip.hpp>
#include <cstdlib>
#include <string>

// MIGRAPHX_GPU_HIP_FLAGS is set in main, before the first call. It is read once per process.
TEST_CASE(quoted_hip_flag_stays_one_argument)
{
    auto options                            = migraphx::gpu::compile_hip_options({}, "gfx908");
    const std::vector<std::string> expected = {"-I/opt/custom headers",
                                               "-DNAME=1",
                                               "-I/opt/third headers",
                                               "-DSTR=\"a b\"",
                                               "-DX=\"q\"",
                                               ""};
    EXPECT(options.size() >= expected.size());
    EXPECT(std::vector<std::string>(options.end() - expected.size(), options.end()) == expected);
}

int main(int argc, const char* argv[])
{
    // Shell-style quoting that compile_hip_options must split into whole arguments. This is set
    // here and not with the ctest ENVIRONMENT property because the installed test package
    // rewrites that property inside plain double quotes, which truncates a value containing quotes.
    const char* flags = R"(-I"/opt/custom headers" -DNAME=1 -I/opt/third\ headers )"
                        R"('-DSTR="a b"' "-DX=\"q\"" "")";
#ifdef _WIN32
    _putenv_s("MIGRAPHX_GPU_HIP_FLAGS", flags);
#else
    setenv("MIGRAPHX_GPU_HIP_FLAGS", flags, 1);
#endif
    test::run(argc, argv);
}
