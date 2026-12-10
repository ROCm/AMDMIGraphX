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
#ifndef MIGRAPHX_GUARD_MIGRAPHLIB_EXECUTION_ENV_HPP
#define MIGRAPHX_GUARD_MIGRAPHLIB_EXECUTION_ENV_HPP

#include <functional>
#include <vector>
#include <migraphx/any_ptr.hpp>
#include <migraphx/instruction_ref.hpp>
#include <migraphx/argument.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct execution_environment
{
    any_ptr queue                                                                  = any_ptr{};
    bool async                                                                     = false;
    std::function<void(instruction_ref, const argument&)> trace                    = nullptr;
    std::function<optional<argument>(instruction_ref, const argument&)> substitute = nullptr;
    /// Chooses the instructions whose inputs `trace_inputs` receives. Null selects all of them.
    std::function<bool(instruction_ref)> select_inputs = nullptr;
    /// Called right before a selected instruction runs, with host copies of its inputs (same
    /// order as `instruction::inputs`; an input without data is passed as it is). The inputs
    /// of an instruction that is not selected are not copied.
    std::function<void(instruction_ref, const std::vector<argument>&)> trace_inputs = nullptr;
};

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif /* MIGRAPHX_GUARD_MIGRAPHLIB_EXECUTION_ENV_HPP */
