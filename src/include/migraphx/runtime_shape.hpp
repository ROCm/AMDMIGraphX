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
#ifndef MIGRAPHX_GUARD_MIGRAPHX_RUNTIME_SHAPE_HPP
#define MIGRAPHX_GUARD_MIGRAPHX_RUNTIME_SHAPE_HPP

#include <migraphx/config.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/module.hpp>

#include <optional>
#include <string>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

MIGRAPHX_EXPORT std::size_t fixed_dimension(const shape& s,
                                            std::size_t axis,
                                            const std::string& operation_name,
                                            const std::string& dimension_name);

MIGRAPHX_EXPORT std::optional<instruction_ref>
try_add_runtime_allocation(module& m,
                           shape::type_t type,
                           const std::vector<shape::dynamic_dimension>& dims,
                           const std::vector<instruction_ref>& shape_sources);

MIGRAPHX_EXPORT std::optional<instruction_ref>
try_add_runtime_reshape(module& m,
                        instruction_ref input,
                        const std::vector<shape::dynamic_dimension>& dims,
                        const std::vector<instruction_ref>& shape_sources);

MIGRAPHX_EXPORT std::optional<instruction_ref>
try_insert_runtime_reshape(module& m,
                           instruction_ref ins,
                           instruction_ref input,
                           const std::vector<shape::dynamic_dimension>& dims,
                           const std::vector<instruction_ref>& shape_sources);

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
