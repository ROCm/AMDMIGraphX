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
#ifndef MIGRAPHX_GUARD_MIGRAPHLIB_VALUE_ORIGIN_HPP
#define MIGRAPHX_GUARD_MIGRAPHLIB_VALUE_ORIGIN_HPP

#include <migraphx/config.hpp>
#include <cstddef>
#include <string>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

/// How well an instruction result is known to be a named source value.
enum class value_origin_status
{
    /// The importer bound the name to the result of this instruction.
    verified_value,
    /// The result replaced the instruction that was verified, by a rewrite that keeps the logical
    /// value (same type and lengths).
    identity_propagated,
    /// The name was carried over by a rewrite that changed the type or the lengths. The values are
    /// not the named value; the name only says where they come from.
    transformed
};

MIGRAPHX_EXPORT std::string to_string(value_origin_status s);
/// Throws when the text is not the name of a status.
MIGRAPHX_EXPORT value_origin_status value_origin_status_from_string(const std::string& s);

/**
 * @brief The exact source value (for example an ONNX tensor) that an instruction result is.
 *
 * It is recorded by the importer when debug symbols are enabled, and only follows the
 * instruction through rewrites that keep the logical value. A name that was not bound this way is
 * never invented: fused or transformed results keep the (weaker) node-level debug symbols.
 */
struct MIGRAPHX_EXPORT value_origin
{
    /// Module that holds the value in the imported program, for example `main`.
    std::string scope;
    /// Name of the value in the source graph (for ONNX, the `node.output` name).
    std::string name;
    /// Index of the value among the outputs of the node that produced it.
    std::size_t output_index = 0;
    /// The node that produced the value (its name, or the generated unique id).
    std::string producer;
    value_origin_status status = value_origin_status::verified_value;

    /// True when both name the same source value; the status and the producer are not compared.
    bool same_value(const value_origin& other) const;
};

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif // MIGRAPHX_GUARD_MIGRAPHLIB_VALUE_ORIGIN_HPP
