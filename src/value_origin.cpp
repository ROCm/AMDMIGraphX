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
#include <migraphx/value_origin.hpp>
#include <migraphx/errors.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

std::string to_string(value_origin_status s)
{
    switch(s)
    {
    case value_origin_status::verified_value: return "verified_value";
    case value_origin_status::identity_propagated: return "identity_propagated";
    case value_origin_status::transformed: return "transformed";
    }
    MIGRAPHX_THROW("VALUE_ORIGIN: unknown status");
}

value_origin_status value_origin_status_from_string(const std::string& s)
{
    if(s == "verified_value")
        return value_origin_status::verified_value;
    if(s == "identity_propagated")
        return value_origin_status::identity_propagated;
    if(s == "transformed")
        return value_origin_status::transformed;
    MIGRAPHX_THROW("VALUE_ORIGIN: unknown status '" + s + "'");
}

bool value_origin::same_value(const value_origin& other) const
{
    return scope == other.scope and name == other.name and output_index == other.output_index;
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
