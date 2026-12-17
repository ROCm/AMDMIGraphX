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
#include <migraphx/make_op.hpp>
#include <migraphx/register_op.hpp>
#include <algorithm>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

operation make_op(const std::string& name) { return load_op(name); }

// Overwrites the fields of w, the value of operator name, with the fields for_each passes
template <class F>
static void merge_fields(value& w, const std::string& name, F for_each)
{
    for_each([&](const auto& key, const auto& x) {
        if(not w.contains(key))
            // NOLINTNEXTLINE(performance-inefficient-string-concatenation)
            MIGRAPHX_THROW("No key '" + key + "' in " + name);
        w.at(key) = x;
    });
}

template <class F>
static operation make_op_generic(const std::string& name, F for_each, const serialize_context& sctx)
{
    auto op = load_op(name);
    value w = op.to_value();
    merge_fields(w, name, for_each);
    op.from_value(w, sctx);
    return op;
}

operation make_op(const std::string& name,
                  const std::initializer_list<std::pair<std::string, value>>& v)
{
    return make_op_generic(
        name,
        [&](auto f) {
            for(auto&& [key, x] : v)
                f(key, x);
        },
        serialize_context{});
}

operation make_op_from_value(const std::string& name, const value& v)
{
    return make_op_from_value(name, v, serialize_context{});
}

operation make_op_from_value(const std::string& name, const value& v, const serialize_context& sctx)
{
    if(not(v.is_object() or (v.empty() and v.is_array())))
        MIGRAPHX_THROW("Value is not an object for make_op: " + name);
    // A value saved from the same operator has exactly its fields, so read it directly rather
    // than copying every field into a merged value first
    auto op = load_op(name);
    auto w  = op.to_value();
    if(v.size() == w.size() and
       std::all_of(w.begin(), w.end(), [&](const value& x) { return v.contains(x.get_key()); }))
    {
        // An operator without fields is saved as an empty array rather than an object, so it reads
        // its own empty value instead
        op.from_value(w.empty() ? w : v, sctx);
        return op;
    }
    merge_fields(w, name, [&](auto f) {
        for(auto&& x : v)
            f(x.get_key(), x);
    });
    op.from_value(w, sctx);
    return op;
}

operation make_json_op(const std::string& name, const std::string& s)
{
    return make_op(name, from_json_string(convert_to_json(s)));
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
