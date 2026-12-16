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
#include <migraphx/serialize.hpp>
#include <migraphx/msgpack.hpp>
#include <migraphx/float_equal.hpp>
#include <migraphx/functional.hpp>
#include <test.hpp>

#include <numeric>
#include <map>
#include <vector>

struct empty_type
{
};
struct reflectable_type
{
    enum simple_enum
    {
        simple1,
        simple2,
        simple3
    };
    enum class class_enum
    {
        class1,
        class2,
        class3
    };
    std::vector<std::size_t> ints = {};
    std::string name              = "";
    float fvalue                  = 0.0;
    empty_type et{};
    simple_enum se = simple1;
    class_enum ce  = class_enum::class1;

    struct nested_type
    {
        int value;
        template <class Self, class F>
        static auto reflect(Self& self, F f)
        {
            return migraphx::pack(f(self.value, "value"));
        }
    };
    std::vector<nested_type> nested_types                 = {};
    std::tuple<int, nested_type, std::string> tuple_items = std::make_tuple(0, nested_type{0}, "");
    migraphx::optional<int> opt_value                     = migraphx::nullopt;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return migraphx::pack(f(self.ints, "ints"),
                              f(self.name, "name"),
                              f(self.fvalue, "fvalue"),
                              f(self.et, "et"),
                              f(self.se, "se"),
                              f(self.ce, "ce"),
                              f(self.nested_types, "nested_types"),
                              f(self.tuple_items, "tuple_items"));
    }
};

TEST_CASE(serialize_reflectable_type)
{
    reflectable_type t1{{1, 2},
                        "hello",
                        1.0,
                        {},
                        reflectable_type::simple1,
                        reflectable_type::class_enum::class2,
                        {{1}, {2}},
                        {5, {4}, "hello"},
                        {migraphx::nullopt}};
    migraphx::value v1  = migraphx::to_value(t1);
    reflectable_type t2 = migraphx::from_value<reflectable_type>(v1);
    migraphx::value v2  = migraphx::to_value(t2);
    migraphx::value v3  = migraphx::to_value(reflectable_type{});

    EXPECT(v1 == v2);
    EXPECT(v1 != v3);
    EXPECT(v2 != v3);
}

TEST_CASE(serialize_empty_array)
{
    std::vector<std::size_t> ints = {};
    migraphx::value v             = migraphx::to_value(ints);
    EXPECT(v.is_array());
    EXPECT(v.empty());
    v.push_back(1);
    EXPECT(v.size() == 1);
    EXPECT(v.front().to<int>() == 1);
}

struct empty_struct
{
    template <class Self, class F>
    static auto reflect(Self&, F)
    {
        return migraphx::pack();
    }
};

TEST_CASE(serialize_empty_struct)
{
    empty_struct es{};
    migraphx::value v = migraphx::to_value(es);
    EXPECT(v.is_object());
    EXPECT(v.empty());
    v["a"] = 1;
    EXPECT(v.size() == 1);
    EXPECT(v.at("a").to<int>() == 1);
}

TEST_CASE(serialize_empty_optional)
{
    migraphx::optional<int> x{};
    migraphx::value v = migraphx::to_value(x);
    EXPECT(v.is_null());
}

TEST_CASE(serialize_optional)
{
    migraphx::optional<int> x{2};
    migraphx::value v = migraphx::to_value(x);
    EXPECT(v.is_int64());
    EXPECT(v.to<int>() == 2);
}

TEST_CASE(serialize_map)
{
    std::map<int, int> m = {{1, 1}, {2, 4}, {3, 9}};
    migraphx::value v    = migraphx::to_value(m);
    EXPECT(v.is_array());
    EXPECT(m == migraphx::from_value<std::map<int, int>>(v));
}

TEST_CASE(serialize_invalid_map1)
{
    migraphx::value v = {{1, 1}, {2, 4}, {3, 9, 27}};
    EXPECT(test::throws([&] { migraphx::from_value<std::map<int, int>>(v); }));
}

TEST_CASE(serialize_invalid_map2)
{
    migraphx::value v = 2;
    EXPECT(test::throws([&] { migraphx::from_value<std::map<int, int>>(v); }));
}

TEST_CASE(serialize_struct_to_map)
{
    migraphx::value v = migraphx::to_value(reflectable_type{});
    EXPECT(v.is_object());
    std::map<std::string, migraphx::value> m;
    migraphx::from_value(v, m);
    EXPECT(m.size() == v.size());
}

TEST_CASE(serialize_vector_value)
{
    std::vector<migraphx::value> x = {{1}, {2}};
    migraphx::value v              = migraphx::to_value(x);
    EXPECT(x == migraphx::from_value<std::vector<migraphx::value>>(v));
}

TEST_CASE(from_value_binary)
{
    std::vector<std::uint8_t> data(10);
    std::iota(data.begin(), data.end(), 0);

    migraphx::value v = migraphx::value::binary{data};

    auto out = migraphx::from_value<migraphx::value::binary>(v);
    EXPECT(out == data);
}

TEST_CASE(to_value_initializer_list_int)
{
    auto v = migraphx::to_value({1, 2, 3});
    EXPECT(v.is_array());
    EXPECT(v.size() == 3);
    EXPECT(v[0].to<int>() == 1);
    EXPECT(v[1].to<int>() == 2);
    EXPECT(v[2].to<int>() == 3);
}

TEST_CASE(to_value_initializer_list_double)
{
    auto v = migraphx::to_value({1.5, 2.5, 3.5});
    EXPECT(v.is_array());
    EXPECT(v.size() == 3);
    EXPECT(migraphx::float_equal(v[0].to<double>(), 1.5));
    EXPECT(migraphx::float_equal(v[1].to<double>(), 2.5));
    EXPECT(migraphx::float_equal(v[2].to<double>(), 3.5));
}

TEST_CASE(to_value_initializer_list_string)
{
    auto v = migraphx::to_value({std::string("hello"), std::string("world")});
    EXPECT(v.is_array());
    EXPECT(v.size() == 2);
    EXPECT(v[0].to<std::string>() == "hello");
    EXPECT(v[1].to<std::string>() == "world");
}

TEST_CASE(to_value_initializer_list_empty)
{
    auto v = migraphx::to_value(std::initializer_list<int>{});
    EXPECT(v.is_array());
    EXPECT(v.size() == 0);
}

TEST_CASE(to_value_initializer_list_single)
{
    auto v = migraphx::to_value({42});
    EXPECT(v.is_array());
    EXPECT(v.size() == 1);
    EXPECT(v[0].to<int>() == 42);
}

TEST_CASE(to_value_initializer_list_matches_vector)
{
    auto v1 = migraphx::to_value({10, 20, 30});
    auto v2 = migraphx::to_value(std::vector<int>{10, 20, 30});
    EXPECT(v1 == v2);
}

TEST_CASE(to_value_initializer_list_roundtrip)
{
    auto v   = migraphx::to_value({5, 10, 15, 20});
    auto vec = migraphx::from_value<std::vector<int>>(v);
    EXPECT(vec == std::vector<int>{5, 10, 15, 20});
}

TEST_CASE(serialize_default_context_matches_context_free)
{
    reflectable_type t1{{1, 2},
                        "hello",
                        1.0,
                        {},
                        reflectable_type::simple2,
                        reflectable_type::class_enum::class3,
                        {{1}, {2}},
                        {5, {4}, "hello"},
                        {3}};
    migraphx::serialize_context sctx;
    migraphx::value v1  = migraphx::to_value(t1, sctx);
    reflectable_type t2 = migraphx::from_value<reflectable_type>(v1, sctx);
    EXPECT(v1 == migraphx::to_value(t1));
    EXPECT(migraphx::to_value(t2) == v1);
    EXPECT(migraphx::to_value(empty_struct{}, sctx) == migraphx::to_value(empty_struct{}));
    EXPECT(migraphx::to_value(std::vector<int>{1, 2}, sctx) ==
           migraphx::to_value(std::vector<int>{1, 2}));
}

struct reflect_and_member_value
{
    int x = 0;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return migraphx::pack(f(self.x, "x"));
    }

    migraphx::value to_value() const
    {
        migraphx::value result;
        result["member"] = x;
        return result;
    }
    void from_value(const migraphx::value& v) { x = v.at("member").to<int>() + 1; }
};

TEST_CASE(serialize_context_member_outranks_reflection)
{
    migraphx::serialize_context sctx;
    reflect_and_member_value r{3};
    auto v = migraphx::to_value(r, sctx);
    EXPECT(v == migraphx::to_value(r));
    EXPECT(v.contains("member"));
    EXPECT(not v.contains("x"));
    EXPECT(migraphx::from_value<reflect_and_member_value>(v, sctx).x == 4);
}

struct binary_member_type
{
    migraphx::value::binary data{};
    int n = 0;

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return migraphx::pack(f(self.data, "data"), f(self.n, "n"));
    }
};

TEST_CASE(binary_to_value_is_binary)
{
    migraphx::value::binary b{std::vector<std::uint8_t>{1, 2, 3, 255}};
    auto v = migraphx::to_value(b);
    EXPECT(v.is_binary());
    EXPECT(migraphx::from_value<migraphx::value::binary>(v) == b);
}

TEST_CASE(binary_member_to_value_is_binary)
{
    binary_member_type x{migraphx::value::binary{std::vector<std::uint8_t>{7, 8, 9}}, 3};
    auto v = migraphx::to_value(x);
    EXPECT(v.at("data").is_binary());
    auto y = migraphx::from_value<binary_member_type>(v);
    EXPECT(y.data == x.data);
    EXPECT(y.n == 3);
    auto z = migraphx::from_value<binary_member_type>(v, migraphx::serialize_context{});
    EXPECT(z.data == x.data);
    // Programs are saved with a context, so that path must keep the binary whole too
    EXPECT(migraphx::to_value(x, migraphx::serialize_context{}).at("data").is_binary());
}

TEST_CASE(binary_from_byte_array)
{
    // Files saved before binaries were kept whole store them as an array of bytes
    migraphx::value v = {{"data", {7, 8, 9}}, {"n", 3}};
    migraphx::value::binary expected{std::vector<std::uint8_t>{7, 8, 9}};
    EXPECT(migraphx::from_value<binary_member_type>(v).data == expected);
    // Programs are loaded with a context, from msgpack
    auto w = migraphx::from_msgpack(migraphx::to_msgpack(v));
    EXPECT(migraphx::from_value<binary_member_type>(w, migraphx::serialize_context{}).data ==
           expected);
}

TEST_CASE(binary_from_json_bytes_object)
{
    // A binary printed as JSON, as print_py does, reaches python as an object holding its bytes
    migraphx::value bytes = migraphx::value::object{};
    bytes["bytes"]        = {7, 8, 9};
    migraphx::value v     = migraphx::value::object{};
    v["data"]             = bytes;
    v["n"]                = 3;
    migraphx::value::binary expected{std::vector<std::uint8_t>{7, 8, 9}};
    EXPECT(migraphx::from_value<binary_member_type>(v).data == expected);
    EXPECT(migraphx::from_value<binary_member_type>(v, migraphx::serialize_context{}).data ==
           expected);
}

struct value_member_type
{
    migraphx::value data{};
    migraphx::optional<migraphx::value> extra{};

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return migraphx::pack(f(self.data, "data"), f(self.extra, "extra"));
    }
};

TEST_CASE(value_member_from_value_drops_key)
{
    migraphx::value data  = {1, 2};
    migraphx::value extra = {3, 4};
    value_member_type x{data, extra};
    auto v = migraphx::to_value(x);
    auto y = migraphx::from_value<value_member_type>(v);
    EXPECT(y.data.get_key().empty());
    EXPECT(y.data == data);
    EXPECT(migraphx::has_value(y.extra));
    EXPECT(y.extra->get_key().empty());
    EXPECT(*y.extra == extra);

    auto z = migraphx::from_value<value_member_type>(v, migraphx::serialize_context{});
    EXPECT(z.data.get_key().empty());
    EXPECT(z.data == data);
    EXPECT(migraphx::has_value(z.extra));
    EXPECT(z.extra->get_key().empty());
    EXPECT(*z.extra == extra);
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
