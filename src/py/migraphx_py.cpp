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

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <migraphx/program.hpp>
#include <migraphx/program_verify.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/instruction_ref.hpp>
#include <migraphx/operation.hpp>
#include <migraphx/quantization.hpp>
#include <migraphx/autocast_fp8.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/ref/target.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/load_save.hpp>
#include <migraphx/register_target.hpp>
#include <migraphx/json.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/op/common.hpp>
#include <migraphx/op/builder/insert.hpp>
#include <migraphx/op/builder/op_builder.hpp>
#include <migraphx/float8.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/compile_modes.hpp>
#include <migraphx/version.h>
#include <migraphx/iterator_for.hpp>
#include <migraphx/logger.hpp>
#include <algorithm>
#include <iterator>
#ifdef HAVE_GPU
#include <migraphx/gpu/hip.hpp>
#endif
#ifdef MIGRAPHX_ENABLE_TENSORFLOW
#include <migraphx/tf.hpp>
#endif
#ifdef MIGRAPHX_ENABLE_ONNX
#include <migraphx/onnx.hpp>
#endif

using half   = migraphx::half;
namespace py = pybind11;

#ifdef __clang__
#define MIGRAPHX_PUSH_UNUSED_WARNING \
    _Pragma("clang diagnostic push") \
        _Pragma("clang diagnostic ignored \"-Wused-but-marked-unused\"")
#define MIGRAPHX_POP_WARNING _Pragma("clang diagnostic pop")
#else
#define MIGRAPHX_PUSH_UNUSED_WARNING
#define MIGRAPHX_POP_WARNING
#endif
#define MIGRAPHX_PYBIND11_MODULE(...) \
    MIGRAPHX_PUSH_UNUSED_WARNING      \
    PYBIND11_MODULE(__VA_ARGS__)      \
    MIGRAPHX_POP_WARNING

#define MIGRAPHX_PYTHON_GENERATE_SHAPE_ENUM(x, t) .value(#x, migraphx::shape::type_t::x)
namespace migraphx {

migraphx::value to_value(py::kwargs kwargs);
migraphx::value to_value(py::list lst);

template <class T, class F>
void visit_py(T x, F f)
{
    if(py::isinstance<py::kwargs>(x))
    {
        f(to_value(x.template cast<py::kwargs>()));
    }
    else if(py::isinstance<py::list>(x))
    {
        f(to_value(x.template cast<py::list>()));
    }
    else if(py::isinstance<py::bool_>(x))
    {
        f(x.template cast<bool>());
    }
    else if(py::isinstance<py::int_>(x) or py::hasattr(x, "__index__"))
    {
        f(x.template cast<int>());
    }
    else if(py::isinstance<py::float_>(x))
    {
        f(x.template cast<float>());
    }
    else if(py::isinstance<py::str>(x))
    {
        f(x.template cast<std::string>());
    }
    else if(py::isinstance<migraphx::shape::dynamic_dimension>(x))
    {
        f(migraphx::to_value(x.template cast<migraphx::shape::dynamic_dimension>()));
    }
    else
    {
        MIGRAPHX_THROW("VISIT_PY: Unsupported data type!");
    }
}

migraphx::value to_value(py::list lst)
{
    migraphx::value v = migraphx::value::array{};
    for(auto val : lst)
    {
        visit_py(val, [&](auto py_val) { v.push_back(py_val); });
    }

    return v;
}

migraphx::value to_value(py::kwargs kwargs)
{
    migraphx::value v = migraphx::value::object{};

    for(auto arg : kwargs)
    {
        auto&& key = py::str(arg.first);
        auto&& val = arg.second;
        visit_py(val, [&](auto py_val) { v[key] = py_val; });
    }
    return v;
}
} // namespace migraphx

namespace pybind11 {
namespace detail {

template <>
struct type_caster<migraphx::value::binary> : list_caster<migraphx::value::binary, std::uint8_t>
{
};

template <>
struct npy_format_descriptor<half>
{
    static std::string format()
    {
        // following: https://docs.python.org/3/library/struct.html#format-characters
        return "e";
    }
    static constexpr auto name() { return _("half"); }
};

template <>
struct npy_format_descriptor<migraphx::fp8::fp8e4m3fnuz>
{
    static std::string format()
    {
        // TODO: no standard format in numpy for fp8
        return "z";
    }
    static constexpr auto name() { return _("fp8e4m3fnuz"); }
};

template <>
struct npy_format_descriptor<migraphx::fp8::fp8e5m2fnuz>
{
    static std::string format()
    {
        // TODO: no standard format in numpy for fp8
        return "z";
    }
    static constexpr auto name() { return _("fp8e5m2fnuz"); }
};

template <>
struct npy_format_descriptor<migraphx::fp8::fp8e4m3fn>
{
    static std::string format()
    {
        // TODO: no standard format in numpy for fp8
        return "z";
    }
    static constexpr auto name() { return _("fp8e4m3fn"); }
};

template <>
struct npy_format_descriptor<migraphx::fp8::fp8e5m2>
{
    static std::string format()
    {
        // TODO: no standard format in numpy for fp8
        return "z";
    }
    static constexpr auto name() { return _("fp8e5m2"); }
};

template <>
struct npy_format_descriptor<migraphx::fp8::fp8e8m0fnu>
{
    static std::string format()
    {
        // TODO: no standard format in numpy for fp8
        return "z";
    }
    static constexpr auto name() { return _("fp8e8m0fnu"); }
};

template <>
struct npy_format_descriptor<migraphx::bf16>
{
    static std::string format()
    {
        // TODO: no standard format in numpy for bf16
        return "z";
    }
    static constexpr auto name() { return _("bf16"); }
};

} // namespace detail
} // namespace pybind11

template <class F>
void visit_type(const migraphx::shape& s, F f)
{
    s.visit_type(f);
}

template <class T, class F>
void visit(const migraphx::raw_data<T>& x, F f)
{
    x.visit(f);
}

template <class F>
void visit_types(F f)
{
    migraphx::shape::visit_types(f);
}

template <class T>
py::buffer_info to_buffer_info(T& x)
{
    migraphx::shape s = x.get_shape();
    assert(s.type() != migraphx::shape::tuple_type);
    if(s.dynamic())
        MIGRAPHX_THROW("MIGRAPHX PYTHON: dynamic shape argument passed to to_buffer_info");
    auto strides = s.strides();
    std::transform(
        strides.begin(), strides.end(), strides.begin(), [&](auto i) { return i * s.type_size(); });
    py::buffer_info b;
    visit_type(s, [&](auto as) {
        // migraphx use int8_t data to store bool type, we need to
        // explicitly specify the data type as bool for python
        if(s.type() == migraphx::shape::bool_type)
        {
            b = py::buffer_info(x.data(),
                                as.size(),
                                py::format_descriptor<bool>::format(),
                                s.ndim(),
                                s.lens(),
                                strides);
        }
        else
        {
            b = py::buffer_info(x.data(),
                                as.size(),
                                py::format_descriptor<decltype(as())>::format(),
                                s.ndim(),
                                s.lens(),
                                strides);
        }
    });
    return b;
}

py::object to_py_object(const migraphx::value& val)
{
    py::object result;

    val.visit_value([&](const auto& x) {
        if constexpr(std::is_same<std::decay_t<decltype(x)>, std::vector<migraphx::value>>{})
        {
            if(val.is_object())
            {
                py::dict py_dict;
                for(const auto& item : x)
                {
                    py_dict[py::str(item.get_key())] = to_py_object(item.without_key());
                }
                result = py_dict;
            }
            else
            {
                py::list py_list;
                for(const auto& item : x)
                {
                    py_list.append(to_py_object(item));
                }
                result = py_list;
            }
        }
        else
        {
            result = py::cast(x);
        }
    });

    return result;
}

std::vector<std::string> to_expression_strings(const std::vector<migraphx::sym::expr>& exprs)
{
    std::vector<std::string> strings;
    std::transform(exprs.begin(), exprs.end(), std::back_inserter(strings), [](const auto& e) {
        return e.to_string();
    });
    return strings;
}

migraphx::shape to_shape(const py::buffer_info& info)
{
    migraphx::shape::type_t t;
    std::size_t n = 0;
    // Unsupported pybuffer types lead to undefined behaviour when comparing with migraphx type enum
    if(info.format == "z")
    {
        MIGRAPHX_THROW(
            "MIGRAPHX PYTHON: Unsupported data type. For fp8 and bf16 literals try using "
            "migraphx.generate_argument with migraphx.add_literal");
    }
    visit_types([&](auto as) {
        if(info.format == py::format_descriptor<decltype(as())>::format() or
           (info.format == "l" and py::format_descriptor<decltype(as())>::format() == "q") or
           (info.format == "L" and py::format_descriptor<decltype(as())>::format() == "Q"))
        {
            t = as.type_enum();
            n = sizeof(as());
        }
        else if(info.format == "?" and py::format_descriptor<decltype(as())>::format() == "b")
        {
            t = migraphx::shape::bool_type;
            n = sizeof(bool);
        }
    });

    if(n == 0)
    {
        MIGRAPHX_THROW("MIGRAPHX PYTHON: Unsupported data type " + info.format);
    }

    auto strides = info.strides;
    std::transform(strides.begin(), strides.end(), strides.begin(), [&](auto i) -> std::size_t {
        return n > 0 ? i / n : 0;
    });

    // scalar support
    if(info.shape.empty())
    {
        return migraphx::shape{t};
    }
    else
    {
        return migraphx::shape{t, info.shape, strides};
    }
}

namespace {
struct py_macro
{
    std::string op_name;
    migraphx::value options;
};

migraphx::parameter_map to_parameter_map(const py::dict& params)
{
    migraphx::parameter_map result;
    std::transform(
        params.begin(), params.end(), std::inserter(result, result.end()), [](auto item) {
            auto key = item.first.template cast<std::string>();
            if(py::isinstance<migraphx::argument>(item.second))
                return std::make_pair(key, item.second.template cast<migraphx::argument>());
            py::buffer buffer    = item.second.template cast<py::buffer>();
            py::buffer_info info = buffer.request();
            return std::make_pair(key, migraphx::argument(to_shape(info), info.ptr));
        });
    return result;
}

} // namespace

MIGRAPHX_PYBIND11_MODULE(migraphx, m)
{
    py::class_<migraphx::shape> shape_cls(m, "shape");
    shape_cls
        .def(py::init([](py::kwargs kwargs) {
            auto v = migraphx::to_value(kwargs);
            auto t = migraphx::shape::parse_type(v.get("type", "float"));
            if(v.contains("dyn_dims"))
            {
                const auto& dims = v.at("dyn_dims");
                // make_symbolic_shape infers packed, standard strides when dyn_strides is omitted.
                if(not dims.empty() and dims.front().if_string() != nullptr)
                    return migraphx::shape::make_symbolic_shape(
                        t,
                        dims.to_vector<std::string>(),
                        v.get("dyn_strides", std::vector<std::string>{}));
                if(v.contains("dyn_strides") and not v.at("dyn_strides").empty())
                    MIGRAPHX_THROW("python api: shape: incorrect usage of object array `dyn_dims` "
                                   "and string array `dyn_strides`.");
                return migraphx::shape(
                    t, migraphx::from_value<std::vector<migraphx::shape::dynamic_dimension>>(dims));
            }
            auto lens = v.get<std::size_t>("lens", {1});
            if(lens.empty())
                return migraphx::shape(t);
            else if(v.contains("strides"))
                return migraphx::shape(t, lens, v.at("strides").to_vector<std::size_t>());
            else if(v.contains("permutation"))
                return migraphx::shape::from_permutation(
                    t, lens, v.at("permutation").to_vector<int64_t>());
            else
                return migraphx::shape(t, lens);
        }))
        .def("type", &migraphx::shape::type)
        .def("lens", &migraphx::shape::lens)
        .def("strides", &migraphx::shape::strides)
        .def("ndim", &migraphx::shape::ndim)
        .def("elements", &migraphx::shape::elements)
        .def("bytes", &migraphx::shape::bytes)
        .def("type_string", &migraphx::shape::type_string)
        .def("type_size", &migraphx::shape::type_size)
        .def("dyn_dims", &migraphx::shape::dyn_dims)
        .def("dyn_strides",
             [](const migraphx::shape& s) { return to_expression_strings(s.dyn_strides()); })
        .def("sub_shapes", &migraphx::shape::sub_shapes)
        .def("packed", &migraphx::shape::packed)
        .def("transposed", &migraphx::shape::transposed)
        .def("broadcasted", &migraphx::shape::broadcasted)
        .def("standard", &migraphx::shape::standard)
        .def("scalar", &migraphx::shape::scalar)
        .def("dynamic", &migraphx::shape::dynamic)
        .def("symbolic", &migraphx::shape::symbolic)
        .def("__eq__", std::equal_to<migraphx::shape>{})
        .def("__ne__", std::not_equal_to<migraphx::shape>{})
        .def("__repr__", [](const migraphx::shape& s) { return migraphx::to_string(s); });

    py::enum_<migraphx::shape::type_t>(shape_cls, "type_t")
        MIGRAPHX_SHAPE_VISIT_TYPES(MIGRAPHX_PYTHON_GENERATE_SHAPE_ENUM);

    py::class_<migraphx::shape::dynamic_dimension>(shape_cls, "dynamic_dimension")
        .def(py::init<>())
        .def(py::init<std::size_t, std::size_t>())
        .def(py::init<std::size_t, std::size_t, std::set<std::size_t>>())
        .def(py::init([](const std::string& expression,
                         const std::unordered_map<std::string, migraphx::shape::dynamic_dimension>&
                             symbols) {
                 return migraphx::shape::make_symbolic_dynamic_dimension(expression, symbols);
             }),
             py::arg("expression"),
             py::arg("symbols") =
                 std::unordered_map<std::string, migraphx::shape::dynamic_dimension>{})
        .def_property_readonly("expression",
                               [](const migraphx::shape::dynamic_dimension& d) -> py::object {
                                   if(not d.is_symbolic())
                                       return py::none();
                                   return py::cast(d.sym_expr.to_string());
                               })
        .def_property_readonly(
            "min", [](const migraphx::shape::dynamic_dimension& d) { return d.get_interval().min; })
        .def_property_readonly(
            "max", [](const migraphx::shape::dynamic_dimension& d) { return d.get_interval().max; })
        .def_property_readonly(
            "optimals",
            [](const migraphx::shape::dynamic_dimension& d) { return d.get_optimals(); })
        .def("is_fixed", &migraphx::shape::dynamic_dimension::is_fixed)
        .def("is_symbolic", &migraphx::shape::dynamic_dimension::is_symbolic);

    py::class_<migraphx::argument>(m, "argument", py::buffer_protocol())
        .def_buffer([](migraphx::argument& x) -> py::buffer_info { return to_buffer_info(x); })
        // The argument only stores a pointer into the buffer, so keep the buffer object alive
        // for as long as the argument exists.
        .def(py::init([](py::buffer b) {
                 py::buffer_info info = b.request();
                 return migraphx::argument(to_shape(info), info.ptr);
             }),
             py::keep_alive<1, 2>())
        .def("get_shape", &migraphx::argument::get_shape)
        .def("data_ptr",
             [](migraphx::argument& x) { return reinterpret_cast<std::uintptr_t>(x.data()); })
        .def("tolist",
             [](migraphx::argument& x) {
                 py::list l{x.get_shape().elements()};
                 visit(x, [&](auto data) { l = py::cast(data.to_vector()); });
                 return l;
             })
        .def_static(
            "save",
            [](const migraphx::argument& a, const std::string& filename) {
                migraphx::save_argument(a, filename);
            },
            "Save argument to a file encoded in msgpack format",
            py::arg("arg"),
            py::arg("filename"))
        .def_static(
            "load",
            [](const std::string& filename) { return migraphx::load_argument(filename); },
            "Load argument from a file encoded in msgpack format",
            py::arg("filename"))
        .def("__eq__", std::equal_to<migraphx::argument>{})
        .def("__ne__", std::not_equal_to<migraphx::argument>{})
        .def("__repr__", [](const migraphx::argument& x) { return migraphx::to_string(x); });

    py::class_<migraphx::target>(m, "target");

    py::class_<migraphx::instruction_ref>(m, "instruction_ref")
        .def("shape", [](migraphx::instruction_ref i) { return i->get_shape(); })
        .def("op", [](migraphx::instruction_ref i) { return i->get_operator(); })
        .def("inputs", [](migraphx::instruction_ref i) { return i->inputs(); })
        .def("outputs", [](migraphx::instruction_ref i) { return i->outputs(); })
        .def("name", [](migraphx::instruction_ref i) { return i->name(); })
        .def("get_literal",
             [](migraphx::instruction_ref i) { return i->get_literal().get_argument(); })
        .def("get_debug_symbols",
             [](migraphx::instruction_ref i) { return i->get_debug_symbols(); })
        .def(py::hash(py::self))
        .def(py::self == py::self)
        .def(py::self != py::self);

    py::class_<migraphx::module, std::unique_ptr<migraphx::module, py::nodelete>>(m, "module")
        .def("print", [](const migraphx::module& mm) { std::cout << mm << std::endl; })
        .def(
            "add_instruction",
            [](migraphx::module& mm,
               const migraphx::operation& op,
               std::vector<migraphx::instruction_ref>& args,
               std::vector<migraphx::module*>& mod_args,
               const std::vector<std::string>& debug_symbols) {
                auto ins = mm.add_instruction(op, args, mod_args);
                if(not debug_symbols.empty())
                    mm.add_debug_symbols(ins, {debug_symbols.begin(), debug_symbols.end()});
                return ins;
            },
            py::arg("op"),
            py::arg("args"),
            py::arg("mod_args")      = std::vector<migraphx::module*>{},
            py::arg("debug_symbols") = std::vector<std::string>{})
        .def(
            "add_literal",
            [](migraphx::module& mm,
               migraphx::argument a,
               const std::vector<std::string>& debug_symbols) {
                auto ins =
                    mm.add_literal(migraphx::literal::from_raw_buffer(a.get_shape(), a.data()));
                if(not debug_symbols.empty())
                    mm.add_debug_symbols(ins, {debug_symbols.begin(), debug_symbols.end()});
                return ins;
            },
            py::arg("data"),
            py::arg("debug_symbols") = std::vector<std::string>{})
        .def(
            "add_literal",
            [](migraphx::module& mm,
               py::buffer data,
               const std::vector<std::string>& debug_symbols) {
                py::buffer_info info = data.request();
                auto literal_shape   = to_shape(info);
                auto ins             = mm.add_literal(migraphx::literal::from_raw_buffer(
                    literal_shape, reinterpret_cast<char*>(info.ptr)));
                if(not debug_symbols.empty())
                    mm.add_debug_symbols(ins, {debug_symbols.begin(), debug_symbols.end()});
                return ins;
            },
            py::arg("data"),
            py::arg("debug_symbols") = std::vector<std::string>{})
        .def(
            "add_parameter",
            [](migraphx::module& mm,
               const std::string& name,
               const migraphx::shape shape,
               const std::vector<std::string>& debug_symbols) {
                auto ins = mm.add_parameter(name, shape);
                if(not debug_symbols.empty())
                    mm.add_debug_symbols(ins, {debug_symbols.begin(), debug_symbols.end()});
                return ins;
            },
            py::arg("name"),
            py::arg("shape"),
            py::arg("debug_symbols") = std::vector<std::string>{})
        .def(
            "add_return",
            [](migraphx::module& mm,
               std::vector<migraphx::instruction_ref>& args,
               const std::vector<std::string>& debug_symbols) {
                auto ins = mm.add_return(args);
                if(not debug_symbols.empty())
                    mm.add_debug_symbols(ins, {debug_symbols.begin(), debug_symbols.end()});
                return ins;
            },
            py::arg("args"),
            py::arg("debug_symbols") = std::vector<std::string>{})
        .def(
            "replace_return",
            [](migraphx::module& mm,
               std::vector<migraphx::instruction_ref>& args,
               const std::vector<std::string>& debug_symbols) {
                auto ins = mm.replace_return(args);
                if(not debug_symbols.empty())
                    mm.add_debug_symbols(ins, {debug_symbols.begin(), debug_symbols.end()});
                return ins;
            },
            py::arg("args"),
            py::arg("debug_symbols") = std::vector<std::string>{})
        .def(
            "add_macro",
            [](migraphx::module& mm,
               const py_macro& mac,
               std::vector<migraphx::instruction_ref>& args,
               std::vector<migraphx::module*>& mod_args,
               const std::vector<std::string>& debug_symbols) {
                auto result =
                    migraphx::op::builder::add(mac.op_name, mm, args, mod_args, mac.options);
                if(not debug_symbols.empty())
                {
                    std::set<std::string> syms{debug_symbols.begin(), debug_symbols.end()};
                    for(auto ins : migraphx::get_added_instructions(args, result))
                        mm.add_debug_symbols(ins, syms);
                }
                return result;
            },
            py::arg("macro"),
            py::arg("args"),
            py::arg("mod_args")      = std::vector<migraphx::module*>{},
            py::arg("debug_symbols") = std::vector<std::string>{})
        .def(
            "insert_macro",
            [](migraphx::module& mm,
               migraphx::instruction_ref ins,
               const py_macro& mac,
               std::vector<migraphx::instruction_ref>& args,
               std::vector<migraphx::module*>& mod_args,
               const std::vector<std::string>& debug_symbols) {
                auto result = migraphx::op::builder::insert(
                    mac.op_name, mm, ins, args, mod_args, mac.options);
                if(not debug_symbols.empty())
                {
                    std::set<std::string> syms{debug_symbols.begin(), debug_symbols.end()};
                    for(auto added : migraphx::get_added_instructions(args, result))
                        mm.add_debug_symbols(added, syms);
                }
                return result;
            },
            py::arg("ins"),
            py::arg("macro"),
            py::arg("args"),
            py::arg("mod_args")      = std::vector<migraphx::module*>{},
            py::arg("debug_symbols") = std::vector<std::string>{})
        .def("__repr__", [](const migraphx::module& mm) { return migraphx::to_string(mm); })
        .def(
            "__iter__",
            [](const migraphx::module& mm) {
                auto r = migraphx::iterator_for(mm);
                return py::make_iterator(r.begin(), r.end());
            },
            py::keep_alive<0, 1>());

    py::enum_<migraphx::compile_modes>(m, "compile_modes")
        .value("eager", migraphx::compile_modes::eager)
        .value("balanced", migraphx::compile_modes::balanced)
        .value("max", migraphx::compile_modes::max);

    py::enum_<migraphx::verify::program_mode>(m, "program_verify_mode")
        .value("outputs", migraphx::verify::program_mode::outputs)
        .value("instructions", migraphx::verify::program_mode::instructions)
        .value("reduce", migraphx::verify::program_mode::reduce)
        .value("bisect", migraphx::verify::program_mode::bisect)
        .value("layerwise", migraphx::verify::program_mode::layerwise);

    py::enum_<migraphx::verify::program_precision>(m, "program_verify_precision")
        .value("fp32", migraphx::verify::program_precision::fp32)
        .value("fp16", migraphx::verify::program_precision::fp16)
        .value("bf16", migraphx::verify::program_precision::bf16);

    py::class_<migraphx::verify::layer_result>(m, "program_verify_layer_result")
        .def_readonly("name", &migraphx::verify::layer_result::name)
        .def_readonly("operator", &migraphx::verify::layer_result::op)
        .def_readonly("message", &migraphx::verify::layer_result::message)
        .def_readonly("index", &migraphx::verify::layer_result::index)
        .def_readonly("rms_error", &migraphx::verify::layer_result::rms_error)
        .def_readonly("passed", &migraphx::verify::layer_result::passed)
        .def_readonly("exception", &migraphx::verify::layer_result::exception);

    py::class_<migraphx::verify::program_result>(m, "program_verify_result")
        .def("passed", &migraphx::verify::program_result::passed)
        .def("failures", &migraphx::verify::program_result::failures)
        .def_readonly("mode", &migraphx::verify::program_result::mode)
        .def_readonly("results", &migraphx::verify::program_result::results)
        .def_readonly("failure_step", &migraphx::verify::program_result::failure_step);

    py::class_<migraphx::program>(m, "program")
        .def(py::init([]() { return migraphx::program(); }))
        .def("get_parameter_names", &migraphx::program::get_parameter_names)
        .def("get_parameter_shapes", &migraphx::program::get_parameter_shapes)
        .def("get_output_shapes", &migraphx::program::get_output_shapes)
        .def("is_compiled", &migraphx::program::is_compiled)
        .def(
            "compile",
            [](migraphx::program& p,
               const migraphx::target& t,
               bool offload_copy,
               bool fast_math,
               bool exhaustive_tune,
               migraphx::compile_modes compile_mode,
               const py::dict& advance_backend_options) {
                migraphx::compile_options options;
                options.offload_copy    = offload_copy;
                options.fast_math       = fast_math;
                options.exhaustive_tune = exhaustive_tune;
                options.compile_mode    = compile_mode;
                for(auto opt : advance_backend_options)
                {
                    auto key = py::str(opt.first).cast<std::string>();
                    migraphx::visit_py(opt.second,
                                       [&](auto val) { options.backend_options[key] = val; });
                }
                p.compile(t, options);
            },
            py::arg("t"),
            py::arg("offload_copy")            = true,
            py::arg("fast_math")               = true,
            py::arg("exhaustive_tune")         = false,
            py::arg("compile_mode")            = migraphx::compile_modes::balanced,
            py::arg("advance_backend_options") = py::dict())
        .def(
            "finalize",
            [](migraphx::program& p, const migraphx::target& t) { p.finalize(t); },
            "Attach a target+context and finalize an already-lowered program "
            "(e.g. loaded from an .mxr) without running compile passes.",
            py::arg("t"))
        .def("get_main_module", [](const migraphx::program& p) { return p.get_main_module(); })
        .def(
            "create_module",
            [](migraphx::program& p, const std::string& name) { return p.create_module(name); },
            py::arg("name"))
        .def(
            "verify",
            [](const migraphx::program& p,
               const migraphx::target& target,
               migraphx::verify::program_mode mode,
               const py::dict& params,
               const py::kwargs& kwargs) {
                return migraphx::verify::verify_program(
                    p,
                    target,
                    mode,
                    to_parameter_map(params),
                    migraphx::from_value<migraphx::verify::program_options>(
                        migraphx::to_value(kwargs)));
            },
            py::arg("target"),
            py::arg("mode")   = migraphx::verify::program_mode::outputs,
            py::arg("params") = py::dict())
        .def("run",
             [](migraphx::program& p, py::dict params) { return p.eval(to_parameter_map(params)); })
        .def("run_async",
             [](migraphx::program& p,
                py::dict params,
                std::uintptr_t stream,
                std::string stream_name) {
                 migraphx::execution_environment exec_env{
                     migraphx::any_ptr(reinterpret_cast<void*>(stream), stream_name), true};
                 return p.eval(to_parameter_map(params), exec_env);
             })
        .def("to_py",
             [](const migraphx::program& p) {
                 std::stringstream ss;
                 p.print_py(ss);
                 return ss.str();
             })
        .def("sort", &migraphx::program::sort)
        .def("print", [](const migraphx::program& p) { std::cout << p << std::endl; })
        .def("__eq__", std::equal_to<migraphx::program>{})
        .def("__ne__", std::not_equal_to<migraphx::program>{})
        .def("__repr__", [](const migraphx::program& p) { return migraphx::to_string(p); });

    py::class_<migraphx::operation> op(m, "op");
    op.def(py::init([](const std::string& name, py::kwargs kwargs) {
          migraphx::value v = migraphx::value::object{};
          if(kwargs)
          {
              v = migraphx::to_value(kwargs);
          }
          return migraphx::make_op(name, v);
      }))
        .def("name", &migraphx::operation::name)
        .def("values", [](const migraphx::operation& operation) -> py::object {
            return to_py_object(operation.to_value());
        });

    py::enum_<migraphx::op::pooling_mode>(op, "pooling_mode")
        .value("average", migraphx::op::pooling_mode::average)
        .value("max", migraphx::op::pooling_mode::max)
        .value("lpnorm", migraphx::op::pooling_mode::lpnorm);

    py::enum_<migraphx::op::rnn_direction>(op, "rnn_direction")
        .value("forward", migraphx::op::rnn_direction::forward)
        .value("reverse", migraphx::op::rnn_direction::reverse)
        .value("bidirectional", migraphx::op::rnn_direction::bidirectional);

    py::class_<py_macro>(m, "macro")
        .def(py::init([](const std::string& name, py::kwargs kwargs) {
            migraphx::value v = migraphx::value::object{};
            if(kwargs)
            {
                v = migraphx::to_value(kwargs);
            }
            return py_macro{name, v};
        }))
        .def("name", [](const py_macro& mac) { return mac.op_name; })
        .def("options",
             [](const py_macro& mac) -> py::object { return to_py_object(mac.options); });

    m.def(
        "has_op_builder",
        [](const std::string& name) { return migraphx::op::builder::has_op_builder(name); },
        py::arg("name"),
        "Whether an op-builder (e.g. a \"tm::\" kit builder) is registered.");

    m.def(
        "argument_from_pointer",
        [](const migraphx::shape shape, const int64_t address) {
            return migraphx::argument(shape, reinterpret_cast<void*>(address));
        },
        py::arg("shape"),
        py::arg("address"));

    py::enum_<migraphx::log::severity>(m, "log_level", "Severity levels for the MIGraphX logger")
        .value("none", migraphx::log::severity::none)
        .value("error", migraphx::log::severity::error)
        .value("warn", migraphx::log::severity::warn)
        .value("info", migraphx::log::severity::info)
        .value("debug", migraphx::log::severity::debug)
        .value("trace", migraphx::log::severity::trace);

    m.def(
        "set_log_level",
        [](migraphx::log::severity level, size_t sink_id) {
            migraphx::log::set_severity(level, sink_id);
        },
        "Set the severity level for a logger sink (sink 0 is the default stderr sink). "
        "Lower the level (e.g. log_level.warn) to silence INFO messages.",
        py::arg("level"),
        py::arg("sink_id") = 0);

    m.def(
        "add_file_logger",
        [](const std::string& filename, migraphx::log::severity level) {
            return migraphx::log::add_file_logger(filename, level);
        },
        "Add a file sink to the logger and return its sink id",
        py::arg("filename"),
        py::arg("level") = migraphx::log::severity::info);

    m.def("is_log_enabled",
          &migraphx::log::is_enabled,
          "Return whether any sink is enabled at the given severity level",
          py::arg("level"));

#ifdef MIGRAPHX_ENABLE_TENSORFLOW
    m.def(
        "parse_tf",
        [](const std::string& filename,
           bool is_nhwc,
           unsigned int batch_size,
           std::unordered_map<std::string, std::vector<std::size_t>> map_input_dims,
           std::vector<std::string> output_names) {
            return migraphx::parse_tf(
                filename, migraphx::tf_options{is_nhwc, batch_size, map_input_dims, output_names});
        },
        "Parse tf protobuf (default format is nhwc)",
        py::arg("filename"),
        py::arg("is_nhwc")        = true,
        py::arg("batch_size")     = 1,
        py::arg("map_input_dims") = std::unordered_map<std::string, std::vector<std::size_t>>(),
        py::arg("output_names")   = std::vector<std::string>());
#endif

#ifdef MIGRAPHX_ENABLE_ONNX
    m.def("get_onnx_operators", [] { return migraphx::get_onnx_operators(); });
    m.def(
        "parse_onnx",
        [](const std::string& filename,
           unsigned int default_dim_value,
           migraphx::shape::dynamic_dimension default_dyn_dim_value,
           std::unordered_map<std::string, migraphx::shape::dynamic_dimension> dim_params,
           std::unordered_map<std::string, std::vector<std::size_t>> map_input_dims,
           std::unordered_map<std::string, std::vector<migraphx::shape::dynamic_dimension>>
               map_dyn_input_dims,
           bool skip_unknown_operators,
           bool print_program_on_error,
           int64_t max_loop_iterations,
           int64_t limit_max_iterations,
           bool use_debug_symbols) {
            migraphx::onnx_options options;
            options.default_dim_value      = default_dim_value;
            options.default_dyn_dim_value  = default_dyn_dim_value;
            options.dim_params             = dim_params;
            options.map_input_dims         = map_input_dims;
            options.map_dyn_input_dims     = map_dyn_input_dims;
            options.skip_unknown_operators = skip_unknown_operators;
            options.print_program_on_error = print_program_on_error;
            options.max_loop_iterations    = max_loop_iterations;
            options.limit_max_iterations   = limit_max_iterations;
            options.use_debug_symbols      = use_debug_symbols;
            return migraphx::parse_onnx(filename, options);
        },
        "Parse onnx file",
        py::arg("filename"),
        py::arg("default_dim_value")     = 0,
        py::arg("default_dyn_dim_value") = migraphx::shape::dynamic_dimension{1, 1},
        py::arg("dim_params") =
            std::unordered_map<std::string, migraphx::shape::dynamic_dimension>(),
        py::arg("map_input_dims") = std::unordered_map<std::string, std::vector<std::size_t>>(),
        py::arg("map_dyn_input_dims") =
            std::unordered_map<std::string, std::vector<migraphx::shape::dynamic_dimension>>(),
        py::arg("skip_unknown_operators") = false,
        py::arg("print_program_on_error") = false,
        py::arg("max_loop_iterations")    = 10,
        py::arg("limit_max_iterations")   = std::numeric_limits<uint16_t>::max(),
        py::arg("use_debug_symbols")      = false);

    m.def(
        "parse_onnx_buffer",
        [](const std::string& onnx_buffer,
           unsigned int default_dim_value,
           migraphx::shape::dynamic_dimension default_dyn_dim_value,
           std::unordered_map<std::string, migraphx::shape::dynamic_dimension> dim_params,
           std::unordered_map<std::string, std::vector<std::size_t>> map_input_dims,
           std::unordered_map<std::string, std::vector<migraphx::shape::dynamic_dimension>>
               map_dyn_input_dims,
           bool skip_unknown_operators,
           bool print_program_on_error,
           const std::string& external_data_path,
           bool use_debug_symbols) {
            migraphx::onnx_options options;
            options.default_dim_value      = default_dim_value;
            options.default_dyn_dim_value  = default_dyn_dim_value;
            options.dim_params             = dim_params;
            options.map_input_dims         = map_input_dims;
            options.map_dyn_input_dims     = map_dyn_input_dims;
            options.skip_unknown_operators = skip_unknown_operators;
            options.print_program_on_error = print_program_on_error;
            options.external_data_path     = external_data_path;
            options.use_debug_symbols      = use_debug_symbols;
            return migraphx::parse_onnx_buffer(onnx_buffer, options);
        },
        "Parse onnx file",
        py::arg("filename"),
        py::arg("default_dim_value")     = 0,
        py::arg("default_dyn_dim_value") = migraphx::shape::dynamic_dimension{1, 1},
        py::arg("dim_params") =
            std::unordered_map<std::string, migraphx::shape::dynamic_dimension>(),
        py::arg("map_input_dims") = std::unordered_map<std::string, std::vector<std::size_t>>(),
        py::arg("map_dyn_input_dims") =
            std::unordered_map<std::string, std::vector<migraphx::shape::dynamic_dimension>>(),
        py::arg("skip_unknown_operators") = false,
        py::arg("print_program_on_error") = false,
        py::arg("external_data_path")     = "",
        py::arg("use_debug_symbols")      = false);
#endif

    m.def(
        "load",
        [](const std::string& name,
           const std::string& format,
           const std::string& external_data_path,
           bool verify_external_weights,
           const std::vector<std::string>& external_data_allowed_paths) {
            migraphx::file_options options;
            options.format                      = format;
            options.external_data_path          = external_data_path;
            options.verify_external_weights     = verify_external_weights;
            options.external_data_allowed_paths = external_data_allowed_paths;
            return migraphx::load(name, options);
        },
        "Load MIGraphX program",
        py::arg("filename"),
        py::arg("format")                      = "msgpack",
        py::arg("external_data_path")          = "",
        py::arg("verify_external_weights")     = false,
        py::arg("external_data_allowed_paths") = std::vector<std::string>{});

    m.def(
        "save",
        [](const migraphx::program& p,
           const std::string& name,
           const std::string& format,
           std::optional<std::size_t> external_weights,
           const std::string& external_weights_file,
           bool reuse_external_data) {
            migraphx::file_options options;
            options.format                     = format;
            options.external_weights_threshold = external_weights;
            options.external_weights_file      = external_weights_file;
            options.reuse_external_data        = reuse_external_data;
            return migraphx::save(p, name, options);
        },
        "Save MIGraphX program",
        py::arg("p"),
        py::arg("filename"),
        py::arg("format")                = "msgpack",
        py::arg("external_weights")      = std::nullopt,
        py::arg("external_weights_file") = "",
        py::arg("reuse_external_data")   = false);

    m.def(
        "save_buffer",
        [](const migraphx::program& p) {
            auto buffer = migraphx::save_buffer(p);
            return py::bytes(buffer.data(), buffer.size());
        },
        "Serialize MIGraphX program",
        py::arg("p"));

    m.def(
        "load_buffer",
        [](const py::bytes& b) {
            std::string_view byte_str{b};
            std::vector<char> char_arr(byte_str.begin(), byte_str.end());
            return migraphx::load_buffer(char_arr);
        },
        "Deserialize MIGraphX program",
        py::arg("b"));

    m.def("get_target", [](const std::string& name, py::kwargs kwargs) {
        if(kwargs.empty())
            return migraphx::make_target(name);
        return migraphx::make_target(name, migraphx::to_value(kwargs));
    });
    m.def("create_argument", [](const migraphx::shape& s, const std::vector<double>& values) {
        if(values.size() != s.elements())
            MIGRAPHX_THROW("Values and shape elements do not match");
        migraphx::argument a{s};
        a.fill(values.begin(), values.end());
        return a;
    });

    m.def(
        "generate_argument",
        [](const migraphx::shape& s, unsigned long seed) {
            return migraphx::generate_argument(s, seed);
        },
        py::arg("s"),
        py::arg("seed") = 0);

    m.def("fill_argument", &migraphx::fill_argument, py::arg("s"), py::arg("value"));
    m.def("quantize_fp16",
          &migraphx::quantize_fp16,
          py::arg("prog"),
          py::arg("ins_names") = std::vector<std::string>{"all"});
    m.def("quantize_int8",
          &migraphx::quantize_int8,
          py::arg("prog"),
          py::arg("t"),
          py::arg("calibration") = std::vector<migraphx::parameter_map>{},
          py::arg("ins_names")   = std::unordered_set<std::string>{"dot", "convolution"});
    m.def("quantize_fp8",
          &migraphx::quantize_fp8,
          py::arg("prog"),
          py::arg("t"),
          py::arg("calibration") = std::vector<migraphx::parameter_map>{});
    m.def(
        "autocast_fp8",
        [](migraphx::program& prog) {
            migraphx::run_passes(*prog.get_main_module(), {migraphx::autocast_fp8_pass{}});
        },
        "Auto-convert FP8 parameters and return values to Float for MIGraphX Program",
        py::arg("prog"));
    m.def("quantize_bf16",
          &migraphx::quantize_bf16,
          py::arg("prog"),
          py::arg("ins_names") = std::vector<std::string>{"all"});

#ifdef HAVE_GPU
    m.def("allocate_gpu", &migraphx::gpu::allocate_gpu, py::arg("s"), py::arg("host") = false);
    m.def("to_gpu", &migraphx::gpu::to_gpu, py::arg("arg"), py::arg("host") = false);
    m.def("from_gpu", &migraphx::gpu::from_gpu);
    m.def("gpu_sync", [] { migraphx::gpu::gpu_sync(); });
#endif

#ifdef VERSION_INFO
    m.attr("__version__") = VERSION_INFO;
#else
    auto version_string = std::to_string(MIGRAPHX_VERSION_MAJOR) + "." +
                          std::to_string(MIGRAPHX_VERSION_MINOR) + "." +
                          std::to_string(MIGRAPHX_VERSION_PATCH) + ".dev";

    std::string tweak(MIGRAPHX_VERSION_TWEAK);
    if(not tweak.empty())
        version_string += "+" + tweak;

    m.attr("__version__") = version_string;
#endif
}
