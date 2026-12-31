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
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <migraphx/shape.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/float_equal.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/gpu/mlir.hpp>
#include <migraphx/gpu/prepare_mlir.hpp>
#include <numeric>
#include <ostream>
#include <tuple>

#ifdef MIGRAPHX_MLIR
#include <mlir-c/Dialect/RockEnums.h>
#include <mlir-c/IR.h>
#include <mlir-c/BuiltinAttributes.h>
#include <mlir-c/BuiltinTypes.h>
#include <mlir-c/Diagnostics.h>
#include <mlir-c/Dialect/MIGraphX.h>
#include <mlir-c/Dialect/Rock.h>
#include <mlir-c/IntegerSet.h>
#include <mlir-c/Pass.h>
#include <mlir-c/Support.h>
#include <mutex>
// Version 7 adds the rock.lds_carveout kernel attribute, which tells rocMLIR the L1/LDS split the
// kernel is launched with. Version 6 has no such attribute and is still supported.
// Version 8 adds mlirMIGraphXAdd{HighLevel,Backend}PipelineWithConvolve, which the
// mlir_fuse_conv_chains option needs; without it the option is ignored.
//
// Separately, version 3 of the Rock C API (MLIR_ROCK_C_API_VERSION) lets rocMLIR build the tuning
// space for the numCTAs and warp-specialization requests and own the carveout. It is used when
// available; older libraries ignore those two requests and keep the handling above.
#if !defined(MLIR_MIGRAPHX_DIALECT_API_VERSION) || MLIR_MIGRAPHX_DIALECT_API_VERSION < 6 || \
    MLIR_MIGRAPHX_DIALECT_API_VERSION > 8
#warning "Incompatible version of rocMLIR library used, disabling"
// Only undefine when not using cppcheck
#ifndef CPPCHECK
#undef MIGRAPHX_MLIR
#endif
#else
#include <mlir-c/RegisterRocMLIR.h>
#endif
#endif

#include <migraphx/env.hpp>
#include <migraphx/manage_ptr.hpp>
#include <migraphx/module.hpp>
#include <migraphx/program.hpp>
#include <migraphx/load_save.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/config.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/gpu/code_object_op.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/compile_gen.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <migraphx/gpu/perfdb.hpp>
#include <migraphx/gpu/tuning_config.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/permutation.hpp>
#include <migraphx/file_buffer.hpp>
#include <migraphx/logger.hpp>
#include <deque>
#include <variant>
#include <fstream>
#include <sstream>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_TRACE_MLIR);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_MLIR_TUNE_EXHAUSTIVE);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_MLIR_TUNE_LIMIT);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_MLIR_TUNING_DB);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_MLIR_TUNING_CFG);
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_MLIR_ENABLE_SPLITK);

#ifdef MIGRAPHX_MLIR
template <class T, class F, F f> // NOLINT
struct mlir_handle
{
    struct ptr
    {
        ptr() = default;
        ptr(std::nullptr_t) {}
        ptr(T x) : obj(x) {}

        std::intptr_t get_value() const
        {
            static_assert(sizeof(T) == sizeof(std::intptr_t), "MLIR Handle different size");
            return reinterpret_cast<const std::intptr_t&>(obj);
        }

        T get() const { return obj; }

        friend bool operator==(ptr x, ptr y) { return x.get_value() == y.get_value(); }

        friend bool operator!=(ptr x, ptr y) { return not(x == y); }

        explicit operator bool() const noexcept { return obj != ptr(); }
        T obj{};
    };

    struct deleter
    {
        using pointer = ptr;

        void operator()(pointer x) const
        {
            if(x != nullptr)
            {
                (void)f(x.obj);
            }
        }
    };

    mlir_handle() : handle(nullptr) {}

    mlir_handle(T p) : handle(ptr{p}) {}

    T get() const
    {
        return handle.get().get(); // NOLINT(readability-redundant-smartptr-get)
    }

    T release() { return handle.release().get(); }

    private:
    std::unique_ptr<ptr, deleter> handle;
};

#define MIGRAPHX_MANAGE_MLIR_HANDLE(T, F) migraphx::gpu::mlir_handle<T, decltype(&F), &F> // NOLINT

using mlir_context           = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirContext, mlirContextDestroy);
using mlir_dialect_registry  = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirDialectRegistry,
                                                          mlirDialectRegistryDestroy);
using mlir_module            = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirModule, mlirModuleDestroy);
using mlir_operation         = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirOperation, mlirOperationDestroy);
using mlir_op_printing_flags = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirOpPrintingFlags,
                                                           mlirOpPrintingFlagsDestroy);
using mlir_region            = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirRegion, mlirRegionDestroy);
using mlir_block             = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirBlock, mlirBlockDestroy);
using mlir_pass_manager      = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirPassManager, mlirPassManagerDestroy);
using mlir_tuning_table      = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirRockTuningTable,
                                                      mlirRockTuningTableDestroy);
using mlir_tuning_space      = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirRockTuningSpace,
                                                      mlirRockTuningSpaceDestroy);
using mlir_tuning_param      = MIGRAPHX_MANAGE_MLIR_HANDLE(MlirRockTuningParam,
                                                      mlirRockTuningParamDestroy);

static std::atomic<int>& dump_counter()
{
    // NOLINTNEXTLINE
    static std::atomic<int> c = 0;
    return c;
}

static std::string_view to_string_view(MlirStringRef s) { return {s.data, s.length}; }

static MlirStringRef make_mlir_string_ref(const std::string_view& s)
{
    return mlirStringRefCreate(s.data(), s.size());
}

template <class F, class T, class Printer>
static void mlir_print(F f, T x, Printer printer)
{
    f(
        x,
        +[](MlirStringRef s, void* data) {
            (*reinterpret_cast<Printer*>(data))(to_string_view(s));
        },
        &printer);
}

template <class F, class T>
[[maybe_unused]] static void mlir_print(F f, T x, std::ostream& os)
{
    mlir_print(f, x, [&](auto s) { os << s; });
}

template <class F, class T>
static std::string mlir_print(F f, T x)
{
    std::stringstream ss;
    mlir_print(f, x, [&](auto s) { ss << s; });
    return ss.str();
}

struct mlir_logger
{
    std::stringstream ss;
    mlir_context* ctx;
    std::optional<MlirDiagnosticHandlerID> id;

    mlir_logger() : ctx(nullptr), id(std::nullopt) {}

    mlir_logger(mlir_context* context) : ctx(context)
    {
        id =
            mlirContextAttachDiagnosticHandler(ctx->get(), mlir_diagnostic_print_cb, this, nullptr);
    }

    ~mlir_logger()
    {
        if(id.has_value())
            mlirContextDetachDiagnosticHandler(ctx->get(), *id);
    }

    mlir_logger(const mlir_logger& other)            = delete;
    mlir_logger& operator=(const mlir_logger& other) = delete;

    mlir_logger(mlir_logger&& other) noexcept
        : ss(std::move(other.ss)), ctx(other.ctx), id(other.id)
    {
        other.ctx = nullptr;
        other.id  = std::nullopt;
    }

    mlir_logger& operator=(mlir_logger other) noexcept
    {
        std::swap(ss, other.ss);
        std::swap(ctx, other.ctx);
        std::swap(id, other.id);
        return *this;
    }

    std::string str() const { return ss.str(); }

    void clear() { ss = std::stringstream{}; }

    static MlirLogicalResult mlir_diagnostic_print_cb(MlirDiagnostic diag, void* logger);

    MlirLogicalResult handle(MlirDiagnostic diag);
};

MlirLogicalResult mlir_logger::mlir_diagnostic_print_cb(MlirDiagnostic diag, void* logger)
{
    return reinterpret_cast<mlir_logger*>(logger)->handle(diag);
}

MlirLogicalResult mlir_logger::handle(MlirDiagnostic diag)
{
    MlirDiagnosticSeverity sev = mlirDiagnosticGetSeverity(diag);
    switch(sev)
    {
    case MlirDiagnosticSeverity::MlirDiagnosticError: ss << "Error: "; break;
    case MlirDiagnosticSeverity::MlirDiagnosticWarning: ss << "Warning: "; break;
    case MlirDiagnosticSeverity::MlirDiagnosticNote: ss << "Note: "; break;
    case MlirDiagnosticSeverity::MlirDiagnosticRemark: ss << "Remark: "; break;
    }
    mlir_print(mlirDiagnosticPrint, diag, [&](auto s) { ss << s; });
    ss << std::endl;
    for(intptr_t i = 0, e = mlirDiagnosticGetNumNotes(diag); i < e; ++i)
    {
        (void)handle(mlirDiagnosticGetNote(diag, i));
    }
    return mlirLogicalResultSuccess();
}

struct mlir_program
{
    mlir_program()
        : ctx(mlirContextCreateWithRegistry(get_dialect_registry().get(),
                                            /*threadingEnable=*/false)),
          location(mlirLocationUnknownGet(ctx.get())),
          mmodule(mlirModuleCreateEmpty(location)),
          logger(&ctx)
    {
        // Keep this context single-threaded because MIGraphX already compiles independent tuning
        // candidates in parallel.
        mlirContextLoadAllAvailableDialects(ctx.get());
    }

    static mlir_dialect_registry& get_dialect_registry()
    {
        static std::once_flag init_guard;
        static mlir_dialect_registry the_registry;
        // The MLIR registration functions (for dialects and passes) are not
        // necessarily thread-safe and need to be executed exactly once
        // (especially since they eventually call non-thread-safe LLVM
        // initilizations).
        std::call_once(init_guard, [&]() {
            the_registry = mlirDialectRegistryCreate();
            mlirRegisterRocMLIRDialects(the_registry.get());
            mlirRegisterRocMLIRPasses();
        });
        return the_registry;
    }

    MlirType make_type(shape::type_t t) const
    {
        // non-computable type is not visit-able
        if(t == shape::fp4x2_type)
        {
            return mlirFloat4E2M1FNTypeGet(ctx.get());
        }
        MlirType result;
        shape::visit(t, [&](auto as) {
            if(as.type_enum() == shape::float_type)
                result = mlirF32TypeGet(ctx.get());
            else if(as.type_enum() == shape::half_type)
                result = mlirF16TypeGet(ctx.get());
            else if(as.type_enum() == shape::bf16_type)
                result = mlirBF16TypeGet(ctx.get());
            else if(as.type_enum() == shape::fp8e4m3fnuz_type)
                result = mlirFloat8E4M3FNUZTypeGet(ctx.get());
            else if(as.type_enum() == shape::fp8e5m2fnuz_type)
                result = mlirFloat8E5M2FNUZTypeGet(ctx.get());
            else if(as.type_enum() == shape::fp8e4m3fn_type)
                result = mlirFloat8E4M3FNTypeGet(ctx.get());
            else if(as.type_enum() == shape::fp8e5m2_type)
                result = mlirFloat8E5M2TypeGet(ctx.get());
            else if(as.type_enum() == shape::fp8e8m0fnu_type)
                result = mlirFloat8E8M0FNUTypeGet(ctx.get());
            else if(as.type_enum() == shape::double_type)
                result = mlirF64TypeGet(ctx.get());
            else if(as.is_integral())
            {
                if(as.is_unsigned())
                {
                    result = mlirIntegerTypeUnsignedGet(ctx.get(), as.size() * 8);
                }
                else
                {
                    result = mlirIntegerTypeSignedGet(ctx.get(), as.size() * 8);
                }
            }
            else
                MIGRAPHX_THROW("Unsupported type: " + std::to_string(as.type_enum()));
        });
        return result;
    }

    MlirType make_mlir_shaped(const shape& s) const
    {
        if(s.dynamic())
            MIGRAPHX_THROW("MLIR does not support dynamic shapes");
        std::vector<int64_t> lens(s.lens().begin(), s.lens().end());
        std::vector<int64_t> strides(s.strides().begin(), s.strides().end());
        return rocmlirMIXRShapedTypeGet(
            lens.size(), lens.data(), strides.data(), make_type(s.type()));
    }

    template <class Range>
    std::vector<MlirType> make_mlir_shapeds(const Range& r)
    {
        std::vector<MlirType> result;
        std::transform(r.begin(), r.end(), std::back_inserter(result), [&](const auto& i) {
            return make_mlir_shaped(i);
        });
        return result;
    }

    MlirType make_function_type(const std::vector<shape>& inputs, const std::vector<shape>& outputs)
    {
        auto in  = make_mlir_shapeds(inputs);
        auto out = make_mlir_shapeds(outputs);
        return mlirFunctionTypeGet(ctx.get(), in.size(), in.data(), out.size(), out.data());
    }

    MlirIdentifier id(const std::string_view& s) const
    {
        return mlirIdentifierGet(ctx.get(), make_mlir_string_ref(s));
    }

    MlirAttribute attribute(std::int64_t i) const
    {
        return mlirIntegerAttrGet(mlirIntegerTypeGet(ctx.get(), 64), i);
    }
    MlirAttribute attribute(std::uint64_t i) const
    {
        if(i > (std::numeric_limits<std::uint64_t>::max() / 2))
            MIGRAPHX_THROW("MLIR cant handle large integer values since they are ambiguous");
        return mlirIntegerAttrGet(mlirIntegerTypeGet(ctx.get(), 64), i);
    }
    MlirAttribute attribute(unsigned char i) const { return attribute(std::uint64_t(i)); }
    MlirAttribute attribute(bool b) const { return mlirBoolAttrGet(ctx.get(), b ? 1 : 0); }
    MlirAttribute attribute(double d) const
    {
        return mlirFloatAttrDoubleGet(ctx.get(), mlirF64TypeGet(ctx.get()), d);
    }
    MlirAttribute attribute(const std::string& s) const
    {
        return mlirStringAttrGet(ctx.get(), make_mlir_string_ref(s));
    }
    MlirAttribute attribute(std::nullptr_t) const { return {}; }
    template <class T>
    MlirAttribute attribute(const std::vector<T>& v) const
    {
        std::vector<MlirAttribute> attributes;
        attributes.reserve(v.size());
        std::transform(v.begin(), v.end(), std::back_inserter(attributes), [&](auto&& x) {
            return attribute(x);
        });
        return mlirArrayAttrGet(ctx.get(), attributes.size(), attributes.data());
    }
    MlirAttribute attribute(const value& v) const
    {
        MlirAttribute attr;
        v.visit_value([&](auto&& x) { attr = attribute(x); });
        return attr;
    }
    MlirAttribute attribute(const std::vector<value>& v) const
    {
        if(v.empty())
        {
            return mlirArrayAttrGet(ctx.get(), 0, nullptr);
        }
        if(not v.front().get_key().empty())
        {
            std::vector<MlirNamedAttribute> attributes = name_attributes(v);
            return mlirDictionaryAttrGet(ctx.get(), attributes.size(), attributes.data());
        }
        else
        {
            std::vector<MlirAttribute> attributes;
            attributes.reserve(v.size());
            std::transform(v.begin(), v.end(), std::back_inserter(attributes), [&](auto&& x) {
                return attribute(x);
            });
            return mlirArrayAttrGet(ctx.get(), attributes.size(), attributes.data());
        }
    }

    MlirAttribute attribute(MlirType t) const { return mlirTypeAttrGet(t); }

    MlirAttribute attribute(MlirAttribute a) const { return a; }

    template <class T>
    MlirNamedAttribute name_attribute(const std::string_view& key, const T& x) const
    {
        MlirNamedAttribute attr;
        attr.name      = id(key);
        attr.attribute = attribute(x);
        return attr;
    }

    using attribute_t       = std::variant<std::nullptr_t,
                                           std::uint64_t,
                                           unsigned char,
                                           bool,
                                           double,
                                           std::string,
                                           value,
                                           std::vector<value>,
                                           MlirType,
                                           MlirAttribute>;
    using named_attribute_t = std::pair<std::string_view, attribute_t>;

    MlirNamedAttribute name_attribute(const named_attribute_t& na) const
    {
        return name_attribute(na.first,
                              std::visit([&](const auto& x) { return attribute(x); }, na.second));
    }

    std::vector<MlirNamedAttribute>
    name_attributes(const std::vector<named_attribute_t>& named_attrs) const
    {
        std::vector<MlirNamedAttribute> attributes;
        attributes.reserve(named_attrs.size());
        std::transform(named_attrs.begin(),
                       named_attrs.end(),
                       std::back_inserter(attributes),
                       [&](const named_attribute_t& a) { return name_attribute(a); });
        return attributes;
    }

    std::vector<MlirNamedAttribute> name_attributes(const value& v) const
    {
        std::vector<MlirNamedAttribute> attributes;
        attributes.reserve(v.size());
        migraphx::transform_if(
            v.begin(),
            v.end(),
            std::back_inserter(attributes),
            [&](const value& x) { return not x.is_null(); },
            [&](const value& x) { return name_attribute(x.get_key(), x.without_key()); });
        return attributes;
    }

    struct mlir_operation_state
    {
        mlir_operation_state(mlir_program& p, const std::string_view& name)
            : prog(&p), op_state(mlirOperationStateGet(make_mlir_string_ref(name), p.location))
        {
        }

        void set_operand_segment_sizes(const std::vector<int>& sizes)
        {
            MlirAttribute segment_sizes_attr =
                mlirDenseI32ArrayGet(prog->ctx.get(), sizes.size(), sizes.data());
            MlirNamedAttribute named_attr = mlirNamedAttributeGet(
                mlirIdentifierGet(prog->ctx.get(),
                                  mlirStringRefCreateFromCString("operandSegmentSizes")),
                segment_sizes_attr);
            mlirOperationStateAddAttributes(&op_state, 1, &named_attr);
        }

        mlir_operation_state& add_attributes(const std::vector<named_attribute_t>& named_attrs)
        {
            auto attributes = prog->name_attributes(named_attrs);
            if(not attributes.empty())
            {
                mlirOperationStateAddAttributes(&op_state, attributes.size(), attributes.data());
            }
            return *this;
        }

        mlir_operation_state& add_attribute_value(const value& v)
        {
            auto attributes = prog->name_attributes(v);
            if(not attributes.empty())
            {
                mlirOperationStateAddAttributes(&op_state, attributes.size(), attributes.data());
            }
            return *this;
        }

        mlir_operation_state& add_regions(std::vector<mlir_region> rs)
        {
            regions = std::move(rs);
            return *this;
        }

        mlir_operation_state& add_region(mlir_region r)
        {
            regions.emplace_back(std::move(r));
            return *this;
        }

        mlir_operation_state& add_results(const std::vector<shape>& outputs)
        {
            auto x = prog->make_mlir_shapeds(outputs);
            if(not x.empty())
            {
                mlirOperationStateAddResults(&op_state, x.size(), x.data());
            }
            return *this;
        }

        mlir_operation_state& add_operands(const std::vector<MlirValue>& inputs)
        {
            if(not inputs.empty())
            {
                mlirOperationStateAddOperands(&op_state, inputs.size(), inputs.data());
            }
            return *this;
        }

        mlir_operation create_operation()
        {
            std::vector<MlirRegion> mregions(regions.size());
            std::transform(regions.begin(), regions.end(), mregions.begin(), [](const auto& r) {
                return r.get();
            });
            if(not mregions.empty())
            {
                mlirOperationStateAddOwnedRegions(&op_state, mregions.size(), mregions.data());
            }
            mlir_operation op(mlirOperationCreate(&op_state));
            // Release memory since mlir_operation owns it
            for(auto& r : regions)
                r.release();
            regions.clear();
            return op;
        }

        mlir_program* prog;
        MlirOperationState op_state;
        std::vector<mlir_region> regions = {};
    };

    mlir_operation_state create_operation_state(const std::string_view& name)
    {
        return {*this, name};
    }

    std::vector<MlirValue> insert(MlirBlock body, mlir_operation_state ops)
    {
        std::vector<MlirValue> result;
        mlir_operation op = ops.create_operation();
        auto weak_op      = op.get();
        mlirBlockAppendOwnedOperation(body, op.release());

        auto n = mlirOperationGetNumResults(weak_op);
        result.reserve(n);
        transform(range(n), std::back_inserter(result), [&](auto i) {
            return mlirOperationGetResult(weak_op, i);
        });
        return result;
    }

    MlirBlock insert(MlirBlock body,
                     const module& m,
                     const std::vector<shape>& outputs,
                     std::unordered_map<instruction_ref, MlirValue>& ins_map)
    {
        auto names = m.get_parameter_names();
        std::sort(names.begin(), names.end());
        std::vector<shape> input_shapes;
        std::transform(
            names.begin(),
            names.end(),
            std::back_inserter(input_shapes),
            [&](const std::string& name) { return get_shape_for_mlir(m.get_parameter(name)); });

        std::vector<MlirLocation> arg_locs(input_shapes.size(), location);
        auto body_inputs   = make_mlir_shapeds(input_shapes);
        mlir_region region = mlirRegionCreate();
        mlir_block fbody = mlirBlockCreate(body_inputs.size(), body_inputs.data(), arg_locs.data());
        MlirBlock result = fbody.get();
        mlirRegionAppendOwnedBlock(region.get(), fbody.release());

        auto ops = create_operation_state("func.func");
        ops.add_attributes({{"function_type", make_function_type(input_shapes, outputs)},
                            {"sym_name", sym_name},
                            {"rock.kernel", std::string("mixr")},
                            {"rock.arch", target_arch},
                            {"rock.num_cu", num_cu},
                            {"rock.num_chiplets", num_chiplets}});
        if(enabled(MIGRAPHX_MLIR_ENABLE_SPLITK{}))
        {
            ops.add_attributes({{"rock.enable_splitk_for_tuning", mlirUnitAttrGet(ctx.get())}});
        }
        // rocMLIR only enables it for an i64 value of 1; a bool attribute would be an i1.
        if(float16_accumulation)
        {
            ops.add_attributes({{"rock.float16_accumulation", std::uint64_t{1}}});
        }
#if MLIR_ROCK_C_API_VERSION < 3 && MLIR_MIGRAPHX_DIALECT_API_VERSION >= 7
        // The L1/LDS split the kernel is launched with, so that rocMLIR compiles against the LDS
        // budget at that carveout. Absent means the driver's default split. Newer libraries set it
        // through mlirRockSetLDSCarveout instead, see parse().
        if(lds_carveout >= 0)
        {
            // The attribute type has no signed integer alternative
            const std::uint64_t carveout = lds_carveout;
            ops.add_attributes({{"rock.lds_carveout", carveout}});
        }
#endif
        ops.add_region(std::move(region));
        insert(body, std::move(ops));

        for(auto i : range(names.size()))
            ins_map[m.get_parameter(names[i])] = mlirBlockGetArgument(result, i);
        return result;
    }

    static bool is_reshape(const std::string& name)
    {
        return contains({"reshape", "reshape_lazy", "squeeze", "unsqueeze", "flatten"}, name);
    }

    static std::string get_name(instruction_ref ins)
    {
        if(ins->name() == "@return")
            return "func.return";
        if(ins->name() == "@literal")
            return "migraphx.literal";
        if(ins->name() == "unpack_int4")
            return "migraphx.unpack";
        if(ins->name() == "convolution_backwards")
            return "migraphx.backwards_data_convolution";
        if(is_reshape(ins->name()))
            return "migraphx.reshape";
        return "migraphx." + ins->name();
    }

    static value get_operator_value(instruction_ref ins)
    {
        const operation& op = ins->get_operator();
        auto v              = op.to_value();

        // Reshape operator can have dim 0 or -1.
        // Avoid passing those on to MLIR:
        if(is_reshape(op.name()))
            v = {{"dims", ins->get_shape().lens()}};

        if(contains({"convolution", "quant_convolution", "convolution_backwards"}, op.name()) and
           v.at("padding").size() == v.at("stride").size())
        {
            // Adjust symetrical padding
            auto padding = v.at("padding");
            std::copy(padding.begin(), padding.end(), std::back_inserter(v.at("padding")));
        }

        if(op.name() == "unpack_int4")
            v["axis"] = ins->get_shape().ndim() - 1;

        return v;
    }

    static bool input_is_unpack_fp4(instruction_ref ins)
    {
        auto aliases = instruction::get_output_alias(ins);
        return std::any_of(aliases.begin(), aliases.end(), [](instruction_ref alias) {
            if(alias->name() == "reshape")
            {
                return input_is_unpack_fp4(alias->inputs().front());
            }
            if(alias->name() == "unpack_fp4")
            {
                return true;
            }
            return false;
        });
    }

    static shape make_fp4_unpacked_shape(shape s)
    {
        auto new_lens    = s.lens();
        auto new_strides = s.strides();
        int fast_axis =
            std::min_element(s.strides().cbegin(), s.strides().cend()) - s.strides().cbegin();
        new_lens[fast_axis] *= 2;
        for(auto i : range(new_strides.size()))
        {
            if(i != fast_axis)
            {
                new_strides.at(i) *= 2;
            }
        }
        return {shape::fp4x2_type, new_lens, new_strides};
    }

    static shape get_shape_for_mlir(instruction_ref ins)
    {
        shape ret = ins->get_shape();
        if(ins->name() == "@return")
        {
            assert(ins->inputs().size() == 1);
            ret = ins->inputs().front()->get_shape();
        }
        else if(input_is_unpack_fp4(ins))
        {
            ret = ret.with_type(shape::fp4x2_type);
        }
        else if(ins->get_shape().type() == shape::fp4x2_type)
        {
            ret = make_fp4_unpacked_shape(ret);
        }
        return ret;
    }

    static std::string get_symbol_name(const module& m)
    {
        return "mlir_" + gen::generate_name_from_ops(m);
    }

    static void validate(const module& m)
    {
        if(m.begin() == m.end())
            MIGRAPHX_THROW("Empty module");
        auto last = std::prev(m.end());
        if(last->name() != "@return")
            MIGRAPHX_THROW("Missing @return as last instruction.");
    }

    static std::vector<shape> get_output_shapes(const module& m,
                                                const std::vector<shape>& input_shapes = {})
    {
        if(input_shapes.empty())
            return m.get_output_shapes();
        auto r = input_shapes.back();
        if(r.type() != shape::tuple_type)
            return {r};
        return r.sub_shapes();
    }

    static bool is_skipped(instruction_ref ins)
    {
        return contains({"contiguous", "unpack_fp4"}, ins->name());
    }

    static instruction_ref get_terminal_return(instruction_ref ins)
    {
        if(is_skipped(ins))
            return get_terminal_return(ins->inputs().at(0));
        return ins;
    }

    static auto make_get_shape_for_mlir(const module& m, const std::vector<shape>& output_shapes)
    {
        auto returns = m.get_returns();
        std::unordered_map<instruction_ref, shape> ret_shapes;
        std::transform(returns.begin(),
                       returns.end(),
                       output_shapes.begin(),
                       std::inserter(ret_shapes, ret_shapes.begin()),
                       [](instruction_ref ins, const shape& s) {
                           return std::make_pair(get_terminal_return(ins), s);
                       });
        return [=](instruction_ref ins) {
            shape ret = contains(ret_shapes, ins) ? ret_shapes.at(ins) : ins->get_shape();
            if(ins->name() == "@return")
            {
                assert(ins->inputs().size() == 1);
                ret = output_shapes.front();
            }
            else if(input_is_unpack_fp4(ins))
            {
                ret = ret.with_type(shape::fp4x2_type);
            }
            else if(ins->get_shape().type() == shape::fp4x2_type)
            {
                ret = make_fp4_unpacked_shape(ret);
            }
            return ret;
        };
    }

    void parse(const module& m, const std::vector<shape>& input_shapes = {})
    {
        validate(m);
        sym_name   = get_symbol_name(m);
        auto mbody = mlirModuleGetBody(mmodule.get());
        std::unordered_map<instruction_ref, MlirValue> ins_map;
        auto output_shapes = get_output_shapes(m, input_shapes);
        auto fbody         = insert(mbody, m, output_shapes, ins_map);

        auto get_shape_for_mlir = make_get_shape_for_mlir(m, output_shapes);

        for(auto ins : iterator_for(m))
        {
            if(ins->name() == "@param")
                continue;
            if(is_skipped(ins))
            {
                ins_map[ins] = ins_map[ins->inputs().at(0)];
                continue;
            }
            auto name = get_name(ins);
            auto ops  = create_operation_state(name);
            ops.add_attribute_value(get_operator_value(ins));

            // handles single output
            if(ins->name() != "@return")
                ops.add_results({get_shape_for_mlir(ins)});

            if(ins->name() == "@literal")
            {
                literal r = ins->get_literal();

                MlirType shaped_type = make_mlir_shaped(ins->get_shape());
                MlirType tensor_type = rocmlirMIXRShapedTypeAsTensor(shaped_type);
                MlirAttribute mlir_value_attr =
                    mlirDenseElementsAttrRawBufferGet(tensor_type, r.get_shape().bytes(), r.data());
                ops.add_attributes({{"value", mlir_value_attr}});
            }

            if(ins->name() == "convolution" or ins->name() == "dot")
            {
                pp =
                    problem_params{ins->get_operator(), to_shapes(ins->inputs()), ins->get_shape()};
            }

            std::vector<MlirValue> inputs;
            transform(
                ins->inputs(), std::back_inserter(inputs), [&](auto i) { return ins_map.at(i); });
            if(ins->name() == "quant_dot")
            {
                if(ins->inputs().size() == 4)
                {
                    // Specify operand segment sizes BEFORE creating the operation so MLIR sees it.
                    // Use the canonical MLIR attribute name 'operandSegmentSizes'.
                    const std::vector<int> seg_sizes = {1, 1, 1, 1};
                    ops.set_operand_segment_sizes(seg_sizes);
                }
                else if(ins->inputs().size() == 2)
                {
                    const std::vector<int> seg_sizes = {1, 1, 0, 0};
                    ops.set_operand_segment_sizes(seg_sizes);
                }
            }
            ops.add_operands(inputs);

            auto outputs = insert(fbody, std::move(ops));

            if(ins->name() != "@return")
            {
                assert(outputs.size() == 1);
                ins_map[ins] = outputs.front();
            }
        }
#if MLIR_ROCK_C_API_VERSION >= 3
        // rocMLIR owns the carveout: it validates the request and compiles against the LDS budget
        // at that split. Left alone when unset, so modules without a carveout are unchanged.
        if(lds_carveout >= 0 and not mlirRockSetLDSCarveout(mmodule.get(), lds_carveout))
            MIGRAPHX_THROW("rocMLIR rejected lds_carveout " + std::to_string(lds_carveout));
#endif
    }

    // Runs the high-level pipeline on `module`. Returns rocMLIR's diagnostics on a rejection,
    // or an empty string.
    std::string try_run_high_level_pipeline(MlirModule module,
                                            [[maybe_unused]] bool convolve_requested)
    {
        mlir_pass_manager pm_front{mlirPassManagerCreate(ctx.get())};
#if MLIR_MIGRAPHX_DIALECT_API_VERSION >= 8
        MlirMIGraphXConvolveOptions convolve{};
        convolve.useConvolve = convolve_requested;
        mlirMIGraphXAddHighLevelPipelineWithConvolve(pm_front.get(), &convolve);
#else
        mlirMIGraphXAddHighLevelPipeline(pm_front.get());
#endif
        // At trace level 3, print the IR after a failing pass for debugging
        if(value_of(MIGRAPHX_TRACE_MLIR{}) >= 3)
        {
            mlirContextEnableMultithreading(ctx.get(), false);
            MlirOpPrintingFlags flags = mlirOpPrintingFlagsCreate();
            mlirPassManagerEnableIRPrinting(pm_front.get(),
                                            /*printBeforeAll=*/false,
                                            /*printAfterAll=*/true,
                                            /*printModuleScope=*/true,
                                            /*printAfterOnlyOnChange=*/false,
                                            /*printAfterOnlyOnFailure=*/true,
                                            flags,
                                            mlirStringRefCreate("", 0));
        }
        logger.clear();
        if(mlirLogicalResultIsFailure(
               mlirPassManagerRunOnOp(pm_front.get(), mlirModuleGetOperation(module))))
        {
            std::string error = "Invalid MLIR created: " + logger.str();
            if(enabled(MIGRAPHX_TRACE_MLIR{}))
            {
                std::cout << error << std::endl;
            }
            return error;
        }
        return {};
    }

    // Decides once whether this kernel is lowered as a chain of convolutions. rocMLIR wants
    // the same convolve options in both pipelines, so it is asked on a copy of the module
    // and every other kernel, a single convolution included, keeps its usual lowering.
    bool resolve_convolve()
    {
        if(convolve_resolved)
            return use_convolve;
        convolve_resolved = true;
#if MLIR_MIGRAPHX_DIALECT_API_VERSION >= 8
        if(fuse_conv_chains_opt)
        {
            mlir_module copy{
                mlirModuleFromOperation(mlirOperationClone(mlirModuleGetOperation(mmodule.get())))};
            use_convolve =
                try_run_high_level_pipeline(copy.get(), true).empty() and
                mlirMIGraphXGetConvolveKind(copy.get(), num_ctas_opt) == MlirMIGraphXConvolveChain;
        }
#endif
        return use_convolve;
    }

    void run_high_level_pipeline()
    {
        resolve_convolve();
        auto error = try_run_high_level_pipeline(mmodule.get(), use_convolve);
        if(not error.empty())
            MIGRAPHX_THROW(error);
    }

    void run_backend_pipeline(const std::string& solution)
    {
        mlir_pass_manager pm_back{mlirPassManagerCreate(ctx.get())};
        MlirMIGraphXBackendOptions opts{};
        opts.arch       = target_arch.c_str();
        opts.perfConfig = solution.c_str();
        opts.optLevel   = 3;
#if MLIR_MIGRAPHX_DIALECT_API_VERSION >= 8
        MlirMIGraphXConvolveOptions convolve{};
        convolve.useConvolve = use_convolve;
        if(not mlirMIGraphXAddBackendPipelineWithConvolve(pm_back.get(), &opts, &convolve))
            MIGRAPHX_THROW("rocMLIR rejected the options: mlir_fuse_conv_chains=" +
                           std::to_string(use_convolve) +
                           ", mlir_num_ctas=" + std::to_string(num_ctas_opt));
#else
        mlirMIGraphXAddBackendPipeline(pm_back.get(), &opts);
#endif
        logger.clear();
        const size_t trace = value_of(MIGRAPHX_TRACE_MLIR{});
        static std::mutex mutex;
        auto mod_op = mlirModuleGetOperation(mmodule.get());
        if(trace >= 2)
        {
            const std::lock_guard<std::mutex> lock(mutex);
            std::cout << mlir_print(&mlirOperationPrint, mod_op) << std::endl;
        }

        if(mlirLogicalResultIsFailure(mlirPassManagerRunOnOp(pm_back.get(), mod_op)))
        {
            std::string error = "MLIR backend compilation failed: " + logger.str();
            if(enabled(MIGRAPHX_TRACE_MLIR{}))
            {
                std::cout << error << std::endl;
            }
            MIGRAPHX_THROW(error);
        }
    }

    code_object_op compile(const value& solution)
    {
        // 1st pipeline to call
        run_high_level_pipeline();
        std::string tuning_cfg_path = string_value_of(MIGRAPHX_MLIR_TUNING_CFG{});
        if(not tuning_cfg_path.empty())
            get_module_tuned();
        if(solution.is_null())
            MIGRAPHX_THROW("MLIR backend pipeline requires a tuning solution");
        set_tuning(solution);
        // 2nd pipeline to call
        run_backend_pipeline(solution.to<std::string>());

        code_object_op op{};
        op.symbol_name = sym_name;
        op.code_object = get_binary();
        auto [cluster, grid_global, local] = get_launch_params();
        op.local                           = local;
        // grid_global is local * (number of clusters); the real launch grid is that many
        // workgroups per cluster, so it scales by the cluster size (1 when not clustered).
        op.global       = grid_global * std::max<std::size_t>(cluster, 1);
        op.cluster_size = cluster;
#if MLIR_ROCK_C_API_VERSION >= 3
        // Launch with the split rocMLIR compiled the kernel against
        std::int32_t carveout = -1;
        if(not mlirRockGetLDSCarveout(mmodule.get(), &carveout))
            MIGRAPHX_THROW("Failed to read the lds_carveout of the MLIR kernel");
        op.lds_carveout = carveout;
#else
        // Launch with the same split the kernel was compiled against
        op.lds_carveout = lds_carveout;
#endif
        return op;
    }

    void set_gpu_properties(const context& migraphx_ctx)
    {
        const auto& device   = migraphx_ctx.get_current_device();
        target_arch          = device.get_device_name();
        num_cu               = device.get_cu_count();
        num_chiplets         = device.get_chiplet_count();
        float16_accumulation = migraphx_ctx.get_mlir_float16_accumulation();
        lds_carveout         = get_lds_carveout(migraphx_ctx);
        num_ctas_opt         = migraphx_ctx.get_mlir_num_ctas();
        warp_specialize_opt  = migraphx_ctx.get_mlir_warp_specialize();
        // As in fuse_mlir, a chain needs a cluster, so the option means nothing at 1
        fuse_conv_chains_opt = migraphx_ctx.get_mlir_fuse_conv_chains() and num_ctas_opt != 1;
#if MLIR_ROCK_C_API_VERSION < 3
        if(num_ctas_opt != 1 or warp_specialize_opt != warp_specialize_mode::off)
        {
            static std::once_flag warned_old;
            std::call_once(warned_old, [&] {
                log::warn() << "mlir_num_ctas and mlir_warp_specialize are ignored: this rocMLIR "
                               "library is too old to build the tuning space for them";
            });
        }
#endif
    }

#if MLIR_ROCK_C_API_VERSION >= 3
    // The numCTAs and warp-specialization requests, forwarded with no device check. rocMLIR
    // decides which candidates can honor them, so the tuning space it returns is already what
    // should be benchmarked, and it records the requests in the tuning key.
    RocmlirTuningSpaceOptions get_tuning_space_options() const
    {
        RocmlirTuningSpaceOptions options = {};
        options.numCTAsRequest            = num_ctas_opt;
        switch(warp_specialize_opt)
        {
        case warp_specialize_mode::off: options.warpSpecialize = RocmlirWarpSpecializeOff; break;
        case warp_specialize_mode::tune: options.warpSpecialize = RocmlirWarpSpecializeTune; break;
        case warp_specialize_mode::force:
            options.warpSpecialize = RocmlirWarpSpecializeForce;
            break;
        }
        return options;
    }
#endif

    // The carveout to compile and launch with: the context's value, forwarded unconditionally
    // with no device check. Unset (-1, the driver's default split) on every device unless
    // explicitly requested; rocMLIR owns applying it where supported and ignoring it elsewhere.
    static int get_lds_carveout(const context& migraphx_ctx)
    {
        const int carveout = migraphx_ctx.get_lds_carveout();
#if MLIR_ROCK_C_API_VERSION < 3 && MLIR_MIGRAPHX_DIALECT_API_VERSION < 7
        if(carveout >= 0)
        {
            static std::once_flag warned_old;
            std::call_once(warned_old, [&] {
                log::warn() << "lds_carveout is applied at launch, but this rocMLIR library is "
                               "too old to be told about it, so kernels are still compiled "
                               "against the default LDS budget";
            });
        }
#endif
        return carveout;
    }

    std::tuple<std::size_t, std::size_t, std::size_t> get_launch_params() const
    {
        uint32_t attrs[3];
        // returns block, grid and cluster sizes
        mlirGetKernelAttrs(mmodule.get(), attrs);
        std::size_t local   = attrs[0];
        std::size_t global  = local * attrs[1];
        std::size_t cluster = attrs[2];
        return {cluster, global, local};
    }

    value::binary get_binary() const
    {
        size_t size = 0;
        mlirGetBinary(mmodule.get(), &size, nullptr);
        value::binary result(size);
        if(mlirGetBinary(mmodule.get(), &size, reinterpret_cast<char*>(result.data())))
            return result;
        MIGRAPHX_THROW("Failed to compile mlir program");
    }

    // NOLINTNEXTLINE(readability-make-member-function-const)
    void set_tuning(const value& v)
    {
        const auto* str = v.if_string();
        if(str == nullptr)
            MIGRAPHX_THROW("mlir tuning solutions must be strings");
        if(not mlirRockTuningSetFromStr(mmodule.get(), make_mlir_string_ref(*str)))
            MIGRAPHX_THROW("Failed setting tuning key: " + *str);
    }

    tuning_config get_tuning_config(bool exhaustive)
    {
        tuning_config tc;
        tc.detailed_problem_info =
            mlir_print(&mlirOperationPrint, mlirModuleGetOperation(mmodule.get()));
        run_high_level_pipeline();
        auto tuning_mode =
            exhaustive ? RocmlirTuningParamSetKindFull : RocmlirTuningParamSetKindQuick;
        if(enabled(MIGRAPHX_MLIR_TUNE_EXHAUSTIVE{}))
            tuning_mode = RocmlirTuningParamSetKindExhaustive;
#if MLIR_ROCK_C_API_VERSION >= 3
        const auto space_options = get_tuning_space_options();
        mlir_tuning_space params{
            mlirRockTuningSpaceCreateWithOptions(mmodule.get(), tuning_mode, &space_options)};
        if(params.get().ptr == nullptr)
            MIGRAPHX_THROW("rocMLIR rejected the tuning space request: mlir_num_ctas=" +
                           std::to_string(num_ctas_opt) +
                           ", mlir_warp_specialize=" + to_string(warp_specialize_opt));
#else
        mlir_tuning_space params{mlirRockTuningSpaceCreate(mmodule.get(), tuning_mode)};
#endif
        const auto limit =
            value_of(MIGRAPHX_MLIR_TUNE_LIMIT{}, std::numeric_limits<std::size_t>::max());
        for(auto i : range(std::min<std::size_t>(limit, mlirRockTuningGetNumParams(params.get()))))
        {
            mlir_tuning_param param{mlirRockTuningParamCreate()};
            if(not mlirRockTuningParamGet(params.get(), i, param.get()))
                MIGRAPHX_THROW("Incorrect mlir tuning parameter: " + std::to_string(i));
            std::array<char, ROCMLIR_TUNING_KEY_BUFSZ> perf_key;
            size_t perf_key_bytes =
                mlirRockTuningParamToString(param.get(), perf_key.data(), perf_key.size());
            if(perf_key_bytes > perf_key.size())
                MIGRAPHX_THROW("Tuning perf key was " + std::to_string(perf_key_bytes) +
                               " bytes and thus too long");
            tc.solutions.emplace_back(
                std::string(perf_key.begin(), perf_key.begin() + perf_key_bytes));
        }
        std::array<char, ROCMLIR_TUNING_KEY_BUFSZ> tuning_key;
#if MLIR_ROCK_C_API_VERSION >= 3
        // The key records the numCTAs and warp-specialization requests, so a config tuned under
        // one request is not reused under another.
        size_t tuning_key_bytes = mlirRockTuningGetKeyWithOptions(
            mmodule.get(), &space_options, tuning_key.data(), tuning_key.size());
#else
        size_t tuning_key_bytes =
            mlirRockTuningGetKey(mmodule.get(), tuning_key.data(), tuning_key.size());
#endif
        if(tuning_key_bytes > tuning_key.size())
            MIGRAPHX_THROW("Tuning table key was " + std::to_string(tuning_key_bytes) +
                           " bytes and thus too long");
        std::string problem(tuning_key.begin(), tuning_key.begin() + tuning_key_bytes);
        // rocMLIR's key omits the accumulation mode, so keep the two modes' tuning apart. The
        // suffix is the matching rocmlir-gen flag, so the key still reproduces the kernel.
        if(float16_accumulation)
            problem += " -float16-accumulation";
        // The fastest config depends on the split the kernel is launched with, so tuning results
        // for different carveouts are kept apart. Keys without a carveout are unchanged.
        if(lds_carveout >= 0)
            problem += " -lds_carveout " + std::to_string(lds_carveout);
        // rocMLIR's key omits the convolve lowering, so keep the tuning of a chain apart.
        // Kernels that are not lowered as a chain keep their key.
        if(use_convolve)
            problem += " -convolve";
        tc.problem = std::move(problem);
        return tc;
    }

    std::string get_tune_params(bool xdlops) const { return get_mlir_perf_for_conv(pp, xdlops); }

    // This function appends to tuning cfg file that could be
    // used with rocMLIR tuning scripts.
    void dump_tuning_cfg(const std::string& prob_config) const
    {
        std::string tuning_cfg_path = string_value_of(MIGRAPHX_MLIR_TUNING_CFG{});
        if(not tuning_cfg_path.empty())
        {
            // The problem is the last field of the key; the fields before it (arch, CU count,
            // chiplet count) vary between rocMLIR versions.
            std::vector<std::string> tokens = split_string(prob_config, '\t');
            std::string prob                = tokens.back();
            prob =
                trim(prob, [](unsigned char c) { return (c == '\0') or (std::isspace(c) != 0); });
            // rocMLIR's tuning scripts have no way to express the accumulation mode, so a line for
            // this problem would tune the 32-bit kernel instead.
            if(float16_accumulation)
            {
                log::warn() << "Not adding " << prob << " to MIGRAPHX_MLIR_TUNING_CFG: rocMLIR's "
                            << "tuning scripts cannot tune 16-bit accumulation";
                return;
            }

            if(starts_with(prob, "conv"))
            {
                tuning_cfg_path += ".conv";
            }
            else
            {
                tuning_cfg_path += ".gemm";
            }
            std::ofstream tuning_cfg(tuning_cfg_path, std::ios::app);
            tuning_cfg << prob << std::endl;
        }
    }

    static std::pair<mlir_tuning_table, bool> load_tuning_table()
    {
        mlir_tuning_table tuning_table{mlirRockTuningTableCreate()};
        bool found_table           = false;
        std::string tuning_db_path = string_value_of(MIGRAPHX_MLIR_TUNING_DB{});
        if(not tuning_db_path.empty())
        {
            std::ifstream tuning_db_tsv(tuning_db_path);
            if(tuning_db_tsv)
            {
                found_table = true;
                std::string line;
                while(std::getline(tuning_db_tsv, line))
                {
                    std::vector<std::string> tokens = split_string(line, '\t');
                    std::string arch                = tokens[0];
                    const std::string& num_cu       = tokens[1];
                    const std::string& prob         = tokens[2];
                    const std::string& perf         = tokens[3];
                    std::string key = arch.append("\t").append(num_cu).append("\t").append(prob);
                    mlirRockTuningUpdateTable(tuning_table.get(),
                                              make_mlir_string_ref(key),
                                              make_mlir_string_ref(perf),
                                              1.0);
                }
            }
        }
        else
        {
            found_table = false;
            log::warn() << "MLIR tuning db not found. Please set MIGRAPHX_MLIR_TUNING_DB for "
                           "optimal performance.";
        }
        return std::make_pair(std::move(tuning_table), found_table);
    }

    bool get_module_tuned() const
    {
        static std::pair<mlir_tuning_table, bool> tuning_table = load_tuning_table();
        if(not mlirRockTuningSetFromTable(tuning_table.first.get(), mmodule.get()))
        {
            std::array<char, ROCMLIR_TUNING_KEY_BUFSZ> prob_config;
            size_t prob_config_bytes =
                mlirRockTuningGetKey(mmodule.get(), prob_config.data(), prob_config.size());
            if(prob_config_bytes >= prob_config.size())
            {
                log::error() << "MLIR tuning key overflowed buffer, needed " << prob_config_bytes
                             << " bytes";
                return false;
            }
            std::string prob_config_str(prob_config.begin(),
                                        prob_config.begin() + prob_config_bytes);
            if(tuning_table.second)
            {
                log::info() << "MLIR tuning table did not include a key for " << prob_config_str;
            }
            dump_tuning_cfg(prob_config_str);
            return false;
        }
        return true;
    }

    mlir_context ctx;
    MlirLocation location;
    mlir_module mmodule;
    mlir_logger logger;
    problem_params pp;
    std::deque<std::string> strings{};
    std::string target_arch   = "";
    std::size_t num_cu        = 0;
    std::size_t num_chiplets  = 0;
    bool float16_accumulation = false;
    // Percentage of the L1/LDS storage given to LDS, or -1 for the driver's default split
    int lds_carveout = -1;
    // The mlir_num_ctas backend option (0, 1, 2, 4, 8 or 16; 1 asks for no clusters)
    int num_ctas_opt = 1;
    // The mlir_warp_specialize backend option
    warp_specialize_mode warp_specialize_opt = warp_specialize_mode::off;
    // The mlir_fuse_conv_chains backend option, kept only when clusters are requested
    bool fuse_conv_chains_opt = false;
    // Whether this kernel is lowered as a chain of convolutions, see resolve_convolve
    bool use_convolve      = false;
    bool convolve_resolved = false;
    std::string sym_name;
};

static void prepare(module& m) { run_passes(m, {prepare_mlir{}}); }

bool is_module_fusible(const module& m, const context& migraphx_ctx, const value& solution)
{
    // A string tuning solution is required here; a null one has no config and the
    // MLIR backend pipeline rejects it downstream, so fail fast with a clear error.
    const auto* tuning = solution.if_string();
    if(tuning == nullptr)
        MIGRAPHX_THROW("is_module_fusible requires a string tuning solution");
    auto mm = m;
    prepare(mm);
    mlir_program mp;
    mp.set_gpu_properties(migraphx_ctx);
    mp.parse(mm);
    mp.run_high_level_pipeline();
    return mlirIsModuleFusible(mp.mmodule.get(), make_mlir_string_ref(*tuning));
}

// rocMLIR can only map a layout with a unit stride to memory
static bool has_unit_stride(const shape& s) { return s.standard() or contains(s.strides(), 1); }

static shape append_unit_dim(const shape& s)
{
    auto lens    = s.lens();
    auto strides = s.strides();
    lens.push_back(1);
    strides.push_back(1);
    return {s.type(), lens, strides};
}

// Unsqueeze the return values whose output layout has no unit stride
static std::vector<shape> adjust_return_shapes(module& m, const std::vector<shape>& outputs)
{
    auto ret = std::prev(m.end());
    assert(ret->name() == "@return");
    auto returns = ret->inputs();
    assert(returns.size() == outputs.size());
    std::vector<instruction_ref> new_returns;
    std::transform(returns.begin(),
                   returns.end(),
                   outputs.begin(),
                   std::back_inserter(new_returns),
                   [&](instruction_ref ins, const shape& s) {
                       if(has_unit_stride(s))
                           return ins;
                       return m.insert_instruction(
                           ret, make_op("unsqueeze", {{"axes", {s.ndim()}}}), ins);
                   });
    if(new_returns != returns)
        m.replace_return(new_returns);
    std::vector<shape> result;
    std::transform(outputs.begin(), outputs.end(), std::back_inserter(result), [](const shape& s) {
        return has_unit_stride(s) ? s : append_unit_dim(s);
    });
    return result;
}

std::vector<shape> adjust_param_shapes(module& m, const std::vector<shape>& inputs)
{
    auto result = inputs;
    auto names  = m.get_parameter_names();
    std::sort(names.begin(), names.end());
    for(auto i : range(names.size()))
    {
        const auto& name  = names[i];
        const auto& input = inputs[i];
        auto param        = m.get_parameter(name);
        assert(param->get_shape().standard());
        if(input.standard())
            continue;
        instruction_ref new_param;
        if(has_unit_stride(input))
        {
            new_param = m.add_parameter(name + ".0", input);
        }
        else
        {
            // Give the buffer a trailing unit dimension and squeeze it away
            // inside the kernel so the layout stays expressible
            auto unit_param = m.add_parameter(name + ".0", append_unit_dim(input));
            new_param       = m.insert_instruction(
                std::next(unit_param), make_op("squeeze", {{"axes", {input.ndim()}}}), unit_param);
        }
        m.replace_instruction(param, new_param);
        m.remove_instruction(param);
    }
    // The output buffers are handled the same way with an unsqueeze before the return
    const auto& output = inputs.back();
    if(output.type() == shape::tuple_type)
        result.back() = shape{adjust_return_shapes(m, output.sub_shapes())};
    else
        result.back() = adjust_return_shapes(m, {output}).front();
    return result;
}

static void replace_params_with_literals(module& m, const std::vector<instruction_ref>& inputs)
{
    auto names = m.get_parameter_names();
    std::sort(names.begin(), names.end());
    for(auto i : range(names.size()))
    {
        const auto& name  = names[i];
        const auto& input = inputs[i];
        if(input->name() != "@literal")
            continue;
        auto param = m.get_parameter(name);
        auto lit   = m.add_literal(input->get_literal());
        m.replace_instruction(param, lit);
        m.remove_instruction(param);
    }
}

std::string dump_mlir(module m, const std::vector<shape>& inputs)
{
    const_module_ref mr = &m;
    auto shapes         = inputs;
    if(not inputs.empty())
    {
        shapes = adjust_param_shapes(m, inputs);
    }
    prepare(m);
    mlir_program mp;
    mp.parse(*mr, shapes);
    auto mod_op = mlirModuleGetOperation(mp.mmodule.get());
    return mlir_print(&mlirOperationPrint, mod_op);
}

static void abbreviate_symbol_names(std::string& n)
{
    static const std::vector<std::pair<std::string, std::string>> abbrs = {
        {"reduce_max_reshape_sub_exp_reshape_reduce_sum_reshape_div", "softmax"},
        {"reduce_max_sub_exp_reduce_sum_div", "softmax"},
        {"reshape", "rsp"},
        {"transpose", "trp"},
        {"slice", "slc"}};

    for(auto const& [key, val] : abbrs)
    {
        replace_string_inplace(n, key, val);
    }
}

static std::string compute_dump_name(const module& m, const std::string& ext)
{
    std::vector<instruction_ref> sizes;
    for(auto ins : iterator_for(m))
    {
        if(contains({"quant_convolution", "quant_dot", "convolution", "dot"}, ins->name()))
            sizes.insert(sizes.end(), ins->inputs().begin(), ins->inputs().end());
    }
    auto shape_str = "_" + shape::to_sizes_string(to_shapes(sizes));
    auto sym_names = mlir_program::get_symbol_name(m);
    abbreviate_symbol_names(sym_names);

    // On most commonly used file systems, the max file name size is 255 characters
    const int max_file_length = 255;
    std::string fname         = sym_names + shape_str;
    replace_string_inplace(fname, ", ", "_");
    replace_string_inplace(fname, ":", "s");

    if(fname.length() + ext.length() > max_file_length)
    {
        auto cnt    = "_" + std::to_string(dump_counter()++);
        auto cutoff = max_file_length - ext.length() - cnt.length();
        fname.resize(cutoff);
        fname += cnt;
    }
    fname += ext;

    return fname;
}

void dump_mlir_to_file(const context& migraphx_ctx,
                       module m,
                       const std::vector<shape>& inputs,
                       const fs::path& location)
{
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);

    auto shapes = inputs;
    if(not inputs.empty())
    {
        shapes = adjust_param_shapes(m, inputs);
    }
    prepare(m);

    auto name = compute_dump_name(m, ".mlir");
    auto f    = location / name;
    log::info() << "Dumping MLIR file to: " << f;

    // Use the compile's properties so the dump reproduces the kernel, accumulation mode included
    mlir_program mp;
    mp.set_gpu_properties(migraphx_ctx);
    mp.parse(m, shapes);
    auto mod_op = mlirModuleGetOperation(mp.mmodule.get());

    std::string mlir_str = mlir_print(&mlirOperationPrint, mod_op);

    write_string(f, mlir_str);
}

std::string dump_mlir(module m) { return dump_mlir(std::move(m), {}); }

mlir_code_object compile_mlir(const context& migraphx_ctx,
                              module m,
                              const std::vector<shape>& in_shapes,
                              const value& solution)
{
    auto shapes = adjust_param_shapes(m, in_shapes);
    prepare(m);
    const bool trace = enabled(MIGRAPHX_TRACE_MLIR{});

    static std::mutex mutex;
    if(trace)
    {
        const std::lock_guard<std::mutex> lock(mutex);
        std::cout << m << std::endl;
    }

    mlir_program mp;

    mp.set_gpu_properties(migraphx_ctx);
    mp.parse(m, shapes);
    auto mod_op = mlirModuleGetOperation(mp.mmodule.get());
    if(trace)
    {
        const std::lock_guard<std::mutex> lock(mutex);
        std::cout << mlir_print(&mlirOperationPrint, mod_op) << std::endl;
    }

    auto co            = mp.compile(solution);
    co.expected_inputs = in_shapes;
    co.output          = in_shapes.back();

    mlir_code_object mco;
    mco.cop                 = co;
    size_t num_prefill_args = mlirGetNumPrefillArgs(mp.mmodule.get());
    if(num_prefill_args > 0)
    {
        std::vector<size_t> prefill_indices(num_prefill_args);
        std::vector<MlirAttribute> prefill_mlir_values(num_prefill_args);
        mlirGetPrefillArgsInfo(
            mp.mmodule.get(), prefill_indices.data(), prefill_mlir_values.data(), num_prefill_args);
        std::vector<value> prefill_values(prefill_mlir_values.size());
        std::transform(prefill_mlir_values.begin(),
                       prefill_mlir_values.end(),
                       prefill_values.begin(),
                       [](const auto& v) -> value {
                           // migx hip::fill only supports integer type. rocMLIR types the
                           // prefill after the element type of the buffer being filled, so a
                           // kernel writing an integer output (an int8 convolution
                           // accumulating into i32, say) hands back an integer attribute
                           // rather than a float one.
                           if(mlirAttributeIsAInteger(v))
                               return static_cast<int>(mlirIntegerAttrGetValueInt(v));
                           if(mlirAttributeIsAFloat(v))
                           {
                               auto d = mlirFloatAttrGetValueDouble(v);
                               if(not float_equal(std::trunc(d), d))
                                   MIGRAPHX_THROW("rock.prefill value " + std::to_string(d) +
                                                  " is not representable as an integer");
                               return static_cast<int>(d);
                           }
                           MIGRAPHX_THROW("Unsupported rock.prefill attribute type");
                       });
        mco.prefill_indices = prefill_indices;
        mco.prefill_values  = prefill_values;
    }
    return mco;
}

std::string mlir_compile_key(const context& migraphx_ctx,
                             module m,
                             const std::vector<shape>& in_shapes,
                             const value& solution)
{
    auto shapes = adjust_param_shapes(m, in_shapes);
    prepare(m);

    mlir_program mp;
    mp.set_gpu_properties(migraphx_ctx);
    mp.parse(m, shapes);

    std::stringstream ss;
    ss << "arch=" << migraphx_ctx.get_current_device().get_device_name() << "\n";
    // Only when set, so the keys of kernels that do not use a carveout are unchanged. Older
    // rocMLIR libraries do not see it in the module, but the code object carries it.
    if(mp.lds_carveout >= 0)
        ss << "lds_carveout=" << mp.lds_carveout << "\n";
    // A chain picks the convolve pipelines but leaves the parsed module unchanged, so record
    // it. Only for a chain, so the keys of every other kernel are unchanged.
    if(mp.resolve_convolve())
        ss << "fuse_conv_chains=1\n";
    ss << "solution=" << solution << "\n";
    // The shapes are listed even though the parsed module already reflects them, because they
    // also become fields of the code object that the caller inserts.
    for(const auto& s : in_shapes)
        ss << "input=" << s << "\n";
    // The printer's defaults come from LLVM's global command-line options: rocMLIR sets
    // --mlir-print-local-scope when it is registered, and the in-process lld linker resets every
    // option during the first compile. Pinning the flags keeps the key the same however many
    // kernels the process has compiled.
    // Local scope is the form rocMLIR selects, so keys computed before any compile, which is
    // most of those already stored, still match.
    mlir_op_printing_flags flags{mlirOpPrintingFlagsCreate()};
    mlirOpPrintingFlagsUseLocalScope(flags.get());
    mlirOpPrintingFlagsEnableDebugInfo(flags.get(), /*enable=*/false, /*prettyForm=*/false);
    // Never elide constants: kernels that differ only in a large literal must not share a key.
    mlirOpPrintingFlagsElideLargeElementsAttrs(flags.get(), INTPTR_MAX);
    mlirOpPrintingFlagsElideLargeResourceString(flags.get(), INTPTR_MAX);
    // A module that fails to verify would otherwise be printed in the generic form.
    mlirOpPrintingFlagsAssumeVerified(flags.get());
    ss << mlir_print(
        [&](MlirOperation op, MlirStringCallback callback, void* data) {
            mlirOperationPrintWithFlags(op, flags.get(), callback, data);
        },
        mlirModuleGetOperation(mp.mmodule.get()));
    return ss.str();
}

instruction_ref insert_mlir(module& m,
                            instruction_ref ins,
                            code_object_op co,
                            const std::vector<instruction_ref>& inputs)
{

    std::vector<instruction_ref> refs;
    std::size_t last = 0;
    refs.reserve(inputs.size());
    std::copy(inputs.begin(), inputs.end(), std::back_inserter(refs));
    last               = refs.size() - 1;
    co.expected_inputs = to_shapes(refs);
    co.output_arg      = last;
    return m.insert_instruction(ins, co, refs);
}

tuning_config get_tuning_config_mlir(const context& migraphx_ctx,
                                     module m,
                                     const std::vector<shape>& inputs,
                                     bool exhaustive)
{
    auto shapes = adjust_param_shapes(m, inputs);
    prepare(m);
    mlir_program mp;
    mp.set_gpu_properties(migraphx_ctx);
    mp.parse(m, shapes);
    const bool trace = enabled(MIGRAPHX_TRACE_MLIR{});
    if(trace)
    {
        auto mod_op = mlirModuleGetOperation(mp.mmodule.get());
        std::cout << mlir_print(&mlirOperationPrint, mod_op) << std::endl;
    }
    auto tc = mp.get_tuning_config(exhaustive);
    static std::mutex mutex;
    if(trace)
    {
        const std::lock_guard<std::mutex> lock(mutex);
        std::cout << "Problem: " << tc.problem << std::endl;
        auto mod_op = mlirModuleGetOperation(mp.mmodule.get());
        std::cout << mlir_print(&mlirOperationPrint, mod_op) << std::endl;
    }
    return tc;
}

bool mlir_lds_usage_fits_arch(int64_t gemm_o,
                              const std::string& arch,
                              shape::type_t elem_type,
                              const module* m)
{
    mlir_program prog;
    if(m != nullptr)
    {
        prog.parse(*m);
        return mlirMIGraphXLDSUsageFitsArch(
            0, nullptr, prog.make_type(elem_type), prog.mmodule.get());
    }

    return mlirMIGraphXLDSUsageFitsArch(
        gemm_o, arch.c_str(), prog.make_type(elem_type), MlirModule{});
}

bool mlir_supports_conv_chains()
{
#if MLIR_MIGRAPHX_DIALECT_API_VERSION >= 8 && MLIR_ROCK_C_API_VERSION >= 3
    return true;
#else
    return false;
#endif
}

bool mlir_fuses_conv_chain(const context& migraphx_ctx, module m, const std::vector<shape>& inputs)
{
    // Parsed with the shapes the kernel is compiled with, so the answer is for its real layouts
    auto shapes = adjust_param_shapes(m, inputs);
    prepare(m);
    mlir_program mp;
    mp.set_gpu_properties(migraphx_ctx);
    mp.fuse_conv_chains_opt = true;
    mp.parse(m, shapes);
    // A chain rocMLIR cannot keep on chip is a pipeline rejection, reported under
    // MIGRAPHX_TRACE_MLIR; any other failure is an error
    return mp.resolve_convolve();
}

void dump_mlir_to_mxr(module m,
                      const std::vector<instruction_ref>& inputs,
                      const fs::path& location)
{
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);

    adjust_param_shapes(m, to_shapes(inputs));
    replace_params_with_literals(m, inputs);
    std::vector<instruction_ref> sizes;
    for(auto ins : iterator_for(m))
    {
        if(contains({"quant_convolution", "quant_dot", "convolution", "dot"}, ins->name()))
            sizes.insert(sizes.end(), ins->inputs().begin(), ins->inputs().end());
    }
    auto name = compute_dump_name(m, ".mxr");
    auto f    = location / name;
    log::info() << "Dumping MXR file to: " << f;
    save(program{m}, f.string());
}

#else

template <class T>
void use(T&)
{
}

std::string dump_mlir(module) { return {}; }

std::string dump_mlir(module m, const std::vector<shape>& inputs)
{
    use(m);
    use(inputs);
    return {};
}

// Disabling clang-tidy warning on non-real useage.
// NOLINTBEGIN(performance-unnecessary-value-param)
mlir_code_object compile_mlir(const context&, module, const std::vector<shape>&, const value&)
{
    return {};
}

std::string mlir_compile_key(const context&, module, const std::vector<shape>&, const value&)
{
    return {};
}

instruction_ref
// cppcheck-suppress funcArgNamesDifferent
insert_mlir(module& m, instruction_ref, code_object_op co, const std::vector<instruction_ref>&)
{
    use(co);
    use(m);
    return m.end();
}

tuning_config get_tuning_config_mlir(const context&, module, const std::vector<shape>&, bool)
{
    return {};
}

bool mlir_lds_usage_fits_arch(int64_t, const std::string&, shape::type_t, const module*)
{
    return false;
}

bool mlir_supports_conv_chains() { return false; }

bool mlir_fuses_conv_chain(const context&, module, const std::vector<shape>&) { return false; }

// Conservative "MLIR unavailable" default: the module cannot be MLIR-fused, so callers
// take their non-MLIR path. Present so libmigraphx_gpu.so has no dangling MLIR symbols
// when MIGRAPHX_MLIR is disabled.
bool is_module_fusible(const module&, const context&, const value&) { return false; }

std::vector<shape> adjust_param_shapes(module&, const std::vector<shape>&) { return {}; }

void dump_mlir_to_file(const context&, module, const std::vector<shape>&, const fs::path&) {}

void dump_mlir_to_mxr(module, const std::vector<instruction_ref>&, const fs::path&) {}
// NOLINTEND(performance-unnecessary-value-param)

#endif

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
