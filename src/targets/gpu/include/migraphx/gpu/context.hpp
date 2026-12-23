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
#ifndef MIGRAPHX_GUARD_RTGLIB_CONTEXT_HPP
#define MIGRAPHX_GUARD_RTGLIB_CONTEXT_HPP

#include <migraphx/gpu/export.h>
#include <migraphx/context.hpp>
#include <migraphx/gpu/miopen.hpp>
#if !MIGRAPHX_USE_MIOPEN
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <migraphx/manage_ptr.hpp>
#endif
#include <migraphx/gpu/rocblas.hpp>
#include <migraphx/gpu/hipblaslt.hpp>
#include <migraphx/gpu/hip.hpp>
#include <migraphx/env.hpp>
#include <migraphx/enum.hpp>
#include <migraphx/config.hpp>
#include <migraphx/logger.hpp>
#include <migraphx/gpu/device_name.hpp>
#include <migraphx/gpu/problem_cache.hpp>
#include <migraphx/gpu/device_description.hpp>
#include <migraphx/gpu/kernel.hpp>
#include <unordered_map>
#include <memory>
#include <optional>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_ENABLE_NULL_STREAM)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_NSTREAMS)

struct binary_cache;

/// Lets a context own a cache without seeing its definition.
MIGRAPHX_GPU_EXPORT std::shared_ptr<binary_cache> make_binary_cache();

using hip_event_ptr = MIGRAPHX_MANAGE_PTR(hipEvent_t, hipEventDestroy);

struct hip_device
{
    hip_device() { add_stream(); }

    hip_device(std::size_t id, std::size_t n)
        : device_id(id), desc(device_description::from_device(id))
    {
        // Set the device prior to Events that get created within a Context.
        set_device(device_id);

        for(std::size_t i = 0; i < n; i++)
            add_stream();
    }

    explicit hip_device(const device_description& d) : cross_compile_mode(true), desc(d)
    {
        desc.normalize();
        if(desc.arch.empty())
            MIGRAPHX_THROW("Cross-compile device_description.arch must be set");
        add_stream();
    }

    struct stream
    {
        using hip_stream_ptr = MIGRAPHX_MANAGE_PTR(hipStream_t, hipStreamDestroy);

        stream() {}

        stream(std::size_t device_number) : id(device_number) {}

        void setup() const { set_device(id); }

        static hip_stream_ptr create_stream()
        {
            hipStream_t result = nullptr;
            auto status        = hipStreamCreateWithFlags(&result, hipStreamNonBlocking);
            if(status != hipSuccess)
                MIGRAPHX_THROW("Failed to allocate stream: " + hip_error(status));
            return hip_stream_ptr{result};
        }

        hipStream_t get()
        {
            if(external_stream.has_value())
                return external_stream.value();
            if(not enabled(MIGRAPHX_ENABLE_NULL_STREAM{}))
            {
                setup();
                if(s == nullptr)
                    s = create_stream();
                assert(s.get() != nullptr);
                return s.get();
            }
            return nullptr;
        }

#if MIGRAPHX_USE_MIOPEN
        auto create_miopen_handle()
        {
            if(not enabled(MIGRAPHX_ENABLE_NULL_STREAM{}))
                return make_obj<miopen_handle>(&miopenCreateWithStream, get());
            else
                return make_obj<miopen_handle>(&miopenCreate);
        }

        auto get_miopen()
        {
            setup();
            if(mihandle == nullptr)
                mihandle = create_miopen_handle();
            assert(mihandle.get() != nullptr);
            return mihandle.get();
        }
#endif

#if MIGRAPHX_USE_ROCBLAS
        auto get_rocblas()
        {
            setup();
            if(rbhandle == nullptr)
                rbhandle = create_rocblas_handle_ptr(get());
            assert(rbhandle.get() != nullptr);
            return rbhandle.get();
        }
#endif

#if MIGRAPHX_USE_HIPBLASLT
        auto get_hipblaslt()
        {
            setup();
            if(hblthandle == nullptr)
            {
                hblthandle = create_hipblaslt_handle_ptr();
            }
            assert(hblthandle.get() != nullptr);
            return hblthandle.get();
        }
#endif

        void set_raw_stream(hipStream_t raw_stream)
        {
#if MIGRAPHX_USE_MIOPEN
            if(mihandle != nullptr)
                miopenSetStream(mihandle.get(), raw_stream);
#endif
#if MIGRAPHX_USE_ROCBLAS
            if(rbhandle != nullptr)
                rocblas_set_stream(rbhandle.get(), raw_stream);
#endif
        }

        bool has_external_stream() const { return external_stream.has_value(); }

        void set_queue(hipStream_t q)
        {
            external_stream = q;
            set_raw_stream(q);
        }

        void restore_queue()
        {
            external_stream.reset();
            set_raw_stream(s.get());
        }

        void wait() const
        {
            hipStream_t cur = external_stream.value_or(s.get());
            if(cur == nullptr)
                return;
            setup();
            auto status = hipStreamSynchronize(cur);
            if(status != hipSuccess)
                MIGRAPHX_THROW("Failed to wait: " + hip_error(status));
        }

        void wait(hipEvent_t event)
        {
            setup();
            auto status = hipStreamWaitEvent(get(), event, 0);
            if(status != hipSuccess)
                MIGRAPHX_THROW("Failed to wait: " + hip_error(status));
        }

        void record(hipEvent_t event)
        {
            setup();
            auto status = hipEventRecord(event, get());
            if(status != hipSuccess)
                MIGRAPHX_THROW("Failed to record: " + hip_error(status));
        }

        private:
        std::size_t id           = 0;
        shared<hip_stream_ptr> s = nullptr;
        std::optional<hipStream_t> external_stream{};

#if MIGRAPHX_USE_MIOPEN
        shared<miopen_handle> mihandle = nullptr;
#endif
#if MIGRAPHX_USE_ROCBLAS
        shared<rocblas_handle_ptr> rbhandle = nullptr;
#endif

#if MIGRAPHX_USE_HIPBLASLT
        shared<hipblaslt_handle_ptr> hblthandle = nullptr;
#endif
    };

    void add_stream() { streams.emplace_back(device_id); }

    stream& get_stream() { return streams.at(current_stream); }

    stream& get_stream(std::size_t n) { return streams.at(n); }

    const stream& get_stream() const { return streams.at(current_stream); }

    const stream& get_stream(std::size_t n) const { return streams.at(n); }

    void set_stream(std::size_t n) { current_stream = n; }

    std::size_t nstreams() const { return streams.size(); }

    void create_streams(std::size_t n)
    {
        while(streams.size() < n + 1)
            add_stream();
    }

    std::size_t stream_id() const { return current_stream; }

    const device_description& get_device_description() const { return desc; }

    std::string get_device_name() const { return desc.arch; }

    std::string get_gfx_name() const { return gpu::get_gfx_name(get_device_name()); }

    std::size_t get_cu_count() const { return desc.num_cu; }

    std::size_t get_chiplet_count() const { return desc.num_chiplets; }

    bool is_cross_compile() const { return cross_compile_mode; }

    std::size_t get_max_workitems_per_cu() const { return desc.max_threads_per_cu; }

    std::size_t get_max_workitems_per_block() const { return desc.max_threads_per_block; }

    /// Number of resident workgroups when using the maximum block size
    std::size_t get_max_workgroups() const
    {
        assert(desc.max_threads_per_block > 0);
        return desc.num_cu * desc.max_threads_per_cu / desc.max_threads_per_block;
    }

    std::size_t get_wavefront_size() const { return desc.wavefront_size; }

    std::size_t get_last_level_cache_size() const { return desc.last_level_cache_size; }

    std::size_t get_max_shared_memory_per_block() const { return desc.max_shared_memory_per_block; }

    private:
    std::size_t device_id      = 0;
    std::size_t current_stream = 0;
    bool cross_compile_mode    = false;
    std::vector<stream> streams;
    device_description desc = {};

    public:
    std::unordered_map<std::string, argument> preallocations{};
};

// The warp-specialization request passed to rocMLIR, which builds the candidates. off: none.
// tune: rocMLIR adds a warp-specialized copy of each eligible candidate, so the benchmark
// decides. force: rocMLIR replaces each eligible candidate by its warp-specialized copy.
//
// A nested enum, as layout_convolution::layout_order is, so that the generated to_string is
// found only through ADL and does not hide migraphx::to_string in this namespace.
struct warp_specialize_mode_holder
{
    MIGRAPHX_NESTED_ENUM(warp_specialize_mode, off, tune, force)
};
using warp_specialize_mode = warp_specialize_mode_holder::warp_specialize_mode;

struct context
{
    struct auto_save_problem_cache : problem_cache
    {
        auto_save_problem_cache() : problem_cache{} {}

        auto_save_problem_cache(const auto_save_problem_cache&)            = delete;
        auto_save_problem_cache& operator=(const auto_save_problem_cache&) = delete;
        virtual ~auto_save_problem_cache()
        {
            // The destructor is implicitly noexcept, so a save() failure (disk
            // full, permissions) must be swallowed here or it would terminate.
            // save() is a no-op when no writable file paths are configured.
            try
            {
                this->save();
            }
            catch(const std::exception& e)
            {
                log::warn() << "auto_save_problem_cache: save failed: " << e.what();
            }
            catch(...)
            {
                log::warn() << "auto_save_problem_cache: save failed: unknown error";
            }
        }
    };
    context(std::size_t device_id = 0, std::size_t n = value_of(MIGRAPHX_NSTREAMS{}, 1))
        : current_device(std::make_shared<hip_device>(device_id, n)),
          begin_event(create_event()),
          finish_event(create_event())
    {
        // Bind the cache to this context's device (cross-compile safe: the
        // key is derived from the context, not a live HIP query).
        pc->set_device_key(*this);
    }

    /// Construct a context for a device that is not present, which can only be
    /// used to compile and not to execute.
    explicit context(const device_description& desc)
        : current_device(std::make_shared<hip_device>(desc))
    {
    }

    hip_device& get_current_device()
    {
        assert(current_device != nullptr);
        return *current_device;
    }

    const hip_device& get_current_device() const
    {
        assert(current_device != nullptr);
        return *current_device;
    }

    bool is_cross_compile() const
    {
        return current_device != nullptr and current_device->is_cross_compile();
    }

    bool get_exhaustive_tune_flag() const { return exhaustive_tune; }

    void set_exhaustive_tune_flag(bool t) { exhaustive_tune = t; }

    // When true, kernels compile in-process instead of spawning migraphx-hiprtc-driver; the
    // binary cache's compiler-version probe still spawns it.
    // Set via compile_options::backend_options["hiprtc_disable_processes"].
    bool get_disable_processes() const { return disable_processes; }

    void set_disable_processes(bool v) { disable_processes = v; }

    // When true, MLIR kernels request 16-bit accumulation from rocMLIR.
    // Set via compile_options::backend_options["mlir_float16_accumulation"].
    bool get_mlir_float16_accumulation() const { return mlir_float16_accumulation; }

    void set_mlir_float16_accumulation(bool v) { mlir_float16_accumulation = v; }

    // The percentage (0 to 100) of the combined L1/LDS storage to use as LDS for the kernels
    // compiled with this context, or -1 to keep the driver's default split. It is recorded on
    // the kernels that support it and applied before each launch.
    // Set via compile_options::backend_options["lds_carveout"].
    int get_lds_carveout() const { return lds_carveout; }

    void set_lds_carveout(int v) { lds_carveout = v; }

    // The cluster size requested from rocMLIR for MLIR kernels. rocMLIR builds the candidates:
    // 0 leaves the cluster sizes to its tuning space, 1 (the default) asks for unclustered
    // candidates only, and 2, 4, 8 or 16 asks it to also offer candidates with up to that many
    // workgroups per cluster, capped by what the device supports.
    // Set via compile_options::backend_options["mlir_num_ctas"].
    int get_mlir_num_ctas() const { return mlir_num_ctas; }

    void set_mlir_num_ctas(int v) { mlir_num_ctas = v; }

    // The warp-specialization request for MLIR kernels, see warp_specialize_mode.
    // Set via compile_options::backend_options["mlir_warp_specialize"].
    warp_specialize_mode get_mlir_warp_specialize() const { return mlir_warp_specialize; }

    void set_mlir_warp_specialize(warp_specialize_mode v) { mlir_warp_specialize = v; }

    // Let rocMLIR fuse a chain of convolutions into one kernel where it can, with mlir_num_ctas
    // as the cluster size. Other kernels are unchanged, and so is everything at mlir_num_ctas 1.
    // Set via compile_options::backend_options["mlir_fuse_conv_chains"].
    bool get_mlir_fuse_conv_chains() const { return mlir_fuse_conv_chains; }

    void set_mlir_fuse_conv_chains(bool v) { mlir_fuse_conv_chains = v; }

    hip_device::stream& get_stream() { return get_current_device().get_stream(); }
    hip_device::stream& get_stream(std::size_t n) { return get_current_device().get_stream(n); }

    const hip_device::stream& get_stream() const { return get_current_device().get_stream(); }
    const hip_device::stream& get_stream(std::size_t n) const
    {
        return get_current_device().get_stream(n);
    }

    void set_stream(std::size_t n) { get_current_device().set_stream(n); }

    void create_streams(std::size_t n) { get_current_device().create_streams(n); }

    void create_events(std::size_t num_of_events)
    {
        for(std::size_t i = events.size(); i < num_of_events + 1; ++i)
            events.emplace_back(create_event());
    }

    hipEvent_t get_event(std::size_t i) const { return events.at(i).get(); }

    std::vector<argument> literals{};
    void finish() const
    {
        if(is_cross_compile())
            MIGRAPHX_THROW("Cannot execute in cross-compilation mode");
        get_stream().wait();
    }

    static hip_event_ptr create_event()
    {
        hipEvent_t event;
        auto status = hipEventCreateWithFlags(&event, hipEventDisableTiming);
        if(status != hipSuccess)
            MIGRAPHX_THROW("Failed to create event: " + hip_error(status));
        return hip_event_ptr{event};
    }

    static hip_event_ptr create_event_for_timing()
    {
        hipEvent_t event;
        auto status = hipEventCreate(&event);
        if(status != hipSuccess)
            MIGRAPHX_THROW("Failed to create event: " + hip_error(status));
        return hip_event_ptr{event};
    }

    value to_value() const
    {
        value result;
        result["events"]  = events.size();
        result["streams"] = current_device->nstreams();
        // Kernels of a dynamic model compile at run time with the loaded context. The key is
        // written only when set, so other programs serialize as before.
        if(mlir_float16_accumulation)
            result["mlir_float16_accumulation"] = true;
        // 0 is a real request, so only the unset value is left out
        if(lds_carveout >= 0)
            result["lds_carveout"] = lds_carveout;
        if(mlir_num_ctas != 1)
            result["mlir_num_ctas"] = mlir_num_ctas;
        if(mlir_warp_specialize != warp_specialize_mode::off)
            result["mlir_warp_specialize"] = to_string(mlir_warp_specialize);
        if(mlir_fuse_conv_chains)
            result["mlir_fuse_conv_chains"] = true;

        return result;
    }

    void from_value(const value& v)
    {
        auto v_events        = v.at("events");
        std::size_t n_events = v_events.without_key().to<std::size_t>();
        this->create_events(n_events - 1);

        auto v_streams        = v.at("streams");
        std::size_t n_streams = v_streams.without_key().to<std::size_t>();

        mlir_float16_accumulation = v.contains("mlir_float16_accumulation") and
                                    v.at("mlir_float16_accumulation").without_key().to<bool>();
        lds_carveout  = v.get("lds_carveout", -1);
        mlir_num_ctas = v.get("mlir_num_ctas", 1);
        mlir_warp_specialize =
            from_string<warp_specialize_mode>(v.get("mlir_warp_specialize", std::string{"off"}));
        mlir_fuse_conv_chains = v.contains("mlir_fuse_conv_chains") and
                                v.at("mlir_fuse_conv_chains").without_key().to<bool>();

        auto device          = get_device_id();
        this->current_device = std::make_shared<hip_device>(device, n_streams);
        // Refresh the cache's device binding to match the rehydrated device.
        if(pc != nullptr)
            pc->set_device_key(*this);
    }

    // Pure event-based synchronization point.  Records an event on the
    // caller's queue and makes the context's current stream wait on it.
    void wait_for(any_ptr queue)
    {
        if(is_cross_compile())
            MIGRAPHX_THROW("Cannot execute in cross-compilation mode");
        auto status = hipEventRecord(begin_event.get(), queue.get<hipStream_t>());
        if(status != hipSuccess)
            MIGRAPHX_THROW("Failed to record: " + hip_error(status));
        get_stream().wait(begin_event.get());
    }

    // Symmetric counterpart of wait_for().  Records an event on the context's
    // current stream and makes the caller's queue wait on it.
    void finish_on(any_ptr queue)
    {
        if(is_cross_compile())
            MIGRAPHX_THROW("Cannot execute in cross-compilation mode");
        get_stream().record(finish_event.get());
        auto status = hipStreamWaitEvent(queue.get<hipStream_t>(), finish_event.get(), 0);
        if(status != hipSuccess)
            MIGRAPHX_THROW("Failed to wait on event: " + hip_error(status));
    }

    any_ptr get_queue()
    {
        if(is_cross_compile())
            MIGRAPHX_THROW("Cannot execute in cross-compilation mode");
        auto* s = get_stream().get();
        return s == nullptr ? any_ptr{} : any_ptr{s};
    }

    // Bind a caller-provided queue for subsequent submissions.
    // Passing an empty / null any_ptr is equivalent to binding the HIP
    // default stream (nullptr), which is a distinct, valid operation from
    // restore_queue() -- the two must not be conflated.  We bypass the typed
    // any_ptr accessor when the pointer is null because a default-constructed
    // any_ptr carries no type name and would otherwise throw on get<>().
    void set_queue(any_ptr queue)
    {
        hipStream_t s = queue.unsafe_get() == nullptr ? nullptr : queue.get<hipStream_t>();
        get_stream().set_queue(s);
    }

    void restore_queue() { get_stream().restore_queue(); }

    std::pair<hipEvent_t, hipEvent_t> get_perf_events() const
    {
        if(measure_perf)
            return std::make_pair(start_event.get(), stop_event.get());
        return std::make_pair(nullptr, nullptr);
    }

    static float get_elapsed_ms(hipEvent_t start, hipEvent_t stop)
    {
        float result = 0;
        if(start != nullptr and stop != nullptr)
        {
            auto status = hipEventElapsedTime(&result, start, stop);
            if(status != hipSuccess)
                MIGRAPHX_THROW("Failed hipEventElapsedTime: " + hip_error(status));
        }
        return result;
    }

    /// Access the problem cache directly to look up, insert, mark, and save
    /// tuning solutions (see problem_cache for the layered priority search).
    problem_cache& get_problem_cache() { return *pc; }

    /// Configure the problem cache from the read-only caches (system-level,
    /// never written) and the read/write developer caches (solutions save back).
    void load_problem_caches(const std::vector<std::string>& read_only_paths,
                             const std::vector<std::string>& writable_paths)
    {
        pc->load(read_only_paths, writable_paths);
    }

    /// Compiled kernels shared across every module compiled with this context.
    binary_cache& get_binary_cache()
    {
        assert(bc != nullptr);
        return *bc;
    }

    /// Replace the default cache with one built from the compile options.
    void set_binary_cache(std::shared_ptr<binary_cache> bcache) { bc = std::move(bcache); }

    // The first call for a module_id loads the module and later calls resolve their symbol in it;
    // a negative id loads a private module. Finalize runs sequentially per program, so the table
    // needs no locking.
    kernel load_kernel(std::int64_t module_id,
                       const value::binary& code_object,
                       const std::string& symbol_name)
    {
        if(module_id < 0)
            return {code_object, symbol_name};
        return {shared_modules.try_emplace(module_id, code_object).first->second, symbol_name};
    }

    private:
    // TODO: Make this a vector to support multiple devices
    std::shared_ptr<hip_device> current_device;
    std::vector<shared<hip_event_ptr>> events;
    bool exhaustive_tune           = false;
    bool disable_processes         = false;
    bool mlir_float16_accumulation = false;
    int lds_carveout                          = -1;
    int mlir_num_ctas                         = 1;
    warp_specialize_mode mlir_warp_specialize = warp_specialize_mode::off;
    bool mlir_fuse_conv_chains                = false;
    bool measure_perf              = false;
    // for event perf timing
    shared<hip_event_ptr> start_event = nullptr;
    shared<hip_event_ptr> stop_event  = nullptr;
    // for stream synchronization
    shared<hip_event_ptr> begin_event           = nullptr;
    shared<hip_event_ptr> finish_event          = nullptr;
    std::shared_ptr<auto_save_problem_cache> pc = std::make_shared<auto_save_problem_cache>();
    std::shared_ptr<binary_cache> bc            = make_binary_cache();
    // Loaded modules keyed by code_object_op::module_id, see load_kernel
    std::unordered_map<std::int64_t, code_module> shared_modules;
};

inline void migraphx_to_value(value& v, const context& ctx) { v = ctx.to_value(); }
inline void migraphx_from_value(const value& v, context& ctx) { ctx.from_value(v); }

} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
