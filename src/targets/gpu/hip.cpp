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

#include <migraphx/gpu/hip.hpp>
#include <migraphx/manage_ptr.hpp>
#include <migraphx/register_op.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/device/contiguous.hpp>
#include <migraphx/gpu/device/fill.hpp>
#include <migraphx/gpu/device/generate_random.hpp>
#if MIGRAPHX_USE_MIOPEN
#include <miopen/miopen.h>
#endif
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

MIGRAPHX_REGISTER_OP(hip_allocate)
MIGRAPHX_REGISTER_OP(hip_fill)
MIGRAPHX_REGISTER_OP(hip_sync_stream)
MIGRAPHX_REGISTER_OP(hip_load_scalar)
MIGRAPHX_REGISTER_OP(hip_copy_to_gpu)
MIGRAPHX_REGISTER_OP(hip_copy_from_gpu)
MIGRAPHX_REGISTER_OP(hip_copy)
MIGRAPHX_REGISTER_OP(hip_allocate_memory)
MIGRAPHX_REGISTER_OP(hip_copy_literal)

using hip_ptr      = MIGRAPHX_MANAGE_PTR(void, hipFree);
using hip_host_ptr = MIGRAPHX_MANAGE_PTR(void, hipHostUnregister);

std::string hip_error(int error) { return hipGetErrorString(static_cast<hipError_t>(error)); }

static bool is_device_ptr(const void* ptr)
{
    hipPointerAttribute_t attr;
    auto status = hipPointerGetAttributes(&attr, ptr);
    if(status != hipSuccess)
        return false;
    return attr.type == hipMemoryTypeDevice;
}

static void* get_device_ptr(void* hptr)
{
    void* result = nullptr;
    auto status  = hipHostGetDevicePointer(&result, hptr, 0);
    if(status != hipSuccess)
        MIGRAPHX_THROW("Failed getting device pointer: " + hip_error(status));
    return result;
}

struct host_ptr_cache
{
    std::unordered_map<void*, std::weak_ptr<void>> cache;
    std::mutex m;
    std::shared_ptr<void> get(void* ptr)
    {
        std::lock_guard<std::mutex> lock(m);
        auto it = cache.find(ptr);
        if(it != cache.end())
            return it->second.lock();
        return nullptr;
    }

    void put(const std::shared_ptr<void>& p)
    {
        std::lock_guard<std::mutex> lock(m);
        cache[p.get()] = p;
    }
};

static host_ptr_cache& get_host_ptr_cache()
{
    static host_ptr_cache cache;
    return cache;
}

static std::shared_ptr<void> allocate_gpu(std::size_t sz, bool host = false)
{
    void* alloc_ptr = nullptr;
    auto status     = host ? hipHostMalloc(&alloc_ptr, sz) : hipMalloc(&alloc_ptr, sz);
    if(status != hipSuccess)
    {
        if(host)
            MIGRAPHX_THROW("Gpu allocation failed: " + hip_error(status));
        else
            return allocate_gpu(sz, true);
    }
    assert(alloc_ptr != nullptr);
    std::shared_ptr<void> result = share(hip_ptr{alloc_ptr});
    if(host)
    {
        get_host_ptr_cache().put(result);
    }
    return result;
}

static std::shared_ptr<void> register_on_gpu(void* ptr, std::size_t sz)
{
    std::shared_ptr<void> result = get_host_ptr_cache().get(ptr);
    if(result)
    {
        return result;
    }
    auto status = hipHostRegister(ptr, sz, hipHostRegisterMapped);
    if(status != hipSuccess)
        MIGRAPHX_THROW("Gpu register failed: " + hip_error(status));
    result = share(hip_host_ptr{ptr});
    get_host_ptr_cache().put(result);
    return result;
}

template <class T>
static std::vector<T> read_from_gpu(const void* x, std::size_t sz)
{
    gpu_sync();
    std::vector<T> result(sz);
    assert(not is_device_ptr(result.data()));
    if(not is_device_ptr(x))
    {
        MIGRAPHX_THROW(
            "read_from_gpu() requires Src buffer to be on the GPU, Copy from gpu failed\n");
    }
    auto status = hipMemcpy(result.data(), x, sz * sizeof(T), hipMemcpyDeviceToHost);
    if(status != hipSuccess)
        MIGRAPHX_THROW("Copy from gpu failed: " + hip_error(status)); // NOLINT
    return result;
}

std::shared_ptr<void> write_to_gpu(const void* x, std::size_t sz, bool host)
{
    gpu_sync();
    auto result = allocate_gpu(sz, host);
    assert(host or is_device_ptr(result.get()));
    assert(not is_device_ptr(x));
    auto status = hipMemcpy(result.get(), x, sz, hipMemcpyHostToDevice);
    if(status != hipSuccess)
        MIGRAPHX_THROW("Copy to gpu failed: " + hip_error(status));
    return result;
}

argument allocate_gpu(const shape& s, bool host)
{
    auto p = allocate_gpu(s.bytes() + 1, host);
    return {s, [p]() mutable { return reinterpret_cast<char*>(p.get()); }};
}

// Unregistering waits for pending gpu work that may still read the host buffer, so the
// registration is declared last to be released before the buffer
struct registered_host_buffer
{
    argument host;
    std::shared_ptr<void> registration;
};

argument register_on_gpu(const argument& arg)
{
    // An empty argument, such as a KV cache of length 0, has no host memory to register
    if(arg.get_shape().bytes() == 0)
        return arg;
    auto r          = std::make_shared<registered_host_buffer>();
    r->host         = arg.share();
    r->registration = register_on_gpu(r->host.data(), r->host.get_shape().bytes());
    return {r->host.get_shape(), [r] { return get_device_ptr(r->registration.get()); }};
}

argument to_gpu(const argument& arg, bool host)
{
    argument result;
    shape arg_shape = arg.get_shape();
    if(arg_shape.type() == shape::tuple_type)
    {
        std::vector<argument> sub_obj = arg.get_sub_objects();
        std::vector<argument> res_args;
        migraphx::transform(
            sub_obj, std::back_inserter(res_args), [&](const auto& x) { return to_gpu(x, host); });
        result = argument{res_args};
    }
    else
    {
        auto p = write_to_gpu(arg.data(), arg.get_shape().bytes(), host);
        result = {arg.get_shape(), p};
    }
    return result;
}

struct copy_cache
{
    std::shared_ptr<argument> get(const std::string& key)
    {
        std::lock_guard<std::mutex> lock(m);
        auto it = cache.find(key);
        if(it != cache.end())
            return it->second.lock();
        return nullptr;
    }

    void put(const std::string& key, const std::shared_ptr<argument>& arg)
    {
        std::lock_guard<std::mutex> lock(m);
        cache[key] = arg;
    }

    private:
    std::unordered_map<std::string, std::weak_ptr<argument>> cache;
    std::mutex m;
};

static copy_cache& get_copy_cache()
{
    static copy_cache cache;
    return cache;
}

// An argument for the same data as arg that keeps the owner alive
static argument share_owner(const argument& arg, const std::shared_ptr<argument>& owner)
{
    if(arg.get_shape().type() != shape::tuple_type)
        return {arg.get_shape(), [arg, owner] { return arg.data(); }};
    std::vector<argument> sub_objects = arg.get_sub_objects();
    std::vector<argument> result;
    migraphx::transform(sub_objects, std::back_inserter(result), [&](const argument& sub) {
        return share_owner(sub, owner);
    });
    return {result};
}

argument cache_copy(const std::string& key, const std::function<argument()>& loader)
{
    auto data = get_copy_cache().get(key);
    if(data == nullptr)
    {
        data = std::make_shared<argument>(to_gpu(loader()));
        get_copy_cache().put(key, data);
    }
    return share_owner(*data, data);
}

argument from_gpu(const argument& arg)
{
    argument result;
    shape arg_shape = arg.get_shape();
    if(arg_shape.type() == shape::tuple_type)
    {
        std::vector<argument> sub_obj = arg.get_sub_objects();
        std::vector<argument> res_args;
        migraphx::transform(
            sub_obj, std::back_inserter(res_args), [&](const auto& x) { return from_gpu(x); });
        result = argument{res_args};
    }
    else
    {
        auto v = read_from_gpu<migraphx::byte>(arg.data(), arg.get_shape().bytes());
        // cppcheck-suppress returnDanglingLifetime
        result = {arg.get_shape(), [v]() mutable { return v.data(); }};
    }
    return result;
}

void set_device(std::size_t id)
{
    auto status = hipSetDevice(id);
    if(status != hipSuccess)
        MIGRAPHX_THROW("Error setting device: " + hip_error(status));
}

void gpu_sync()
{
    auto status = hipDeviceSynchronize();
    if(status != hipSuccess)
        MIGRAPHX_THROW("hip device synchronization failed: " + hip_error(status));
}

void gpu_sync(const context& ctx) { ctx.finish(); }

void gpu_spin_sync(context& ctx)
{
    for(;;)
    {
        auto status = hipStreamQuery(ctx.get_stream().get());
        if(status == hipSuccess)
            return;
        if(status != hipErrorNotReady)
            MIGRAPHX_THROW("hip stream query failed: " + hip_error(status));
    }
}

static void hip_async_memset(context& ctx, const argument& dst, int value)
{
    std::size_t dst_size = dst.get_shape().bytes();
    auto status          = hipMemsetAsync(dst.data(), value, dst_size, ctx.get_stream().get());
    if(status != hipSuccess)
        MIGRAPHX_THROW("Gpu fill failed: " + hip_error(status));
}

static void
hip_async_copy(context& ctx, const argument& src, const argument& dst, hipMemcpyKind kind)
{
    std::size_t src_size = src.get_shape().bytes();
    std::size_t dst_size = dst.get_shape().bytes();
    if(src_size > dst_size)
        MIGRAPHX_THROW("Not enough memory available in destination to do copy");
    auto status = hipMemcpyAsync(dst.data(), src.data(), src_size, kind, ctx.get_stream().get());
    if(status != hipSuccess)
        MIGRAPHX_THROW("Gpu copy failed: " + hip_error(status));
}

void gpu_copy(context& ctx, const argument& src, const argument& dst)
{
    // Launching the copy kernel on an empty argument fails
    if(src.get_shape().elements() == 0)
        return;
    // Workaround: Use contiguous as hip's memcpy is broken
    device::contiguous(ctx.get_stream().get(), dst, src);
    // hip_async_copy(ctx, src, dst, hipMemcpyDeviceToDevice);
}

void copy_to_gpu(context& ctx, const argument& src, const argument& dst)
{
    if(src.get_shape() == dst.get_shape() and dst.get_shape().packed())
    {
        hip_async_copy(ctx, src, dst, hipMemcpyHostToDevice);
    }
    else
    {
        gpu_copy(ctx, register_on_gpu(src), dst);
    }
}

void copy_from_gpu(context& ctx, const argument& src, const argument& dst)
{
    if(src.get_shape() == dst.get_shape() and dst.get_shape().packed())
    {
        hip_async_copy(ctx, src, dst, hipMemcpyDeviceToHost);
    }
    else
    {
        gpu_copy(ctx, src, register_on_gpu(dst));
    }
}

argument get_preallocation(context& ctx, const std::string& id)
{
    return ctx.get_current_device().preallocations.at(id);
}

void gpu_fill(context& ctx, const argument& dst, int value)
{
    if(dst.get_sub_objects().empty())
    {
        if(dst.get_shape().packed())
        {
            // A packed tensor can be zeroed bytewise; memset with other values
            // would fill bytes, not elements
            assert(value == 0);
            hip_async_memset(ctx, dst, value);
        }
        else
        {
            device::fill(ctx.get_stream().get(), dst, value);
        }
    }
    else
    {
        for(const auto& arg : dst.get_sub_objects())
            gpu_fill(ctx, arg, value);
    }
}

static void fill_random(context& ctx, const argument& dst, unsigned long seed)
{
    if(dst.get_sub_objects().empty())
    {
        device::generate_random(ctx.get_stream().get(), dst, seed);
    }
    else
    {
        for(const auto& arg : dst.get_sub_objects())
            fill_random(ctx, arg, seed);
    }
}

argument gpu_generate_random(context& ctx, const shape& s, unsigned long seed)
{
    auto result = allocate_gpu(s);
    fill_random(ctx, result, seed);
    return result;
}

void store_preallocated_param(context& ctx, const std::string& id, const argument& a)
{
    ctx.get_current_device().preallocations[id] = a;
}

// clang-format off
} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
