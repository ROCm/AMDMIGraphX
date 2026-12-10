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
#ifndef MIGRAPHX_GUARD_MIGRAPHLIB_TENSOR_DUMP_HPP
#define MIGRAPHX_GUARD_MIGRAPHLIB_TENSOR_DUMP_HPP

#include <migraphx/argument.hpp>
#include <migraphx/config.hpp>
#include <migraphx/execution_environment.hpp>
#include <migraphx/filesystem.hpp>
#include <migraphx/instruction_ref.hpp>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct program;

/// What the dump does when a tensor cannot be written.
enum class tensor_dump_error_policy
{
    /// Throw a `migraphx::exception` that names the tensor.
    fail,
    /// Log a warning that names the tensor and skip it.
    warn_and_continue
};

/// Options of a `tensor_dump_sink`.
struct MIGRAPHX_EXPORT tensor_dump_options
{
    /// Directory that receives `tensors.tsv` and the `.bin` files. It is created when it does not
    /// exist and must not already contain a `tensors.tsv`.
    fs::path directory;
    /// Only dump instructions whose kernel id matches this ECMAScript regular expression (searched,
    /// not fully matched). Empty selects everything.
    std::string include;
    /// Skip instructions whose kernel id matches this regular expression. Empty skips nothing.
    std::string exclude;
    /// Only dump the results of `gpu::code_object` instructions.
    bool code_objects_only = false;
    /// Also dump the inputs of the selected instructions, copied right before they run
    /// (`stage` is `input`). Needs `tensor_dump_sink::attach`. Inputs that hold nothing yet
    /// (allocations, scratch memory, output parameters), tuples, and constants are skipped.
    bool dump_inputs = false;
    /// With `dump_inputs`, also dump inputs that are constants of the program (`@literal`),
    /// which are usually the weights.
    bool include_constant_inputs = false;
    /// A single tensor larger than this many bytes is an error (see `on_error`).
    std::size_t max_tensor_bytes = std::size_t{1} << 30u;
    /// Once the dump holds this many bytes, every further tensor is an error (see `on_error`).
    std::size_t max_total_bytes       = std::size_t{16} << 30u;
    tensor_dump_error_policy on_error = tensor_dump_error_policy::fail;
};

/**
 * @brief Writes the tensors of a running program to a directory.
 *
 * The directory holds one `tensors.tsv` manifest, one row per tensor, and one raw `.bin` file per
 * tensor with the logical row-major elements of the tensor (strides are resolved, nothing is
 * converted). The manifest layout is described in `docs/dev/tensor_dump.rst`; its first columns
 * are the ones of the HIP-EP post-fusion dump, so the same tools can read both.
 *
 * The sink is only used when it is asked for: a program that runs without `trace_callback()` does
 * no file I/O and no extra copy. The program must not change between the construction of the sink
 * and the last evaluation that uses it.
 */
struct MIGRAPHX_EXPORT tensor_dump_sink
{
    tensor_dump_sink(const program& p, tensor_dump_options options);

    /// Starts a new execution of the program: increments `execution_id` of the following rows.
    void begin_execution();

    /// Dumps the output of an instruction. Instructions that have no compute result or are
    /// excluded by the options are ignored.
    void operator()(instruction_ref ins, const argument& output) const;

    /// A function for `execution_environment::trace` that forwards to this sink.
    std::function<void(instruction_ref, const argument&)> trace_callback() const;

    /// Sets the callbacks of `env` that this sink needs: `trace` for the outputs, and with
    /// `dump_inputs` also `select_inputs` and `trace_inputs`.
    void attach(execution_environment& env) const;

    /// Number of tensor files written so far.
    std::size_t tensors_written() const;
    /// Number of tensor bytes written so far.
    std::size_t bytes_written() const;

    private:
    struct impl;
    std::shared_ptr<impl> state;
};

/// The elements of `a` in logical row-major order, with every stride resolved (broadcast and
/// transposed views included). The elements are copied bit for bit. Throws when the shape is
/// dynamic, a tuple, or describes memory outside of the buffer of `a`.
MIGRAPHX_EXPORT std::vector<char> gather_logical_row_major(const argument& a);

/// The name of an element type in a tensor dump manifest (`f32`, `f16`, `bf16`, `i64`, ...).
MIGRAPHX_EXPORT std::string tensor_dump_dtype_name(shape::type_t t);

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif // MIGRAPHX_GUARD_MIGRAPHLIB_TENSOR_DUMP_HPP
