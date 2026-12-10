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
#include <migraphx/tune_axis.hpp>
#include <migraphx/gpu/compiler.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/compile_hip_code_object.hpp>
#include <migraphx/gpu/compile_hip.hpp>
#include <migraphx/gpu/compile_gen.hpp>
#include <migraphx/reduce_dims.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/module.hpp>
#include <migraphx/builtin.hpp>
#include <migraphx/ranges.hpp>
#include <unordered_map>
#include <migraphx/instruction.hpp>
#include <migraphx/split_factor.hpp>
#include <migraphx/bit.hpp>
#include <map>
#include <set>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace gpu {

using namespace migraphx::gpu::gen; // NOLINT

static const char* const simple_reduce_kernel = R"__migraphx__(
#include <migraphx/kernels/index.hpp>
#include <migraphx/kernels/reduce.hpp>
#include <migraphx/kernels/vectorize.hpp>
#include <args.hpp>

namespace migraphx {

${preamble}

extern "C" {
MIGRAPHX_GLOBAL void reduce_kernel(void* input_p, void* output_p) 
{
    
    transform_args(make_tensors(), ${transformers})(input_p, output_p)([](auto input, auto output) {

        simple_reduce<reduce::${algo}>(${reduction}, ${init}, input, output, ${read}, ${write});
    });
}
    
}

} // namespace migraphx

)__migraphx__";

static std::vector<std::size_t> get_reduce_lens(const std::vector<std::size_t>& input_lens,
                                                const std::vector<std::size_t>& output_lens)
{
    std::vector<std::size_t> reduce_lens;
    std::transform(output_lens.begin(),
                   output_lens.end(),
                   input_lens.begin(),
                   std::back_inserter(reduce_lens),
                   [](auto x, auto y) -> std::size_t {
                       if(x == y)
                           return 1;
                       else
                           return y;
                   });
    return reduce_lens;
}

static shape get_input_shape(const std::vector<shape>& inputs)
{
    auto it = std::max_element(inputs.begin(), inputs.end(), by(std::less<>{}, [](const shape& s) {
                                   return s.elements();
                               }));
    return *it;
}

template <class T>
static shape get_reduced_shape(const shape& s, const std::vector<T>& axes)
{
    auto lens = s.lens();
    std::fill(lens.begin(), lens.end(), 1);
    for(const auto& axis : axes)
        lens[axis] = s.lens()[axis];
    return s.with_lens(lens);
}

template <class T>
static shape get_output_shape(const shape& s, const std::vector<T>& axes)
{
    auto lens = s.lens();
    for(const auto& axis : axes)
        lens[axis] = 1;
    return s.with_lens(lens);
}

/// The minimum stride of the input along the reduced dimensions, skipping the
/// dimensions where the input only has a single element since their strides
/// are meaningless. Returns the max value when the input has no reduced
/// dimensions at all.
template <class ReduceLens>
static std::size_t min_reduce_stride(const shape& input, const ReduceLens& rlens)
{
    const auto init = std::numeric_limits<std::size_t>::max();
    auto is         = range(rlens.size());
    return transform_accumulate(
        is.begin(), is.end(), init, MIGRAPHX_LIFT(std::min), [&](auto i) -> std::size_t {
            if(rlens[i] == 1 or input.lens()[i] == 1)
                return init;
            return input.strides()[i];
        });
}

template <class ReduceLens>
static std::string get_reduce_algo(context& ctx, const std::vector<shape>& inputs, ReduceLens rlens)
{
    auto relements = std::accumulate(rlens.begin(), rlens.end(), 1, std::multiplies<>{});
    // Use the memory layout of the dominant inputs to decide the algorithm
    // since the small inputs will be served from cache either way
    auto max_bytes = std::max_element(inputs.begin(),
                                      inputs.end(),
                                      by(std::less<>{}, [](const shape& s) { return s.bytes(); }))
                         ->bytes();
    // Use lane when any dominant input is strided along the reduction: the
    // lane algorithm reads the strided input coalesced across the outputs,
    // whereas the block algorithm would waste most of every cacheline on it.
    // Dense inputs still stream whole cachelines per lane.
    bool is_strided_reduce = std::any_of(inputs.begin(), inputs.end(), [&](const shape& input) {
        if(input.bytes() * 4 < max_bytes)
            return false;
        auto min_stride = min_reduce_stride(input, rlens);
        // Inputs with no reduced dimensions do not read along the reduction
        if(min_stride == std::numeric_limits<std::size_t>::max())
            return false;
        return min_stride > 2;
    });
    if(is_strided_reduce)
        return "lane";
    if(relements <= ctx.get_current_device().get_wavefront_size())
        return "wave";
    return "block";
}

static std::string get_reduce_algo(context& ctx, const std::vector<shape>& inputs)
{
    auto rlens = get_reduce_lens(inputs.front().lens(), inputs.back().lens());
    return get_reduce_algo(ctx, inputs, rlens);
}

static std::size_t compute_subwave_size(context& ctx, std::size_t n)
{
    std::size_t max_wavefront_size = ctx.get_current_device().get_wavefront_size();
    std::size_t wavefront_size     = 1;
    while(wavefront_size <= n and wavefront_size < max_wavefront_size)
        wavefront_size *= 2;
    return wavefront_size;
}

struct reduce_tile
{
    std::size_t axis = 0;
    std::size_t size = 1;
};

struct strided_tile
{
    std::size_t block_size = 256;
    std::size_t out_tile   = 64;
    bool large             = false;

    std::string algo() const
    {
        return "block_strided<" + std::to_string(out_tile) + (large ? ", true" : "") + ">";
    }
};

/// The lane algorithm needs one thread per output. When there are too few
/// outputs to fill the device, a workgroup instead computes a tile of
/// consecutive outputs and the remaining lanes parallelize each reduction.
static optional<strided_tile>
find_strided_tile(context& ctx, std::size_t relements, std::size_t block_size)
{
    strided_tile result{block_size, ctx.get_current_device().get_wavefront_size()};
    if(result.block_size <= result.out_tile or (result.block_size % result.out_tile) != 0)
        return nullopt;
    auto seg_lanes = result.block_size / result.out_tile;
    // The unrolled stride loop with per-thread register storage is limited to
    // 256 iterations, so larger reductions re-read the inputs lazily instead
    result.large = (relements + seg_lanes - 1) / seg_lanes > 255;
    return result;
}

/// Find a non-reduced axis where most of the input bytes are broadcast, so all
/// the outputs along that axis read the same data. Computing such outputs in
/// the same workgroup lets the broadcast input be loaded from cache instead of
/// being streamed from memory once per output.
static optional<reduce_tile> find_reduce_tile(const std::vector<shape>& inputs,
                                              std::size_t noutputs,
                                              const shape& reduce_output_shape,
                                              const std::vector<std::size_t>& reduce_lens)
{
    const std::size_t min_tile  = 2;
    const std::size_t max_tile  = 16;
    const std::size_t min_bytes = 8388608; // 8MB
    // The loads can only be reused from cache when the reduction reads are
    // dense, otherwise the cacheline footprint of a single output exceeds the
    // cache
    auto reusable = [&](const shape& input) {
        auto min_stride = min_reduce_stride(input, reduce_lens);
        return min_stride <= 2 or min_stride == std::numeric_limits<std::size_t>::max();
    };
    // Sum the memory footprint of the inputs that are reused(or not) across the
    // outputs along the axis, skipping the output shapes since they are only
    // written once per element
    auto axis_bytes = [&](std::size_t axis, bool reused) {
        return transform_accumulate(inputs.begin(),
                                    inputs.end() - noutputs,
                                    std::size_t{0},
                                    std::plus<>{},
                                    [&](const shape& input) -> std::size_t {
                                        if((input.strides()[axis] == 0 and reusable(input)) ==
                                           reused)
                                            return input.bytes();
                                        return 0;
                                    });
    };
    using candidate    = std::pair<std::size_t, reduce_tile>;
    auto get_candidate = [&](std::size_t axis) -> optional<candidate> {
        auto extent = reduce_output_shape.lens()[axis];
        if(extent < min_tile)
            return nullopt;
        auto tile = extent / split_dim(extent, max_tile);
        if(tile < min_tile or tile > max_tile)
            return nullopt;
        auto saved = axis_bytes(axis, true);
        if(saved < min_bytes)
            return nullopt;
        // The non-broadcast inputs are re-read once per output in the tile, so
        // tiling should only be done when the broadcast bytes dominate
        if(saved < axis_bytes(axis, false) * 4)
            return nullopt;
        return candidate{saved, reduce_tile{axis, tile}};
    };
    auto is = range(reduce_output_shape.lens().size());
    std::vector<optional<candidate>> candidates;
    std::transform(is.begin(), is.end(), std::back_inserter(candidates), get_candidate);
    auto it = std::max_element(candidates.begin(),
                               candidates.end(),
                               by(std::less<>{}, [](const optional<candidate>& c) -> std::size_t {
                                   return c.has_value() ? c->first : 0;
                               }));
    if(it == candidates.end() or not it->has_value())
        return nullopt;
    return (*it)->second;
}

/// The batched algorithm holds the reduction results of a whole tile in one
/// vector, so the module must be a single arithmetic reduction whose result
/// only flows through pointwise ops that read nothing else. A second
/// reduction, a pointwise that mixes the result with a sliced read, or a
/// parameter read at a single output index (a per-output scalar or broadcast
/// parameter) would mix the outputs of the tile.
static bool can_batch_reduce(const module& rm)
{
    auto ins_is_reduce = [](const instruction& ins) {
        return ins.get_operator().attributes().get("reduce", false);
    };
    auto reduce = std::find_if(rm.begin(), rm.end(), ins_is_reduce);
    if(reduce == rm.end() or std::any_of(std::next(reduce), rm.end(), ins_is_reduce))
        return false;
    if(not contains({"reduce_sum", "reduce_prod", "reduce_max", "reduce_min", "reduce_mean"},
                    reduce->name()))
        return false;
    const auto& rlens = reduce->get_shape().lens();
    // The instructions computed from the reduction result
    std::unordered_set<instruction_ref> chain = {reduce};
    for(auto ins : iterator_for(rm))
    {
        if(ins == reduce)
            continue;
        bool uses_reduce =
            any_of(ins->inputs(), [&](instruction_ref input) { return contains(chain, input); });
        if(ins->name() == "@return")
        {
            if(ins->inputs().size() != 1 or not uses_reduce)
                return false;
            continue;
        }
        if(uses_reduce)
        {
            // The result may only flow through pointwise/identity ops that
            // don't mix in other reads
            if(not contains({"pointwise", "identity"}, ins->name()))
                return false;
            if(not all_of(ins->inputs(),
                          [&](instruction_ref input) { return contains(chain, input); }))
                return false;
            chain.insert(ins);
            continue;
        }
        if(contains({"@param", "@literal", "identity"}, ins->name()))
            continue;
        if(ins->name() != "pointwise")
            return false;
        // Per-output scalars and broadcast parameters are read at a single
        // output index, which would only read the first output of the tile
        if(any_of(ins->inputs(), [&](instruction_ref input) {
               if(input->name() != "@param")
                   return false;
               return input->get_shape().lens() == rlens or input->get_shape().broadcasted();
           }))
            return false;
    }
    return true;
}

/// The k of the topk in the module, 0 when there is none
static std::size_t find_topk(const module& rm)
{
    auto it = std::find_if(
        rm.begin(), rm.end(), [](const instruction& ins) { return ins.name() == "topk"; });
    if(it == rm.end())
        return 0;
    return topk_k(*it);
}

/// The vectors are capped at 4, the elements per lane the selection sorts in
/// registers, and only used when a wave still covers the whole reduction. The
/// width also divides k, since the topk output is among the shapes checked.
static vectorize
topk_vectorize(context& ctx, std::size_t axis, const std::vector<shape>& inputs, std::size_t n)
{
    const std::vector<std::size_t> candidates = {4, 2};
    std::vector<std::size_t> sizes;
    std::copy_if(candidates.begin(), candidates.end(), std::back_inserter(sizes), [&](auto size) {
        return n / size >= ctx.get_current_device().get_wavefront_size();
    });
    if(sizes.empty())
        return {1, axis};
    return vectorize::elements(axis, inputs, sizes);
}

/// This will adjust the input shapes so a partial reduction is done per workgroup.
/// This is done by splitting the reduction axis so each split group becomes
/// part of the batch. So if we want to do a split redution of a tensor
/// {K}, then this will create a tensor of {K/N, N} where N is the number of
/// split groups. To compute the number of split groups it finds the largest
/// divisor that can divide K to make it less than min_size.
/// The max_splits parameter limits the maximum number of split groups to prevent excessive
/// splitting.
static std::vector<shape> split_reduce(const std::vector<shape>& inputs,
                                       std::size_t min_size   = 8192,
                                       std::size_t max_splits = 16)
{
    std::vector<shape> result;
    auto input_shape         = inputs.front();
    const auto& reduce_shape = inputs[inputs.size() - 2];
    const auto& output_shape = inputs[inputs.size() - 1];

    auto is          = range(reduce_shape.lens().size());
    using array_type = std::array<std::size_t, 2>;
    auto initial     = array_type{std::numeric_limits<std::size_t>::max(),
                                  std::numeric_limits<std::size_t>::max()};
    auto faxis       = transform_accumulate(
        is.begin(), is.end(), initial, MIGRAPHX_LIFT(std::min), [&](auto i) -> array_type {
            if(input_shape.lens()[i] == output_shape.lens()[i])
                return initial;
            return {input_shape.strides()[i], std::size_t(i)};
        })[1];

    assert(faxis < reduce_shape.lens().size());

    std::size_t r = input_shape.lens()[faxis];
    // r0 is the size of the reduction along the other axes(that is not faxis)
    std::size_t r0 = reduce_shape.elements() / r;
    // Scale the min_size by r0 to account for the reduction from other axes.
    std::size_t n = split_dim(r, std::min<std::size_t>(min_size / r0, 1), max_splits);
    assert(n != 1);
    std::transform(
        inputs.begin(), inputs.end(), std::back_inserter(result), [&](const shape& s) -> shape {
            auto lens    = s.lens();
            auto strides = s.strides();

            lens.push_back(n);
            if(lens[faxis] == 1)
            {
                strides.push_back(0);
            }
            else
            {
                lens[faxis] /= n;
                strides.push_back(strides[faxis] * lens[faxis]);
            }

            return {s.type(), lens, strides};
        });
    return reduce_dims(normalize_permutation(result));
}

struct simple_reduce_compiler : compiler<simple_reduce_compiler>
{
    std::vector<std::string> names() const
    {
        return {"simple_reduce",
                "reduce_sum",
                "reduce_mean",
                "reduce_max",
                "reduce_min",
                "reduce_prod",
                "reduce_any",
                "reduce_all"};
    }

    static std::size_t get_reduce_elements(const std::vector<shape>& inputs)
    {
        return inputs.front().elements() / inputs.back().elements();
    }

    hip_src make_src(context& ctx, const std::vector<shape>& inputs, const value& v) const
    {
        hip_compile_options options;
        options.inputs         = inputs;
        options.output         = inputs.back();
        options.virtual_inputs = reduce_dims(inputs);
        auto faxis             = find_fast_axis({options.virtual_inputs.front()});
        vectorize vec{};
        auto nelements = options.virtual_inputs.back().elements();
        auto algo      = v.get("algo", get_reduce_algo(ctx, options.virtual_inputs));
        if(algo == "block" or algo == "wave")
        {
            // Vectorize if the axis is a reduction axis. The occupancy-based
            // vector sizes are not used since vectorizing the reduction axis
            // does not reduce the number of workgroups, only the lanes
            // reducing each output, so a full-width vector is always fewer
            // load instructions for the same parallelism across outputs.
            if(options.virtual_inputs.back().lens()[faxis] == 1)
                vec = vectorize::elements(faxis, options.virtual_inputs, {8, 4, 2});
            auto relements = get_reduce_elements(options.virtual_inputs) / vec.size;
            if(algo == "block")
            {
                auto block_size = compute_block_size(ctx, relements, 256);
                if(relements >= block_size * 256)
                    algo = "block_large";
                options.set_launch_params(
                    v, compute_global_for(ctx, nelements * block_size, 256), block_size);
            }
            else
            {
                auto subwave_size = compute_subwave_size(ctx, relements);
                algo              = "subwave<" + std::to_string(subwave_size) + ">";
                options.set_launch_params(v,
                                          compute_global_for(ctx, nelements * subwave_size, 256),
                                          ctx.get_current_device().get_wavefront_size());
            }
        }
        else if(algo == "lane")
        {
            auto relements   = get_reduce_elements(options.virtual_inputs);
            bool few_outputs = nelements < ctx.get_current_device().get_cu_count() * 1024;
            optional<strided_tile> stile;
            if(few_outputs)
                stile = find_strided_tile(ctx, relements, 256);
            if(stile.has_value())
            {
                algo         = stile->algo();
                auto ngroups = (nelements + stile->out_tile - 1) / stile->out_tile;
                options.set_launch_params(v,
                                          compute_global_for(ctx, ngroups * stile->block_size, 256),
                                          stile->block_size);
            }
            else
            {
                options.set_launch_params(v, compute_global_for(ctx, nelements, 256));
            }
        }
        else
        {
            MIGRAPHX_THROW("Unknown reduce algo: " + algo);
        }
        options.kernel_name  = "reduce_kernel";
        std::string identity = "[](auto x) { return x; }";
        auto src = interpolate_string(simple_reduce_kernel,
                                      {{"reduction", v.at("reduction").to<std::string>()},
                                       {"init", v.get("init", std::string{"0"})},
                                       {"read", v.get("read", identity)},
                                       {"write", v.get("write", identity)},
                                       {"algo", algo},
                                       {"transformers", make_transformer_args(vec)},
                                       {"preamble", v.get("preamble", std::string{})}});
        options.emplace_param("-Wno-float-equal");
        return {src, options};
    }

    operation compile_op(context& ctx, const std::vector<shape>& inputs, const value& v) const
    {
        return compile_hip_code_object(ctx, make_src(ctx, inputs, v));
    }

    static value make_value(instruction_ref ins, const operation& op)
    {
        value v = value::object{};
        reduce_op r{};
        r.set(ins, op);
        v["reduction"] = r.reduction;
        v["read"]      = r.read;
        v["write"]     = r.write;
        v["init"]      = r.init;
        return v;
    }

    compiler_replace compile(context& ctx, instruction_ref ins, const operation& op) const
    {
        return compile_op(ctx, to_shapes(ins->inputs()), make_value(ins, op));
    }

    std::string
    compile_key(context& ctx, instruction_ref ins, const operation& op, const value&) const
    {
        return hip_compile_key(ctx, make_src(ctx, to_shapes(ins->inputs()), make_value(ins, op)));
    }
};

static const char* const fused_reduce_kernel = R"__migraphx__(
#include <migraphx/kernels/index.hpp>
#include <migraphx/kernels/reduce.hpp>
#include <migraphx/kernels/pointwise.hpp>
#include <migraphx/kernels/vectorize.hpp>
#include <migraphx/kernels/unpack_int4.hpp>
#include <migraphx/kernels/gather_view.hpp>
#include <args.hpp>

namespace migraphx {

${preamble}

extern "C" {
MIGRAPHX_GLOBAL void ${kernel}(${params})
{
    transform_args(make_tensors(), ${transformers}, rotate_and_pack_last<${noutputs}>())(${args})([](auto y, auto... xs) {
        fused_reduce<reduce::${algo}, ${reduced}>(y, ${assign}{}, ${lambda}, xs...);
    });
}
    
}

} // namespace migraphx

)__migraphx__";

namespace {

bool is_unpack(instruction_ref ins) { return ins->name() == "unpack_int4"; }

bool is_gather(const instruction& ins) { return ins.name() == "gather"; }

/// The parameters of the submodule in the order of the inputs
std::vector<instruction_ref> sorted_params(const module& rm)
{
    auto names = rm.get_parameter_names();
    std::sort(names.begin(), names.end());
    std::vector<instruction_ref> params;
    std::transform(names.begin(), names.end(), std::back_inserter(params), [&](const auto& name) {
        return rm.get_parameter(name);
    });
    return params;
}

/// The position of x in the range, which must hold it
template <class Range, class T>
std::size_t index_of(const Range& r, const T& x)
{
    auto it = std::find(r.begin(), r.end(), x);
    assert(it != r.end());
    return std::distance(r.begin(), it);
}

std::size_t gather_axis(const instruction& gather)
{
    return tune_axis(gather.inputs().front()->get_shape().ndim(),
                     gather.get_operator().to_value().at("axis").to<int>(),
                     gather.name());
}

/// The gathers of parameters in the submodule as {data index, indices index,
/// axis, data length along the axis}
value find_gather_args(const module& rm)
{
    value result = value::array{};
    auto params  = sorted_params(rm);
    transform_if(rm.begin(),
                 rm.end(),
                 std::back_inserter(result),
                 &is_gather,
                 [&](const instruction& ins) -> value {
                     auto data    = ins.inputs().front();
                     auto indices = ins.inputs().back();
                     auto axis    = gather_axis(ins);
                     return {{"data", index_of(params, data)},
                             {"indices", index_of(params, indices)},
                             {"axis", axis},
                             {"len", data->get_shape().lens()[axis]}};
                 });
    return result;
}

/// The shape of the data gathered along the axis by n indices: the axis
/// counts the indices and the strides of the data are kept
shape gathered_shape(const shape& data, std::size_t axis, std::size_t n)
{
    auto lens  = data.lens();
    lens[axis] = n;
    return {data.type(), lens, data.strides()};
}

/// The submodule with each gather of parameters erased, since the kernel
/// passes the gathered view of the data in place of the data parameter: the
/// data parameter takes the gathered shape and the indices parameter is
/// left unused
module erase_gathers(const module& rm)
{
    module result{rm.name()};
    std::unordered_map<instruction_ref, instruction_ref> map_ins;
    for(auto ins : iterator_for(rm))
    {
        if(not is_gather(*ins))
            continue;
        auto data    = ins->inputs().front();
        auto indices = ins->inputs().back();
        assert(data->name() == "@param");
        auto name = any_cast<builtin::param>(data->get_operator()).parameter;
        auto gathered =
            gathered_shape(data->get_shape(), gather_axis(*ins), indices->get_shape().elements());
        map_ins[data] = result.add_parameter(name, gathered);
        map_ins[ins]  = map_ins[data];
    }
    result.add_return(result.add_instructions(&rm, &map_ins));
    result.set_bypass(rm.bypass());
    return result;
}

/// The submodule parameters read by an unpack_int4 (two int4 values per
/// byte) as {input index, unpack axis}
value find_packed_args(const module& rm)
{
    value result = value::array{};
    auto params  = sorted_params(rm);
    auto is      = range(params.size());
    transform_if(
        is.begin(),
        is.end(),
        std::back_inserter(result),
        [&](std::size_t i) {
            const auto& outputs = params[i]->outputs();
            return std::any_of(outputs.begin(), outputs.end(), &is_unpack);
        },
        [&](std::size_t i) -> value {
            const auto& outputs = params[i]->outputs();
            // The fusion only feeds a packed input to its unpack
            assert(std::all_of(outputs.begin(), outputs.end(), &is_unpack));
            auto unpack = outputs.front();
            auto axis   = tune_axis(params[i]->get_shape().ndim(),
                                    unpack->get_operator().to_value().at("axis").to<int>(),
                                    unpack->name());
            return {{"index", i}, {"axis", axis}};
        });
    return result;
}

/// The logical unpacked shape: the unpack axis doubles in length and the
/// other strides double to count unpacked elements
shape unpack_shape(const shape& s, std::size_t axis)
{
    assert(axis < s.ndim());
    auto lens = s.lens();
    lens[axis] *= 2;
    auto strides = s.strides();
    std::transform(
        strides.begin(), strides.end(), strides.begin(), [](auto stride) { return stride * 2; });
    strides[axis] = s.strides()[axis];
    return {s.type(), lens, strides};
}

/// Convert the logical shape back to the packed shape along the given axis
shape pack_shape(const shape& s, std::size_t axis)
{
    assert(axis < s.ndim());
    auto lens = s.lens();
    if(lens[axis] % 2 != 0 or s.strides()[axis] != 1)
        MIGRAPHX_THROW("fused_reduce: unsupported packed input layout");
    lens[axis] /= 2;
    auto strides = s.strides();
    auto is      = range(strides.size());
    std::transform(is.begin(), is.end(), strides.begin(), [&](auto i) -> std::size_t {
        if(i == axis)
            return 1;
        if(lens[i] == 1)
            return 0;
        if(s.strides()[i] % 2 != 0)
            MIGRAPHX_THROW("fused_reduce: unsupported packed input layout");
        return s.strides()[i] / 2;
    });
    return {s.type(), lens, strides};
}

/// The unit-stride axis, which is where the unpack axis lands after
/// reduce_dims merges dimensions
optional<std::size_t> find_unit_axis(const shape& s)
{
    auto is = range(s.ndim());
    auto it = std::find_if(is.begin(), is.end(), [&](auto axis) {
        return s.strides()[axis] == 1 and s.lens()[axis] > 1;
    });
    if(it == is.end())
        return nullopt;
    return *it;
}

struct fused_reduce_plan
{
    std::vector<shape> finputs        = {};
    std::vector<shape> virtual_inputs = {};
    shape reduce_output_shape         = {};
    shape reduction_shape             = {};
    vectorize vec                     = {};
    std::string algo                  = {};
    std::string assign                = {};
    std::size_t relements             = 0;
    /// The k selected by the topk in the module, 0 when there is none
    std::size_t topk = 0;
    // Packed input index to its unpack axis on the original input shape
    std::map<std::size_t, std::size_t> packed_args = {};
    struct gather_arg
    {
        /// The input holding the indices
        std::size_t indices = 0;
        /// The gather axis on the normalized virtual shapes
        std::size_t axis = 0;
        /// The length of the data along the gather axis
        std::size_t len = 0;
    };
    // Gathered input index to its gather
    std::map<std::size_t, gather_arg> gather_args = {};
    /// The input index of each virtual input: the gather indices are not
    /// inputs of the reduction, so they have no virtual input
    std::vector<std::size_t> arg_indices = {};

    std::size_t virtual_index(std::size_t input) const { return index_of(arg_indices, input); }

    bool is_gather_axis(std::size_t axis) const
    {
        return std::any_of(gather_args.begin(), gather_args.end(), [&](const auto& p) {
            return p.second.axis == axis;
        });
    }
};

/// A shape to normalize along with the virtual inputs that tracks the gather
/// axis: the only non-zero stride is on that axis, so it neither merges with
/// its neighbours nor votes on the layout
shape gather_axis_marker(const shape& s, std::size_t axis)
{
    std::vector<std::size_t> strides(s.ndim(), 0);
    strides[axis] = 1;
    return {s.type(), s.lens(), strides};
}

/// The packed and gathered inputs of the plan from the compile values
void parse_plan_args(fused_reduce_plan& plan, const value& v)
{
    if(v.contains("packed_args"))
    {
        for(const auto& pa : v.at("packed_args"))
        {
            auto index = pa.at("index").to<std::size_t>();
            assert(index < plan.finputs.size());
            plan.packed_args[index] = pa.at("axis").to<std::size_t>();
        }
    }
    if(v.contains("gather_args"))
    {
        for(const auto& ga : v.at("gather_args"))
        {
            auto index   = ga.at("data").to<std::size_t>();
            auto indices = ga.at("indices").to<std::size_t>();
            assert(index < plan.finputs.size());
            assert(indices < plan.finputs.size());
            plan.gather_args[index] = {
                indices, ga.at("axis").to<std::size_t>(), ga.at("len").to<std::size_t>()};
        }
    }
}

/// The normalized virtual inputs of the plan, followed by the reduction and
/// output shapes. Every input shares the same dimensions: the packed inputs
/// are unpacked, the gathered inputs at the gathered shape with their axis
/// tracked through the normalization, and the gather indices left out.
void plan_virtual_inputs(fused_reduce_plan& plan,
                         const std::vector<std::size_t>& axes,
                         std::size_t noutputs)
{
    std::set<std::size_t> index_args;
    std::transform(plan.gather_args.begin(),
                   plan.gather_args.end(),
                   std::inserter(index_args, index_args.end()),
                   [](const auto& p) { return p.second.indices; });
    auto is = range(plan.finputs.size());
    std::copy_if(is.begin(), is.end(), std::back_inserter(plan.arg_indices), [&](std::size_t i) {
        return not contains(index_args, i);
    });
    std::transform(plan.arg_indices.begin(),
                   plan.arg_indices.end(),
                   std::back_inserter(plan.virtual_inputs),
                   [&](std::size_t i) {
                       auto s   = plan.finputs[i];
                       auto git = plan.gather_args.find(i);
                       if(git != plan.gather_args.end())
                           s = gathered_shape(
                               s, git->second.axis, plan.finputs[git->second.indices].elements());
                       auto pit = plan.packed_args.find(i);
                       if(pit != plan.packed_args.end())
                           s = unpack_shape(s, pit->second);
                       return s;
                   });
    auto input_shape  = get_input_shape(plan.virtual_inputs);
    auto output_shape = get_output_shape(input_shape, axes);
    // Every output is indexed by the same outer slice coordinates. Inner
    // results (e.g. softmax) can still extend along the reduced axes.
    if(not all_of(range(noutputs), [&](auto i) {
           const auto& s = plan.finputs[plan.finputs.size() - noutputs + i];
           return s.ndim() == output_shape.ndim() and all_of(range(s.ndim()), [&](auto axis) {
                      return contains(axes, axis) or s.lens()[axis] == output_shape.lens()[axis];
                  });
       }))
        MIGRAPHX_THROW("fused_reduce: outputs do not match the shared reduction domain");
    plan.virtual_inputs.push_back(get_reduced_shape(input_shape, axes));
    plan.virtual_inputs.push_back(output_shape);
    for(const auto& [index, ga] : plan.gather_args)
        plan.virtual_inputs.push_back(
            gather_axis_marker(plan.virtual_inputs[plan.virtual_index(index)], ga.axis));
    plan.virtual_inputs = reduce_dims(normalize_permutation(plan.virtual_inputs));
    // The markers were pushed in map order
    for(auto it = plan.gather_args.rbegin(); it != plan.gather_args.rend(); ++it)
    {
        auto axis = find_unit_axis(plan.virtual_inputs.back());
        plan.virtual_inputs.pop_back();
        if(not axis.has_value())
            MIGRAPHX_THROW("fused_reduce: gather axis was merged");
        it->second.axis = *axis;
    }
}

/// The compile values of the gathers and packed inputs of the submodule and
/// the topk, with the module the kernel is generated from: the gathers are
/// erased since the kernel reads the gathered inputs as plain inputs
module prepare_reduce_module(const module& rm, value& v)
{
    auto gather_args = find_gather_args(rm);
    if(not gather_args.empty())
        v["gather_args"] = gather_args;
    auto erased      = erase_gathers(rm);
    auto packed_args = find_packed_args(erased);
    if(not packed_args.empty())
        v["packed_args"] = packed_args;
    v["topk"] = find_topk(erased);
    return erased;
}

// Computes the virtual inputs, default reduction algorithm, vectorization, and vectorized
// number of reduction elements. This is shared by both compilation and tuning so that the
// tuning config's default solution matches what compile_op would pick on its own.
fused_reduce_plan
compute_fused_reduce_plan(context& ctx, const std::vector<shape>& inputs, const value& v)
{
    fused_reduce_plan plan;
    plan.assign  = v.get("assign", "assign_none");
    auto axes    = v.at("axes").to_vector<std::size_t>();
    plan.finputs = flatten_tuple_shapes(inputs);
    parse_plan_args(plan, v);
    plan_virtual_inputs(plan, axes, plan.finputs.size() - inputs.size() + 1);
    if(plan.assign != "assign_none")
    {
        if(not plan.gather_args.empty())
            MIGRAPHX_THROW("fused_reduce: gathered inputs cant be split");
        plan.virtual_inputs = split_reduce(plan.virtual_inputs);
    }
    plan.reduce_output_shape = plan.virtual_inputs.back();
    plan.virtual_inputs.pop_back();
    plan.reduction_shape = plan.virtual_inputs.back();
    plan.virtual_inputs.pop_back();

    auto faxis = find_fast_axis({plan.virtual_inputs.front()});
    if(not plan.packed_args.empty())
    {
        // The vectorization axis must be the unpack axis so the packed
        // input lines up when read at half the vector size
        auto uaxis = find_unit_axis(
            plan.virtual_inputs[plan.virtual_index(plan.packed_args.begin()->first)]);
        if(not uaxis.has_value())
            MIGRAPHX_THROW("fused_reduce: unsupported packed input layout");
        faxis = *uaxis;
    }
    bool no_vectorize = v.get("no_vectorize", false);
    plan.topk         = v.get("topk", std::size_t{0});
    // The topk selection needs the whole reduction in one workgroup
    if(plan.topk > 0)
        plan.algo = "block";
    else
        plan.algo =
            v.get("algo", get_reduce_algo(ctx, plan.virtual_inputs, plan.reduction_shape.lens()));
    bool vectorizable = contains({"block", "block_tile", "block_batch", "wave"}, plan.algo) and
                        plan.reduce_output_shape.lens()[faxis] == 1;
    if(not plan.packed_args.empty())
    {
        // A packed input holds two elements per byte, so it always needs a
        // vector of at least two; a full 16-byte load is 32 logical elements
        if(vectorizable)
            plan.vec = vectorize::elements(faxis, plan.virtual_inputs, {32, 16, 8, 4, 2}, true);
        if(plan.vec.size < 2)
            plan.vec = vectorize::elements(faxis, plan.virtual_inputs, {2}, true);
        if(plan.vec.size < 2)
            MIGRAPHX_THROW("fused_reduce: packed inputs require vectorization");
    }
    else if(vectorizable and not no_vectorize)
    {
        if(plan.topk > 0)
            plan.vec =
                topk_vectorize(ctx, faxis, plan.virtual_inputs, plan.reduction_shape.lens()[faxis]);
        else
            // The occupancy-based vector sizes are not used since vectorizing the
            // reduction axis does not reduce the number of workgroups, only the lanes
            // reducing each output, so a full-width vector is always fewer load
            // instructions for the same parallelism across outputs.
            plan.vec = vectorize::elements(faxis, plan.virtual_inputs, {8, 4, 2}, true);
    }
    // The gathered rows are not contiguous along the gather axis
    if(plan.vec.size > 1 and plan.is_gather_axis(plan.vec.axis))
        MIGRAPHX_THROW("fused_reduce: cant vectorize along a gathered axis");
    plan.relements = plan.reduction_shape.elements() / plan.vec.size;
    return plan;
}

/// Like the standalone topk kernel, about 4 elements per lane are sorted in
/// registers, or one vector per lane when the vectors are wider
std::size_t topk_block_size(const context& ctx, const fused_reduce_plan& plan)
{
    auto per_lane = std::max<std::size_t>(4, plan.vec.size);
    auto n        = plan.reduction_shape.elements();
    return compute_topk_block_size(ctx, plan.topk, std::max<std::size_t>(n / per_lane, 1));
}

/// The lane algorithm should be replaced with block_strided when there are
/// too few outputs to fill the device with one lane per output, or when a
/// dominant input is dense along the reduction: the segmented lanes read the
/// dense input in coalesced segments which lane cant do.
bool prefer_block_strided(context& ctx, const fused_reduce_plan& plan, std::size_t noutputs)
{
    bool few_outputs =
        plan.reduce_output_shape.elements() < ctx.get_current_device().get_cu_count() * 1024;
    auto max_bytes = std::max_element(plan.virtual_inputs.begin(),
                                      plan.virtual_inputs.end(),
                                      by(std::less<>{}, [](const shape& s) { return s.bytes(); }))
                         ->bytes();
    bool mixed_density = std::any_of(
        plan.virtual_inputs.begin(), plan.virtual_inputs.end() - noutputs, [&](const shape& input) {
            if(input.bytes() * 4 < max_bytes)
                return false;
            return min_reduce_stride(input, plan.reduction_shape.lens()) <= 2;
        });
    return few_outputs or mixed_density;
}
} // namespace

struct fused_reduce_compiler : compiler<fused_reduce_compiler>
{
    /// The batched pass fully unrolls its stride loop, which is limited to 256
    /// iterations per lane; tuning only offers block_batch up to 128 iterations
    /// so the accumulators stay register bound
    static constexpr std::size_t max_batch_iterations   = 256;
    static constexpr std::size_t tuned_batch_iterations = 128;

    static std::size_t
    batch_iterations(std::size_t n_per_block, std::size_t relements, std::size_t block_size)
    {
        return (n_per_block * relements) / block_size;
    }

    /// About 4 elements per lane per output keeps enough loads in flight without
    /// exhausting the registers of the tiled passes
    static std::size_t
    tile_block_size(const context& ctx, std::size_t relements, std::size_t max_block)
    {
        return compute_block_size(ctx, std::max<std::size_t>(relements / 4, 1), max_block);
    }

    /// The block algorithm's stride loop is limited to 256 iterations per lane,
    /// so larger reductions need block_large
    static bool fits_block(std::size_t relements, std::size_t block_size)
    {
        return relements < (block_size - 1) * 256;
    }

    /// Two outputs per workgroup when a short reduction leaves each lane of a
    /// full workgroup with only a few elements: the per-workgroup overhead is
    /// amortized over two reductions and each lane keeps twice the loads in
    /// flight. Only offered when the outputs fill the device at the tiled
    /// block size, the tuner benchmarks it against the plain block algorithm.
    static optional<reduce_tile> find_short_reduce_tile(const context& ctx,
                                                        const shape& reduce_output_shape,
                                                        const std::vector<std::size_t>& reduce_lens,
                                                        std::size_t relements)
    {
        const std::size_t tile       = 2;
        const std::size_t full_block = 256;
        auto block_size              = tile_block_size(ctx, relements, full_block);
        if(block_size >= full_block)
            return nullopt;
        const auto& device = ctx.get_current_device();
        auto resident      = device.get_cu_count() * device.get_max_workitems_per_cu() / block_size;
        if(reduce_output_shape.elements() < resident)
            return nullopt;
        // Tile the last non-reduced axis so the outputs of a tile are adjacent
        auto is = reverse(range(reduce_output_shape.lens().size()));
        auto it = std::find_if(is.begin(), is.end(), [&](auto axis) {
            return reduce_lens[axis] == 1 and reduce_output_shape.lens()[axis] % tile == 0;
        });
        if(it == is.end())
            return nullopt;
        std::size_t axis = *it;
        return reduce_tile{axis, tile};
    }

    static std::string tiled_algo_name(const std::string& algo, std::size_t axis, std::size_t n)
    {
        return algo + "<" + std::to_string(axis) + ", " + std::to_string(n) + ">";
    }

    std::vector<std::string> names() const { return {"fused_reduce", "split_fused_reduce"}; }

    hip_src make_src(context& ctx, const std::vector<shape>& inputs, const value& v) const
    {
        auto plan      = compute_fused_reduce_plan(ctx, inputs, v);
        auto noutputs  = plan.finputs.size() - inputs.size() + 1;
        auto algo      = plan.algo;
        auto relements = plan.relements;
        auto nelements = plan.reduce_output_shape.elements();

        hip_compile_options options;
        options.inputs = plan.finputs;
        options.output = inputs.back();
        // The gather indices keep their shape, the reduce inputs are emitted
        // at their normalized shape
        options.virtual_inputs = plan.finputs;
        assert(plan.arg_indices.size() == plan.virtual_inputs.size());
        for_each(plan.arg_indices.begin(),
                 plan.arg_indices.end(),
                 plan.virtual_inputs.begin(),
                 [&](std::size_t index, const shape& s) { options.virtual_inputs[index] = s; });
        std::vector<std::string> transformers;
        // The gathered inputs are emitted at the data length along the gather
        // axis and the kernel reads them through the view gathered by the
        // indices input
        for(const auto& [index, ga] : plan.gather_args)
        {
            options.virtual_inputs[index] =
                gathered_shape(options.virtual_inputs[index], ga.axis, ga.len);
            transformers.push_back("gather_arg<" + std::to_string(ga.axis) + ", " +
                                   std::to_string(index) + ", " + std::to_string(ga.indices) +
                                   ">()");
        }
        // Emit the packed inputs at their packed shape with a packed element
        // type so the vectorizer reads them at half the vector size
        for(const auto& pa : plan.packed_args)
        {
            auto index = pa.first;
            auto uaxis = find_unit_axis(plan.virtual_inputs[plan.virtual_index(index)]);
            if(not uaxis.has_value() or *uaxis != plan.vec.axis)
                MIGRAPHX_THROW("fused_reduce: unsupported packed input layout");
            options.virtual_inputs[index] = pack_shape(options.virtual_inputs[index], *uaxis);
            assert(contains({shape::int8_type, shape::uint8_type}, plan.finputs[index].type()));
            options.type_overrides[index] = plan.finputs[index].type() == shape::int8_type
                                                ? "migraphx::int4x2_t"
                                                : "migraphx::uint4x2_t";
        }
        transformers.push_back(plan.vec.str());
        // A tile along the gather axis would read adjacent data rows instead
        // of the gathered ones, so a cached solution tiling it falls back
        if(contains({"block_tile", "block_batch"}, algo) and
           plan.is_gather_axis(v.at("tile_axis").to<std::size_t>()))
            algo = "block";
        // The batch slice moves the tile axis to the front, which the gather
        // view cant follow since it slices on its original axis
        if(algo == "block_batch" and not plan.gather_args.empty())
            algo = "block_tile";
        if(contains({"block", "block_tile", "block_batch"}, algo))
        {
            auto n_per_block = v.get("n_per_block", std::size_t{1});
            auto block_size  = v.get("block_size",
                                     plan.topk > 0 ? topk_block_size(ctx, plan)
                                                   : compute_block_size(ctx, relements, 1024));
            assert(n_per_block > 0);
            assert(block_size > 0);
            assert(nelements % n_per_block == 0);
            if(not fits_block(relements, block_size))
            {
                algo = "block_large";
            }
            else if(algo == "block_batch")
            {
                auto tile_axis = v.at("tile_axis").to<std::size_t>();
                block_size     = v.get("block_size", tile_block_size(ctx, relements, 256));
                bool batch =
                    batch_iterations(n_per_block, relements, block_size) <= max_batch_iterations;
                algo =
                    tiled_algo_name(batch ? "block_batch" : "block_tile", tile_axis, n_per_block);
            }
            else if(algo == "block_tile")
            {
                auto tile_axis = v.at("tile_axis").to<std::size_t>();
                // Smaller workgroups keep the reused loads resident in cache
                block_size = v.get(
                    "block_size", compute_block_size(ctx, relements, n_per_block == 2 ? 512 : 256));
                algo = tiled_algo_name("block_tile", tile_axis, n_per_block);
            }
            options.set_launch_params(
                v, compute_global_for(ctx, nelements * block_size / n_per_block, 256), block_size);
        }
        else if(algo == "wave")
        {
            auto subwave_size = v.get("subwave_size", compute_subwave_size(ctx, relements));
            algo              = "subwave<" + std::to_string(subwave_size) + ">";
            options.set_launch_params(v,
                                      compute_global_for(ctx, nelements * subwave_size, 256),
                                      ctx.get_current_device().get_wavefront_size());
        }
        else if(algo == "block_strided")
        {
            auto stile = find_strided_tile(ctx, relements, v.get("block_size", 256));
            if(not stile.has_value())
                MIGRAPHX_THROW("Invalid block_size for block_strided reduce");
            algo         = stile->algo();
            auto ngroups = (nelements + stile->out_tile - 1) / stile->out_tile;
            options.set_launch_params(
                v, compute_global_for(ctx, ngroups * stile->block_size, 256), stile->block_size);
        }
        else if(algo == "lane")
        {
            options.set_launch_params(v, compute_global_for(ctx, nelements, 256));
        }
        else
        {
            MIGRAPHX_THROW("Unknown reduce algo: " + algo);
        }
        options.kernel_name = v.get("kernel", "reduce_kernel");
        auto reduced        = "decltype(" + generate_make_shape(plan.reduce_output_shape) + ")";
        auto src =
            interpolate_string(fused_reduce_kernel,
                               {{"kernel", options.kernel_name},
                                {"params", enum_params(plan.finputs.size(), "void * private_p")},
                                {"args", enum_params(plan.finputs.size(), "private_p")},
                                {"assign", plan.assign},
                                {"algo", algo},
                                {"reduced", reduced},
                                {"lambda", v.at("lambda").to<std::string>()},
                                {"transformers", make_transformer_args(transformers)},
                                {"noutputs", std::to_string(noutputs)},
                                {"preamble", v.get("preamble", std::string{})}});
        options.emplace_param("-Wno-float-equal");
        return {src, options};
    }

    operation compile_op(context& ctx, const std::vector<shape>& inputs, const value& v) const
    {
        return compile_hip_code_object(ctx, make_src(ctx, inputs, v));
    }

    static value make_value(instruction_ref ins, const operation& op, const value& solution)
    {
        assert(not ins->module_inputs().empty());
        auto v = op.to_value();
        for(const auto& x : solution)
            v.insert(x);
        auto* rm    = ins->module_inputs().front();
        auto erased = prepare_reduce_module(*rm, v);
        // A cached solution can be for a different module with the same
        // shapes, so recheck that the module supports the batched algorithm
        if(v.get("algo", std::string{}) == "block_batch" and not can_batch_reduce(erased))
            v["algo"] = "block_tile";
        v["preamble"] = generate_reduce(erased, "fused_reduce_op");
        v["lambda"]   = "MIGRAPHX_LIFT(fused_reduce_op)";
        v["kernel"]   = generate_name_from_ops(*rm) + "_kernel";
        return v;
    }

    compiler_replace
    compile(context& ctx, instruction_ref ins, const operation& op, const value& solution) const
    {
        return compile_op(ctx, to_shapes(ins->inputs()), make_value(ins, op, solution));
    }

    std::string
    compile_key(context& ctx, instruction_ref ins, const operation& op, const value& solution) const
    {
        return hip_compile_key(
            ctx, make_src(ctx, to_shapes(ins->inputs()), make_value(ins, op, solution)));
    }

    /// The tuning solutions for a fused reduce, built from its plan
    struct tuning_solutions
    {
        fused_reduce_plan plan;
        optional<reduce_tile> tile;
        std::size_t noutputs = 0;
        /// The vector result of the batched pass is only assigned to a single output
        bool batchable = false;
        tuning_config tc;

        /// Add a solution for the algo with the given block size, plus the
        /// larger-block alternative when it differs. The extra parameters are
        /// included in each solution.
        void add_block_size_solutions(const std::string& algo,
                                      std::size_t block_size,
                                      std::size_t large_block_size,
                                      const value& extra = value::object{})
        {
            auto solution          = extra;
            solution["algo"]       = algo;
            solution["block_size"] = block_size;
            tc.solutions.push_back(solution);
            if(large_block_size != block_size)
            {
                solution["block_size"] = large_block_size;
                tc.solutions.push_back(solution);
            }
        }

        /// Without exhaustive tuning, offer the heuristic default algorithm plus a few
        /// alternatives so benchmarking can decide: block_batch/block_tile when a tile
        /// is found, a larger block size (max 1024 instead of 256) for block, and
        /// block_strided when the lane heuristics prefer it.
        void add_default_solutions(context& ctx)
        {
            if(plan.algo == "block")
            {
                if(tile.has_value() and plan.assign == "assign_none")
                {
                    // The batched pass loads the broadcast input once per tile
                    // instead of once per output, so offer it first as the
                    // default ahead of the cache-bound block_tile
                    auto batch_block = tile_block_size(ctx, plan.relements, 256);
                    if(batchable and batch_iterations(tile->size, plan.relements, batch_block) <=
                                         tuned_batch_iterations)
                    {
                        add_block_size_solutions(
                            "block_batch",
                            batch_block,
                            compute_block_size(ctx, plan.relements, 256),
                            {{"tile_axis", tile->axis}, {"n_per_block", tile->size}});
                    }
                    // For the cache-bound tiled reduction a smaller workgroup
                    // that leaves about 4 elements per lane pipelines enough
                    // loads to often beat the default block size, so offer
                    // both and let benchmarking decide
                    std::size_t max_block = tile->size == 2 ? 512 : 256;
                    add_block_size_solutions(
                        "block_tile",
                        tile_block_size(ctx, plan.relements, max_block),
                        compute_block_size(ctx, plan.relements, max_block),
                        {{"tile_axis", tile->axis}, {"n_per_block", tile->size}});
                }
                add_block_size_solutions("block",
                                         compute_block_size(ctx, plan.relements, 256),
                                         compute_block_size(ctx, plan.relements, 1024));
            }
            else if(plan.algo == "lane" and prefer_block_strided(ctx, plan, noutputs) and
                    find_strided_tile(ctx, plan.relements, 256).has_value())
            {
                // A block_strided workgroup computes a tile of out_tile outputs at once, so
                // its block size is fitted to the parallel work across the whole tile
                // rather than a single reduction
                auto swork = ctx.get_current_device().get_wavefront_size() * plan.relements;
                add_block_size_solutions("block_strided",
                                         compute_block_size(ctx, swork, 256),
                                         compute_block_size(ctx, swork, 1024));
                tc.solutions.push_back({{"algo", "lane"}});
                add_block_size_solutions("block",
                                         compute_block_size(ctx, plan.relements, 256),
                                         compute_block_size(ctx, plan.relements, 1024));
            }
            else
            {
                tc.solutions.push_back({{"algo", plan.algo}});
            }
        }

        /// Every algorithm at each candidate block or subwave size for exhaustive tuning
        void add_exhaustive_solutions(const context& ctx)
        {
            auto relements = plan.reduction_shape.elements();
            std::unordered_set<std::size_t> tile_sizes;
            for(auto per_lane : {1, 2, 4, 8, 16})
            {
                std::size_t x = relements / per_lane;
                for(auto max_block : {256, 512, 1024})
                    tile_sizes.insert(compute_block_size(ctx, x, max_block));
                if(x < ctx.get_current_device().get_wavefront_size())
                    tile_sizes.insert(bit_ceil(x));
            }
            for(auto tile_size : tile_sizes)
            {
                if(tile_size > ctx.get_current_device().get_wavefront_size())
                    tc.solutions.push_back({{"algo", "block"}, {"block_size", tile_size}});
                else
                    tc.solutions.push_back({{"algo", "wave"}, {"subwave_size", tile_size}});
            }
            tc.solutions.push_back({{"algo", "lane"}});
            for(auto block_size : {128, 256, 512, 1024})
                tc.solutions.push_back({{"algo", "block_strided"}, {"block_size", block_size}});
            if(tile.has_value() and plan.assign == "assign_none")
            {
                for(auto block_size : {64, 128, 256, 512})
                {
                    value solution = {{"algo", "block_tile"},
                                      {"block_size", block_size},
                                      {"tile_axis", tile->axis},
                                      {"n_per_block", tile->size}};
                    tc.solutions.push_back(solution);
                    if(batchable and batch_iterations(tile->size, plan.relements, block_size) <=
                                         tuned_batch_iterations)
                    {
                        solution["algo"] = "block_batch";
                        tc.solutions.push_back(solution);
                    }
                }
            }
        }

        /// Block solutions for a topk over n elements per lane: block_size (about
        /// 4 elements per lane), one element per lane, and with exhaustive tuning
        /// every size the block algorithm fits. The extra parameters are included
        /// in each solution.
        void add_topk_block_sizes(const context& ctx,
                                  bool exhaustive,
                                  std::size_t n,
                                  std::size_t block_size,
                                  const value& extra = value::object{})
        {
            std::set<std::size_t> block_sizes = {block_size, compute_block_size(ctx, n, 1024)};
            if(exhaustive)
            {
                const std::vector<std::size_t> candidates = {64, 128, 256, 512, 1024};
                std::copy_if(candidates.begin(),
                             candidates.end(),
                             std::inserter(block_sizes, block_sizes.end()),
                             [&](auto candidate) { return fits_block(n, candidate); });
            }
            std::transform(block_sizes.begin(),
                           block_sizes.end(),
                           std::back_inserter(tc.solutions),
                           [&](auto size) {
                               auto solution          = extra;
                               solution["algo"]       = "block";
                               solution["block_size"] = size;
                               return solution;
                           });
        }

        /// Only the block algorithm fits a topk, so tune the block size (more waves
        /// vs. more elements sorted per lane) with and without vectorized loads
        void add_topk_solutions(const context& ctx, bool exhaustive)
        {
            auto nelements = plan.reduction_shape.elements();
            if(plan.vec.size > 1)
                add_topk_block_sizes(ctx, exhaustive, plan.relements, topk_block_size(ctx, plan));
            add_topk_block_sizes(ctx,
                                 exhaustive,
                                 nelements,
                                 tile_block_size(ctx, nelements, 1024),
                                 {{"no_vectorize", true}});
        }
    };

    optional<tuning_config>
    get_tuning_config(context& ctx, instruction_ref ins, const operation& op, bool exhaustive) const
    {
        if(not contains({"fused_reduce", "split_fused_reduce"}, op.name()))
            return nullopt;
        assert(not ins->module_inputs().empty());
        auto shapes = to_shapes(ins->inputs());
        auto v      = op.to_value();
        auto rm     = prepare_reduce_module(*ins->module_inputs().front(), v);
        tuning_solutions ts;
        ts.plan       = compute_fused_reduce_plan(ctx, shapes, v);
        ts.noutputs   = ts.plan.finputs.size() - shapes.size() + 1;
        ts.tc.problem = to_value(shapes);
        if(ts.plan.topk > 0)
        {
            ts.add_topk_solutions(ctx, exhaustive);
            return ts.tc;
        }
        ts.tile = find_reduce_tile(ts.plan.virtual_inputs,
                                   ts.noutputs,
                                   ts.plan.reduce_output_shape,
                                   ts.plan.reduction_shape.lens());
        if(not ts.tile.has_value())
            ts.tile = find_short_reduce_tile(ctx,
                                             ts.plan.reduce_output_shape,
                                             ts.plan.reduction_shape.lens(),
                                             ts.plan.relements);
        // Tiling the gather axis would read adjacent data rows instead of
        // the gathered ones
        if(ts.tile.has_value() and ts.plan.is_gather_axis(ts.tile->axis))
            ts.tile = nullopt;
        // The batch slice cant move the tile axis past a gathered input
        ts.batchable = ts.tile.has_value() and ts.noutputs == 1 and ts.plan.gather_args.empty() and
                       can_batch_reduce(rm);
        if(exhaustive)
            ts.add_exhaustive_solutions(ctx);
        else
            ts.add_default_solutions(ctx);
        return ts.tc;
    }
};
} // namespace gpu
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
