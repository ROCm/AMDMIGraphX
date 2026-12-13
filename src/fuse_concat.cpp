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
#include <migraphx/fuse_concat.hpp>
#include <migraphx/pass_manager.hpp>
#include <migraphx/module.hpp>
#include <migraphx/dead_code_elimination.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/check_shapes.hpp>
#include <migraphx/functional.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/matcher.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/register_op.hpp>
#include <migraphx/ranges.hpp>
#include <memory>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct fused_concat
{
    int64_t axis = 0;

    std::string name() const { return "fused_concat"; }

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.axis, "axis"));
    }

    shape compute_shape(std::vector<shape> inputs, const std::vector<module_ref>& mods) const
    {
        // original concat can have multiple inputs. Let's say it has `n` input args.
        // Each of those `n` input args are converted into pointwise modules that take atleast 1
        // input parameter. Fused concat will have `n+1` module arguments. `n+1`th module is the
        // post pointwise module which can take 0 or more input arguments.
        if(mods.size() < 2)
            MIGRAPHX_THROW("FUSED_CONCAT: Missing fused modules");
        auto expected_inputs = transform_accumulate(
            mods.begin(), mods.end() - 1, std::size_t{0}, std::plus<>{}, [](const_module_ref mod) {
                auto nparams = mod->get_parameter_names().size();
                if(nparams == 0)
                    MIGRAPHX_THROW("FUSED_CONCAT: Pre-concat module requires an input parameter");
                return nparams;
            });
        const_module_ref post_mod = mods.back();
        auto post_params          = post_mod->get_parameter_names().size();
        if(post_params == 0)
            MIGRAPHX_THROW("FUSED_CONCAT: Post-concat module requires a concat parameter");
        expected_inputs += post_params - 1;
        if(expected_inputs != inputs.size())
            MIGRAPHX_THROW("FUSED_CONCAT: Expected " + std::to_string(expected_inputs) +
                           " inputs for fused modules but got " + std::to_string(inputs.size()));

        check_shapes{inputs, *this}.same_ndims();
        auto input_iter = inputs.begin();
        std::vector<shape> concat_inputs;
        for(const_module_ref mod : range(mods.begin(), mods.end() - 1))
        {
            concat_inputs.push_back(*input_iter);
            input_iter += mod->get_parameter_names().size();
        }
        // post_mod has one input argument that is result of concat and will get generated from
        // pre-mods internally. Therefore deduct 1 from post_mod params.
        auto type                    = std::prev(post_mod->end())->get_shape().type();
        const auto& first_shape_lens = concat_inputs.front().lens();
        auto mismatch_it =
            std::find_if_not(concat_inputs.begin() + 1, concat_inputs.end(), [&](auto s) {
                const auto& lens = s.lens();
                return std::equal(lens.begin(),
                                  lens.begin() + axis,
                                  first_shape_lens.begin(),
                                  first_shape_lens.begin() + axis) and
                       std::equal(lens.begin() + axis + 1,
                                  lens.end(),
                                  first_shape_lens.begin() + axis + 1,
                                  first_shape_lens.end());
            });
        if(mismatch_it != concat_inputs.end())
            MIGRAPHX_THROW("FUSED_CONCAT: all input dimensions should match along non-axis of " +
                           std::to_string(axis) + ": {" + to_string_range(first_shape_lens) +
                           "} != {" + to_string_range(mismatch_it->lens()) + "}");

        std::size_t new_dim_axis = transform_accumulate(
            concat_inputs.begin(), concat_inputs.end(), 0, std::plus<>{}, [&](const auto& input) {
                return input.lens()[axis];
            });
        auto new_lens  = concat_inputs.front().lens();
        new_lens[axis] = new_dim_axis;
        return shape::from_permutation(type, new_lens, find_permutation(inputs));
    }
};
MIGRAPHX_REGISTER_OP(fused_concat);

namespace {

// The producer fuses the pointwise into its own kernel later
bool is_epilogue(instruction_ref ins, const std::unordered_set<std::string>& epilogue_ops)
{
    auto producer = ins->inputs().front();
    return contains(epilogue_ops, producer->name()) and producer->outputs().size() == 1;
}

// A constant input is copied into the concat by a kernel of its own unless the concat is fused
bool has_constant_input(instruction_ref concat)
{
    return std::any_of(concat->inputs().begin(), concat->inputs().end(), [](instruction_ref input) {
        return input->can_eval();
    });
}

// A pointwise input of a concat that is fused into the concat
bool is_fusable_pointwise(instruction_ref ins, const std::unordered_set<std::string>& epilogue_ops)
{
    if(ins->name() != "pointwise" or ins->outputs().size() != 1 or
       ins->get_shape().type() == shape::tuple_type)
        return false;
    return not is_epilogue(ins, epilogue_ops) or has_constant_input(ins->outputs().front());
}

auto fusable_concat_input(const std::unordered_set<std::string>& epilogue_ops)
{
    // The set is shared since matchers are copied for every instruction visited
    return match::make_basic_pred_matcher(
        [ops = std::make_shared<const std::unordered_set<std::string>>(epilogue_ops)](
            instruction_ref ins) { return is_fusable_pointwise(ins, *ops); });
}

template <class... Ts>
auto fusable_pointwise(Ts... xs)
{
    return match::name("pointwise")(match::not_tuple(), xs...);
}

template <std::size_t N, std::size_t Max = 2>
struct concat_counter
{
    static_assert(N < Max, "Factor N must be less than Max");
    std::shared_ptr<unsigned int> counter = std::make_shared<unsigned int>(0);
    unsigned int get_noop_counter() const
    {
        if(counter == nullptr)
            MIGRAPHX_THROW("Invalid counter");
        return N + Max * (*counter)++;
    }
};

struct find_concat_pointwise : concat_counter<0>
{
    std::unordered_set<std::string> epilogue_ops;

    auto matcher() const
    {
        return match::name("concat")(
            match::used_once(), match::any_of[match::inputs()](fusable_concat_input(epilogue_ops)));
    }

    void apply(module_pass_manager& mpm, const match::matcher_result& r) const
    {
        auto concat_ins = r.result;

        std::vector<instruction_ref> inputs;
        size_t num_noops = 0;
        for(auto input : concat_ins->inputs())
        {
            if(is_fusable_pointwise(input, epilogue_ops))
            {
                inputs.insert(inputs.end(), input->inputs().begin(), input->inputs().end());
            }
            else
            {
                num_noops++;
                inputs.push_back(input);
            }
        }
        if(num_noops > std::max(size_t{1}, concat_ins->inputs().size() / 4))
        {
            return;
        }
        std::vector<module_ref> module_inputs;
        auto module_prefix = mpm.get_module().name() + ":";
        std::transform(concat_ins->inputs().begin(),
                       concat_ins->inputs().end(),
                       std::back_inserter(module_inputs),
                       [&](instruction_ref input) {
                           if(is_fusable_pointwise(input, epilogue_ops))
                           {
                               auto* pm = input->module_inputs().front();
                               return mpm.create_module("concat:" + pm->name(), *pm);
                           }
                           auto* pm = mpm.create_module(module_prefix + "concat:noop" +
                                                        std::to_string(get_noop_counter()));
                           auto x   = pm->add_parameter("x0", shape{input->get_shape().type()});
                           pm->add_return({x});
                           pm->set_bypass();
                           return pm;
                       });
        auto* post_pm =
            mpm.create_module(module_prefix + "noop:concat" + std::to_string(get_noop_counter()));
        auto x = post_pm->add_parameter("!x0", shape{concat_ins->get_shape().type()});
        post_pm->add_return({x});
        post_pm->set_bypass();
        module_inputs.push_back(post_pm);
        mpm.get_module().replace_instruction(
            concat_ins,
            make_op("fused_concat", concat_ins->normalized_operator().to_value()),
            inputs,
            module_inputs);
    }
};

struct find_pointwise_concat_pointwise : concat_counter<1>
{
    std::unordered_set<std::string> epilogue_ops;

    auto matcher() const
    {
        auto concat = match::name("concat")(
            match::used_once(), match::any_of[match::inputs()](fusable_concat_input(epilogue_ops)));
        return fusable_pointwise(match::any_of[match::inputs()](concat.bind("concat")));
    }

    void apply(module_pass_manager& mpm, const match::matcher_result& r) const
    {
        auto ins        = r.result;
        auto concat_ins = r.instructions["concat"];

        auto concat_arg = std::find(ins->inputs().begin(), ins->inputs().end(), concat_ins) -
                          ins->inputs().begin();
        std::vector<instruction_ref> inputs;
        for(auto input : concat_ins->inputs())
        {
            if(is_fusable_pointwise(input, epilogue_ops))
                inputs.insert(inputs.end(), input->inputs().begin(), input->inputs().end());
            else
                inputs.push_back(input);
        }
        std::copy_if(ins->inputs().begin(),
                     ins->inputs().end(),
                     std::back_inserter(inputs),
                     [&](auto input) { return input != concat_ins; });

        std::vector<module_ref> module_inputs;
        auto module_prefix = mpm.get_module().name() + ":";
        std::transform(concat_ins->inputs().begin(),
                       concat_ins->inputs().end(),
                       std::back_inserter(module_inputs),
                       [&](instruction_ref input) {
                           if(is_fusable_pointwise(input, epilogue_ops))
                           {
                               auto* pm = input->module_inputs().front();
                               return mpm.create_module("concat:" + pm->name(), *pm);
                           }
                           auto* pm = mpm.create_module(module_prefix + "concat:noop" +
                                                        std::to_string(get_noop_counter()));
                           auto x   = pm->add_parameter("x0", shape{input->get_shape().type()});
                           pm->add_return({x});
                           pm->set_bypass();
                           return pm;
                       });

        auto* post_pm                  = ins->module_inputs().front();
        auto* rm                       = mpm.create_module(post_pm->name() + ":concat", *post_pm);
        std::vector<std::string> names = rm->get_parameter_names();
        std::sort(names.begin(), names.end());
        auto concat_param_name = names[concat_arg];
        auto concat_param      = rm->get_parameter(concat_param_name);
        auto param = rm->add_parameter("!" + concat_param_name, concat_param->get_shape());
        rm->replace_instruction(concat_param, param);
        rm->remove_instruction(concat_param);

        module_inputs.push_back(rm);
        mpm.get_module().replace_instruction(
            ins,
            make_op("fused_concat", concat_ins->normalized_operator().to_value()),
            inputs,
            module_inputs);
    }
};

// Split a pointwise op along the segments of a concat input whose inputs are
// all non-pointwise views (such as the two slices of a rotate-half). Each
// segment becomes a pointwise on sliced inputs, so the resulting concat of
// pointwise ops can then fuse into a single fused_concat kernel.
struct find_pointwise_concat_split
{
    auto matcher() const
    {
        auto concat = match::name("concat")(
            match::used_once(), match::none_of[match::inputs()](match::name("pointwise")));
        return fusable_pointwise(match::used_once(),
                                 match::any_of[match::inputs()](concat.bind("concat")));
    }

    void apply(module_pass_manager& mpm, const match::matcher_result& r) const
    {
        auto ins        = r.result;
        auto concat_ins = r.instructions["concat"];
        if(concat_ins->inputs().size() < 2)
            return;
        if(std::count(ins->inputs().begin(), ins->inputs().end(), concat_ins) != 1)
            return;
        auto concat_op = concat_ins->normalized_operator();
        auto axis      = concat_op.to_value()["axis"].to<int64_t>();
        auto* pm       = ins->module_inputs().front();
        auto& m        = mpm.get_module();
        std::vector<instruction_ref> segments;
        int64_t offset = 0;
        for(auto seg : concat_ins->inputs())
        {
            int64_t len = seg->get_shape().lens()[axis];
            std::vector<instruction_ref> inputs;
            std::transform(
                ins->inputs().begin(),
                ins->inputs().end(),
                std::back_inserter(inputs),
                [&](instruction_ref input) {
                    if(input == concat_ins)
                        return seg;
                    return m.insert_instruction(
                        ins,
                        make_op("slice",
                                {{"axes", {axis}}, {"starts", {offset}}, {"ends", {offset + len}}}),
                        input);
                });
            module pm_copy = *pm;
            auto* seg_pm   = mpm.create_module(
                pm->name() + ":split" + std::to_string(segments.size()), std::move(pm_copy));
            seg_pm->set_bypass();
            segments.push_back(m.insert_instruction(ins, ins->get_operator(), inputs, {seg_pm}));
            offset += len;
        }
        m.replace_instruction(ins, concat_op, segments);
    }
};

// Merge a same-axis concat that feeds directly into another concat
struct find_nested_concat
{
    auto matcher() const
    {
        auto concat_used_once = match::name("concat")(match::used_once());
        return match::name("concat")(match::any_of[match::inputs()](concat_used_once));
    }

    static int64_t get_axis(instruction_ref ins)
    {
        return ins->normalized_operator().to_value()["axis"].to<int64_t>();
    }

    void apply(module_pass_manager& mpm, const match::matcher_result& r) const
    {
        auto ins  = r.result;
        auto axis = get_axis(ins);
        std::vector<instruction_ref> args;
        fix([&](auto self, auto&& inputs) {
            for(auto&& i : inputs)
            {
                if(i->name() == "concat" and get_axis(i) == axis and i->outputs().size() == 1)
                    self(i->inputs());
                else
                    args.push_back(i);
            }
        })(ins->inputs());
        mpm.get_module().replace_instruction(ins, ins->normalized_operator(), args);
    }
};

} // namespace

void fuse_concat::apply(module_pass_manager& mpm) const
{
    match::find_matches(mpm, find_pointwise_concat_split{});
    mpm.run_pass(migraphx::dead_code_elimination{});
    match::find_matches(mpm, find_nested_concat{});
    mpm.run_pass(migraphx::dead_code_elimination{});
    match::find_matches(mpm, find_pointwise_concat_pointwise{{}, epilogue_ops});
    mpm.run_pass(migraphx::dead_code_elimination{});
    match::find_matches(mpm, find_concat_pointwise{{}, epilogue_ops});
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
