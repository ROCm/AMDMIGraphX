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
#include <migraphx/simplify_dyn_ops.hpp>
#include <migraphx/op/slice.hpp>
#include <migraphx/op/onehot.hpp>
#include <migraphx/op/resize.hpp>
#include <migraphx/matcher.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/common.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/tensor_view.hpp>
#include <migraphx/tune_axis.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

/**
 *    Convert broadcast_with_dims operators with a static input tensor and a constant `dims` input
 *    into multibroadcast op with a static output shape attribute.
 *
 */
struct find_broadcast_with_dims_static : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        return match::name("broadcast_with_dims")(match::nargs(2),
                                                  match::arg(0)(match::static_shape()),
                                                  match::arg(1)(match::is_constant()));
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto ins    = mr.result;
        auto inputs = ins->inputs();

        // read the values of arg(1) to create input to multibroadcast
        std::vector<size_t> sizes_vec;
        inputs.at(1)->eval().visit(
            [&](auto output) { sizes_vec.assign(output.begin(), output.end()); });

        m.replace_instruction(
            ins, make_op("multibroadcast", {{"out_lens", sizes_vec}}), inputs.at(0));
    }
};

// A dyn_concat is an ordinary concat when every data input has a static shape and every count is
// provably the full extent of that input. Rewrite its tuple projections and canonical prefix slice
// so dead-code elimination can remove the tuple operation and its count computations.
struct find_static_dyn_concat : match::supports_dynamic_shapes
{
    auto matcher() const { return match::name("dyn_concat"); }

    static bool is_full_prefix_slice(instruction_ref ins,
                                     instruction_ref buffer,
                                     const std::vector<instruction_ref>& counts,
                                     std::size_t axis)
    {
        if(ins->name() != "dyn_slice" or ins->inputs().size() != 3 or
           ins->inputs().front() != buffer or not contains(counts, ins->inputs().back()))
            return false;
        auto axes = ins->get_operator().to_value().at("axes").to_vector<int64_t>();
        if(axes.size() != 1 or
           tune_axis(buffer->get_shape().ndim(), axes.front(), ins->name()) != axis)
            return false;
        auto starts = ins->inputs().at(1)->eval(false);
        return not starts.empty() and
               all_of(starts.to_vector<int64_t>(), [](auto start) { return start == 0; });
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto ins    = mr.result;
        auto inputs = ins->inputs();
        std::vector<instruction_ref> data(inputs.begin() + 1, inputs.end());
        if(any_of(data, [](auto input) { return input->get_shape().dynamic(); }))
            return;

        auto axis         = tune_axis(data.front()->get_shape().ndim(),
                                      ins->get_operator().to_value().at("axis").to<int64_t>(),
                                      ins->name());
        auto count_values = inputs.front()->sym_eval();
        if(count_values.empty())
            return;
        auto fixed_counts = sym::fixed_values<int64_t>(count_values.get());
        if(not fixed_counts.has_value() or
           not std::equal(fixed_counts->begin(),
                          fixed_counts->end(),
                          data.begin(),
                          data.end(),
                          [&](int64_t count, instruction_ref input) {
                              const int64_t len = input->get_shape().lens().at(axis);
                              return count == len;
                          }))
            return;
        // Every count is the full extent of its input, so the total is the output capacity.
        auto total = ins->get_shape().sub_shapes().front().lens().at(axis);

        auto concat = data.size() == 1
                          ? data.front()
                          : m.insert_instruction(ins, make_op("concat", {{"axis", axis}}), data);
        auto total_literal = m.insert_literal(ins, literal{{shape::int64_type, {1}}, {total}});

        std::vector<instruction_ref> buffers;
        std::vector<instruction_ref> counts;
        auto outputs = ins->outputs();
        for(auto output : outputs)
        {
            if(output->name() != "get_tuple_elem")
                continue;
            auto index = output->get_operator().to_value().at("index").to<std::size_t>();
            if(index == 0)
                buffers.push_back(output);
            else if(index == 1)
                counts.push_back(output);
        }
        for(auto buffer : buffers)
        {
            auto consumers = buffer->outputs();
            for(auto consumer : consumers)
                if(is_full_prefix_slice(consumer, buffer, counts, axis))
                    m.replace_instruction(consumer, concat);
            m.replace_instruction(buffer, concat);
        }
        for(auto count_output : counts)
            m.replace_instruction(count_output, total_literal);
    }
};

/**
 * Convert a 2-input Resize op with constant scales/sizes to a 1-input Resize op
 * with scales/sizes as attributes.
 * From:  resize(data, constant_scales_or_sizes)
 * To:    resize[scales={...}](data)  or  resize[sizes={...}](data)
 *
 * This enables subsequent passes (like rewrite_resize) to handle the resize
 * with known output dimensions.
 */
struct find_resize_static : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        return match::name("resize")(match::nargs(2),
                                     match::arg(0)(match::static_shape()),
                                     match::arg(1)(match::is_constant()));
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto ins       = mr.result;
        auto inputs    = ins->inputs();
        auto resize_op = any_cast<op::resize>(ins->get_operator());

        // Determine if input is sizes (integral) or scales (floating point)
        // and create the appropriate 1-input resize op
        operation new_resize;
        inputs.at(1)->eval().visit([&](auto input) {
            using type = typename decltype(input)::value_type;
            if constexpr(std::is_integral<type>{})
            {
                // Input is output sizes
                std::vector<size_t> sizes_vec(input.begin(), input.end());
                new_resize = make_op(
                    "resize",
                    {{"sizes", sizes_vec},
                     {"nearest_mode", resize_op.nearest_mode},
                     {"mode", resize_op.mode},
                     {"coordinate_transformation_mode", resize_op.coordinate_transformation_mode}});
            }
            else
            {
                // Input is scales
                std::vector<float> scales_vec(input.begin(), input.end());
                new_resize = make_op(
                    "resize",
                    {{"scales", scales_vec},
                     {"nearest_mode", resize_op.nearest_mode},
                     {"mode", resize_op.mode},
                     {"coordinate_transformation_mode", resize_op.coordinate_transformation_mode}});
            }
        });
        m.replace_instruction(ins, new_resize, inputs.at(0));
    }
};

/**
 * Convert a static shape broadcast/multibroadcast with shape donors into a 1 input version.
 * Some compiler passes (ex. simplify_algebra) only support the 1 input versions
 * of the broadcasting operators.
 * From:
 * broadcast_op(argument_with_static_shape, static_shape_donors...)
 * To:
 * broadcast_op(argument_with_static_shape); broadcast_op.out_lens = constant_output_dims
 */
struct find_static_donor_broadcasts : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        return match::broadcast(match::none_of(match::nargs(1)),
                                match::all_of[match::inputs()](match::static_shape()));
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto ins          = mr.result;
        auto out_lens     = ins->get_shape().lens();
        auto broadcast_op = ins->get_operator();
        if(broadcast_op.name() == "broadcast")
        {
            broadcast_op.from_value({{"out_lens", out_lens}});
        }
        else
        {
            broadcast_op.from_value({{"out_lens", out_lens}, {"out_dyn_dims", {}}});
        }
        m.replace_instruction(ins, broadcast_op, ins->inputs().at(0));
    }
};

struct find_static_fixed_pad : match::supports_dynamic_shapes
{
    auto matcher() const { return match::name("fixed_pad")(match::arg(0)(match::static_shape())); }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto ins = mr.result;
        m.replace_instruction(ins, ins->inputs().front());
    }
};

/**
 * Simplify slice with 2 inputs to the 1 input version if inputs[1] is constant.
 * From:
 * slice(data, constant_input); two attributes set
 * To:
 * slice(data); slice.starts, slice.ends. slice.axes set
 */
struct find_const_2in_slice : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        return match::name("slice")(match::nargs(2), match::arg(1)(match::is_constant()));
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto ins       = mr.result;
        auto inputs    = ins->inputs();
        auto slice_op  = any_cast<op::slice>(ins->get_operator());
        auto set_attrs = slice_op.get_set_attributes();
        std::vector<int64_t> starts_vec;
        std::vector<int64_t> ends_vec;
        std::vector<int64_t> axes_vec;
        if(set_attrs == op::slice::ends_axes)
        {
            // slice(data, starts)
            inputs.at(1)->eval().visit(
                [&](auto output) { starts_vec.assign(output.begin(), output.end()); });
            ends_vec = slice_op.ends;
            axes_vec = slice_op.axes;
        }
        else if(set_attrs == op::slice::starts_axes)
        {
            // slice(data, ends)
            inputs.at(1)->eval().visit(
                [&](auto output) { ends_vec.assign(output.begin(), output.end()); });
            starts_vec = slice_op.starts;
            axes_vec   = slice_op.axes;
        }
        else
        {
            // slice(data, axes)
            inputs.at(1)->eval().visit(
                [&](auto output) { axes_vec.assign(output.begin(), output.end()); });
            starts_vec = slice_op.starts;
            ends_vec   = slice_op.ends;
        }
        m.replace_instruction(
            ins,
            make_op("slice", {{"starts", starts_vec}, {"ends", ends_vec}, {"axes", axes_vec}}),
            inputs.at(0));
    }
};

/**
 * Simplify slice with 3 inputs to the 1 input version if inputs[1:2] are constant.
 * From:
 * slice(data, constant_input1, constant_input2); one attribute set
 * To:
 * slice(data); slice.starts, slice.ends. slice.axes set
 */
struct find_const_3in_slice : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        return match::name("slice")(match::nargs(3),
                                    match::arg(1)(match::is_constant()),
                                    match::arg(2)(match::is_constant()));
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto ins       = mr.result;
        auto inputs    = ins->inputs();
        auto slice_op  = any_cast<op::slice>(ins->get_operator());
        auto set_attrs = slice_op.get_set_attributes();
        std::vector<int64_t> starts_vec;
        std::vector<int64_t> ends_vec;
        std::vector<int64_t> axes_vec;
        if(set_attrs == op::slice::axes_only)
        {
            // slice(data, starts, ends)
            inputs.at(1)->eval().visit(
                [&](auto output) { starts_vec.assign(output.begin(), output.end()); });
            inputs.at(2)->eval().visit(
                [&](auto output) { ends_vec.assign(output.begin(), output.end()); });
            axes_vec = slice_op.axes;
        }
        else if(set_attrs == op::slice::ends_only)
        {
            // slice(data, starts, axes)
            inputs.at(1)->eval().visit(
                [&](auto output) { starts_vec.assign(output.begin(), output.end()); });
            inputs.at(2)->eval().visit(
                [&](auto output) { axes_vec.assign(output.begin(), output.end()); });
            ends_vec = slice_op.ends;
        }
        else
        {
            // slice(data, ends, axes)
            inputs.at(1)->eval().visit(
                [&](auto output) { ends_vec.assign(output.begin(), output.end()); });
            inputs.at(2)->eval().visit(
                [&](auto output) { axes_vec.assign(output.begin(), output.end()); });
            starts_vec = slice_op.starts;
        }
        m.replace_instruction(
            ins,
            make_op("slice", {{"starts", starts_vec}, {"ends", ends_vec}, {"axes", axes_vec}}),
            inputs.at(0));
    }
};

/**
 * Simplify slice with 4 inputs to the 1 input version if inputs[1:3] are constant.
 * From:
 * slice(data, constant_starts, constant_ends, constant_axes)
 * To:
 * slice(data); slice.starts, slice.ends. slice.axes set
 */
struct find_const_4in_slice : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        return match::name("slice")(match::nargs(4),
                                    match::arg(1)(match::is_constant()),
                                    match::arg(2)(match::is_constant()),
                                    match::arg(3)(match::is_constant()));
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto ins            = mr.result;
        auto inputs         = ins->inputs();
        argument starts_arg = inputs.at(1)->eval(false);
        argument ends_arg   = inputs.at(2)->eval(false);
        argument axes_arg   = inputs.at(3)->eval(false);
        if(not starts_arg.empty() and not ends_arg.empty() and not axes_arg.empty())
        {
            std::vector<int64_t> starts_vec;
            std::vector<int64_t> ends_vec;
            std::vector<int64_t> axes_vec;
            starts_arg.visit([&](auto output) { starts_vec.assign(output.begin(), output.end()); });
            ends_arg.visit([&](auto output) { ends_vec.assign(output.begin(), output.end()); });
            axes_arg.visit([&](auto output) { axes_vec.assign(output.begin(), output.end()); });
            m.replace_instruction(
                ins,
                make_op("slice", {{"starts", starts_vec}, {"ends", ends_vec}, {"axes", axes_vec}}),
                inputs.at(0));
        }
    }
};

/**
 * Simplify dimensions_of to a literal when the input arugment has a static shape
 * or the dynamic dimensions from `start` to `end` are fixed.
 */
struct find_static_dimensions_of : match::supports_dynamic_shapes
{
    auto matcher() const { return match::name("dimensions_of")(); }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto ins                 = mr.result;
        auto input               = ins->inputs().at(0);
        auto dimensions_of_value = ins->get_operator().to_value();
        auto start               = dimensions_of_value.at("start").to<std::size_t>();
        auto end                 = dimensions_of_value.at("end").to<std::size_t>();
        if(input->get_shape().dynamic())
        {
            // check if dynamic dimensions from start to end are fixed
            auto dds = input->get_shape().dyn_dims();
            if(std::any_of(dds.begin() + start, dds.begin() + end, [](const auto& dd) {
                   return not dd.is_fixed();
               }))
            {
                return;
            }
        }
        std::size_t output_ndim = end - start;
        std::vector<int64_t> vec_shape(output_ndim);
        migraphx::shape s(migraphx::shape::int64_type, {output_ndim});
        std::vector<std::size_t> input_lens = input->get_shape().to_static(1).lens();
        std::transform(input_lens.begin() + start,
                       input_lens.begin() + end,
                       vec_shape.begin(),
                       [](auto i) { return int64_t(i); });
        migraphx::shape output_shape{migraphx::shape::int64_type, {end - start}};
        auto lit_ins = m.add_literal(migraphx::literal{output_shape, vec_shape});
        m.replace_instruction(ins, lit_ins);
    }
};

/**
 * Simplify allocate into 2 argument reshape that has constant output dimensions into a static 1
 * argument reshape. Intended to simplify what ONNX parse_reshape creates for dynamic reshapes.
 * This matcher can be generalized to matching reshape(data, static_shape_output_tensor).
 * From:
 * x = allocate(constant_output_dims) -> reshape(data, x)
 * To:
 * reshape(data); reshape.dims = constant_output_dims
 */
struct find_const_alloc_reshapes : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        auto const_alloc = match::arg(1)(match::name("allocate")(match::is_constant()));
        return match::name("reshape")(match::nargs(2), const_alloc);
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto reshape_ins         = mr.result;
        auto reshape_inputs      = reshape_ins->inputs();
        auto alloc_ins           = reshape_inputs.at(1);
        argument output_dims_arg = alloc_ins->inputs().at(0)->eval(false);
        std::vector<int64_t> output_dims_vec;
        output_dims_arg.visit(
            [&](auto output) { output_dims_vec.assign(output.begin(), output.end()); });
        m.replace_instruction(
            reshape_ins, make_op("reshape", {{"dims", output_dims_vec}}), reshape_inputs.at(0));
        // have dead_code_elimination remove the previous allocate
    }
};

/**
 * Simplify allocate into fill operator that has constant output dimensions and constant value.
 * The allocate into fill instructions is what is produced when parsing the ONNX
 * ConstantOfShape operator. This replacement could be handled with propagate_constant, but
 * would rather have the simplification happen earlier during compiling.
 * This matcher can be generalized to matching fill(constant_value, static_shape_output_tensor).
 * From:
 * x = allocate(constant_ouptut_dims) -> fill(constant_value, x)
 * To:
 * literal
 */
struct find_const_alloc_fill : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        auto const_alloc = match::arg(1)(match::name("allocate")(match::is_constant()));
        return match::name("fill")(match::arg(0)(match::is_constant()), const_alloc);
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto fill_ins = mr.result;
        auto fill_arg = fill_ins->eval(false);
        auto l = m.add_literal(literal::from_raw_buffer(fill_arg.get_shape(), fill_arg.data()));
        m.replace_instruction(fill_ins, l);
    }
};

/**
 * Simplify broadcast_for_dot instructions with two static shaped arguments
 * From:
 * broadcast_for_dot(static_shape_arg, static_shape_arg)
 * To:
 * multibroadcast(static_shape_arg); output_lens = static_broadcast_for_dotted_shape
 */
struct find_static_broadcast_for_dot : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        return match::name("broadcast_for_dot")(match::arg(0)(match::static_shape()),
                                                match::arg(1)(match::static_shape()));
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto broadcast_for_dot_ins = mr.result;
        auto inputs                = broadcast_for_dot_ins->inputs();
        auto s0                    = inputs.at(0)->get_shape();
        auto s1                    = inputs.at(1)->get_shape();
        auto l0_it                 = s0.lens().end() - 2;
        std::vector<std::size_t> l0_broadcasted_lens(s0.lens().begin(), l0_it);
        auto l1_it = s1.lens().begin() + s1.ndim() - 2;
        std::vector<std::size_t> l1_broadcasted_lens(s1.lens().begin(), l1_it);
        auto output_lens = compute_broadcasted_lens(l0_broadcasted_lens, l1_broadcasted_lens);
        output_lens.insert(output_lens.end(), l0_it, s0.lens().end());
        m.replace_instruction(broadcast_for_dot_ins,
                              make_op("multibroadcast", {{"out_lens", output_lens}}),
                              inputs.at(0));
    }
};

/**
 * Simplify onehot instructions with static shape `indices` input and
 * a compile-time constant `depth` attribute or input.
 * From:
 * onehot(static_shape_arg, constant_arg, values) or
 * onehot(static_shape_arg, values)
 * To:
 * A = literal(shape = onehot_output_shape, value = 0)
 * B = unsqueeze(literal(lens = indices_lens, strides = broadcasted scalar, value = 1),
 * axis=onehot_axis) C = scatter(A, unsqueeze(indices, axis=onehot_axis), B) diff = on_value -
 * off_value D = mul(diff, C); return = add(D, off_value);
 *
 * NOTE: It might be cleaner to use some form of `fill` instead of
 * (on_value - off_value) * mask + off_value when we have `fill` working
 * on the GPU.
 */
struct find_static_onehot : match::supports_dynamic_shapes
{
    auto matcher() const
    {
        auto match_2_args = match::nargs(2)(match::arg(0)(match::static_shape()),
                                            match::arg(1)(match::static_shape()));
        auto match_3_args = match::nargs(3)(match::arg(0)(match::static_shape()),
                                            match::arg(1)(match::is_constant()),
                                            match::arg(2)(match::static_shape()));
        return match::name("onehot")(match::any_of(match_2_args, match_3_args));
    }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto onehot_ins     = mr.result;
        auto onehot_inputs  = onehot_ins->inputs();
        auto onehot_op      = any_cast<op::onehot>(onehot_ins->get_operator());
        auto indices_ins    = onehot_inputs[0];
        shape indices_shape = indices_ins->get_shape();
        std::size_t depth_val;
        migraphx::instruction_ref values_ins;
        if(onehot_op.depth.has_value())
        {
            assert(onehot_inputs.size() == 2);
            depth_val  = onehot_op.depth.value();
            values_ins = onehot_inputs[1];
        }
        else
        {
            assert(onehot_inputs.size() == 3);
            auto depth_ins = onehot_inputs[1];
            depth_ins->eval().visit([&](auto d) { depth_val = d[0]; });
            values_ins = onehot_inputs[2];
        }
        shape values_shape                          = values_ins->get_shape();
        std::vector<std::size_t> static_output_lens = indices_shape.lens();
        auto normalized_axis =
            (onehot_op.axis < 0) ? onehot_op.axis + indices_shape.ndim() + 1 : onehot_op.axis;
        static_output_lens.insert(static_output_lens.begin() + normalized_axis, depth_val);
        shape output_shape{values_shape.type(), static_output_lens};
        std::vector<float> zeros(output_shape.elements(), 0);
        auto zeros_lit      = m.add_literal(literal(output_shape, zeros));
        auto unsqueeze_inds = m.insert_instruction(
            onehot_ins, migraphx::make_op("unsqueeze", {{"axes", {normalized_axis}}}), indices_ins);
        // broadcast the one scalar to the correct shape
        auto ones_lit = m.add_literal(literal(shape{values_shape.type(), {1}, {0}}, {1}));
        auto mb_ones  = m.insert_instruction(
            onehot_ins,
            migraphx::make_op("multibroadcast", {{"out_lens", unsqueeze_inds->get_shape().lens()}}),
            ones_lit);
        auto mask = m.insert_instruction(
            onehot_ins,
            make_op("scatter_none", {{"axis", normalized_axis}, {"skip_out_of_bounds", true}}),
            zeros_lit,
            unsqueeze_inds,
            mb_ones);
        auto off_val =
            m.insert_instruction(onehot_ins,
                                 make_op("slice", {{"axes", {0}}, {"starts", {0}}, {"ends", {1}}}),
                                 values_ins);
        auto on_val =
            m.insert_instruction(onehot_ins,
                                 make_op("slice", {{"axes", {0}}, {"starts", {1}}, {"ends", {2}}}),
                                 values_ins);
        auto diff_val      = m.insert_instruction(onehot_ins, make_op("sub"), on_val, off_val);
        auto mul_diff_mask = insert_common_op(m, onehot_ins, make_op("mul"), {diff_val, mask});
        auto mb_off_val    = m.insert_instruction(
            onehot_ins, make_op("multibroadcast", {{"out_lens", output_shape.lens()}}), off_val);
        m.replace_instruction(onehot_ins, make_op("add"), mb_off_val, mul_diff_mask);
    }
};

/**
 * Go through `select_module` instructions and update the `output_dyn_shapes` attribute.
 * Checks the submodule output shapes and determines an appropriate `output_dyn_shapes` attribute.
 * Compatible symbolic output shapes are preserved; inferred range shapes ignore opt values.
 * Intended to be run after the other simplify_dyn_ops passes.
 */
struct simplify_select_module_output_shape : match::supports_dynamic_shapes
{
    auto matcher() const { return match::name("select_module"); }

    void apply(module& m, const match::matcher_result& mr) const
    {
        auto sm_ins           = mr.result;
        auto sm_module_inputs = sm_ins->module_inputs();
        std::vector<std::vector<shape>> all_output_shapes(sm_module_inputs.size());
        std::transform(sm_module_inputs.begin(),
                       sm_module_inputs.end(),
                       all_output_shapes.begin(),
                       [](auto submod) { return submod->get_output_shapes(); });
        if(all_output_shapes.empty())
            return;
        const auto num_out_shapes = all_output_shapes.front().size();
        if(not all_of(all_output_shapes,
                      [&](const auto& outputs) { return outputs.size() == num_out_shapes; }))
            return;

        std::vector<shape> dyn_shapes(num_out_shapes);
        const auto& current_shapes = sm_ins->get_shape().sub_shapes();
        auto num_submod            = sm_module_inputs.size();
        // compare respective output shapes from each submodule to get a range for the output shape
        for(int i : range(num_out_shapes))
        {
            std::vector<shape> shapes_at_index(num_submod);
            std::transform(all_output_shapes.begin(),
                           all_output_shapes.end(),
                           shapes_at_index.begin(),
                           [&](const auto& output_shapes) { return output_shapes.at(i); });
            const auto* current =
                current_shapes.size() == num_out_shapes ? &current_shapes.at(i) : nullptr;
            auto inferred = infer_output_shape(shapes_at_index, current);
            if(not inferred)
                return;
            dyn_shapes.at(i) = *inferred;
        }
        auto tuple_shape                = shape{dyn_shapes};
        auto attributes                 = sm_ins->get_operator().to_value();
        attributes["output_dyn_shapes"] = to_value(tuple_shape);
        m.replace_instruction(
            sm_ins, make_op("select_module", attributes), sm_ins->inputs(), sm_module_inputs);
    }

    optional<shape> infer_output_shape(const std::vector<shape>& candidates,
                                       const shape* current) const
    {
        const auto& first = candidates.front();
        if(not all_of(candidates, [&](const shape& s) {
               return s.type() == first.type() and s.ndim() == first.ndim() and
                      s.sub_shapes().size() == first.sub_shapes().size();
           }))
            return nullopt;
        if(first.type() != shape::tuple_type)
        {
            if(current != nullptr and current->symbolic() and
               all_of(candidates, [&](const shape& s) {
                   return shape::is_compatible_type_and_lens(s, *current);
               }))
                return *current;
            return dyn_shape_from_shapes(candidates);
        }

        std::vector<shape> sub_shapes;
        for(auto index : range(first.sub_shapes().size()))
        {
            std::vector<shape> children;
            std::transform(candidates.begin(),
                           candidates.end(),
                           std::back_inserter(children),
                           [&](const shape& s) { return s.sub_shapes().at(index); });
            const auto* current_child = current != nullptr and index < current->sub_shapes().size()
                                            ? &current->sub_shapes().at(index)
                                            : nullptr;
            auto child                = infer_output_shape(children, current_child);
            if(not child)
                return nullopt;
            sub_shapes.push_back(*child);
        }
        return shape{sub_shapes};
    }

    /**
     * Calculating an appropriate shape that encompasses all of the given vector of shapes.
     * Equivalent to creating a 2D matrix of shape lengths and do a reduce over each axis.
     * The shapes can be dynamic or static.
     * Assuming all shapes have the same ndim.
     */
    shape dyn_shape_from_shapes(std::vector<shape> shape_vec) const
    {
        // making 2D matrices of min_lens and max_lens
        // specifically using uint64_t because we're going to put the values into a tensor_view
        // later
        std::vector<uint64_t> all_min_lens;
        std::vector<uint64_t> all_max_lens;
        for(const auto& s : shape_vec)
        {
            auto min_lens = s.min_lens();
            auto max_lens = s.max_lens();
            std::copy(min_lens.begin(), min_lens.end(), std::back_inserter(all_min_lens));
            std::copy(max_lens.begin(), max_lens.end(), std::back_inserter(all_max_lens));
        }
        assert(all_min_lens.size() == shape_vec.size() * shape_vec.front().ndim());
        assert(all_max_lens.size() == shape_vec.size() * shape_vec.front().ndim());
        auto num_rows = shape_vec.size();
        auto num_cols = shape_vec.front().ndim();
        shape tensor_shape{shape::uint64_type, {num_rows, num_cols}};
        auto min_lens_matrix = make_view(tensor_shape, all_min_lens.data());
        auto max_lens_matrix = make_view(tensor_shape, all_max_lens.data());

        std::vector<uint64_t> mins(num_cols);
        std::vector<uint64_t> maxes(num_cols);
        // rearranging data into column vectors to reduce over
        // i = row, j = column
        for(int j : range(num_cols))
        {
            std::vector<uint64_t> reduce_min_vals(num_rows);
            std::vector<uint64_t> reduce_max_vals(num_rows);
            for(int i : range(num_rows))
            {
                reduce_min_vals.at(i) = min_lens_matrix(i, j);
                reduce_max_vals.at(i) = max_lens_matrix(i, j);
            }
            uint64_t max_int = std::numeric_limits<uint64_t>::max();
            uint64_t min_val =
                std::accumulate(reduce_min_vals.begin(),
                                reduce_min_vals.end(),
                                max_int,
                                [](uint64_t x, uint64_t y) { return x < y ? x : y; });
            uint64_t max_val = std::accumulate(
                reduce_max_vals.begin(), reduce_max_vals.end(), 0, [](uint64_t x, uint64_t y) {
                    return x > y ? x : y;
                });
            mins.at(j)  = min_val;
            maxes.at(j) = max_val;
        }
        // fixed output shape case
        if(mins == maxes)
        {
            return shape{shape_vec.front().type(), mins};
        }
        // dynamic output shape case
        return shape{shape_vec.front().type(), mins, maxes, {}};
    }
};

void simplify_dyn_ops::apply(module& m) const
{
    match::find_matches(m,
                        find_broadcast_with_dims_static{},
                        find_static_dyn_concat{},
                        find_resize_static{},
                        find_static_dimensions_of{},
                        find_const_alloc_reshapes{},
                        find_static_donor_broadcasts{},
                        find_static_fixed_pad{},
                        find_const_2in_slice{},
                        find_const_3in_slice{},
                        find_const_4in_slice{},
                        find_const_alloc_fill{},
                        find_static_broadcast_for_dot{},
                        find_static_onehot{});
    match::find_matches(m, simplify_select_module_output_shape{});
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
