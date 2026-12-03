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

#ifndef MIGRAPHX_GUARD_OPERATORS_RESIZE_HPP
#define MIGRAPHX_GUARD_OPERATORS_RESIZE_HPP

#include <array>
#include <migraphx/check_shapes.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/streamutils.hpp>
#include <migraphx/literal.hpp>
#include <migraphx/par_for.hpp>
#include <migraphx/config.hpp>
#include <cmath>
#include <utility>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {
namespace op {

/**
 * The Resize operation mirrors the Onnx Resize operation with some differences.
 * Currently, only Nearest mode is supported.  "Axes" and "ROI" attributes not recognized.
 *
 * Accepts either one or two runtime inputs.
 * Input 0 - data to be resized
 * Input 1 - sizes or scales.  If data type is uint64, Input 1 is interpreted as output sizes;
 *           otherwise as scaling factors.
 *
 * If the second input is not used, either a "sizes" or "scales" attribute must be
 * provided.
 */
struct resize
{
    // Selects one of several integer rounding rules for use with Nearest mode.
    //
    // Returns a lambda that returns size_t.
    static auto& get_nearest_op(const std::string& near_mode)
    {
        using nearest_op = std::function<std::size_t(std::size_t, double)>;
        static std::unordered_map<std::string, nearest_op> const nearest_ops = {
            {"round_prefer_floor",
             [=](std::size_t d_in, double val) {
                 val = std::max(0.0, std::min(d_in - 1.0, val));
                 return static_cast<std::size_t>(std::ceil((val - 0.5)));
             }},
            {"round_prefer_ceil",
             [=](std::size_t d_in, double val) {
                 val = std::max(0.0, std::min(d_in - 1.0, val));
                 return static_cast<std::size_t>(std::round((val)));
             }},
            {"floor",
             [=](std::size_t d_in, double val) {
                 val = std::max(0.0, std::min(d_in - 1.0, val));
                 return static_cast<std::size_t>(std::floor((val)));
             }},
            {"ceil", [=](std::size_t d_in, double val) {
                 val = std::max(0.0, std::min(d_in - 1.0, val));
                 return static_cast<std::size_t>(std::ceil((val)));
             }}};

        if(not contains(nearest_ops, near_mode))
        {
            MIGRAPHX_THROW("RESIZE: nearest_mode " + near_mode + " not supported!");
        }

        return nearest_ops.at(near_mode);
    }

    // Selects one of several rules for converting a coordinate by a scaling factor.
    // These rules differ in how they account for subpixel distances and end
    // values.  They apply to all modes.
    //
    // Returns a lambda that returns double.
    static auto& get_original_idx_op(const std::string& s_mode)
    {
        using original_idx_op =
            std::function<double(std::size_t, std::size_t, std::size_t, double)>;
        static std::unordered_map<std::string, original_idx_op> const idx_ops = {
            {"half_pixel",
             [=](std::size_t, std::size_t, std::size_t idx, double scale) {
                 return (idx + 0.5) / scale - 0.5;
             }},
            {"pytorch_half_pixel",
             [=](std::size_t, std::size_t l_out, std::size_t idx, double scale) {
                 return l_out > 1 ? (idx + 0.5) / scale - 0.5 : 0.0;
             }},
            {"align_corners",
             [=](std::size_t l_in, std::size_t l_out, std::size_t idx, double) {
                 return (l_out == 1) ? 0.0 : (1.0 * idx * (l_in - 1.0) / (l_out - 1.0));
             }},
            {"asymmetric",
             [=](std::size_t, std::size_t, std::size_t idx, double scale) { return idx / scale; }},
            {"tf_half_pixel_for_nn", [=](std::size_t, std::size_t, std::size_t idx, double scale) {
                 return (idx + 0.5) / scale;
             }}};

        if(not contains(idx_ops, s_mode))
        {
            MIGRAPHX_THROW("RESIZE: coordinate_transformation_mode " + s_mode + " not supported!");
        }

        return idx_ops.at(s_mode);
    }

    std::vector<float> scales;
    std::vector<size_t> sizes;
    // what integer rounding rule to use with Nearest mode.
    std::string nearest_mode{"floor"};
    // Resizing modes: "nearest", "linear", "cubic"
    std::string mode{"nearest"};
    // What floating-point conversion rule to use (any resizing mode)
    std::string coordinate_transformation_mode;
    // Cubic interpolation coefficient (typically -0.5 or -0.75)
    float cubic_coeff_a{-0.75f};

    std::string name() const { return "resize"; }

    private:
    // Helper struct to hold interpolation parameters for one dimension
    struct interp_params
    {
        std::size_t i0; // lower index
        std::size_t i1; // upper index
        double weight;  // interpolation weight (0.0 to 1.0)
    };

    // Cubic interpolation kernel function (Keys bicubic)
    static double cubic_kernel(double s, double a)
    {
        double abs_s  = std::abs(s);
        double abs_s2 = abs_s * abs_s;
        double abs_s3 = abs_s2 * abs_s;
        if(abs_s < 1.0)
            return (a + 2.0) * abs_s3 - (a + 3.0) * abs_s2 + 1.0;
        if(abs_s < 2.0)
            return a * abs_s3 - 5.0 * a * abs_s2 + 8.0 * a * abs_s - 4.0 * a;
        return 0.0;
    }

    // Cubic interpolation parameters for one dimension (4 neighbors)
    struct cubic_params
    {
        std::array<std::size_t, 4> indices;
        std::array<double, 4> weights;
    };

    // Compute cubic interpolation parameters for a single dimension
    template <class IdxOp>
    static cubic_params compute_cubic_params_1d(std::size_t in_len,
                                                std::size_t out_len,
                                                std::size_t out_idx,
                                                float scale,
                                                double cubic_a,
                                                const IdxOp& idx_op)
    {
        cubic_params result{};

        if(in_len == 0)
        {
            result.indices = {0, 0, 0, 0};
            result.weights = {0.0, 0.0, 0.0, 0.0};
            return result;
        }

        double coord = idx_op(in_len, out_len, out_idx, scale);
        auto base    = std::floor(coord);

        for(std::ptrdiff_t i = 0; i < 4; ++i)
        {
            std::ptrdiff_t pos = base - 1 + i;
            double t           = coord - pos;
            result.weights[i]  = cubic_kernel(t, cubic_a);
            // Clamp to valid range
            result.indices[i] =
                std::max(std::ptrdiff_t{0}, std::min(pos, static_cast<std::ptrdiff_t>(in_len - 1)));
        }

        return result;
    }

    // Compute interpolation parameters for a single dimension
    template <class IdxOp>
    static interp_params compute_interp_params_1d(std::size_t in_len,
                                                  std::size_t out_len,
                                                  std::size_t out_idx,
                                                  float scale,
                                                  const IdxOp& idx_op)
    {
        // Handle degenerate dimension (length 1) to avoid NaNs
        if(in_len <= 1)
        {
            return {0, 0, 0.0};
        }

        // Compute the original floating-point coordinate
        double coord = idx_op(in_len, out_len, out_idx, scale);

        // Clamp to valid input range [0, in_len-1]
        double max_c = in_len > 0 ? static_cast<double>(in_len - 1) : 0.0;
        coord        = std::max(0.0, std::min(max_c, coord));

        std::size_t base = std::floor(coord);
        std::size_t next = std::min(base + 1, (in_len == 0 ? 0 : in_len - 1));
        double frac      = coord - static_cast<double>(base);

        return {base, next, frac};
    }

    // Compute input indices for nearest neighbor mode
    template <class NearestOp, class IdxOp>
    static std::vector<std::size_t>
    compute_nearest_indices(const std::vector<std::size_t>& in_lens,
                            const std::vector<std::size_t>& out_lens,
                            const std::vector<std::size_t>& out_idx_v,
                            const std::vector<float>& vec_scale,
                            const NearestOp& nearest_op,
                            const IdxOp& idx_op)
    {
        std::vector<std::size_t> in_idx(out_idx_v.size());
        for(std::size_t i = 0; i < out_idx_v.size(); ++i)
        {
            auto idx_val = idx_op(in_lens[i], out_lens[i], out_idx_v[i], vec_scale[i]);
            in_idx[i]    = nearest_op(in_lens[i], idx_val);
        }
        return in_idx;
    }

    // Perform N-D multilinear interpolation for a single output point
    template <class Data, class IdxOp>
    static double compute_linear_interp_point(const Data& data,
                                              const std::vector<std::size_t>& in_lens,
                                              const std::vector<std::size_t>& out_lens,
                                              const std::vector<std::size_t>& out_idx_v,
                                              const std::vector<float>& vec_scale,
                                              const IdxOp& idx_op)
    {
        const std::size_t ndim = out_idx_v.size();

        // Precompute interpolation parameters for each dimension
        std::vector<interp_params> params(ndim);
        for(std::size_t d = 0; d < ndim; d++)
        {
            params[d] = compute_interp_params_1d(
                in_lens[d], out_lens[d], out_idx_v[d], vec_scale[d], idx_op);
        }

        // Accumulate over 2^ndim corners
        double acc                = 0.0;
        const std::size_t corners = (ndim == 0) ? 1 : (1ULL << ndim);
        std::vector<std::size_t> in_idx(ndim);

        for(std::size_t mask = 0; mask < corners; ++mask)
        {
            double w = 1.0;
            for(std::size_t d = 0; d < ndim; ++d)
            {
                const bool use_high = ((mask >> d) & 1U) != 0U;
                w *= use_high ? params[d].weight : (1.0 - params[d].weight);
                in_idx[d] = use_high ? params[d].i1 : params[d].i0;
            }

            if(w == 0.0)
                continue;

            using in_value_t = typename Data::value_type;
            in_value_t v     = data(in_idx.begin(), in_idx.end());
            acc += w * static_cast<double>(v);
        }

        return acc;
    }

    // Perform N-D cubic interpolation for a single output point
    // Uses separable bicubic kernel with 4 neighbors per dimension
    template <class Data, class IdxOp>
    static double compute_cubic_interp_point(const Data& data,
                                             const std::vector<std::size_t>& in_lens,
                                             const std::vector<std::size_t>& out_lens,
                                             const std::vector<std::size_t>& out_idx_v,
                                             const std::vector<float>& vec_scale,
                                             double cubic_a,
                                             const IdxOp& idx_op)
    {
        const std::size_t ndim = out_idx_v.size();

        // Precompute cubic interpolation parameters for each dimension
        std::vector<cubic_params> params(ndim);
        for(std::size_t d = 0; d < ndim; d++)
        {
            params[d] = compute_cubic_params_1d(
                in_lens[d], out_lens[d], out_idx_v[d], vec_scale[d], cubic_a, idx_op);
        }

        // Accumulate over 4^ndim neighbors (4 per dimension for cubic)
        double acc = 0.0;
        shape combo_shape{shape::uint32_type, std::vector<std::size_t>(ndim, 4)};
        std::vector<std::size_t> in_idx(ndim);

        for(std::size_t combo = 0; combo < combo_shape.elements(); ++combo)
        {
            double w         = 1.0;
            auto combo_multi = combo_shape.multi(combo);
            for(std::size_t d = 0; d < ndim; ++d)
            {
                std::size_t neighbor_idx = combo_multi[d];
                w *= params[d].weights[neighbor_idx];
                in_idx[d] = params[d].indices[neighbor_idx];
            }

            if(std::abs(w) < 1e-10)
                continue;

            auto v = data(in_idx.begin(), in_idx.end());
            acc += w * v;
        }

        return acc;
    }

    public:
    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return pack(f(self.scales, "scales"),
                    f(self.sizes, "sizes"),
                    f(self.nearest_mode, "nearest_mode"),
                    f(self.mode, "mode"),
                    f(self.coordinate_transformation_mode, "coordinate_transformation_mode"),
                    f(self.cubic_coeff_a, "cubic_coeff_a"));
    }

    shape compute_shape(std::vector<shape> inputs) const
    {
        check_shapes{inputs, *this, true}.has(1, 2);

        // Allow nearest, linear, and cubic modes
        if(mode != "nearest" and mode != "linear" and mode != "cubic")
            MIGRAPHX_THROW("RESIZE: Only 'nearest', 'linear', and 'cubic' modes are supported");

        // Inputs are X, sizes or scale, ROI and axes not supported.
        if(inputs.size() == 1)
        {
            if(inputs.front().dynamic())
            {
                // Not supported at this point--needs different validity checking
                MIGRAPHX_THROW("RESIZE: Single dynamic input not supported");
            }
            const auto& input_s = inputs.front();
            // No size/scale input.  Size/scale must be an attribute and so output will be static.
            if((sizes.empty()) == (scales.empty()))
                MIGRAPHX_THROW(
                    "RESIZE: One and only one of sizes or scales attributes must be given");
            if(not sizes.empty())
            {
                if(sizes.size() != input_s.ndim())
                    MIGRAPHX_THROW("RESIZE: sizes attribute's size must match rank of input X");
                return input_s.with_lens(sizes);
            }
            else
            {
                if(scales.size() != input_s.ndim())
                    MIGRAPHX_THROW("RESIZE: scales attribute's size must match rank of input X");
                std::vector<size_t> lens;
                std::transform(scales.begin(),
                               scales.end(),
                               input_s.lens().begin(),
                               std::back_inserter(lens),
                               [](auto scale_i, size_t in_len) {
                                   return static_cast<size_t>(scale_i * in_len);
                               });
                return input_s.with_lens(lens);
            }
        }
        else
        {
            // 2 inputs: 2nd sets sizes/scales for output.
            if(inputs.back().ndim() != 1)
                MIGRAPHX_THROW("RESIZE: size/scale input must have rank 1");
            if(inputs.back().dynamic())
                MIGRAPHX_THROW("RESIZE: size/scale input must have static shape");

            if(inputs.front().ndim() != inputs.back().lens()[0])
                MIGRAPHX_THROW("RESIZE: size/scale input's size must match rank of input X");

            // The parser sets the scales attribute when the scales input is constant.
            bool has_scales = scales.size() == inputs.front().ndim() and
                              not shape::is_integral(inputs.back().type());

            // Constant scales and a static input give a static output, as with 1 input.
            if(has_scales and not inputs.front().dynamic())
            {
                std::vector<size_t> lens;
                std::transform(scales.begin(),
                               scales.end(),
                               inputs.front().lens().begin(),
                               std::back_inserter(lens),
                               [](auto scale_i, size_t in_len) {
                                   return static_cast<size_t>(scale_i * in_len);
                               });
                return {inputs.front().type(), lens};
            }

            // Note:  a shape with {0, max_val} ranges can't really be allocated.  For the reference
            // target, this doesn't matter because the real output shape is determined in the
            // compute() method.  For any other target, there must be a compiler pass that replaces
            // this operation with a fixed-size output at runtime.
            std::size_t max_val = std::numeric_limits<std::size_t>::max();
            auto input          = inputs.front().to_dynamic();
            std::vector<shape::dynamic_dimension> dyn_dims(input.ndim(), {0, max_val});

            auto is_integer = [](float s) { return s >= 1 and s == std::floor(s); };
            if(has_scales)
            {
                // Integer scales keep symbolic dimensions and optimals. A shape cannot mix symbolic
                // and range dimensions, so other scales use the range dimensions of to_dynamic().
                const auto& in_dds = std::all_of(scales.begin(), scales.end(), is_integer)
                                         ? inputs.front().dyn_dims()
                                         : input.dyn_dims();
                std::transform(
                    in_dds.begin(),
                    in_dds.end(),
                    scales.begin(),
                    dyn_dims.begin(),
                    [&](const auto& dd, float s) -> shape::dynamic_dimension {
                        if(is_integer(s))
                            return dd * static_cast<std::size_t>(s);
                        auto in = dd.get_interval();
                        std::set<std::size_t> opts;
                        auto in_opts = dd.get_optimals();
                        std::transform(in_opts.begin(),
                                       in_opts.end(),
                                       std::inserter(opts, opts.begin()),
                                       [&](auto o) { return static_cast<std::size_t>(o * s); });
                        return {static_cast<std::size_t>(in.min * s),
                                in.max == max_val ? max_val : static_cast<std::size_t>(in.max * s),
                                opts};
                    });
            }
            else if(not scales.empty())
            {
                for(std::size_t i = 0; i < scales.size(); i++)
                {
                    auto input_interval = input.dyn_dims()[i].get_interval();
                    std::size_t new_min = input_interval.min * scales[i];
                    std::size_t new_max =
                        input_interval.max == max_val
                            ? max_val
                            : static_cast<std::size_t>(input_interval.max * scales[i]);
                    dyn_dims[i] = shape::dynamic_dimension{new_min, new_max};
                }
            }
            return {input.type(), dyn_dims};
        }
    }

    argument compute(shape output_shape, std::vector<argument> args) const
    {
        auto in_lens = args[0].get_shape().lens();

        // Scales are either given, or calculated from output shape
        std::vector<float> vec_scale = this->scales;

        if(args.size() == 1)
        {
            // single input argument; sizes or scales is constant.
            // In practice, the input is never a dynamic shape.
            if(scales.empty())
            {
                std::transform(output_shape.lens().begin(),
                               output_shape.lens().end(),
                               in_lens.begin(),
                               std::back_inserter(vec_scale),
                               [](float out_len, size_t in_len) {
                                   return (in_len == 0 ? 1.0f : out_len / in_len);
                               });
            }
        }
        else
        {
            std::vector<size_t> out_lens(in_lens.size());
            // A scales attribute set with a scales input must have the same values as the input.
            vec_scale.clear();
            // 2 inputs; 2nd input is either sizes or scales.
            // First input may be dynamic.
            args[1].visit([&](auto input) {
                using type = typename decltype(input)::value_type;
                if constexpr(std::is_integral<type>{})
                {
                    // Copy the output size from args[1].
                    std::copy(input.begin(), input.end(), out_lens.begin());
                    // Deduce the scales for each axis
                    std::transform(input.begin(),
                                   input.end(),
                                   in_lens.begin(),
                                   std::back_inserter(vec_scale),
                                   [](float sz, size_t in_len) { return sz / in_len; });
                }
                else
                {
                    // read the scale from args[1]
                    std::copy(input.begin(), input.end(), std::back_inserter(vec_scale));
                    // compute the output dimensions from the given scales.  This computation
                    // always rounds down, unlike the internal computation in Nearest mode
                    // which has several options as given in nearest_mode.
                    std::transform(input.begin(),
                                   input.end(),
                                   in_lens.begin(),
                                   out_lens.begin(),
                                   [](auto scale_i, size_t in_len) -> std::size_t {
                                       return scale_i * in_len;
                                   });
                }
            });
            output_shape = {args[0].get_shape().type(), out_lens};
        }

        argument result{output_shape};

        auto idx_op = get_original_idx_op(coordinate_transformation_mode);

        if(mode == "nearest")
        {
            auto nearest_op = get_nearest_op(nearest_mode);
            // Populate each element in output by selecting "nearest" item in input.
            visit_all(result, args[0])([&](auto output, auto data) {
                par_for(output_shape.elements(), [&](auto out_idx) {
                    auto in_idx     = compute_nearest_indices(in_lens,
                                                          output_shape.lens(),
                                                          output_shape.multi(out_idx),
                                                          vec_scale,
                                                          nearest_op,
                                                          idx_op);
                    output[out_idx] = data(in_idx.begin(), in_idx.end());
                });
            });
        }
        else if(mode == "linear")
        {
            // N-D multilinear interpolation
            visit_all(result, args[0])([&](auto output, auto data) {
                par_for(output_shape.elements(), [&](auto out_idx) {
                    double acc = compute_linear_interp_point(data,
                                                             in_lens,
                                                             output_shape.lens(),
                                                             output_shape.multi(out_idx),
                                                             vec_scale,
                                                             idx_op);

                    output[out_idx] = acc;
                });
            });
        }
        else if(mode == "cubic")
        {
            // N-D cubic interpolation
            visit_all(result, args[0])([&](auto output, auto data) {
                par_for(output_shape.elements(), [&](auto out_idx) {
                    double acc = compute_cubic_interp_point(data,
                                                            in_lens,
                                                            output_shape.lens(),
                                                            output_shape.multi(out_idx),
                                                            vec_scale,
                                                            cubic_coeff_a,
                                                            idx_op);

                    output[out_idx] = acc;
                });
            });
        }
        else
        {
            MIGRAPHX_THROW("RESIZE: Unsupported mode in compute()");
        }

        return result;
    }
};

} // namespace op
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
