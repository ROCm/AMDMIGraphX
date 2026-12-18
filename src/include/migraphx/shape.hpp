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
#ifndef MIGRAPHX_GUARD_MIGRAPHLIB_SHAPE_HPP
#define MIGRAPHX_GUARD_MIGRAPHLIB_SHAPE_HPP

#include <array>
#include <vector>
#include <cassert>
#include <ostream>
#include <numeric>
#include <memory>
#include <set>
#include <limits>

#include <migraphx/functional.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/half.hpp>
#include <migraphx/bf16.hpp>
#include <migraphx/float8.hpp>
#include <migraphx/float8_e8m0.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/sym.hpp>
#include <migraphx/config.hpp>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

struct value;
struct shape_impl;

struct MIGRAPHX_EXPORT shape
{

// Add new types here
// clang-format off
#define MIGRAPHX_SHAPE_VISIT_BASE_TYPES(m) \
    m(bool_type, bool) \
    m(half_type, half) \
    m(float_type, float) \
    m(double_type, double) \
    m(uint8_type, uint8_t) \
    m(int8_type, int8_t) \
    m(uint16_type, uint16_t) \
    m(int16_type, int16_t) \
    m(int32_type, int32_t) \
    m(int64_type, int64_t) \
    m(uint32_type, uint32_t) \
    m(uint64_type, uint64_t) \
    m(fp8e4m3fnuz_type, migraphx::fp8::fp8e4m3fnuz) \
    m(fp8e4m3fn_type, migraphx::fp8::fp8e4m3fn) \
    m(fp8e5m2_type, migraphx::fp8::fp8e5m2) \
    m(bf16_type, bf16) \
    m(fp8e5m2fnuz_type, migraphx::fp8::fp8e5m2fnuz)
#define MIGRAPHX_SHAPE_VISIT_TYPES(m) \
    m(bool_type, bool) \
    m(half_type, half) \
    m(float_type, float) \
    m(double_type, double) \
    m(uint8_type, uint8_t) \
    m(int8_type, int8_t) \
    m(uint16_type, uint16_t) \
    m(int16_type, int16_t) \
    m(int32_type, int32_t) \
    m(int64_type, int64_t) \
    m(uint32_type, uint32_t) \
    m(uint64_type, uint64_t) \
    m(fp8e4m3fnuz_type, migraphx::fp8::fp8e4m3fnuz) \
    m(fp8e4m3fn_type, migraphx::fp8::fp8e4m3fn) \
    m(fp8e5m2_type, migraphx::fp8::fp8e5m2) \
    m(bf16_type, bf16) \
    m(fp8e5m2fnuz_type, migraphx::fp8::fp8e5m2fnuz) \
    m(fp8e8m0fnu_type, migraphx::fp8::fp8e8m0fnu) // clang-format on

#define MIGRAPHX_SHAPE_GENERATE_ENUM_TYPES(x, t) x,
    enum type_t
    {
        MIGRAPHX_SHAPE_VISIT_BASE_TYPES(MIGRAPHX_SHAPE_GENERATE_ENUM_TYPES) tuple_type,
        fp4x2_type, // packed fp4 contained in uint8
        // Last, so that the values of the types above stay the same
        fp8e8m0fnu_type
    };
#undef MIGRAPHX_SHAPE_GENERATE_ENUM_TYPES

    template <class T, class = void>
    struct get_type;
#define MIGRAPHX_SHAPE_GENERATE_GET_TYPE(x, t)                \
    template <class T>                                        \
    struct get_type<t, T> : std::integral_constant<type_t, x> \
    {                                                         \
    };
    MIGRAPHX_SHAPE_VISIT_TYPES(MIGRAPHX_SHAPE_GENERATE_GET_TYPE)
#undef MIGRAPHX_SHAPE_GENERATE_GET_TYPE

    template <class T>
    struct get_type<const T> : get_type<T>
    {
    };

    // TODO: Deprecate the pure range-based form of dynamic_dimension in favor
    // of the symbolic form (sym_expr). The current design carries two parallel
    // notions of bounds -- dynamic_dimension::interval (std::size_t min/max,
    // here) and sym::interval (int64_t min/max, attached to each sym::var) --
    // which is a source of confusion. Once all shape-producing paths go through
    // symbolic expressions, `range`/`optimals` and this nested `interval` can
    // be removed and bounds will live solely on sym::var.
    struct MIGRAPHX_EXPORT dynamic_dimension
    {
        struct interval
        {
            std::size_t min = 0;
            std::size_t max = 0;
            template <class Self, class F>
            static auto reflect(Self& self, F f)
            {
                return pack(f(self.min, "min"), f(self.max, "max"));
            }
            friend bool operator==(const interval& a, const interval& b)
            {
                return a.min == b.min and a.max == b.max;
            }
            friend bool operator!=(const interval& a, const interval& b) { return not(a == b); }
        };

        std::optional<interval> range;
        std::optional<std::set<std::size_t>> optimals;
        sym::expr sym_expr;

        dynamic_dimension() = default;
        dynamic_dimension(std::size_t min_v, std::size_t max_v)
            : range{interval{min_v, max_v}}, optimals{std::set<std::size_t>{}}
        {
        }
        dynamic_dimension(std::size_t min_v, std::size_t max_v, std::set<std::size_t> opt)
            : range{interval{min_v, max_v}},
              optimals(min_v == max_v ? std::set<std::size_t>{} : std::move(opt))
        {
        }
        dynamic_dimension(sym::expr s) : sym_expr(std::move(s))
        {
            if(sym_expr.empty())
                MIGRAPHX_THROW(
                    "dynamic_dimension: cannot construct from an empty symbolic expression");
        }

        template <class Self, class F>
        static auto reflect(Self& self, F f)
        {
            return pack(
                f(self.range, "range"), f(self.optimals, "optimals"), f(self.sym_expr, "sym"));
        }

        interval get_interval() const
        {
            if(is_symbolic())
            {
                auto ival = sym_expr.eval_interval();
                assert(sym::to<int64_t>(ival.min) >= 0 and sym::to<int64_t>(ival.max) >= 0);
                return {sym::to<std::size_t>(ival.min), sym::to<std::size_t>(ival.max)};
            }
            return *range;
        }
        std::set<std::size_t> get_optimals() const
        {
            if(is_symbolic())
                return sym_expr.eval_optimals_uint();
            if(optimals.has_value())
                return *optimals;
            return {};
        }

        bool is_fixed() const;
        bool is_symbolic() const { return not sym_expr.empty(); }
        bool has_optimal() const;

        /**
         * Return a dynamic_dimension with the intersection of two range-based dynamic dimensions
         * if possible. Symbolic dimensions cannot be intersected.
         */
        std::optional<dynamic_dimension> intersection(const dynamic_dimension& other) const
        {
            if(this->is_symbolic() or other.is_symbolic())
                MIGRAPHX_THROW("dynamic_dimension: cannot intersect symbolic dimensions");
            auto this_interval  = this->get_interval();
            auto other_interval = other.get_interval();
            auto left           = std::max(this_interval.min, other_interval.min);
            auto right          = std::min(this_interval.max, other_interval.max);
            if(left <= right)
                return dynamic_dimension{left, right};
            return nullopt;
        }

        MIGRAPHX_EXPORT friend bool operator==(const dynamic_dimension& x,
                                               const dynamic_dimension& y);
        MIGRAPHX_EXPORT friend bool operator!=(const dynamic_dimension& x,
                                               const dynamic_dimension& y);
        MIGRAPHX_EXPORT friend std::ostream& operator<<(std::ostream& os,
                                                        const dynamic_dimension& x);

        // compare to fixed std::size_t dimension
        MIGRAPHX_EXPORT friend bool operator==(const dynamic_dimension& x, const std::size_t& y);
        MIGRAPHX_EXPORT friend bool operator==(const std::size_t& x, const dynamic_dimension& y);
        MIGRAPHX_EXPORT friend bool operator!=(const dynamic_dimension& x, const std::size_t& y);
        MIGRAPHX_EXPORT friend bool operator!=(const std::size_t& x, const dynamic_dimension& y);

        // clang-format off
// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define MIGRAPHX_SHAPE_DYN_DIM_DEFINE_OP(binary_op, assign_op)                                  \
        dynamic_dimension& operator assign_op(const dynamic_dimension& x);                      \
        dynamic_dimension& operator assign_op(const std::size_t& x);                            \
        MIGRAPHX_EXPORT friend dynamic_dimension operator binary_op(                            \
            const dynamic_dimension& x, const dynamic_dimension& y);                            \
        MIGRAPHX_EXPORT friend dynamic_dimension operator binary_op(                            \
            const dynamic_dimension& x, const std::size_t& y);                                  \
        MIGRAPHX_EXPORT friend dynamic_dimension operator binary_op(                            \
            const std::size_t& x, const dynamic_dimension& y);

        MIGRAPHX_SHAPE_DYN_DIM_DEFINE_OP(+, +=)
        MIGRAPHX_SHAPE_DYN_DIM_DEFINE_OP(-, -=)
        MIGRAPHX_SHAPE_DYN_DIM_DEFINE_OP(*, *=)
        MIGRAPHX_SHAPE_DYN_DIM_DEFINE_OP(/, /=)
#undef MIGRAPHX_SHAPE_DYN_DIM_DEFINE_OP
        // clang-format on
    };

    static std::string to_sizes_string(const std::vector<shape>& shapes);

    static const std::vector<type_t>& types();

    static std::string name(type_t t);
    static std::string cpp_type(type_t t);

    static bool is_integral(type_t t);
    static bool is_compatible(const shape& actual, const shape& expected);
    static bool is_compatible_type_and_lens(const shape& actual, const shape& expected);
    static bool is_compatible_lens(const shape& actual, const shape& expected);

    static bool is_unsigned(type_t t);
    static bool is_computable(type_t t);

    shape();
    shape(type_t t);
    shape(type_t t, std::vector<std::size_t> l);
    shape(type_t t, std::vector<std::size_t> l, std::vector<std::size_t> s);

    // Force all calls of the format `shape( type_t, { size_t compatibles } )` to map to
    // shape(type_t, std::vector<std::size_t> l)
    shape(type_t t, std::initializer_list<std::size_t> d);
    shape(type_t t, std::initializer_list<std::size_t> l, std::initializer_list<std::size_t> s);

    // A dynamic shape's dimensions must be either all symbolic or all range-based. Explicit
    // dynamic strides are supported only for symbolic dimensions.
    shape(type_t t, std::vector<dynamic_dimension> dims);
    shape(type_t t, std::vector<dynamic_dimension> dims, std::vector<sym::expr> dstrides);

    // Construct a dynamic shape from vectors of mins, maxes, and optimals.
    // optimals_list is a vector of optimals that corresponds to each min and max.
    shape(type_t t,
          std::vector<std::size_t> mins,
          std::vector<std::size_t> maxes,
          std::vector<std::set<std::size_t>> optimals_list);

    template <class Range>
    shape(type_t t, const Range& l) : shape(t, std::vector<std::size_t>(l.begin(), l.end()))
    {
    }

    template <class Range1, class Range2>
    shape(type_t t, const Range1& l, const Range2& s)
        : shape(t,
                std::vector<std::size_t>(l.begin(), l.end()),
                std::vector<std::size_t>(s.begin(), s.end()))
    {
    }

    explicit shape(const std::vector<shape>& subs);

    /**
     * Creates an output shape with dimensions `l` and strides computed to fulfill the given
     * permutation.
     *
     * `t` = shape type
     * `l` = output dimensions
     * `perm` = order dimensions from slowest dimension to fastest dimension
     *
     *  Example:
     *      `t` = float_type, `l` = [2, 3, 4], `perm` = [1, 2, 0]
     *      axis=1 to slowest dimension, axis=2 to second slowest, axis=0 to fastest
     *      returns shape{type = float, lens = [2, 3, 4], strides = [1, 8 ,2]}
     */
    static shape
    from_permutation(type_t t, const std::vector<std::size_t>& l, const std::vector<int64_t>& perm);
    static shape from_permutation(type_t t,
                                  const std::vector<dynamic_dimension>& dds,
                                  const std::vector<int64_t>& perm);

    type_t type() const;
    const std::vector<std::size_t>& lens() const;
    const std::vector<std::size_t>& strides() const;

    /*!
     * The number of dimensions in the shape, either static or dynamic.
     * Same as the number of indices required to get a data value.
     */
    std::size_t ndim() const;

    /*!
     * Return the number of elements in the tensor.
     */
    std::size_t elements() const;

    /*!
     * Return the number of elements as a symbolic expression. Works for any
     * shape kind: for static shapes returns a literal; for symbolic shapes
     * returns the product of the symbolic dimension expressions. Throws for
     * range-only dynamic shapes.
     */
    sym::expr sym_elements() const;

    /*!
     * Return each dimension as a symbolic expression. Works for any shape kind:
     * static dimensions become literals; symbolic dimensions return their
     * expression.
     */
    std::vector<sym::expr> sym_dims() const;

    /*!
     * Return the number of total bytes used for storage of the tensor data; includes subshapes.
     * For dynamic shape, returns the maximum number of bytes presuming a packed shape.
     */
    std::size_t bytes() const;

    /*!
     * Return the size of the type of the main shape.
     * Returns 0 if there are subshapes.
     */
    std::size_t type_size() const;

    const std::vector<dynamic_dimension>& dyn_dims() const;

    bool symbolic() const;
    const std::vector<sym::expr>& dyn_strides() const;
    bool has_fixed_strides() const;

    /*!
     * Minimum lengths for dynamic shape.
     * lens() for static shape.
     */
    std::vector<std::size_t> min_lens() const;

    /*!
     * Maximum lengths for dynamic shape.
     * lens() for static shape.
     */
    std::vector<std::size_t> max_lens() const;

    /*!
     * Optimum lengths for dynamic shape.
     * Empty for static shape.
     */
    std::vector<std::set<std::size_t>> opt_lens() const;

    /// Map multiple indices to space index
    std::size_t index(std::initializer_list<std::size_t> l) const;
    /// Map multiple indices to space index
    std::size_t index(const std::vector<std::size_t>& l) const;

    /// Map multiple indices from a range of iterator to a space index
    template <class Iterator>
    std::size_t index(Iterator start, Iterator last) const
    {
        if(this->dynamic())
        {
            MIGRAPHX_THROW("SHAPE: index() called on dynamic shape");
        }
        assert(std::distance(start, last) <= this->lens().size());
        assert(this->lens().size() == this->strides().size());
        return std::inner_product(start, last, this->strides().begin(), std::size_t{0}); // NOLINT
    }

    /// Map element index to space index
    std::size_t index(std::size_t i) const;

    /// Map element index to multi-dimensional index
    std::vector<std::size_t> multi(std::size_t idx) const;

    /// Map element index to multi-dimensional index and put them them into location provided by
    /// pointers
    void multi_copy(std::size_t idx, std::size_t* start, const std::size_t* end) const;

    /// Map element index to multi-dimensional index and return them as an
    /// array of size N. If the rank is smaller then N, the remaining
    /// dimensions will be set to 0. If the rank is larger than N, an
    /// exception will be thrown.
    template <std::size_t N>
    std::array<std::size_t, N> multi(std::size_t idx) const
    {
        std::array<std::size_t, N> result{};
        if(N < this->ndim())
            MIGRAPHX_THROW("SHAPE: multi() called with array size less than number of dimensions");
        this->multi_copy(idx, result.data(), result.data() + this->ndim());
        return result;
    }

    /// Check if a multi-dimensional index is within bounds for the shape.
    bool multi_within_bounds(std::vector<std::size_t> multi) const;

    /// Convert multi-dimensional index into a single element index
    template <class Iterator>
    std::size_t single(Iterator start, Iterator last) const
    {
        if(start == last)
            return 0;
        assert(std::distance(start, last) == this->lens().size());
        return *std::prev(last) +
               inner_product(
                   this->lens().begin() + 1,
                   this->lens().end(),
                   start,
                   std::size_t{0},
                   [](const auto& a, const auto& b) { return (a + b[0]) * b[1]; },
                   [](auto len, auto i) -> std::array<std::size_t, 2> { return {i, len}; });
    }

    /// Convert multi-dimensional index into a single element index
    std::size_t single(const std::vector<std::size_t>& idx) const;

    /// Returns true if the shape is packed (number of elements and buffer size the same) with
    /// no padding
    bool packed() const;

    /// Returns true if the shape has been transposed. That is the strides are not in descending
    /// order
    bool transposed() const;

    /// Returns true if the shape is broadcasting a dimension. That is, one of the strides are zero
    bool broadcasted() const;

    /// Returns true if the shape is in its standard format. That is, the shape is both packed and
    /// not transposed.
    bool standard() const;

    /// Returns true if all strides are equal to 0 (scalar tensor)
    bool scalar() const;

    /// Return true if the shape is dynamic
    bool dynamic() const;

    /// Return true if this shape or any of the sub_shapes are dynamic
    bool any_of_dynamic() const;

    /// If type is computable (can do math ops like add or divide) and has a visitor function
    bool computable() const;

    shape normalize_standard() const;

    shape as_standard() const;

    shape with_lens(type_t t, const std::vector<std::size_t>& l) const;
    shape with_lens(const std::vector<std::size_t>& l) const;
    shape with_lens(type_t t, const std::vector<dynamic_dimension>& dds) const;
    shape with_lens(const std::vector<dynamic_dimension>& dds) const;

    /**
     * Shape of an elementwise result over two broadcasted shapes with the same
     * dims: packed over the axes either input varies along and broadcast on the
     * rest, so it stays broadcasted rather than materializing a full layout.
     */
    static shape merge_broadcasts(const shape& x, const shape& y);

    shape with_type(type_t t) const;

    // convert the shape to an equivalent range-based dynamic shape: each static len becomes
    // dd{len, len} (strides are not carried); a symbolic shape is demoted by evaluating
    // each dim's interval/optimals (symbolic strides are dropped). Idempotent on a shape
    // that is already range-based dynamic.
    shape to_dynamic() const;

    // Align a list of shapes to a single representation. If any input contains a
    // range-based dynamic shape (at any nesting level), every shape is converted via
    // to_dynamic() (symbolic inputs are demoted). Otherwise every shape is converted
    // via to_symbolic() (static inputs are promoted to symbolic literals). Recurses
    // into tuple sub-shapes.
    static std::vector<shape> to_dynamic(const std::vector<shape>& shapes);

    // convert the shape to an equivalent symbolic dynamic shape: each static len becomes
    // dd{sym::lit(len)} and each static stride becomes sym::lit(stride). Idempotent on a
    // shape that is already symbolic. Throws on a range-based dynamic shape.
    shape to_symbolic() const;

    // convert the shape to a static one setting any non-fixed dynamic_dimensions to x
    shape to_static(std::size_t x) const;
    shape to_static(const std::unordered_map<sym::expr, std::size_t>& symbol_map = {}) const;

    // Build a symbolic dynamic_dimension by parsing an expression string. Variable constraints
    // and optimals can be carried inline by the expression; the optional symbols map binds
    // metadata to bare variable names for compatibility with existing callers.
    static dynamic_dimension make_symbolic_dynamic_dimension(
        const std::string& expression,
        const std::unordered_map<std::string, dynamic_dimension>& symbols = {});

    /// Build a symbolic shape from dimension and optional stride expression strings. Variable
    /// constraints and optimals are parsed from the expressions themselves. Without explicit
    /// symbolic strides the shape is packed standard.
    static shape make_symbolic_shape(type_t t,
                                     const std::vector<std::string>& dims,
                                     const std::vector<std::string>& strides = {});

    MIGRAPHX_EXPORT friend bool operator==(const shape& x, const shape& y);
    MIGRAPHX_EXPORT friend bool operator!=(const shape& x, const shape& y);
    MIGRAPHX_EXPORT friend std::ostream& operator<<(std::ostream& os, const shape& x);

    static bool same_lens(const shape& x, const shape& y);

    template <class T>
    struct as
    {
        using type = std::conditional_t<std::is_same<T, bool>{}, int8_t, T>;

        type max() const { return std::numeric_limits<type>::max(); }

        type min() const { return std::numeric_limits<type>::lowest(); }

        type nan() const { return std::numeric_limits<type>::quiet_NaN(); }

        type epsilon() const { return std::numeric_limits<type>::epsilon(); }

        template <class U>
        type operator()(U u) const
        {
            return type(u);
        }

        template <class U>
        type* operator()(U* u) const
        {
            return static_cast<type*>(u);
        }

        template <class U>
        const type* operator()(const U* u) const
        {
            return static_cast<type*>(u);
        }

        type operator()() const { return {}; }

        std::size_t size(std::size_t n = 1) const { return sizeof(type) * n; }

        bool is_integral() const { return std::is_integral<type>{}; }
        bool is_signed() const { return std::is_signed<type>{}; }
        bool is_unsigned() const { return std::is_unsigned<type>{}; }

        template <class U>
        type* from(U* buffer, std::size_t n = 0) const
        {
            return reinterpret_cast<type*>(buffer) + n;
        }

        template <class U>
        const type* from(const U* buffer, std::size_t n = 0) const
        {
            return reinterpret_cast<const type*>(buffer) + n;
        }

        type_t type_enum() const { return get_type<type>{}; }
    };

    template <class Visitor, class TupleVisitor>
    static void visit(type_t t, Visitor v, TupleVisitor tv)
    {
        switch(t)
        {
        case tuple_type: {
            tv();
            return;
        }
        case fp4x2_type: {
            MIGRAPHX_THROW("fp4x2_type cannot be visited.");
        }
#define MIGRAPHX_SHAPE_GENERATE_VISITOR_CASE(x, t) \
    case x: v(as<t>()); return;
            MIGRAPHX_SHAPE_VISIT_TYPES(MIGRAPHX_SHAPE_GENERATE_VISITOR_CASE)
#undef MIGRAPHX_SHAPE_GENERATE_VISITOR_CASE
        }
        MIGRAPHX_THROW("Unknown type");
    }

    template <class Visitor>
    static void visit(type_t t, Visitor v)
    {
        return visit(t, v, [] { MIGRAPHX_THROW("Tuple cannot be visited."); });
    }

    template <class... Visitors>
    void visit_type(Visitors... vs) const
    {
        visit(this->type(), vs...);
    }

    template <class Visitor>
    static void visit_types(Visitor v)
    {
#define MIGRAPHX_SHAPE_GENERATE_VISITOR_ALL(x, t) v(as<t>());
        MIGRAPHX_SHAPE_VISIT_TYPES(MIGRAPHX_SHAPE_GENERATE_VISITOR_ALL)
        v(as<uint8_t>());
#undef MIGRAPHX_SHAPE_GENERATE_VISITOR_ALL
    }

    std::string type_string() const;
    static type_t parse_type(const std::string& s);

    const std::vector<shape>& sub_shapes() const;

    std::size_t tuple_size() const;

    /*!
     * Returns the number of elements in the data buffer.
     * For a dynamic shape, returns the maximum number of elements of the data buffer and assumes it
     * is packed.
     * Will clip to the maximum of size_t if overflows for dynamic shapes.
     */
    std::size_t element_space() const;

    void debug_print() const;

    /// Whether a dim-like value has a single, known static integer value.
    static bool is_fixed_dim(std::size_t) { return true; }
    static bool is_fixed_dim(const dynamic_dimension& d) { return d.is_fixed(); }

    /// Extract the static integer value from a fixed dim-like value. Caller is
    /// responsible for ensuring `is_fixed_dim(x)` first.
    static std::size_t static_dim_value(std::size_t x) { return x; }
    static std::size_t static_dim_value(const dynamic_dimension& d)
    {
        if(not d.is_fixed())
            MIGRAPHX_THROW("shape::static_dim_value: dimension is not fixed");
        return d.get_interval().max;
    }

    /// Whether all dims of this shape have a single, known static integer value.
    /// True for static shapes, range-based shapes with all-fixed dims, symbolic
    /// shapes whose dims are all literals (or vars with collapsed bounds), and
    /// tuple shapes whose sub-shapes are all fixed.
    bool is_fixed() const;

    private:
    shape(std::shared_ptr<shape_impl> pimpl);
    std::shared_ptr<const shape_impl> impl;
};

/// Flatten subshapes to a single vector of non-tuple type of shapes
MIGRAPHX_EXPORT std::vector<shape> flatten_tuple_shapes(const std::vector<shape>& shapes);

MIGRAPHX_EXPORT void migraphx_to_value(value& v, const shape& s);
MIGRAPHX_EXPORT void migraphx_from_value(const value& v, shape& s);

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
