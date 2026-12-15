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
#include <migraphx/instruction.hpp>
#include <migraphx/algorithm.hpp>
#include <migraphx/builtin.hpp>
#include <migraphx/erase.hpp>
#include <migraphx/functional.hpp>
#include <migraphx/module.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/output_iterator.hpp>
#include <migraphx/iterator.hpp>
#include <migraphx/logger.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/scope_guard.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/pmr/unordered_map.hpp>
#include <array>
#include <bitset>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <string>
#include <type_traits>
#include <unordered_map>

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

template <class T>
static auto equal_to(const T& x)
{
    return [&](const T& y) { return std::equal_to<T>{}(x, y); };
}

instruction::instruction(operation o, shape r, std::vector<instruction_ref> args)
    : op(std::move(o)), result(std::move(r)), arguments(std::move(args))
{
}

instruction::instruction(operation o,
                         shape r,
                         std::vector<instruction_ref> args,
                         std::vector<module_ref> modules)
    : op(std::move(o)),
      result(std::move(r)),
      arguments(std::move(args)),
      module_args(std::move(modules))
{
}

instruction::instruction(literal l)
    : op(builtin::literal{}), result(l.get_shape()), lit(std::move(l))
{
}

struct replace_shape_order
{
    instruction_ref start;

    std::size_t location(instruction_ref x) const { return std::distance(start, x); }

    bool operator()(instruction_ref x, instruction_ref y) const
    {
        return location(x) > location(y);
    }
};

void instruction::replace(const shape& r)
{
    if(r != result)
    {
        result = r;
        if(output.empty())
        {
            return;
        }
        auto start = std::find_if(output.front()->inputs().begin(),
                                  output.front()->inputs().end(),
                                  [&](instruction_ref x) { return this == as_address(x); });
        assert(as_address(*start) == this);
        std::priority_queue<instruction_ref, std::vector<instruction_ref>, replace_shape_order> q(
            output.begin(), output.end(), replace_shape_order{*start});
        while(not q.empty())
        {
            instruction_ref ins = q.top();
            q.pop();
            assert(ins->name() == "@return" or ins->name().front() != '@');
            auto guard  = on_scope_fail([&]() noexcept { log_debug_symbols_on_exception(*ins); });
            shape new_r = compute_shape(ins->op, ins->arguments, ins->module_args);
            if(new_r != ins->result)
            {
                ins->result = new_r;
                std::copy(ins->output.begin(), ins->output.end(), migraphx::push_inserter(q));
            }
        }
    }
}

void instruction::replace(operation o)
{
    normalized = false;
    op         = std::move(o);
    recompute_shape();
}

void instruction::recompute_shape()
{
    auto guard = on_scope_fail([&]() noexcept { log_debug_symbols_on_exception(*this); });
    replace(compute_shape(op, arguments, module_args));
}

void instruction::clear_arguments()
{
    for(auto&& arg : arguments)
    {
        arg->remove_output(*this);
    }
    arguments.clear();
    module_args.clear();
}

bool operator==(const instruction& i, instruction_ref ref)
{
    return std::addressof(i) == std::addressof(*ref);
}

bool instruction::valid(instruction_ref start, bool check_order) const
{
    return valid() and std::all_of(arguments.begin(), arguments.end(), [&](instruction_ref i) {
               auto self = std::find(i->outputs().begin(), i->outputs().end(), *this);
               bool ret  = self != i->outputs().end();
               if(check_order)
               {
                   // check arguments for this instruction before this instruction
                   ret = ret and (std::distance(start, i) < std::distance(start, *self));
               }
               return ret;
           });
}

bool instruction::valid() const
{
    shape computed;
    if(op.name() == "@literal")
    {
        computed = lit.get_shape();
    }
    else if(op.name() == "@param")
    {
        computed = result;
    }
    else
    {
        try
        {
            computed = compute_shape(op, arguments, module_args);
        }
        catch(migraphx::exception&)
        {
            return false;
        }
    }

    return (result == computed) and
           std::all_of(output.begin(), output.end(), [&](instruction_ref i) {
               return std::find(i->inputs().begin(), i->inputs().end(), *this) != i->inputs().end();
           });
}

const shape& instruction::get_shape() const { return result; }

const literal& instruction::get_literal() const
{
    assert(op.name() == "@literal");
    return lit;
}

const operation& instruction::get_operator() const { return op; }

std::string instruction::name() const { return op.name(); }

const std::vector<instruction_ref>& instruction::inputs() const { return arguments; }

const std::vector<module_ref>& instruction::module_inputs() const { return module_args; }

const std::vector<instruction_ref>& instruction::outputs() const { return output; }

const std::set<std::string>& instruction::get_debug_symbols() const { return debug_symbols; }

void instruction::add_debug_symbols(const std::set<std::string>& symbols)
{
    debug_symbols.insert(symbols.begin(), symbols.end());
}

void instruction::remove_debug_symbols() { debug_symbols.clear(); }

bool operator==(const instruction& x, const instruction& y)
{
    if(not std::equal(x.arguments.begin(),
                      x.arguments.end(),
                      y.arguments.begin(),
                      y.arguments.end(),
                      std::equal_to<instruction_ref>{}))
        return false;
    if(std::tie(x.result, x.op, x.module_args) != std::tie(y.result, y.op, y.module_args))
        return false;
    if(x.name() == "@literal")
        return x.lit == y.lit;
    return true;
}

bool operator!=(const instruction& x, const instruction& y) { return not(x == y); }

bool operator==(instruction_ref ref, const instruction& i) { return i == ref; }

bool operator!=(const instruction& i, instruction_ref ref) { return not(i == ref); }

bool operator!=(instruction_ref ref, const instruction& i) { return not(i == ref); }

void instruction::add_output(instruction_ref ins)
{
    if(std::find_if(output.begin(), output.end(), equal_to(ins)) == output.end())
        output.push_back(ins);
}

void instruction::backreference(instruction_ref ref)
{
    for(auto&& arg : ref->inputs())
        arg->add_output(ref);
}

void instruction::replace_argument(instruction_ref ins,
                                   instruction_ref old,
                                   instruction_ref new_ins)
{
    ins->replace_argument(old, new_ins);
    backreference(ins);
    ins->recompute_shape();
}

void instruction::replace_mod_argument(instruction_ref ins, module_ref old, module_ref new_mod)
{
    ins->replace_mod_argument(old, new_mod);
    backreference(ins);
    ins->recompute_shape();
}

void instruction::replace(instruction_ref ins,
                          operation o,
                          const shape& r,
                          std::vector<instruction_ref> args)
{
    ins->replace(std::move(o), r, std::move(args));
    backreference(ins);
}

void instruction::replace(instruction_ref ins,
                          operation o,
                          const shape& r,
                          std::vector<instruction_ref> args,
                          std::vector<module_ref> module_args)
{
    ins->replace(std::move(o), r, std::move(args), std::move(module_args));
    backreference(ins);
}

void instruction::replace(operation o, const shape& r, std::vector<instruction_ref> args)
{
    lit        = literal{};
    normalized = false;
    op         = std::move(o);
    replace(r);
    replace(std::move(args));
}

void instruction::replace(operation o,
                          const shape& r,
                          std::vector<instruction_ref> args,
                          std::vector<module_ref> mdl_args)
{
    lit = literal{};
    op  = std::move(o);
    replace(r);
    replace(std::move(args), std::move(mdl_args));
}

void instruction::replace_refs(
    instruction_ref ins,
    const std::unordered_map<instruction_ref, instruction_ref>& map_insts,
    const std::unordered_map<module_ref, module_ref>& map_mods)
{
    const auto& args = ins->inputs();
    for(const auto& arg : args)
    {
        if(contains(map_insts, arg))
        {
            instruction::replace_argument(ins, arg, map_insts.at(arg));
        }
    }

    const auto& module_args = ins->module_inputs();
    if(module_args.empty())
        return;

    for(const auto& mod : module_args)
    {
        if(contains(map_mods, mod))
        {
            instruction::replace_mod_argument(ins, mod, map_mods.at(mod));
        }
    }
}

void instruction::replace(std::vector<instruction_ref> args)
{
    clear_arguments();
    arguments = std::move(args);
}

void instruction::replace(std::vector<instruction_ref> args, std::vector<module_ref> mdl_args)
{
    clear_arguments();
    arguments   = std::move(args);
    module_args = std::move(mdl_args);
}

void instruction::replace_argument(instruction_ref old, instruction_ref new_ins)
{
    assert(std::any_of(arguments.begin(), arguments.end(), equal_to(old)));
    std::replace_if(arguments.begin(), arguments.end(), equal_to(old), new_ins);
    old->remove_output(*this);
}

void instruction::replace_mod_argument(module_ref old, module_ref new_mod)
{
    assert(std::any_of(module_args.begin(), module_args.end(), [&](auto i) { return i == old; }));
    std::replace(module_args.begin(), module_args.end(), old, new_mod);
}

bool instruction::is_undefined() const
{
    if(op.name() == "undefined" or
       (op.name() == "@literal" and this->get_literal().get_shape().elements() == 0))
    {
        return true;
    }
    else if(this->inputs().empty())
    {
        return false;
    }
    else
    {
        return std::all_of(this->inputs().begin(), this->inputs().end(), [](auto arg) {
            return all_of(instruction::get_output_alias(arg),
                          [](auto alias) { return alias->is_undefined(); });
        });
    }
}

bool instruction::can_eval() const
{
    if(op.name() == "@literal")
        return true;
    if(not is_context_free(op))
        return false;
    // Finalize-dependent ops cannot be evaluated during pre-finalization constant folding.
    if(has_finalize(op))
        return false;
#if MIGRAPHX_HAS_PMR
    std::array<char, 1024> storage;
    std::pmr::monotonic_buffer_resource resource{storage.data(), storage.size()};
    pmr::unordered_map<const instruction*, bool> cache(&resource);
#else
    pmr::unordered_map<const instruction*, bool> cache;
#endif
    return fix<bool>([&](auto self, const instruction& ins) -> bool {
        auto it = cache.find(&ins);
        if(it != cache.end())
            return it->second;
        bool evaluable = false;
        if(ins.name() == "@literal")
            evaluable = true;
        else if(is_context_free(ins.get_operator()) and not has_finalize(ins.get_operator()))
            evaluable = std::all_of(
                ins.inputs().begin(), ins.inputs().end(), [&](auto arg) { return self(*arg); });
        cache.emplace(&ins, evaluable);
        return evaluable;
    })(*this);
}

argument instruction::eval(bool check_eval) const
{
    if(op.name() == "@literal")
        return this->get_literal().get_argument();
    if(not is_context_free(op))
        return {};
    if(check_eval and not this->can_eval())
        return {};
#if MIGRAPHX_HAS_PMR
    std::array<char, 1024> storage;
    std::pmr::monotonic_buffer_resource resource{storage.data(), storage.size()};
    pmr::unordered_map<const instruction*, argument> cache(&resource);
#else
    pmr::unordered_map<const instruction*, argument> cache;
#endif
    return fix<argument>([&](auto self, const instruction& ins) -> argument {
        if(ins.name() == "@literal")
            return ins.get_literal().get_argument();
        if(not is_context_free(ins.get_operator()))
            return {};
        auto it = cache.find(&ins);
        if(it != cache.end())
            return it->second;
        std::vector<argument> args;
        std::transform(ins.inputs().begin(),
                       ins.inputs().end(),
                       std::back_inserter(args),
                       [&](auto arg) { return self(*arg); });
        auto value = ins.normalized_operator().compute(ins.get_shape(), args);
        cache.emplace(&ins, value);
        return value;
    })(*this);
}

static sym_argument lift_sym_argument(const argument& value)
{
    if(value.empty() or value.get_shape().type() == shape::tuple_type or
       not value.get_shape().computable())
        return {};

    sym_argument result;
    value.visit([&](auto input) {
        result      = sym_argument{value.get_shape()};
        auto output = result.get();
        transform(input, output.begin(), [](auto x) {
            if constexpr(std::is_arithmetic<decltype(x)>{})
                return sym::lit(x);
            else
                return sym::lit(static_cast<double>(x));
        });
    });
    if(result.empty())
        return {};
    return result;
}

// Symbolic analog of eval(). Computes each element as an expression over the shape's symbols, so
// values depending on a symbolic dimension remain computable. Returns empty unless every element
// resolves. An instruction that cannot be computed symbolically takes its value from `fallback`,
// which is called with this evaluation, the instruction and the values of its inputs.
template <class F>
static sym_argument sym_eval_impl(const instruction& start, F fallback)
{
#if MIGRAPHX_HAS_PMR
    std::array<char, 1024> storage;
    std::pmr::monotonic_buffer_resource resource{storage.data(), storage.size()};
    pmr::unordered_map<const instruction*, sym_argument> cache(&resource);
#else
    pmr::unordered_map<const instruction*, sym_argument> cache;
#endif
    return fix<sym_argument>([&](auto self, const instruction& ins) -> sym_argument {
        auto found = cache.find(&ins);
        if(found != cache.end())
            return found->second;

        sym_argument result;
        const auto& output_shape = ins.get_shape();
        if(output_shape.type() != shape::tuple_type and output_shape.computable() and
           not output_shape.dynamic())
        {
            if(ins.can_eval())
            {
                result = lift_sym_argument(ins.eval(false));
            }
            else
            {
                std::vector<sym_argument> args;
                transform(ins.inputs(), std::back_inserter(args), [&](auto input) {
                    auto input_value = self(*input);
                    return input_value.empty() ? sym_argument{{}, input->get_shape()}
                                               : std::move(input_value);
                });
                result = ins.normalized_operator().symbolic_compute(output_shape, args);
                if(not result.valid())
                    result = fallback(self, ins, args);
            }
            if(not result.empty() and (result.get_shape() != output_shape or not result.valid()))
                result = {};
        }
        cache.emplace(&ins, result);
        return result;
    })(start);
}

sym_argument instruction::sym_eval() const { return sym_eval_impl(*this, always(sym_argument{})); }

namespace {
// Gives each value only known at run time a new bounded symbol. Nothing binds these
// symbols at run time, so only the interval of a result may be used.
struct bounded_unknowns
{
    std::size_t count = 0;
    // The cached results of element()
    std::unordered_map<const instruction*, sym_argument> elements;

    // The smallest interval that holds both x and y
    static sym::interval merge_bounds(const sym::interval& x, const sym::interval& y)
    {
        return {sym::scalar_min(x.min, y.min), sym::scalar_max(x.max, y.max)};
    }

    // The smallest interval that holds every element of x
    static sym::interval merge_bounds(const sym_argument& x)
    {
        assert(x.valid() and x.get_shape().elements() > 0);
        const auto values = x.get();
        return transform_accumulate(
            std::next(values.begin()),
            values.end(),
            values.front().eval_interval_default(),
            MIGRAPHX_LIFT(merge_bounds),
            [](const auto& value) { return value.eval_interval_default(); });
    }

    // Whether type t holds every whole number of an interval exactly
    static bool holds_whole_numbers(shape::type_t t, const sym::interval& i)
    {
        bool result = false;
        shape::visit(t, [&](auto as) {
            using type = decltype(as());
            sym::interval limits;
            if constexpr(std::is_floating_point<type>{})
            {
                const double limit = std::ldexp(1.0, std::numeric_limits<type>::digits);
                limits             = {-limit, limit};
            }
            else if constexpr(std::is_integral<type>{})
            {
                limits = {as.min(), as.max()};
            }
            else
            {
                return;
            }
            result = limits.contains(i.min) and limits.contains(i.max);
        });
        return result;
    }

    // The bound with any fraction removed by `round`
    template <class F>
    static sym::scalar whole_bound(const sym::scalar& bound, F round)
    {
        return sym::scalar_invoke(
            [&](auto x) -> sym::scalar {
                if constexpr(std::is_integral<decltype(x)>{})
                    return x;
                else
                    return round(x);
            },
            bound);
    }

    // A symbol is a whole number, so a bound with a fraction is rounded outwards. A bound
    // that is not a number gives no symbol.
    sym::expr unknown(const sym::interval& i)
    {
        const sym::interval bounds{whole_bound(i.min, MIGRAPHX_LIFT(std::floor)),
                                   whole_bound(i.max, MIGRAPHX_LIFT(std::ceil))};
        if(not bounds.valid())
            return {};
        return sym::var("sym_eval_unknown_" + std::to_string(count++), bounds);
    }

    template <class F>
    sym_argument make(const shape& s, F f)
    {
        sym_argument result{s};
        transform(range(s.elements()), result.get().begin(), f);
        return result;
    }

    // A value where each element is within the bounds of the elements of x
    sym_argument make_bounded_by(const shape& s, const sym_argument& x)
    {
        if(x.empty() or x.get_shape().elements() == 0)
            return {};
        const auto bounds = merge_bounds(x);
        return make(s, [&](auto) { return unknown(bounds); });
    }

    // Whether the instruction only gives 0 or 1
    static bool is_boolean_valued(const instruction& ins)
    {
        return contains(
                   {"equal", "less", "greater", "not", "logical_and", "logical_or", "logical_xor"},
                   ins.name()) or
               (ins.name() == "convert" and ins.get_shape().type() == shape::bool_type);
    }

    // Whether each element of the instruction is an element of its first input
    static bool selects_elements(const instruction& ins)
    {
        return contains({"identity",
                         "contiguous",
                         "squeeze",
                         "unsqueeze",
                         "reshape",
                         "reshape_lazy",
                         "flatten",
                         "transpose",
                         "slice",
                         "broadcast",
                         "multibroadcast",
                         "gather"},
                        ins.name());
    }

    // The value of a pointwise instruction that its operator does not compute, as shape s
    sym_argument
    pointwise(const instruction& ins, const shape& s, const std::vector<sym_argument>& args)
    {
        auto name = ins.name();
        if(is_boolean_valued(ins))
            return make(s, [&](auto) { return unknown({0, 1}); });
        // Either branch can be selected
        if(name == "where" and not args[1].empty() and not args[2].empty())
        {
            const auto x = args[1].get();
            const auto y = args[2].get();
            return make(s, [&](auto i) {
                return unknown(
                    merge_bounds(x[i].eval_interval_default(), y[i].eval_interval_default()));
            });
        }
        // Keeps the bounds when both types hold every whole number in them
        if(name == "convert" and not args.front().empty())
        {
            const auto x    = args.front().get();
            const auto from = args.front().get_shape().type();
            return make(s, [&](auto i) {
                const auto bounds = x[i].eval_interval_default();
                if(not holds_whole_numbers(from, bounds) or
                   not holds_whole_numbers(s.type(), bounds))
                    return sym::expr{};
                return unknown(bounds);
            });
        }
        return {};
    }

    // One element of an instruction, which stands for any of its elements, so that an instruction
    // with a dynamic shape has a value. It is empty when the element cannot be resolved. An
    // instruction with a static shape takes its value from eval.
    template <class Eval>
    sym_argument element(Eval eval, const instruction& start)
    {
        return fix<sym_argument>([&](auto self, const instruction& ins) -> sym_argument {
            auto found = elements.find(&ins);
            if(found != elements.end())
                return found->second;

            const shape s{ins.get_shape().type()};
            const auto& inputs = ins.inputs();
            sym_argument result;
            if(not ins.get_shape().dynamic())
            {
                result = make_bounded_by(s, eval(ins));
            }
            else if(is_boolean_valued(ins))
            {
                // Needs no inputs
                result = pointwise(ins, s, {});
            }
            else if(ins.get_operator().attributes().get("pointwise", false))
            {
                std::vector<sym_argument> args;
                transform(
                    inputs, std::back_inserter(args), [&](auto input) { return self(*input); });
                result = ins.normalized_operator().symbolic_compute(s, args);
                if(not result.valid())
                    result = pointwise(ins, s, args);
            }
            else if(ins.name() == "reduce_sum" and inputs.size() == 1)
            {
                const auto x = self(*inputs.front());
                if(not x.empty())
                {
                    const auto& dims = inputs.front()->get_shape().dyn_dims();
                    assert(dims.size() == ins.get_shape().dyn_dims().size());
                    // The number of elements in a sum, from the dimensions that the sum reduces
                    const auto n =
                        std::inner_product(dims.begin(),
                                           dims.end(),
                                           ins.get_shape().dyn_dims().begin(),
                                           sym::interval{1, 1},
                                           std::multiplies<>{},
                                           [](const auto& input_dim, const auto& output_dim) {
                                               const auto i = input_dim.get_interval();
                                               return input_dim == output_dim
                                                          ? sym::interval{1, 1}
                                                          : sym::interval{i.min, i.max};
                                           });
                    result = make(s, [&](auto) {
                        return unknown(x.get().front().eval_interval_default() * n);
                    });
                }
            }
            else if(selects_elements(ins))
            {
                result = make_bounded_by(s, self(*inputs.front()));
            }
            if(not result.valid())
                result = {{}, s};
            elements.emplace(&ins, result);
            return result;
        })(start);
    }

    // Called for an instruction sym_eval cannot resolve, with that sym_eval and the values of the
    // inputs
    template <class Self>
    sym_argument
    operator()(Self self, const instruction& ins, const std::vector<sym_argument>& args)
    {
        const auto& s = ins.get_shape();
        if(selects_elements(ins))
        {
            const auto& input = *ins.inputs().front();
            // sym_eval has no value for a dynamic input
            return make_bounded_by(
                s, input.get_shape().dynamic() ? element(self, input) : args.front());
        }
        // One unknown for each sum, since a sum of many unknowns is slow to simplify
        if(ins.name() == "reduce_sum" and args.size() == 1 and not args.front().empty())
        {
            const auto x = args.front().get();
            // Maps each input element to its sum
            const auto sum_index =
                make_op("multibroadcast", {{"out_lens", x.get_shape().lens()}}).compute_shape({s});
            std::vector<sym::interval> sums(s.elements(), sym::interval{0, 0});
            for(auto i : range(x.size()))
                sums[sum_index.index(i)] += x[i].eval_interval_default();
            return make(s, [&](auto i) { return unknown(sums[i]); });
        }
        return pointwise(ins, s, args);
    }
};
} // namespace

// The range of the values sym_eval() would give, where a value only known at run time counts as
// any value in its range. Returns nullopt when the values cannot be resolved.
std::optional<sym::interval> instruction::sym_eval_bounds() const
{
    const auto values = sym_eval_impl(*this, bounded_unknowns{});
    if(values.empty() or values.get_shape().elements() == 0)
        return std::nullopt;
    return bounded_unknowns::merge_bounds(values);
}

void instruction::finalize(context& ctx)
{
    if(has_finalize(this->op))
        this->op.finalize(ctx, this->get_shape(), to_shapes(this->inputs()), this->module_inputs());
}

void instruction::print(std::ostream& os,
                        instruction_ref ins,
                        const std::unordered_map<instruction_ref, std::string>& names)
{
    os << names.at(ins) << " = ";

    os << ins->get_operator();

    if(ins->name() == "@literal")
    {
        if(ins->get_literal().get_shape().elements() > 10)
            os << "{ ... }";
        else
            os << "{" << ins->get_literal() << "}";
    }

    if(not ins->inputs().empty())
    {
        char delim = '(';
        for(auto&& arg : ins->inputs())
        {
            std::string arg_name = contains(names, arg) ? names.at(arg) : "?";
            os << delim << arg_name;
            delim = ',';
        }
        os << ")";
    }

    // print module inputs
    if(not ins->module_inputs().empty())
    {
        std::string delim = ", [";
        for(const const_module_ref& mod_arg : ins->module_inputs())
        {
            os << delim << mod_arg->name();
            delim = ", ";
        }
        os << "]";
    }

    // skip return instruction shape
    if(ins->name() != "@return")
        os << " -> " << ins->get_shape();

    // print tid
    if(ins->target_id != 0)
        os << ", target_id=" << ins->target_id;

    // print debug symbols if they exist
    if(not ins->debug_symbols.empty())
    {
        os << " # " << join_strings(ins->debug_symbols, ", ");
    }
}

static void debug_name(std::ostream& os, const instruction& ins)
{
    if(ins.name() == "@literal")
    {
        os << "@literal";
        if(ins.get_literal().get_shape().elements() > 10)
            os << "{ ... }";
        else
            os << "{" << ins.get_literal() << "}";
    }
    else
    {
        os << ins.get_operator();
    }
}

void instruction::debug_print() const
{
    debug_name(std::cout, *this);
    std::string delim = "(";
    for(auto arg : this->inputs())
    {
        std::cout << delim;
        debug_name(std::cout, *arg);
        delim = ", ";
    }
    if(not this->inputs().empty())
        std::cout << ")";
    std::cout << " -> " << this->get_shape();

    // print debug symbols if they exist
    if(not debug_symbols.empty())
    {
        std::cout << " # " << join_strings(debug_symbols, ", ");
    }
    std::cout << std::endl;
}

std::vector<instruction_ref> instruction::get_output_alias(instruction_ref ins, bool shallow)
{
    auto alias_indices = ins->get_operator().output_alias(to_shapes(ins->inputs()));
    if(alias_indices.empty())
        return {ins};
    std::vector<instruction_ref> result;
    for(auto i : alias_indices)
    {
        if(shallow)
        {
            result.push_back(ins->inputs().at(i));
        }
        else
        {
            auto nested = get_output_alias(ins->inputs().at(i));
            result.insert(result.end(), nested.begin(), nested.end());
        }
    }
    return result;
}

void instruction::set_normalized(bool value) { normalized = value; }

bool instruction::is_normalized() const { return normalized; }

bool instruction::need_normalization() const
{
    return this->get_operator().need_normalization() and not normalized;
}

operation instruction::normalized_operator() const
{
    operation o = this->get_operator();
    if(this->need_normalization())
    {
        auto s = this->inputs().front()->get_shape();
        if(not normalize_attributes(o, s))
            return this->get_operator();
    }
    return o;
}
std::size_t instruction::get_target_id() const { return target_id; }

void instruction::set_target_id(std::size_t tid) { this->target_id = tid; }

std::vector<shape> to_shapes(const std::vector<instruction_ref>& args)
{
    std::vector<shape> shapes(args.size());
    std::transform(
        args.begin(), args.end(), shapes.begin(), [](instruction_ref i) { return i->get_shape(); });
    return shapes;
}

shape compute_shape(const operation& op, const std::vector<instruction_ref>& args)
{
    return op.compute_shape(to_shapes(args));
}

shape compute_shape(const operation& op,
                    const std::vector<instruction_ref>& args,
                    const std::vector<module_ref>& mods)
{
    if(mods.empty())
    {
        return op.compute_shape(to_shapes(args));
    }
    else
    {
        return op.compute_shape(to_shapes(args), mods);
    }
}

std::vector<shape> try_compute_shape(const operation& op, const std::vector<shape>& inputs)
{
    shape new_shape;
    try
    {
        new_shape = op.compute_shape(inputs);
    }
    catch(...)
    {
        return {};
    }
    return {new_shape};
}

std::vector<instruction_ref> get_added_instructions(const std::vector<instruction_ref>& starts,
                                                    const std::vector<instruction_ref>& ends)
{
    std::vector<instruction_ref> added;
    std::unordered_set<instruction_ref> visited;
    fix([&](auto self, const auto& frontier) {
        for(auto ins : frontier)
        {
            if(contains(starts, ins))
                continue;
            if(not visited.insert(ins).second)
                continue;
            self(ins->inputs());
            added.push_back(ins);
        }
    })(ends);
    return added;
}

void log_debug_symbols_on_exception(const instruction& ins) noexcept
{
    try
    {
        const auto& symbols = ins.get_debug_symbols();
        if(symbols.empty())
            return;
        log::debug() << "Exception thrown for instruction '" << ins.name()
                     << "' with debug symbols: " << join_strings(symbols, ", ");
    }
    // cppcheck-suppress migraphx-EmptyCatchStatement
    catch(...) // logging must not replace the original exception
    {
    }
}

migraphx::instruction* as_address(const std::list<instruction>::iterator& ins) noexcept
{
    return iterator_address(ins);
}

const migraphx::instruction* as_address(const std::list<instruction>::const_iterator& ins) noexcept
{
    return iterator_address(ins);
}

template <class F>
static auto track_visits(instruction_ref start, instruction_ref end, F f)
{
    const std::size_t small = 16;
    std::size_t n           = std::distance(start, end);
    if(n < small)
    {
        // Stop condition is ins distance to end > N or
        // same instruction already visited.
        std::bitset<small> visited;
        auto stop = [&](auto ins) {
            auto i = std::distance(ins, end);
            if(i > n)
                return true;
            if(visited.test(i))
                return true;
            visited.set(i);
            return false;
        };
        return f(stop);
    }
    else
    {
        // Make a hashmap of instructions between start and end.
        // Stop condition is instruction not in the hashmap or
        // same instruction already visited.
        auto instructions     = range(start, std::next(end));
        auto instruction_refs = iterator_for(instructions);
        std::unordered_set<instruction_ref> in_range(instruction_refs.begin(),
                                                     instruction_refs.end());
        auto stop = [&](auto ins) { return in_range.erase(ins) == 0; };
        return f(stop);
    }
}

// DFS through inputs of `end` to find `start`.
// `start` must be positioned before `end`.
bool reaches(instruction_ref start, instruction_ref end)
{
    if(start == end)
        return true;
    std::unordered_set<instruction_ref> visited;
    return fix<bool>([&](auto self, auto ins) -> bool {
        if(ins == start)
            return true;
        // hit a previously visited instruction
        if(not visited.insert(ins).second)
            return false;
        return std::any_of(ins->inputs().begin(), ins->inputs().end(), self);
    })(end);
}

// `reaches` version that checks if instructions are in the module `m`
// Additional condition that stops if DFS instruction's distance to `end`
// is greater than the distance between `start` and `end`.
template <class P>
static bool reaches(instruction_ref start, instruction_ref end, const_module_ref m, P predicate)
{
    if(start == end)
        return true;
    if(not m->has_instruction(start) or not m->has_instruction(end))
        return false;
    assert(std::distance(m->begin(), start) < std::distance(m->begin(), end));
    return track_visits(start, end, [&](auto stop) {
        return fix<bool>([&](auto self, auto ins) -> bool {
            if(not m->has_instruction(ins))
                return false;
            if(ins == start or predicate(ins))
                return true;
            if(stop(ins))
                return false;
            return std::any_of(ins->inputs().begin(), ins->inputs().end(), self);
        })(end);
    });
}

bool reaches(instruction_ref start, instruction_ref end, const_module_ref m)
{
    return reaches(start, end, m, [](auto) { return false; });
}

bool is_interdependent(const std::vector<instruction_ref>& instructions,
                       const_module_ref m,
                       instruction_ref root)
{
    if(instructions.size() < 2)
        return true;
    const std::size_t small_size = 8;
    if(instructions.size() <= small_size)
    {
        std::array<std::size_t, small_size> loc;
        std::transform(instructions.begin(),
                       instructions.end(),
                       loc.begin(),
                       [&](instruction_ref ins) { return std::distance(root, ins); });
        auto start = instructions[std::distance(
            loc.begin(), std::min_element(loc.begin(), loc.begin() + instructions.size()))];
        return all_of(instructions, [&](instruction_ref ins) {
            if(ins == start)
                return true;
            return reaches(start, ins, m, [&](instruction_ref i) {
                return i != ins and contains(instructions, i);
            });
        });
    }
    std::unordered_map<instruction_ref, std::size_t> loc;
    loc.reserve(instructions.size());
    std::transform(
        instructions.begin(),
        instructions.end(),
        std::inserter(loc, loc.end()),
        [&](instruction_ref ins) { return std::make_pair(ins, std::distance(root, ins)); });
    auto min_it = std::min_element(
        loc.begin(), loc.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
    auto start = min_it->first;

    return all_of(instructions, [&](instruction_ref ins) {
        if(ins == start)
            return true;
        return reaches(
            start, ins, m, [&](instruction_ref i) { return i != ins and contains(loc, i); });
    });
}

// Return set of all instructions that are connected to both start and end nodes (inclusive)
std::unordered_set<instruction_ref>
find_instructions_between(instruction_ref start, instruction_ref end, const_module_ref m)
{
    assert(reaches(start, end, m));
    std::unordered_set<instruction_ref> result;
    std::unordered_set<instruction_ref> inss;

    fix<void>([&](auto self, auto ins) {
        if(not m->has_instruction(ins))
            return;
        if(ins->inputs().empty())
            return;
        if(not inss.insert(ins).second)
            return;
        if(ins == start)
            return;
        for(auto input : ins->inputs())
            self(input);
    })(end);

    fix<void>([&](auto self, auto ins) {
        if(ins == end)
            return;
        if(ins != start and not contains(inss, ins))
            return;
        if(not result.insert(ins).second)
            return;
        for(auto output : ins->outputs())
            self(output);
    })(start);
    result.insert(end);
    return result;
}

} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx
