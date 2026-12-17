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
#ifndef MIGRAPHX_GUARD_RTGLIB_MATCHER_HPP
#define MIGRAPHX_GUARD_RTGLIB_MATCHER_HPP

#include <migraphx/float_equal.hpp>
#include <migraphx/functional.hpp>
#include <migraphx/ranges.hpp>
#include <migraphx/instruction.hpp>
#include <migraphx/module.hpp>
#include <migraphx/optional.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/stringutils.hpp>
#include <migraphx/type_name.hpp>
#include <migraphx/source_location.hpp>
#include <migraphx/config.hpp>
#include <migraphx/time.hpp>

#include <array>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifndef MIGRAPHX_USE_TYPE_ERASED_MATCHERS
#define MIGRAPHX_USE_TYPE_ERASED_MATCHERS 0
#endif

#ifndef MIGRAPHX_USE_TYPE_ERASED_OPAQUE_MATCHER
#if MIGRAPHX_USE_TYPE_ERASED_MATCHERS
#define MIGRAPHX_USE_TYPE_ERASED_OPAQUE_MATCHER 0
// Windows and gcc use an excessive amount of memory to compile deeply nested matcher types
#elif defined(_WIN32) || (defined(__GNUC__) && not defined(__clang__))
#define MIGRAPHX_USE_TYPE_ERASED_OPAQUE_MATCHER 1
#else
#define MIGRAPHX_USE_TYPE_ERASED_OPAQUE_MATCHER 0
#endif
#endif

namespace migraphx {
inline namespace MIGRAPHX_INLINE_NS {

namespace match {

struct supports_dynamic_shapes
{
};

struct matcher_context
{
    matcher_context(module& m) : mod(&m) {}
    std::unordered_map<std::string, instruction_ref> instructions;

    template <class M>
    bool matched(M m, instruction_ref ins)
    {
        return has_value(m.match(*this, ins));
    }

    template <class M>
    bool matched(M m, optional<instruction_ref> ins)
    {
        if(ins)
            return has_value(m.match(*this, *ins));
        return false;
    }

    template <class M, class I>
    auto lazy_match(M m, I ins)
    {
        return [=] { return this->matched(m, ins); };
    }

    bool has_instruction(instruction_ref ins) const
    {
        if(mod == nullptr)
            return true;
        return mod->has_instruction(ins);
    }
    bool has_instruction(optional<instruction_ref> ins) const
    {
        if(ins)
            return this->has_instruction(*ins);
        return false;
    }

    bool is_last(instruction_ref ins) const
    {
        assert(mod->begin() != mod->end());
        assert(this->has_instruction(ins));
        return ins == std::prev(mod->end());
    }

    void debug_print(instruction_ref ins) const { mod->debug_print(ins); }

    private:
    module* mod = nullptr;
};

/// Convert a predicate function into a matcher
template <class P>
struct predicate_matcher
{
    P p;

    optional<instruction_ref> match(const matcher_context&, instruction_ref ins) const
    {
        if(p(ins))
            return optional<instruction_ref>{ins};
        return nullopt;
    }
};

/// Convert a predicate function into a matcher
template <class P>
predicate_matcher<P> make_predicate_matcher(P p)
{
    return {std::move(p)};
}

/// Convert a function into a matcher
template <class F>
struct function_matcher
{
    F f;

    auto match(matcher_context& ctx, instruction_ref ins) const { return f(ctx, ins); }
};

/// Convert a function into a matcher
template <class F>
function_matcher<F> make_function_matcher(F f)
{
    return {std::move(f)};
}

/// Converts a matcher to bind the instruction to name
template <class M>
auto bind_match(M m, std::string name)
{
    return make_function_matcher(
        [=, m_name = std::move(name)](matcher_context& ctx,
                                      instruction_ref ins) -> optional<instruction_ref> {
            auto result = m.match(ctx, ins);
            if(result)
            {
                if(not ctx.has_instruction(ins))
                    return nullopt;
                ctx.instructions[m_name] = ins;
            }
            return result;
        });
}

/// Convert a matcher to a bindable matcher
template <class M>
struct bindable_matcher
{
    M m;

    auto bind(std::string name) const { return bind_match(m, std::move(name)); }

    auto match(matcher_context& ctx, instruction_ref ins) const { return m.match(ctx, ins); }
};

/// Create a bindable matcher
template <class M>
bindable_matcher<M> make_bindable_matcher(M m)
{
    return {m};
}

/// Create a bindable matcher from a function
template <class F>
bindable_matcher<function_matcher<F>> make_bf_matcher(F f)
{
    return {{f}};
}

/// Create a bindable matcher from a predicate function
template <class F>
bindable_matcher<predicate_matcher<F>> make_bp_matcher(F f)
{
    return {{f}};
}

using bool_list = std::initializer_list<bool>;

struct id_matcher
{
    auto match(matcher_context&, instruction_ref ins) const
    {
        return optional<instruction_ref>{ins};
    }
};

// Forward declare class and constructors
template <class M>
struct basic_matcher;

struct any_matcher;

template <class M>
struct type_erased_matcher
{
#if MIGRAPHX_USE_TYPE_ERASED_MATCHERS
    using type = any_matcher;
#else
    using type = basic_matcher<M>;
#endif
};

template <class M>
typename type_erased_matcher<M>::type make_basic_matcher(M m);

template <class F>
auto make_basic_fun_matcher(F f);

template <class P>
auto make_basic_pred_matcher(P p);

/// The basic matcher provides the all_of composability of the matcher
template <class M>
struct basic_matcher
{
    M m;

    template <class... Ts>
    auto operator()(Ts... ms) const
    {
        // Copy m because we cant capture `this` by value
        auto mm = m;
        return make_basic_fun_matcher([=](matcher_context& ctx,
                                          instruction_ref ins) -> optional<instruction_ref> {
            auto result = mm.match(ctx, ins);
            if(result)
            {
                bool matches =
                    fold([&](auto x, auto y) { return x and ctx.matched(y, result); })(true, ms...);
                if(matches)
                    return result;
            }
            return nullopt;
        });
    }

    auto bind(std::string name) const { return bind_match(m, std::move(name)); }

    auto match(matcher_context& ctx, instruction_ref ins) const { return m.match(ctx, ins); }
};

/// Create a typed-erased matcher
using any_matcher_base = basic_matcher<
    function_matcher<std::function<optional<instruction_ref>(matcher_context&, instruction_ref)>>>;
struct any_matcher : any_matcher_base
{
    template <class M>
    any_matcher(M mm) : any_matcher_base({[=](auto& ctx, auto ins) { return mm.match(ctx, ins); }})
    {
    }
};

template <class M>
auto opaque(M m)
{
#if MIGRAPHX_USE_TYPE_ERASED_OPAQUE_MATCHER
    return any_matcher{m};
#else
    return m;
#endif
}

/// Create a basic matcher from a matcher
template <class M>
typename type_erased_matcher<M>::type make_basic_matcher(M m)
{
    return {m};
}

/// Create a basic matcher from a function
template <class F>
auto make_basic_fun_matcher(F f)
{
    return make_basic_matcher(make_function_matcher(std::move(f)));
}

/// Create a basic matcher from a predicate function
template <class P>
auto make_basic_pred_matcher(P p)
{
    return make_basic_matcher(make_predicate_matcher(std::move(p)));
}

/// This macro takes care of the boilerplate for defining a matcher
#define MIGRAPHX_BASIC_MATCHER(name, ...)                                     \
    struct name##_m                                                           \
    {                                                                         \
        optional<instruction_ref> match(__VA_ARGS__) const;                   \
    };                                                                        \
    const constexpr auto name = migraphx::match::basic_matcher<name##_m>{{}}; \
    inline optional<instruction_ref> name##_m::match(__VA_ARGS__) const

/// This macro takes care of the boilerplate for defining a predicate matcher
#define MIGRAPHX_PRED_MATCHER(name, ...)                                                  \
    struct name##_m                                                                       \
    {                                                                                     \
        bool operator()(__VA_ARGS__) const;                                               \
    };                                                                                    \
    const constexpr auto name =                                                           \
        migraphx::match::basic_matcher<migraphx::match::predicate_matcher<name##_m>>{{}}; \
    inline bool name##_m::operator()(__VA_ARGS__) const

struct matcher_result
{
    struct instruction_container
    {
        instruction_container() = default;
        instruction_container(std::unordered_map<std::string, instruction_ref> x)
            : ins_map(std::move(x))
        {
        }

        instruction_ref operator[](const std::string& name) const
        {
            auto it = ins_map.find(name);
            if(it == ins_map.end())
                MIGRAPHX_THROW("Accessing name that wasn't bound in matcher: " + name);
            return it->second;
        }

        auto find(const std::string& name) const { return ins_map.find(name); }

        auto begin() const { return ins_map.cbegin(); }

        auto end() const { return ins_map.cend(); }

        bool has_instructions_in(const module& mod) const
        {
            return std::all_of(ins_map.begin(), ins_map.end(), [&](auto&& p) {
                return mod.has_instruction(p.second);
            });
        }

        void debug_print() const
        {
            for(const auto& it : ins_map)
            {
                std::cout << it.first << ": \n";
                it.second->debug_print();
            }
        }

        private:
        std::unordered_map<std::string, instruction_ref> ins_map;
    };

    void debug_print() const
    {
        std::cout << "matcher_container: \n  instructions:";
        instructions.debug_print();
        std::cout << "  result: \n";
        result->debug_print();
    }

    instruction_container instructions;
    instruction_ref result;
};

/// Match a single instruction
template <class M>
matcher_result match_instruction(module& mod, instruction_ref ins, M&& m)
{
    assert(ins != mod.end());
    assert(mod.has_instruction(ins));
    matcher_context ctx{mod};
    matcher_result result;
    if(m.match(ctx, ins))
    {
        result.result       = ins;
        result.instructions = ctx.instructions;
        assert(result.instructions.has_instructions_in(mod));
    }
    else
    {
        result.result = mod.end();
    }
    return result;
}

template <class M>
bool instruction_matches(module& mod, instruction_ref ins, M&& m)
{
    return match_instruction(mod, ins, std::forward<M&&>(m)).result != mod.end();
}

/// Find first instance of a matching instruction in a module
template <class M>
match::matcher_result find_match(module& modl, M&& m)
{
    match::matcher_result result;
    for(auto ins : iterator_for(modl))
    {
        result = match::match_instruction(modl, ins, m);
        if(result.result != modl.end())
            return result;
    }
    return result;
}

MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_TRACE_MATCHES)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_TRACE_MATCHES_FOR)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_VALIDATE_MATCHES)
MIGRAPHX_DECLARE_ENV_VAR(MIGRAPHX_TIME_MATCHERS)

MIGRAPHX_PRED_MATCHER(not_dynamic_shape, instruction_ref ins)
{
    return not ins->get_shape().dynamic();
}

template <class Finder>
auto get_matcher(const Finder& f)
{
    if constexpr(std::is_base_of<supports_dynamic_shapes, Finder>{})
    {
        return f.matcher();
    }
    else
    {
        return not_dynamic_shape(f.matcher());
    }
}

template <class Finder>
auto make_match_runner_with_trace(source_location location, Finder& f)
{
    auto m                  = get_matcher(f);
    const int trace         = value_of(MIGRAPHX_TRACE_MATCHES{});
    const bool validate     = enabled(MIGRAPHX_VALIDATE_MATCHES{});
    const auto trace_filter = string_value_of(MIGRAPHX_TRACE_MATCHES_FOR{});
    const auto& finder_name = get_type_name(f);
    const bool trace_enabled =
        trace > 0 and
        (trace_filter.empty() or contains(std::string{location.file_name()}, trace_filter) or
         contains(std::string{location.function_name()}, trace_filter) or
         contains(finder_name, trace_filter));
    return [=, &f](auto& mod, instruction_ref ins) -> bool {
        using microseconds = std::chrono::duration<double, std::micro>;
        if(trace > 1 and trace_enabled)
            std::cout << "Running matcher: " << finder_name << std::endl;

        match::matcher_result r;
        double match_time = 0.0;
        if(trace_enabled)
        {
            match_time =
                time<microseconds>([&] { r = match::match_instruction(get_module(mod), ins, m); });
        }
        else
        {
            r = match::match_instruction(get_module(mod), ins, m);
        }

        if(trace > 1 and trace_enabled)
        {
            std::cout << "Matcher time for " << finder_name << ": " << match_time << "us"
                      << std::endl;
        }

        // did not match any instruction
        if(r.result == get_module(mod).end())
            return false;

        if(trace_enabled)
        {
            std::cout << "Matched by: " << finder_name << std::endl;
            get_module(mod).debug_print(ins);
        }
        // If its already invalid dont validate it again
        bool invalidated = validate and get_module(mod).validate() != get_module(mod).end();
        if(trace_enabled)
        {
            if(trace > 1)
                std::cout << "Applying matcher: " << finder_name << std::endl;
            auto apply_time = time<microseconds>([&] { f.apply(mod, r); });
            std::cout << "Apply time for " << finder_name << ": " << apply_time << "us"
                      << std::endl;
        }
        else
        {
            f.apply(mod, r);
        }

        if(validate and not invalidated)
        {
            auto invalid = get_module(mod).validate();
            if(invalid != get_module(mod).end())
            {
                std::cout << "Invalid program from match: " << finder_name << std::endl;
                std::cout << "Invalid instructions: " << std::endl;
                get_module(mod).debug_print(invalid->inputs());
                get_module(mod).debug_print(invalid);
            }
        }
        return true;
    };
}

template <class Finder>
auto make_match_runner(Finder& f)
{
    auto m = get_matcher(f);
    return [=, &f](auto& mod, instruction_ref ins) -> bool {
        match::matcher_result r = match::match_instruction(get_module(mod), ins, m);
        if(r.result == get_module(mod).end())
            return false;
        f.apply(mod, r);
        return true;
    };
}

template <class Mod, class RunnerPack>
void find_matches_for(Mod& mod, instruction_ref ins, const RunnerPack& rp)
{
    rp([&](auto&&... rs) {
        bool matched = false;
        each_args(
            [&](auto&& r) {
                if(matched)
                    return;
                matched = r(mod, ins);
            },
            rs...);
    });
}

/// Find matches for an instruction in the module for per section of matchers
template <class Mod, class... Ms>
void find_matches_for(source_location location, Mod& mod, instruction_ref ins, Ms&&... ms)
{
    const int trace          = value_of(MIGRAPHX_TRACE_MATCHES{});
    const bool validate      = enabled(MIGRAPHX_VALIDATE_MATCHES{});
    const auto trace_filter  = string_value_of(MIGRAPHX_TRACE_MATCHES_FOR{});
    const bool time_matchers = enabled(MIGRAPHX_TIME_MATCHERS{});
    bool match               = false;
    each_args(
        [&](auto&& m) {
            const auto& matcher_name = get_type_name(m);
            const bool trace_for = not trace_filter.empty() and
                                   (contains(std::string{location.file_name()}, trace_filter) or
                                    contains(std::string{location.function_name()}, trace_filter) or
                                    contains(matcher_name, trace_filter));
            if(match)
                return;
            // print running matcher even if it doesn't match anything
            if(trace > 1 and trace_for)
                std::cout << "Running matcher: " << matcher_name << std::endl;

            matcher_result r;
            if(time_matchers or trace_for)
            {
                timer match_timer{};
                r = match_instruction(get_module(mod), ins, m.matcher());
                const auto match_time =
                    match_timer.record<std::chrono::duration<double, std::micro>>();
                std::cout << "Matcher time for " << matcher_name << ": " << match_time << "us"
                          << std::endl;
            }
            else
            {
                r = match_instruction(get_module(mod), ins, m.matcher());
            }

            // did not match any instruction
            if(r.result == get_module(mod).end())
                return;

            if(trace > 0 or trace_for)
            {
                std::cout << "Matched by: " << matcher_name << std::endl;
                get_module(mod).debug_print(ins);
            }
            // If its already invalid dont validate it again
            bool invalidated = validate and get_module(mod).validate() != get_module(mod).end();
            auto apply_time =
                time<std::chrono::duration<double, std::micro>>([&] { m.apply(mod, r); });
            if(time_matchers or trace_for)
            {
                std::cout << "Apply time for " << matcher_name << ": " << apply_time << "us"
                          << std::endl;
            }

            if(validate and not invalidated)
            {
                auto invalid = get_module(mod).validate();
                if(invalid != get_module(mod).end())
                {
                    std::cout << "Invalid program from match: " << matcher_name << std::endl;
                    std::cout << "Invalid instructions: " << std::endl;
                    get_module(mod).debug_print(invalid->inputs());
                    get_module(mod).debug_print(invalid);
                }
            }
            match = true;
        },
        ms...);
}

/// Find matches in a module
template <class Mod, class... Ms>
struct find_matches
{
    find_matches(Mod& mod, Ms&&... ms, source_location location = source_location::current())
    {
        const int trace       = value_of(MIGRAPHX_TRACE_MATCHES{});
        const bool validate   = enabled(MIGRAPHX_VALIDATE_MATCHES{});
        const bool need_trace = trace > 0 or validate;

        if(need_trace)
        {
            auto runners = pack(make_match_runner_with_trace(location, ms)...);
            for(auto ins : iterator_for(get_module(mod)))
            {
                find_matches_for(mod, ins, runners);
            }
        }
        else
        {
            auto runners = pack(make_match_runner(ms)...);
            for(auto ins : iterator_for(get_module(mod)))
            {
                find_matches_for(mod, ins, runners);
            }
        }
    }
};

template <class Mod, class... Ms>
find_matches(Mod& mod, Ms&&... ms) -> find_matches<Mod, Ms...>;

template <class M, class F>
struct find_generic_match
{
    M m;
    F f;
    M matcher() const { return m; }

    void apply(module& mod, const matcher_result& mr) const { f(mod, mr); }
};

template <class M, class F>
find_generic_match<M, F> make_match_finder(M m, F f)
{
    return {m, std::move(f)};
}

template <class M>
struct find_skip
{
    M m;
    M matcher() const { return m; }

    void apply(module&, const matcher_result&) const {}
};

template <class M>
find_skip<M> make_find_skip(M m)
{
    return {m};
}

struct lazy_and
{
    template <class F, class G>
    auto operator()(F f, G g) const // NOLINT(performance-unnecessary-value-param)
    {
        return [=] { return f() and g(); };
    }
};

struct lazy_or
{
    template <class F, class G>
    auto operator()(F f, G g) const // NOLINT(performance-unnecessary-value-param)
    {
        return [=] { return f() or g(); };
    }
};

template <class Op, bool Start, bool Matches>
struct match_fold_f
{
    template <class... Ms>
    static bool fold_matchers(matcher_context& ctx, instruction_ref ins, Ms... ms)
    {
        Op op;
        auto matched = [&](auto m) { return [=, &ctx] { return ctx.matched(m, ins); }; };
        return fold(op)(always(Start), matched(ms)...)();
    }

    template <class Pack>
    static bool fold_matchers_pack(matcher_context& ctx, instruction_ref ins, const Pack& p)
    {
        return p([&](auto... ms) { return match_fold_f::fold_matchers(ctx, ins, ms...); });
    }

    template <class... Ts>
    auto operator()(Ts... ms) const
    {
        return make_basic_fun_matcher(
            [=](matcher_context& ctx, instruction_ref ins) -> optional<instruction_ref> {
                bool matches = match_fold_f::fold_matchers(ctx, ins, ms...);
                if(matches == Matches)
                    return {ins};
                return nullopt;
            });
    }

    template <class Selector>
    auto operator[](Selector select) const
    {
        return [=](auto... ms) {
            // Workaround ICE on gcc by packing matchers into an object
            auto mpack = pack(ms...);
            return make_basic_fun_matcher(
                [=](matcher_context& ctx, instruction_ref start) -> optional<instruction_ref> {
                    Op op;
                    bool matches = Start;
                    select(start, [&](auto ins) {
                        auto fm = [&] { return match_fold_f::fold_matchers_pack(ctx, ins, mpack); };
                        matches = op(always(matches), fm)();
                    });
                    if(matches == Matches)
                        return {start};
                    return nullopt;
                });
        };
    }
};

const constexpr auto all_of  = match_fold_f<lazy_and, true, true>{};
const constexpr auto any_of  = match_fold_f<lazy_or, false, true>{};
const constexpr auto none_of = match_fold_f<lazy_or, false, false>{};

template <class... Ms>
auto skip_matches(Ms... ms)
{
    return make_find_skip(any_of(ms...));
}

inline auto inputs()
{
    return [](auto ins, auto f) {
        for(auto&& x : ins->inputs())
            f(x);
    };
}

inline auto outputs()
{
    return [](auto ins, auto f) {
        for(auto&& x : ins->outputs())
            f(x);
    };
}

inline auto trace(const std::string& s)
{
    return [=](auto m) {
        return make_basic_fun_matcher([=](matcher_context& ctx, instruction_ref ins) {
            std::cout << s << ": ";
            ctx.debug_print(ins);
            optional<instruction_ref> result = m.match(ctx, ins);
            if(result.has_value())
                std::cout << "Found\n";
            else
                std::cout << "Not Found\n";
            return result;
        });
    };
}

inline auto trace_found(const std::string& s)
{
    return [=](auto m) {
        return make_basic_fun_matcher([=](matcher_context& ctx, instruction_ref ins) {
            optional<instruction_ref> result = m.match(ctx, ins);
            if(result.has_value())
            {
                std::cout << "Found: " << s << ": ";
                ctx.debug_print(ins);
            }
            return result;
        });
    };
}

inline auto trace_not_found(const std::string& s)
{
    return [=](auto m) {
        return make_basic_fun_matcher([=](matcher_context& ctx, instruction_ref ins) {
            optional<instruction_ref> result = m.match(ctx, ins);
            if(not result.has_value())
            {
                std::cout << "Not Found: " << s << ": ";
                ctx.debug_print(ins);
            }
            return result;
        });
    };
}

MIGRAPHX_PRED_MATCHER(any, instruction_ref) { return true; }
MIGRAPHX_PRED_MATCHER(none, instruction_ref) { return false; }
MIGRAPHX_PRED_MATCHER(standard_shape, instruction_ref ins) { return ins->get_shape().standard(); }
MIGRAPHX_PRED_MATCHER(not_standard_shape, instruction_ref ins)
{
    return not ins->get_shape().standard();
}
MIGRAPHX_PRED_MATCHER(dynamic_shape, instruction_ref ins) { return ins->get_shape().dynamic(); }
MIGRAPHX_PRED_MATCHER(static_shape, instruction_ref ins) { return not ins->get_shape().dynamic(); }
MIGRAPHX_PRED_MATCHER(symbolic_shape, instruction_ref ins) { return ins->get_shape().symbolic(); }
MIGRAPHX_PRED_MATCHER(broadcast_shape, instruction_ref ins)
{
    return ins->get_shape().broadcasted();
}

MIGRAPHX_PRED_MATCHER(scalar_shape, instruction_ref ins) { return ins->get_shape().scalar(); }

MIGRAPHX_PRED_MATCHER(transpose_shape, instruction_ref ins)
{
    return ins->get_shape().transposed();
}

inline auto ndim(std::size_t n)
{
    return make_basic_pred_matcher(
        [=](instruction_ref ins) { return ins->get_shape().ndim() == n; });
}

inline auto nelements(std::size_t n)
{
    return make_basic_pred_matcher(
        [=](instruction_ref ins) { return ins->get_shape().elements() == n; });
}

MIGRAPHX_PRED_MATCHER(not_tuple, instruction_ref ins)
{
    return ins->get_shape().type() != shape::tuple_type;
}
MIGRAPHX_PRED_MATCHER(same_input_shapes, instruction_ref ins)
{
    if(ins->inputs().empty())
        return false;
    auto s = ins->inputs().front()->get_shape();
    return std::all_of(
        ins->inputs().begin(), ins->inputs().end(), [&](auto x) { return x->get_shape() == s; });
}

MIGRAPHX_PRED_MATCHER(same_inputs, instruction_ref ins)
{
    if(ins->inputs().empty())
        return false;
    auto input = ins->inputs().front();
    return std::all_of(
        ins->inputs().begin(), ins->inputs().end(), [&](auto x) { return x == input; });
}

MIGRAPHX_PRED_MATCHER(has_same_value, instruction_ref ins)
{
    if(ins->name() != "@literal")
        return false;
    bool all_same = false;
    ins->get_literal().visit([&](auto s) {
        all_same = std::all_of(s.begin() + 1, s.end(), [&](const auto& scale) {
            return float_equal(scale, s.front());
        });
    });
    return all_same;
}

MIGRAPHX_BASIC_MATCHER(output, const matcher_context&, instruction_ref ins)
{
    if(ins->outputs().size() == 1)
        return {ins->outputs().front()};
    return nullopt;
}

MIGRAPHX_BASIC_MATCHER(used_once, const matcher_context& ctx, instruction_ref ins)
{
    if(ins->outputs().size() == 1)
        return {ins};
    if(ins->outputs().empty() and ctx.is_last(ins))
        return {ins};
    return nullopt;
}

MIGRAPHX_PRED_MATCHER(is_constant, instruction_ref ins) { return ins->can_eval(); }

MIGRAPHX_BASIC_MATCHER(is_unused, const matcher_context& ctx, instruction_ref ins)
{
    if(ins->outputs().empty() and not ctx.is_last(ins))
        return {ins};
    return nullopt;
}

MIGRAPHX_PRED_MATCHER(broadcast, instruction_ref ins)
{
    return contains({"broadcast", "multibroadcast"}, ins->name());
}

/**
 * Makes a matcher that recursively traverses over single inputs to an instruction that
 * match the given matchers. The matcher will then be at the instruction before the `ms`
 * matched instructions.
 */
template <class... Ms>
auto skip(Ms... ms)
{
    static_assert(((not std::is_convertible<Ms, std::string>{}) and ...),
                  "Use a matcher not a string for skip.");
    auto m = any_of(ms...);
    return make_basic_fun_matcher([=](matcher_context& ctx, instruction_ref start) {
        return fix<optional<instruction_ref>>(
            [&](auto self, auto ins) -> optional<instruction_ref> {
                if(ins->inputs().size() == 1 and ctx.matched(m, ins))
                {
                    auto next = ins->inputs().front();
                    return self(next);
                }
                return ins;
            })(start);
    });
}

/**
 * Makes a matcher that recursively traverses over single outputs to an instruction that
 * match the given matchers. The matcher will then return at the instruction after the `ms`
 * matched instructions. If any instruction matched has more than one output the matcher
 * returns nullopt.
 */
template <class... Ms>
auto skip_output(Ms... ms)
{
    auto m = any_of(ms...);
    return make_basic_fun_matcher([=](matcher_context& ctx, instruction_ref start) {
        return fix<optional<instruction_ref>>(
            [&](auto self, auto ins) -> optional<instruction_ref> {
                if(ins->outputs().size() == 1)
                {
                    auto next = ins->outputs().front();
                    if(ctx.matched(m, next))
                    {
                        auto skipped_next = self(next);
                        if(skipped_next)
                            return skipped_next;
                    }
                    return next;
                }
                return nullopt;
            })(start);
    });
}

inline auto var(std::string s)
{
    return make_basic_fun_matcher(
        [=, m_s = std::move(s)](const matcher_context& ctx,
                                instruction_ref) -> optional<instruction_ref> {
            auto it = ctx.instructions.find(m_s);
            if(it == ctx.instructions.end())
                return nullopt;
            return it->second;
        });
}

inline auto name(std::string s)
{
    return make_basic_pred_matcher(
        [=, m_s = std::move(s)](instruction_ref ins) { return ins->name() == m_s; });
}

inline auto name_contains(const std::string& name)
{
    return make_basic_pred_matcher(
        [=](instruction_ref ins) { return contains(ins->get_operator().name(), name); });
}

inline auto name(std::unordered_set<std::string> names)
{
    // Share the set between matcher copies rather than copying it: matchers are copied by value
    // as they are composed and again for every instruction visited, so copying the set each time
    // was a measurable compile-time cost. Keep it const so the copies cannot diverge.
    return make_basic_pred_matcher(
        [m_names = std::make_shared<const std::unordered_set<std::string>>(std::move(names))](
            instruction_ref ins) { return contains(*m_names, ins->name()); });
}

template <class... Ts>
inline auto name(std::string s, Ts... xs) // NOLINT
{
    return name(std::unordered_set<std::string>{std::move(s), std::move(xs)...});
}

inline auto nargs(std::size_t n)
{
    return make_basic_pred_matcher([=](instruction_ref ins) { return ins->inputs().size() == n; });
}

inline auto arg(std::size_t i)
{
    return make_basic_fun_matcher(
        [=](const matcher_context&, instruction_ref ins) -> optional<instruction_ref> {
            if(i < ins->inputs().size())
                return ins->inputs()[i];
            return nullopt;
        });
}

// Workaround for bugs in clang
template <std::size_t...>
struct args_impl_ints
{
};

template <std::size_t... Ns, class... Ms>
auto args_impl(args_impl_ints<Ns...>, Ms... ms)
{
    return match::all_of(nargs(sizeof...(Ns)), arg(Ns)(ms)...);
}

template <class... Ms>
auto args(Ms... ms)
{
    return sequence_c<sizeof...(Ms)>([=](auto... is) {
        // It needs to be written as `decltype(is)::value` for gcc 5
        // cppcheck-suppress migraphx-AvoidNestedValue
        return args_impl(args_impl_ints<decltype(is)::value...>{}, ms...);
    });
}

inline auto either_arg(std::size_t i, std::size_t j)
{
    return [=](auto m1, auto m2) {
        return match::any_of(match::all_of(arg(i)(m1), arg(j)(m2)),
                             match::all_of(arg(j)(m1), arg(i)(m2)));
    };
}

inline auto any_arg(std::size_t i, std::size_t j)
{
    return [=](auto m) { return match::any_of(arg(i)(m), arg(j)(m)); };
}

template <std::size_t N, class M>
std::size_t tree_leafs_impl(matcher_context& ctx,
                            std::array<instruction_ref, N>& leafs,
                            M m,
                            instruction_ref ins)
{
    std::size_t idx = 0;
    fix([&](auto self, auto i) {
        if(idx == leafs.size())
            return;
        if(ctx.matched(m, i) and i->inputs().size() >= 2)
        {
            self(i->inputs()[0]);
            self(i->inputs()[1]);
            return;
        }
        leafs[idx] = i;
        idx++;
    })(ins);
    return idx;
}

template <class M, class... Ms>
auto tree(M main_op, Ms... ms)
{
    return make_basic_fun_matcher(
        [=](matcher_context& ctx, instruction_ref ins) -> optional<instruction_ref> {
            // Flatten leaf nodes
            std::array<instruction_ref, sizeof...(Ms)> leafs;
            std::size_t idx = tree_leafs_impl(ctx, leafs, main_op, ins);
            if(idx != leafs.size())
                return nullopt;
            // Use explicit captures to workaround ICE on gcc
            // Capture by value to workaround compile error on gcc 9
            bool found = sequence_c<sizeof...(Ms)>([ms..., &ctx, &leafs](auto... is) {
                return fold(lazy_and{})(ctx.lazy_match(ms, leafs[is])...)();
            });
            if(not found)
                return nullopt;
            return ins;
        });
}

template <class M, class... Ms>
auto unordered_tree(M main_op, Ms... ms)
{
    return make_basic_fun_matcher(
        [=](matcher_context& ctx, instruction_ref ins) -> optional<instruction_ref> {
            // Flatten leaf nodes
            std::array<instruction_ref, sizeof...(Ms)> leafs;
            std::size_t idx = tree_leafs_impl(ctx, leafs, main_op, ins);
            if(idx != leafs.size())
                return nullopt;
            // Use explicit captures to workaround ICE on gcc
            bool found = sequence_c<sizeof...(Ms)>([ms..., &ctx, &leafs](auto... is) {
                return by(fold(lazy_and{}), [is..., &ctx, &leafs](auto m) {
                    return fold(lazy_or{})(ctx.lazy_match(m, leafs[is])...);
                })(ms...)();
            });
            if(not found)
                return nullopt;
            return ins;
        });
}

template <class M>
auto same_shape(M m)
{
    return make_basic_fun_matcher(
        [=](matcher_context& ctx, instruction_ref ins) -> optional<instruction_ref> {
            auto i = m.match(ctx, ins);
            if(i and (*i)->get_shape() == ins->get_shape())
                return ins;
            return nullopt;
        });
}

template <class... Ms>
auto same_shape(Ms... ms)
{
    return all_of(same_shape(ms)...);
}

template <class M>
auto same_lens(M m)
{
    return make_basic_fun_matcher(
        [=](matcher_context& ctx, instruction_ref ins) -> optional<instruction_ref> {
            auto i = m.match(ctx, ins);
            if(not i)
                return nullopt;
            if(shape::same_lens((*i)->get_shape(), ins->get_shape()))
                return ins;
            return nullopt;
        });
}

template <class... Ms>
auto same_lens(Ms... ms)
{
    return all_of(same_lens(ms)...);
}

/**
 * Like skip, but also steps through a broadcast whose output is dynamic. A dynamic broadcast takes
 * a second input that only supplies the output shape, so its value is that of its first input.
 */
template <class... Ms>
auto skip_with_dynamic_broadcasts(Ms... ms)
{
    auto m = any_of(ms...);
    return make_basic_fun_matcher([=](matcher_context& ctx, instruction_ref start) {
        return fix<optional<instruction_ref>>(
            [&](auto self, auto ins) -> optional<instruction_ref> {
                bool dynamic_broadcast = ins->inputs().size() == 2 and
                                         contains({"broadcast", "multibroadcast"}, ins->name()) and
                                         ins->get_shape().dynamic();
                if((ins->inputs().size() == 1 or dynamic_broadcast) and ctx.matched(m, ins))
                    return self(ins->inputs().front());
                return ins;
            })(start);
    });
}

template <class... Ms>
auto skip_broadcasts(Ms... ms)
{
    return skip_with_dynamic_broadcasts(name("broadcast", "multibroadcast", "contiguous"))(ms...);
}

template <class... Ms>
auto skip_broadcasts_converts(Ms... ms)
{
    return skip_with_dynamic_broadcasts(
        name("broadcast", "multibroadcast", "contiguous", "convert"))(ms...);
}

template <class F>
inline auto literal_value_checker(F f)
{
    return skip_broadcasts_converts(make_basic_pred_matcher([=](instruction_ref ins) {
        if(ins->name() != "@literal")
            return false;
        auto l = ins->get_literal();
        if(l.empty())
            return false;
        return f(l);
    }));
}

struct value_tolerance
{
    /// Multiples of the literal type's epsilon
    optional<double> atol;
    optional<double> rtol;

    /// The window has_value uses when the caller does not name one. Every enumerator is listed so
    /// that a type added to shape::type_t has to name its own window here rather than silently
    /// picking up a window sized for float.
    static value_tolerance get_default_tols(shape::type_t t)
    {
        switch(t)
        {
        // The historical window, and negligible slack at these widths.
        case shape::float_type: [[fallthrough]];
        case shape::double_type: return {10, 10};
        // Seven rounding steps is a small slice of the values half holds per binade, and about five
        // percent of a binade in bf16, which still leaves 1.0 and 1.125 apart.
        case shape::half_type: [[fallthrough]];
        case shape::bf16_type: return {3, 4};
        // Under a single rounding step, so the window cannot reach the neighboring constant in
        // types holding only a handful of values per binade.
        case shape::fp8e4m3fn_type: [[fallthrough]];
        case shape::fp8e4m3fnuz_type: [[fallthrough]];
        case shape::fp8e5m2_type: [[fallthrough]];
        case shape::fp8e5m2fnuz_type: return {0.25, 0.5};
        // Integral types compare exactly. literal::visit throws for tuple and fp4x2, so their
        // window is never reached.
        case shape::bool_type: [[fallthrough]];
        case shape::uint8_type: [[fallthrough]];
        case shape::int8_type: [[fallthrough]];
        case shape::uint16_type: [[fallthrough]];
        case shape::int16_type: [[fallthrough]];
        case shape::uint32_type: [[fallthrough]];
        case shape::int32_type: [[fallthrough]];
        case shape::uint64_type: [[fallthrough]];
        case shape::int64_type: [[fallthrough]];
        case shape::tuple_type: [[fallthrough]];
        case shape::fp4x2_type: return {0, 0};
        }
        MIGRAPHX_THROW("has_value: invalid literal type");
    }
};

namespace detail {
/// Compares every element of `l` against `x` within eps * (atol + rtol * abs(x)), where eps is the
/// literal type's epsilon and the multiples default to `value_tolerance::get_default_tols` for that
/// type. Integral types have an epsilon of zero, so they require an exact match, as does a window
/// of zero.
template <class T>
inline bool literal_has_value(const migraphx::literal& l, T x, value_tolerance tols)
{
    auto defaults = value_tolerance::get_default_tols(l.get_shape().type());
    auto atol     = tols.atol.value_or(defaults.atol.value());
    auto rtol     = tols.rtol.value_or(defaults.rtol.value());
    double target = x;
    bool b        = false;
    l.visit([&](auto v) {
        // A literal views const data, so drop the qualifier or numeric_limits will miss the
        // specialization for the narrow types and report an epsilon of zero.
        using type = std::remove_cv_t<typename decltype(v)::value_type>;
        // No unsigned element equals a negative x, which an unsigned common type would
        // wrap to a large value. Test target, as x < 0 warns when T is unsigned.
        if(std::is_unsigned<type>{} and target < 0)
            return;
        double eps  = std::numeric_limits<type>::epsilon();
        auto window = eps * (atol + rtol * std::fabs(target));
        if(migraphx::float_equal(window, 0))
        {
            // float_equal compares in the common type of val and x, so a floating x
            // is never cast to an integral literal type, where it could wrap. A negative
            // element never equals an unsigned x, which an unsigned common type would
            // wrap it to.
            b = std::all_of(v.begin(), v.end(), [&](auto val) {
                if constexpr(std::is_unsigned<T>{} and std::is_signed<type>{})
                {
                    if(val < 0)
                        return false;
                }
                return migraphx::float_equal(val, x);
            });
        }
        else
        {
            // Difference taken in double: in a narrow type the subtraction would itself round
            // before being compared against the window.
            b = std::all_of(v.begin(), v.end(), [&](auto val) {
                return std::fabs(static_cast<double>(val) - target) < window;
            });
        }
    });
    return b;
}
} // namespace detail

/// Matches a literal holding `x`, using the per-type defaults so that a constant in a narrow type
/// is held to a window that cannot reach the neighboring representable value.
template <class T>
inline auto has_value(T x)
{
    return literal_value_checker(
        [=](migraphx::literal l) { return detail::literal_has_value(l, x, value_tolerance{}); });
}

/// As above with the epsilon multiples given explicitly. Both zero requires an exact match.
template <class T>
inline auto has_value(T x, value_tolerance tols)
{
    return literal_value_checker(
        [=](migraphx::literal l) { return detail::literal_has_value(l, x, tols); });
}

inline auto has_attribute(const std::string& name)
{
    return make_basic_pred_matcher(
        [=](instruction_ref ins) { return ins->get_operator().attributes().contains(name); });
}

template <class T>
inline auto has_op_value(const std::string& name, const T& value)
{
    return make_basic_pred_matcher([=](instruction_ref ins) {
        auto op_val = ins->get_operator().to_value();
        return op_val.contains(name) and op_val[name].to<value::literal_to_string<T>>() == value;
    });
}

template <class... Ms>
auto pointwise(Ms... ms)
{
    return match::has_attribute("pointwise")(ms...);
}

MIGRAPHX_PRED_MATCHER(reduce, instruction_ref ins)
{
    return starts_with(ins->name(), "reduce_") or ins->name() == "argmin" or
           ins->name() == "argmax";
}

} // namespace match
} // namespace MIGRAPHX_INLINE_NS
} // namespace migraphx

#endif
