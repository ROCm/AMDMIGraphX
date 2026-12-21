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

#include <atomic>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <exception>
#include <functional>
#include <iostream>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

#ifndef MIGRAPHX_GUARD_TEST_TEST_HPP
#define MIGRAPHX_GUARD_TEST_TEST_HPP

#if defined(__has_builtin) && !defined(CPPCHECK)
#if __has_builtin(__builtin_LINE) && __has_builtin(__builtin_FILE) && \
    __has_builtin(__builtin_FUNCTION)
// NOLINTNEXTLINE
#define TEST_HAS_BUILT_IN_SOURCE_LOCATION 1
#else
// NOLINTNEXTLINE
#define TEST_HAS_BUILT_IN_SOURCE_LOCATION 0
#endif
#else
// NOLINTNEXTLINE
#define TEST_HAS_BUILT_IN_SOURCE_LOCATION 0
#endif

namespace test {

#if TEST_HAS_BUILT_IN_SOURCE_LOCATION
struct source_location
{
    const char* function = __builtin_FUNCTION();
    const char* file     = __builtin_FILE();
    int line             = __builtin_LINE();
};
#else
struct source_location
{
    const char* function = "";
    const char* file     = "";
    int line             = 0;
};
#endif

template <int N>
struct rank : rank<N - 1>
{
};

template <>
struct rank<0>
{
};

// clang-format off
// NOLINTNEXTLINE
#define TEST_FOREACH_BINARY_OPERATORS(m) \
    m(==, equal) \
    m(!=, not_equal) \
    m(<=, less_than_equal) \
    m(>=, greater_than_equal) \
    m(<, less_than) \
    m(>, greater_than) \
    m(and, and_op) \
    m(or, or_op)
// clang-format on

// clang-format off
// NOLINTNEXTLINE
#define TEST_FOREACH_UNARY_OPERATORS(m) \
    m(not, not_op)
// clang-format on

// NOLINTNEXTLINE
#define TEST_EACH_BINARY_OPERATOR_OBJECT(op, name)     \
    struct name                                        \
    {                                                  \
        static std::string as_string() { return #op; } \
        template <class T, class U>                    \
        static decltype(auto) call(T&& x, U&& y)       \
        {                                              \
            return x op y;                             \
        }                                              \
    };

// NOLINTNEXTLINE
#define TEST_EACH_UNARY_OPERATOR_OBJECT(op, name)      \
    struct name                                        \
    {                                                  \
        static std::string as_string() { return #op; } \
        template <class T>                             \
        static decltype(auto) call(T&& x)              \
        {                                              \
            return op x;                               \
        }                                              \
    };

TEST_FOREACH_BINARY_OPERATORS(TEST_EACH_BINARY_OPERATOR_OBJECT)
TEST_FOREACH_UNARY_OPERATORS(TEST_EACH_UNARY_OPERATOR_OBJECT)

struct nop
{
    static std::string as_string() { return ""; }
    template <class T>
    static T call(T&& x)
    {
        return static_cast<T&&>(x);
    }
};

struct function
{
    static std::string as_string() { return ""; }
    template <class T>
    static decltype(auto) call(T&& x)
    {
        return x();
    }
};

template <class Stream, class T>
void print_stream(Stream& s, const T& x);

template <class Stream, class T>
Stream& print_stream_impl(rank<0>, Stream& s, const T&)
{
    // TODO: Print typename
    s << '?';
    return s;
}

template <class Stream, class Range>
auto print_stream_impl(rank<1>, Stream& s, const Range& v)
    -> decltype(v.end(), print_stream(s, *v.begin()), void())
{
    auto start = v.begin();
    auto last  = v.end();
    s << "{ ";
    if(start != last)
    {
        print_stream(s, *start);
        std::for_each(std::next(start), last, [&](auto&& x) {
            s << ", ";
            print_stream(s, x);
        });
    }
    s << "}";
}

template <class Stream, class T>
auto print_stream_impl(rank<2>, Stream& s, const T& x)
    -> decltype(s << x) // NOLINT(bugprone-multi-level-implicit-pointer-conversion)
{
    if constexpr(std::is_pointer<T>{})
    {
        return s << static_cast<const void*>(x);
    }
    else if constexpr(std::is_same<T, bool>{})
    {
        if(x)
            s << "true";
        else
            s << "false";
        return s;
    }
    else
    {
        return s << x;
    }
}

template <class Stream, class T, class U>
Stream& print_stream_impl(rank<3>, Stream& s, const std::pair<T, U>& p)
{
    s << "{";
    print_stream(s, p.first);
    s << ", ";
    print_stream(s, p.second);
    s << "}";
    return s;
}

template <class Stream>
Stream& print_stream_impl(rank<4>, Stream& s, std::nullptr_t)
{
    s << "nullptr";
    return s;
}

template <class Stream, class Optional>
auto print_stream_impl(rank<5>, Stream& s, const Optional& x)
    -> decltype(bool(Optional{*x}), x.has_value(), x.value(), void())
{
    if(x.has_value())
    {
        print_stream(s, x.value());
    }
    else
    {
        s << "nullopt";
    }
}

template <class Stream, class T>
void print_stream(Stream& s, const T& x)
{
    print_stream_impl(rank<6>{}, s, x);
}

template <class T>
const T& get_value(const T& x)
{
    return x;
}

template <class T, class Operator = nop>
struct lhs_expression;

template <class T>
lhs_expression<T> make_lhs_expression(T&& lhs);

template <class T, class Operator>
lhs_expression<T, Operator> make_lhs_expression(T&& lhs, Operator);

// NOLINTNEXTLINE
#define TEST_EXPR_BINARY_OPERATOR(op, name)                                                  \
    template <class V>                                                                       \
    friend auto operator op(self_t lhs2, V&& rhs2) /* NOLINT */                              \
    {                                                                                        \
        return make_expression(std::move(lhs2), std::forward<V>(rhs2), name{}); /* NOLINT */ \
    }

// NOLINTNEXTLINE
#define TEST_EXPR_UNARY_OPERATOR(op, name)                                      \
    friend auto operator op(self_t self) /* NOLINT */                           \
    {                                                                           \
        return make_lhs_expression(static_cast<decltype(self.lhs)&&>(self.lhs), \
                                   name{}); /* NOLINT */                        \
    }

template <class T, class U, class Operator>
struct expression
{
    using self_t = expression;
    // Capture by reference so operands of any type are captured without copies.
    T lhs; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
    U rhs; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)

    friend std::ostream& operator<<(std::ostream& s, const expression& self)
    {
        print_stream(s, self.lhs);
        s << " " << Operator::as_string() << " ";
        print_stream(s, self.rhs);
        return s;
    }

    friend decltype(auto) get_value(const expression& e) { return e.value(); }

    decltype(auto) value() const { return Operator::call(get_value(lhs), get_value(rhs)); };

    TEST_FOREACH_UNARY_OPERATORS(TEST_EXPR_UNARY_OPERATOR)
    TEST_FOREACH_BINARY_OPERATORS(TEST_EXPR_BINARY_OPERATOR)
};

// TODO: Remove rvalue references
template <class T, class U, class Operator>
expression<T, U, Operator> make_expression(T&& lhs, U&& rhs, Operator)
{
    return {std::forward<T>(lhs), std::forward<U>(rhs)};
}

// TODO: Remove rvalue reference
template <class T>
lhs_expression<T> make_lhs_expression(T&& lhs)
{
    return lhs_expression<T>{std::forward<T>(lhs)};
}

template <class T, class Operator>
lhs_expression<T, Operator> make_lhs_expression(T&& lhs, Operator)
{
    return lhs_expression<T, Operator>{std::forward<T>(lhs)};
}

template <class T, class Operator>
struct lhs_expression
{
    using self_t = lhs_expression;
    // Capture by reference so operands of any type are captured without copies.
    T lhs; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
    explicit lhs_expression(T e) : lhs(static_cast<T&&>(e)) {}

    friend std::ostream& operator<<(std::ostream& s, const lhs_expression& self)
    {
        std::string op = Operator::as_string();
        if(not op.empty())
            s << Operator::as_string() << " ";
        print_stream(s, self.lhs);
        return s;
    }

    friend decltype(auto) get_value(const lhs_expression& e) { return e.value(); }

    decltype(auto) value() const { return Operator::call(get_value(lhs)); }

    TEST_FOREACH_BINARY_OPERATORS(TEST_EXPR_BINARY_OPERATOR)
    TEST_FOREACH_UNARY_OPERATORS(TEST_EXPR_UNARY_OPERATOR)

// NOLINTNEXTLINE
#define TEST_LHS_REOPERATOR(op)                 \
    template <class U>                          \
    auto operator op(const U& rhs) const        \
    {                                           \
        return make_lhs_expression(lhs op rhs); \
    }
    TEST_LHS_REOPERATOR(+)
    TEST_LHS_REOPERATOR(-)
    TEST_LHS_REOPERATOR(*)
    TEST_LHS_REOPERATOR(/)
    TEST_LHS_REOPERATOR(%)
    TEST_LHS_REOPERATOR(&)
    TEST_LHS_REOPERATOR(|)
    TEST_LHS_REOPERATOR(^)
};

template <class F>
struct predicate
{
    std::string msg;
    F f;

    friend std::ostream& operator<<(std::ostream& s, const predicate& self)
    {
        s << self.msg;
        return s;
    }

    decltype(auto) operator()() const { return f(); }

    operator decltype(auto)() const { return f(); }
};

template <class F>
auto make_predicate(const std::string& msg, F f)
{
    return make_lhs_expression(predicate<F>{msg, std::move(f)}, function{});
}

template <class T>
std::string as_string(const T& x)
{
    std::stringstream ss;
    print_stream(ss, x);
    return ss.str();
}

template <class F>
auto make_function(const std::string& name, F f)
{
    return [=](auto&&... xs) {
        std::vector<std::string> args = {as_string(xs)...};
        return make_predicate(name + "(" + as_string(args) + ")", [=] { return f(xs...); });
    };
}

struct capture
{
    template <class T>
    auto operator->*(T&& x) const
    {
        return make_lhs_expression(std::forward<T>(x));
    }
};

enum class color
{
    reset      = 0,
    bold       = 1,
    underlined = 4,
    fg_red     = 31,
    fg_green   = 32,
    fg_yellow  = 33,
    fg_blue    = 34,
    fg_default = 39,
    bg_red     = 41,
    bg_green   = 42,
    bg_yellow  = 43,
    bg_blue    = 44,
    bg_default = 49
};
inline std::ostream& operator<<(std::ostream& os, const color& c)
{
#ifndef _WIN32
    static const bool use_color = isatty(STDOUT_FILENO) != 0;
    if(use_color)
        return os << "\033[" << static_cast<std::size_t>(c) << "m";
#else
    (void)c;
#endif
    return os;
}

inline std::atomic<int>& failures()
{
    // NOLINTNEXTLINE
    static std::atomic<int> f = 0;
    return f;
}

inline void report_failure(int n = 1) { failures() += n; }

struct failed
{
    failed(source_location ploc = source_location{}) : loc(ploc) {}

    failed(const failed&)            = delete;
    failed& operator=(const failed&) = delete;

    ~failed()
    {
        report_failure();
        if(loc.function != nullptr and *loc.function != 0)
            std::cout << loc.function << std::endl;
        if(loc.file != nullptr and *loc.file != 0)
            std::cout << loc.file << ":" << loc.line << ":" << std::endl;
        std::cout << color::bold << color::fg_red << "    FAILED: " << color::reset;
        std::cout << ss.str() << std::endl;
    }

    source_location loc;
    std::ostringstream ss;

    template <class T>
    failed& operator<<(const T& x)
    {
        ss << x;
        return *this;
    }
};

template <class T, class F>
void check_predicate(const T& x, const char* msg, F f, source_location loc = source_location{})
{
    if(not bool(x.value()))
    {
        failed(loc) << msg << " "
                    << "[ " << x << " ]";
        f();
    }
}

template <class F>
bool throws(F f)
{
    try
    {
        f();
        return false;
    }
    catch(...)
    {
        return true;
    }
}

template <class Exception, class F>
bool throws(F f, const std::string& msg = "")
{
    try
    {
        f();
        return false;
    }
    catch(const Exception& ex)
    {
        return std::string(ex.what()).find(msg) != std::string::npos;
    }
}

template <class T, class U>
auto within_abs(T px, U py, double ptol = 1e-6f)
{
    return make_function("near", [](auto x, auto y, auto tol) { return std::abs(x - y) < tol; })(
        px, py, ptol);
}

// This implements the basic globbing algorithm where `*` matches any number
// of characters(including none) and `?` matches any single character. It
// doesnt support character classes.
//
// This is a simple recursive implementation that scans the string where the
// string and pattern matches. When a `*` is found in the pattern, the
// `glob_match` function is called recursively to compare the rest of the
// pattern to the rest of the string. If the recursive call returns true,
// then we have a match. However, if it returns false, then we advance one
// character and call the recusrsive call again. This is referred to as a
// star-loop, which will consume zero or more characters.
//
// This simple recursive implementation works well for short string and
// patterns with few stars. First, it is unlikely to use many stars to glob
// test names. Secondly, using many stars is still signficantly faster than
// using the equivalent std::regex, which has a much slower time complexity.
template <class Iterator1, class Iterator2>
bool glob_match(Iterator1 start, Iterator1 last, Iterator2 pattern_start, Iterator2 pattern_last)
{
    std::tie(start, pattern_start) =
        std::mismatch(start, last, pattern_start, pattern_last, [](auto c, auto m) {
            if(m == '?')
                return true;
            // We need a loop for star, so bail and handle the loop below
            if(m == '*')
                return false;
            return c == m;
        });
    // If there is no more pattern then return true if there is no more string to match
    if(pattern_start == pattern_last)
        return start == last;
    // If the pattern is not a star then its a mismatch
    if(*pattern_start != '*')
        return false;
    // Multiple stars are the same as a single star so skip over multiple stars
    pattern_start = std::find_if(pattern_start, pattern_last, [](auto c) { return c != '*'; });
    // If the star is at the end then return true
    if(pattern_start == pattern_last)
        return true;
    // star-loop: match the rest of the pattern and text
    while(not glob_match(start, last, pattern_start, pattern_last) and start != last)
        start++;
    // If the string is empty then it means a match was never found
    return start != last;
}

using string_map = std::unordered_map<std::string, std::vector<std::string>>;

template <class Keyword>
string_map generic_parse(const std::vector<std::string>& as, Keyword keyword)
{
    string_map result;

    std::string flag;
    for(auto&& x : as)
    {
        auto f = keyword(x);
        if(f.empty())
        {
            result[flag].push_back(x);
        }
        else
        {
            flag = f.front();
            result[flag]; // Ensure the flag exists
            flag = f.back();
        }
    }
    return result;
}

using test_case = std::function<void()>;

inline auto& get_test_cases()
{
    // NOLINTNEXTLINE
    static std::vector<std::pair<std::string, test_case>> cases;
    return cases;
}

inline void add_test_case(std::string name, test_case f)
{
    get_test_cases().emplace_back(std::move(name), std::move(f));
}

struct auto_register_test_case
{
    template <class F>
    auto_register_test_case(const char* name, F f) noexcept
    {
        add_test_case(name, f);
    }
};

struct failure_error
{
};

[[noreturn]] inline void fail() { throw failure_error{}; }

struct skip_test
{
    std::string reason;
};

[[noreturn]] inline void skip(const std::string& reason = "") { throw skip_test{reason}; }

struct driver
{
    driver()
    {
        add_flag({"--help", "-h"}, "Show help");
        add_flag({"--list", "-l"}, "List all test cases");
        add_flag({"--continue", "-c"}, "Continue after failure");
        add_flag({"--quiet", "-q"}, "Don't print out extra output");
        add_arg({"--start-from", "-s"},
                "Run all test cases starting from the given test case name (or glob) in "
                "registration order, skipping the ones before it.");
    }
    struct argument
    {
        std::vector<std::string> flags = {};
        std::string help               = "";
        int nargs                      = 1;
    };

    void add_arg(const std::vector<std::string>& flags, const std::string& help = "")
    {
        arguments.push_back(argument{flags, help, 1});
    }

    void add_flag(const std::vector<std::string>& flags, const std::string& help = "")
    {
        arguments.push_back(argument{flags, help, 0});
    }

    static void wrap(std::ostream& os,
                     const std::string& text,
                     const std::string& prefix = "",
                     unsigned int line_length  = 80)
    {
        std::istringstream iss(text);
        std::string line = prefix;
        do
        {
            std::string word;
            iss >> word;
            if(line.length() + word.length() > line_length)
            {
                os << line << std::endl;
                line = prefix;
            }
            line += word + " ";
        } while(iss);
        if(not line.empty())
            os << line << std::endl;
    }

    void show_help(const std::string& exe) const
    {
        const std::string prefix = "    ";
        std::cout << std::endl;
        std::cout << color::fg_yellow << "USAGE:" << color::reset << std::endl;
        std::cout << "    ";
        std::cout << exe << " <test-case>... <options>" << std::endl;
        std::cout << std::endl;

        std::cout << color::fg_yellow << "ARGS:" << color::reset << std::endl;
        std::cout << "    ";
        std::cout << color::fg_green << "<test-case>..." << color::reset;
        std::cout << std::endl;

        wrap(std::cout,
             "Test cases to run. A test case can be either the exact test case name or a glob. A "
             "glob expression uses a '*' to select zero or more characters or a '?' to select any "
             "single character.",
             prefix + prefix);

        std::cout << std::endl;
        std::cout << color::fg_yellow << "OPTIONS:" << color::reset << std::endl;
        for(auto&& arg : arguments)
        {
            std::cout << color::fg_green;
            std::string arg_prefix = prefix;
            for(const std::string& a : arg.flags)
            {
                std::cout << arg_prefix;
                std::cout << a;
                arg_prefix = ", ";
            }
            std::cout << color::reset << std::endl;
            wrap(std::cout, arg.help, prefix + prefix);
        }
    }

    std::ostream& out() const
    {
        struct null_buffer : std::streambuf
        {
            virtual int overflow(int c) override { return c; }
        };
        static null_buffer buffer;
        static std::ostream null_stream(&buffer);
        if(quiet)
            return null_stream;
        return std::cout;
    }

    string_map parse(int argc, const char* argv[]) const
    {
        std::vector<std::string> args(argv + 1, argv + argc);
        string_map keys;
        for(auto&& arg : arguments)
        {
            for(auto&& flag : arg.flags)
            {
                keys[flag] = {arg.flags.front()};
                if(arg.nargs == 0)
                    keys[flag].push_back("");
            }
        }
        auto result = generic_parse(args, [&](auto&& s) -> std::vector<std::string> {
            if(keys.count(s) > 0)
                return keys[s];
            else
                return {};
        });
        result["__exe__"].push_back(argv[0]);
        return result;
    }

    static std::string create_command(const string_map& args)
    {
        std::stringstream ss;
        ss << args.at("__exe__").front();
        if(args.count("") > 0)
        {
            for(auto&& arg : args.at(""))
                ss << " \"" << arg << "\"";
        }
        for(auto&& p : args)
        {
            if(p.first == "__exe__")
                continue;
            if(p.first.empty())
                continue;
            ss << " " << p.first;
            for(auto&& arg : p.second)
                ss << " \"" << arg << "\"";
        }
        return ss.str();
    }

    static std::string fork(const std::string& name, string_map args)
    {
        std::string msg;
        args[""] = {name};
        args.erase("--continue");
        args.erase("--start-from");
        args["--quiet"];
        auto cmd = create_command(args);
        auto r   = std::system(cmd.c_str()); // NOLINT
        if(r != 0)
            msg = "Exited with " + std::to_string(r);
        return msg;
    }

    static std::vector<std::pair<std::string, test_case>> glob_tests(const std::string& pattern)
    {
        std::vector<std::pair<std::string, test_case>> result;
        std::copy_if(get_test_cases().begin(),
                     get_test_cases().end(),
                     std::back_inserter(result),
                     [&](auto&& p) {
                         return glob_match(
                             p.first.begin(), p.first.end(), pattern.begin(), pattern.end());
                     });
        return result;
    }

    void run_test_case(const std::string& name, const test_case& f, const string_map& args)
    {
        ran++;
        out() << color::fg_green << "[   RUN    ] " << color::reset << color::bold << name
              << color::reset << std::endl;
        std::string msg;
        auto start = std::chrono::steady_clock::now();
        if(args.count("--continue") > 0)
        {
            msg = fork(name, args);
        }
        else
        {
            try
            {
                failures() = 0;
                f();
            }
            catch(const skip_test& s)
            {
                skipped.push_back({name, s.reason});
                out() << color::fg_yellow << "[ SKIPPED  ] " << color::reset << color::bold << name
                      << color::reset;
                if(not s.reason.empty())
                    out() << ": " << color::fg_yellow << s.reason << color::reset;
                out() << std::endl;
                return;
            }
            // cppcheck-suppress migraphx-EmptyCatchStatement
            catch(const failure_error&)
            {
            }
#ifdef _WIN32
            // Windows ends the test without showing the message of an uncaught exception
            catch(const std::exception& e)
            {
                out() << color::fg_red << "[  ERROR   ] " << color::reset
                      << "Uncaught exception: " << e.what() << std::endl;
                throw;
            }
#endif
        }
        auto finish = std::chrono::steady_clock::now();
        auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(finish - start)
                .count();
        if(msg.empty() and failures() != 0)
        {
            if(failures() == 1)
                msg = "Test failure";
            else
                msg = std::to_string(failures()) + " test failures";
        }
        if(msg.empty())
        {
            out() << color::fg_green << "[ COMPLETE ] " << color::reset;
        }
        else
        {
            failed.push_back(name);
            out() << color::fg_red << "[  FAILED  ] " << color::reset;
        }
        out() << color::bold << name << color::reset;
        out() << color::fg_blue << " (" << elapsed_ms << "ms)" << color::reset;
        if(not msg.empty())
            out() << ": " << color::fg_yellow << msg << color::reset;
        out() << std::endl;
    }

    template <class Range>
    void run_test_cases(Range&& cases, const string_map& args)
    {
        if(on_selected_cases and args.count("--continue") == 0)
        {
            std::vector<std::string> selected_cases;
            std::transform(cases.begin(),
                           cases.end(),
                           std::back_inserter(selected_cases),
                           [](const auto& p) { return p.first; });
            on_selected_cases(selected_cases);
        }
        for(auto&& p : cases)
            run_test_case(p.first, p.second, args);
    }

    // NOLINTNEXTLINE(readability-function-size)
    void run(int argc, const char* argv[])
    {
        auto args = parse(argc, argv);
        if(args.count("--help") > 0)
        {
            show_help(args.at("__exe__").front());
            return;
        }
        if(args.count("--list") > 0)
        {
            for(auto&& tc : get_test_cases())
                out() << tc.first << std::endl;
            return;
        }

        if(args.count("--quiet") > 0)
            quiet = true;

        auto cases = args[""];
        if(args.count("--start-from") > 0 and not args.at("--start-from").empty())
        {
            const auto& start = args.at("--start-from").front();
            auto&& all        = get_test_cases();
            auto it           = std::find_if(all.begin(), all.end(), [&](const auto& tc) {
                return tc.first == start or
                       glob_match(tc.first.begin(), tc.first.end(), start.begin(), start.end());
            });
            if(it == all.end())
            {
                out() << color::fg_red << "[  ERROR   ] Start-from test case '" << start
                      << "' not found." << color::reset << std::endl;
                std::exit(1);
            }
            std::vector<std::pair<std::string, test_case>> resumed(it, all.end());
            run_test_cases(resumed, args);
        }
        else if(cases.empty())
        {
            run_test_cases(get_test_cases(), args);
        }
        else
        {
            std::unordered_map<std::string, test_case> m(get_test_cases().begin(),
                                                         get_test_cases().end());

            for(auto&& iname : cases)
            {
                std::vector<std::pair<std::string, test_case>> found_cases;
                for(auto&& pattern : get_case_names(iname))
                {
                    auto f = m.find(pattern);
                    if(f == m.end())
                    {
                        found_cases = glob_tests(pattern);
                    }
                    else
                    {
                        found_cases.push_back(*f);
                    }
                }
                if(found_cases.empty())
                {
                    out() << color::fg_red << "[  ERROR   ] Test case '" << iname << "' not found."
                          << color::reset << std::endl;
                    failed.push_back(iname);
                }
                run_test_cases(found_cases, args);
            }
        }
        out() << color::fg_green << "[==========] " << color::fg_yellow << ran << " tests ran"
              << color::reset << std::endl;
        if(not skipped.empty())
        {
            out() << color::fg_yellow << "[ SKIPPED  ] " << skipped.size() << " tests skipped"
                  << color::reset << std::endl;
            for(auto&& skip_info : skipped)
            {
                out() << color::fg_yellow << "[ SKIPPED  ] " << skip_info.first << color::reset;
                if(not skip_info.second.empty())
                    out() << ": " << color::fg_yellow << skip_info.second << color::reset;
                out() << std::endl;
            }
        }
        if(not failed.empty())
        {
            out() << color::fg_red << "[  FAILED  ] " << color::fg_yellow << failed.size()
                  << " tests failed" << color::reset << std::endl;
            for(auto&& name : failed)
                out() << color::fg_red << "[  FAILED  ] " << color::fg_yellow << name
                      << color::reset << std::endl;
            std::exit(1);
        }
    }

    std::function<void(const std::vector<std::string>&)> on_selected_cases = nullptr;
    std::function<std::vector<std::string>(const std::string&)> get_case_names =
        [](const std::string& name) -> std::vector<std::string> { return {name}; };
    std::vector<argument> arguments = {};
    std::vector<std::string> failed = {};
    std::vector<std::pair<std::string, std::string>> skipped = {};
    std::size_t ran                 = 0;
    bool quiet                      = false;
};

inline void run(int argc, const char* argv[])
{
    driver d{};
    d.run(argc, argv);
}

} // namespace test

// NOLINTNEXTLINE
#define TEST_CAPTURE(...) test::capture{}->*__VA_ARGS__

#ifdef _WIN32
// NOLINTNEXTLINE
#define TEST_PRETTY_FUNCTION __FUNCSIG__
#else
// NOLINTNEXTLINE
#define TEST_PRETTY_FUNCTION __PRETTY_FUNCTION__
#endif

// NOLINTNEXTLINE
#define TEST_SOURCE_LOCATION \
    test::source_location { TEST_PRETTY_FUNCTION, __FILE__, __LINE__ }

// NOLINTNEXTLINE
#define CHECK(...) \
    test::check_predicate(TEST_CAPTURE(__VA_ARGS__), #__VA_ARGS__, [] {}, TEST_SOURCE_LOCATION)

// NOLINTNEXTLINE
#define EXPECT(...)        \
    test::check_predicate( \
        TEST_CAPTURE(__VA_ARGS__), #__VA_ARGS__, &test::fail, TEST_SOURCE_LOCATION)

// NOLINTNEXTLINE
#define STATUS(...) EXPECT((__VA_ARGS__) == 0)

// NOLINTNEXTLINE
#define TEST_CAT(x, ...) TEST_PRIMITIVE_CAT(x, __VA_ARGS__)
// NOLINTNEXTLINE
#define TEST_PRIMITIVE_CAT(x, ...) x##__VA_ARGS__

// NOLINTNEXTLINE
#define TEST_CASE_REGISTER(...)                                                       \
    static test::auto_register_test_case TEST_CAT(register_test_case_, __COUNTER__) = \
        test::auto_register_test_case(#__VA_ARGS__, &__VA_ARGS__);

// NOLINTNEXTLINE
#define TEST_CASE(...)              \
    static void __VA_ARGS__();      \
    TEST_CASE_REGISTER(__VA_ARGS__) \
    static void __VA_ARGS__()

// NOLINTNEXTLINE
#define TEST_CASE_SKIP(name, reason)                           \
    static void name##_body();                                 \
    static void name()                                         \
    {                                                          \
        (void)&name##_body; /* to avoid unused func warning */ \
        test::skip(reason);                                    \
    }                                                          \
    TEST_CASE_REGISTER(name)                                   \
    static void name##_body()

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wglobal-constructors"
#endif

#endif
