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
#include <migraphx/gpu/time_op.hpp>
#include <migraphx/gpu/compile_hip_code_object.hpp>
#include <migraphx/gpu/code_object_op.hpp>
#include <migraphx/gpu/context.hpp>
#include <migraphx/gpu/hip.hpp>
#include <migraphx/gpu/kernel.hpp>
#include <migraphx/manage_ptr.hpp>
#include <migraphx/program.hpp>
#include <migraphx/generate.hpp>
#include <migraphx/errors.hpp>
#include <migraphx/make_op.hpp>
#include <migraphx/reflect.hpp>
#include <migraphx/serialize.hpp>
#include <migraphx/stringutils.hpp>
#include <test.hpp>
#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

// Identity op that sleeps on the host, so a candidate's measured time is deterministic
struct sleep_op
{
    std::size_t usec = 0;
    // The first slow_launches launches sleep for slow_usec instead, like a transiently slow GPU
    std::size_t slow_launches = 0;
    std::size_t slow_usec     = 0;
    std::shared_ptr<std::size_t> launches{};
    // Input of each launch, kept alive so separately generated inputs never share an address
    std::shared_ptr<std::vector<migraphx::argument>> launch_inputs{};

    template <class Self, class F>
    static auto reflect(Self& self, F f)
    {
        return migraphx::pack(f(self.usec, "usec"),
                              f(self.slow_launches, "slow_launches"),
                              f(self.slow_usec, "slow_usec"));
    }

    std::string name() const { return "test::sleep"; }

    migraphx::shape compute_shape(std::vector<migraphx::shape> inputs) const
    {
        return inputs.front();
    }

    migraphx::argument
    compute(migraphx::context&, const migraphx::shape&, std::vector<migraphx::argument> args) const
    {
        if(launches)
            ++(*launches);
        if(launch_inputs)
            launch_inputs->push_back(args.front());
        const bool slow = launches != nullptr and *launches <= slow_launches;
        std::this_thread::sleep_for(std::chrono::microseconds{slow ? slow_usec : usec});
        return args.front();
    }
};

// Benchmark candidate that runs for `usec` microseconds and is identified by its solution id
struct test_candidate
{
    std::size_t usec = 0;
    int id           = 0;
    bool fail        = false;
    // Makes the first launches of the candidate's programs slower, see sleep_op
    std::size_t slow_launches                     = 0;
    std::size_t slow_usec                         = 0;
    std::unordered_map<std::string, double> fills = {};
    // Size of an unused int8 parameter, like a solution's scratch; zero adds none
    std::size_t scratch = 0;
    // Counts make_program calls to observe which candidates each benchmark pass builds
    std::shared_ptr<std::size_t> programs_built = std::make_shared<std::size_t>(0);
    std::shared_ptr<std::size_t> launches       = std::make_shared<std::size_t>(0);
    std::shared_ptr<std::vector<migraphx::argument>> launch_inputs =
        std::make_shared<std::vector<migraphx::argument>>();
    // Key and shape of each argument the benchmark had this candidate generate
    std::shared_ptr<std::vector<std::pair<std::string, migraphx::shape>>> generated =
        std::make_shared<std::vector<std::pair<std::string, migraphx::shape>>>();
    // Trace output, to observe which candidates the precise pass times
    std::shared_ptr<std::stringstream> log = std::make_shared<std::stringstream>();

    // Keys as compile_ops builds them: the fill value, or "random", then the parameter name
    std::vector<std::pair<std::string, migraphx::shape>>
    generate_argument_keys(const migraphx::program& p) const
    {
        const auto* mm = p.get_main_module();
        auto names     = mm->get_parameter_names();
        std::vector<std::pair<std::string, migraphx::shape>> keys;
        std::transform(names.begin(), names.end(), std::back_inserter(keys), [&](const auto& name) {
            auto s    = mm->get_parameter_shape(name);
            auto fill = fills.find(s.type_string() + migraphx::shape::to_sizes_string({s}));
            auto tag =
                fill == fills.end() ? std::string{"random"} : migraphx::to_hex_float(fill->second);
            return std::make_pair(tag + ":" + name, s);
        });
        return keys;
    }

    migraphx::argument generate_argument(migraphx::gpu::context& ctx,
                                         const std::string& key,
                                         const migraphx::shape& s) const
    {
        generated->emplace_back(key, s);
        auto tag = key.substr(0, key.find(':'));
        if(tag == "random")
            return migraphx::gpu::gpu_generate_random(ctx, s, std::hash<std::string>{}(key));
        return migraphx::gpu::to_gpu(migraphx::fill_argument(s, std::stod(tag)));
    }

    migraphx::program make_program() const
    {
        if(fail)
            MIGRAPHX_THROW("test candidate failure");
        ++(*programs_built);
        migraphx::program p;
        auto* mm = p.get_main_module();
        auto x   = mm->add_parameter("x", {migraphx::shape::float_type, {4}});
        if(scratch > 0)
            mm->add_parameter("scratch", {migraphx::shape::int8_type, {scratch}});
        mm->add_return({mm->add_instruction(
            sleep_op{usec, slow_launches, slow_usec, launches, launch_inputs}, x)});
        return p;
    }

    migraphx::tracer trace() const { return {*log}; }

    migraphx::value solution() const { return id; }

    void before_run(const migraphx::program&) const {}
};

static migraphx::gpu::adaptive_topk_benchmark small_adaptive_benchmark(std::size_t top_k)
{
    migraphx::gpu::adaptive_topk_benchmark bench;
    bench.top_k              = top_k;
    bench.precise_ms         = 5;
    bench.coarse_ms          = 2;
    bench.precise_min_bundle = 1;
    bench.max_runs           = 4;
    return bench;
}

TEST_CASE(simple_benchmark_picks_fastest)
{
    migraphx::gpu::context ctx{};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {
        test_candidate{2000, 0}, test_candidate{100, 1}, test_candidate{1000, 2}};
    migraphx::gpu::simple_benchmark bench{/* bundle */ 1, /* nruns */ 4};
    const auto& winner = bench.run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
}

TEST_CASE(simple_benchmark_no_candidates_throws)
{
    migraphx::gpu::context ctx{};
    std::vector<migraphx::gpu::benchmark_candidate> candidates;
    EXPECT(test::throws([&] { migraphx::gpu::simple_benchmark{}.run(ctx, candidates); }));
}

TEST_CASE(adaptive_benchmark_picks_fastest)
{
    migraphx::gpu::context ctx{};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {
        test_candidate{2000, 0}, test_candidate{100, 1}, test_candidate{1000, 2}};
    const auto& winner = small_adaptive_benchmark(2).run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
}

TEST_CASE(adaptive_benchmark_no_candidates_throws)
{
    migraphx::gpu::context ctx{};
    std::vector<migraphx::gpu::benchmark_candidate> candidates;
    EXPECT(test::throws([&] { small_adaptive_benchmark(2).run(ctx, candidates); }));
}

TEST_CASE(adaptive_benchmark_skips_failed_candidates)
{
    migraphx::gpu::context ctx{};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {
        test_candidate{0, 0, true}, test_candidate{100, 1}, test_candidate{1000, 2}};
    const auto& winner = small_adaptive_benchmark(2).run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
}

TEST_CASE(adaptive_benchmark_all_failed_throws)
{
    migraphx::gpu::context ctx{};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {test_candidate{0, 0, true},
                                                                  test_candidate{0, 1, true}};
    EXPECT(test::throws([&] { small_adaptive_benchmark(2).run(ctx, candidates); }));
}

TEST_CASE(adaptive_benchmark_only_times_top_k_precisely)
{
    migraphx::gpu::context ctx{};
    test_candidate fast{100, 1};
    test_candidate mid{1000, 2};
    test_candidate slow{2000, 3};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {slow, fast, mid};
    const auto& winner = small_adaptive_benchmark(1).run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
    EXPECT(fast.log->str().find("Precise solution") != std::string::npos);
    EXPECT(mid.log->str().find("Precise solution") == std::string::npos);
    EXPECT(slow.log->str().find("Precise solution") == std::string::npos);
    // The precise pass reuses the program fast was coarse timed with
    EXPECT(*fast.programs_built == 1);
    EXPECT(*mid.programs_built == 1);
    EXPECT(*slow.programs_built == 1);
}

TEST_CASE(adaptive_benchmark_top_k_zero_times_all_precisely)
{
    migraphx::gpu::context ctx{};
    test_candidate fast{100, 1};
    test_candidate slow{1000, 2};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {slow, fast};
    const auto& winner = small_adaptive_benchmark(0).run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
    EXPECT(*fast.programs_built == 1);
    EXPECT(*slow.programs_built == 1);
}

TEST_CASE(adaptive_benchmark_measures_a_candidate_whose_estimate_misses_the_top_k)
{
    migraphx::gpu::context ctx{};
    test_candidate steady{300, 1};
    test_candidate transient{100, 2};
    // The warmup and the estimate are slower than steady, the later runs are faster
    transient.slow_launches                                    = 2;
    transient.slow_usec                                        = 500;
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {steady, transient};
    auto bench                                                 = small_adaptive_benchmark(1);
    bench.coarse_max_runs                                      = 4;
    const auto& winner                                         = bench.run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 2);
}

TEST_CASE(adaptive_benchmark_zero_coarse_max_runs_throws)
{
    migraphx::gpu::context ctx{};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {test_candidate{100, 1}};
    auto bench                                                 = small_adaptive_benchmark(1);
    bench.coarse_max_runs                                      = 0;
    EXPECT(test::throws([&] { bench.run(ctx, candidates); }));
}

TEST_CASE(adaptive_benchmark_does_not_precisely_time_candidates_far_behind_the_best)
{
    migraphx::gpu::context ctx{};
    test_candidate fast{100, 1};
    test_candidate slow{2000, 2};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {fast, slow};
    const auto& winner = small_adaptive_benchmark(2).run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
    EXPECT(fast.log->str().find("Precise solution") != std::string::npos);
    EXPECT(slow.log->str().find("Precise solution") == std::string::npos);
}

TEST_CASE(adaptive_benchmark_precisely_times_candidates_close_to_the_best)
{
    migraphx::gpu::context ctx{};
    test_candidate fast{100, 1};
    test_candidate near_best{150, 2};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {fast, near_best};
    (void)small_adaptive_benchmark(2).run(ctx, candidates);
    EXPECT(fast.log->str().find("Precise solution") != std::string::npos);
    EXPECT(near_best.log->str().find("Precise solution") != std::string::npos);
}

TEST_CASE(adaptive_benchmark_precise_pass_reuses_the_coarse_programs_of_the_top_k)
{
    migraphx::gpu::context ctx{};
    test_candidate fast{100, 1};
    test_candidate near_best{150, 2};
    test_candidate slow{1000, 3};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {slow, fast, near_best};
    (void)small_adaptive_benchmark(2).run(ctx, candidates);
    EXPECT(fast.log->str().find("Precise solution") != std::string::npos);
    EXPECT(near_best.log->str().find("Precise solution") != std::string::npos);
    // slow is pushed out of the top_k by near_best
    EXPECT(slow.log->str().find("Precise solution") == std::string::npos);
    EXPECT(*fast.programs_built == 1);
    EXPECT(*near_best.programs_built == 1);
    EXPECT(*slow.programs_built == 1);
}

TEST_CASE(simple_benchmark_shares_inputs_between_candidates_with_the_same_fill)
{
    migraphx::gpu::context ctx{};
    migraphx::shape s{migraphx::shape::float_type, {4}};
    test_candidate random{100, 1};
    test_candidate random_again{100, 2};
    test_candidate filled{100, 3};
    filled.fills = {{s.type_string() + migraphx::shape::to_sizes_string({s}), 3}};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {random, random_again, filled};
    (void)migraphx::gpu::simple_benchmark{/* bundle */ 1, /* nruns */ 2}.run(ctx, candidates);
    EXPECT(random.launch_inputs->front().data() == random_again.launch_inputs->front().data());
    EXPECT(random.launch_inputs->front().data() != filled.launch_inputs->front().data());
}

TEST_CASE(adaptive_benchmark_shares_inputs_between_candidates_with_the_same_fill)
{
    migraphx::gpu::context ctx{};
    migraphx::shape s{migraphx::shape::float_type, {4}};
    test_candidate random{100, 1};
    test_candidate random_again{100, 2};
    test_candidate filled{100, 3};
    filled.fills = {{s.type_string() + migraphx::shape::to_sizes_string({s}), 3}};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {random, random_again, filled};
    (void)small_adaptive_benchmark(3).run(ctx, candidates);
    EXPECT(random.launch_inputs->front().data() == random_again.launch_inputs->front().data());
    EXPECT(random.launch_inputs->front().data() != filled.launch_inputs->front().data());
}

TEST_CASE(adaptive_benchmark_zero_cutoff_factor_precisely_times_every_top_k_candidate)
{
    migraphx::gpu::context ctx{};
    test_candidate fast{100, 1};
    test_candidate slow{2000, 2};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {fast, slow};
    auto bench                                                 = small_adaptive_benchmark(2);
    bench.coarse_cutoff_factor                                 = 0;
    const auto& winner                                         = bench.run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
    EXPECT(fast.log->str().find("Precise solution") != std::string::npos);
    EXPECT(slow.log->str().find("Precise solution") != std::string::npos);
}

TEST_CASE(simple_benchmark_regenerates_a_shared_argument_whose_shape_differs)
{
    migraphx::gpu::context ctx{};
    test_candidate small{100, 1};
    small.scratch = 16;
    test_candidate large{100, 2};
    large.scratch                                              = 32;
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {small, large};
    (void)migraphx::gpu::simple_benchmark{/* bundle */ 1, /* nruns */ 2}.run(ctx, candidates);
    EXPECT(small.generated->size() == 2);
    // large reuses x, but not the scratch, whose key matches and whose shape does not
    EXPECT(large.generated->size() == 1);
    EXPECT(large.generated->front().second == migraphx::shape{migraphx::shape::int8_type, {32}});
}

static const char* const busy_kernel_src = R"__migraphx__(
#include <migraphx/kernels/index.hpp>
#include <args.hpp>

using namespace migraphx;

extern "C" {
__global__ void kernel(void* x, void* y)
{
    make_tensors()(x, y)([](auto xt, auto yt) __device__ {
        auto idx = make_index();
        for(index_int i = idx.global; i < xt.get_shape().elements(); i += idx.nglobal())
        {
            auto v = xt[i];
            for(int j = 0; j < ITERATIONS; j++)
                v = v * 0.999f + 0.001f;
            yt[i] = v;
        }
    });
}
}

int main() {}
)__migraphx__";

static migraphx::shape busy_shape() { return {migraphx::shape::float_type, {64 * 256}}; }

// A kernel whose time grows with iterations
static migraphx::operation compile_busy_kernel(int iterations,
                                               std::size_t global = busy_shape().elements())
{
    migraphx::gpu::hip_compile_options options;
    options.global = global;
    options.local  = 256;
    options.inputs = {busy_shape(), busy_shape()};
    options.output = busy_shape();
    options.emplace_param("-DITERATIONS=" + std::to_string(iterations));
    migraphx::gpu::context ctx;
    return migraphx::gpu::compile_hip_code_object(ctx, busy_kernel_src, options);
}

static const migraphx::operation& fast_kernel()
{
    static const auto op = compile_busy_kernel(1);
    return op;
}

static const migraphx::operation& slow_kernel()
{
    static const auto op = compile_busy_kernel(20000);
    return op;
}

// A fast kernel with a partial last workgroup, which a graph node cannot launch
static const migraphx::operation& partial_workgroup_kernel()
{
    static const auto op = compile_busy_kernel(1, busy_shape().elements() - 128);
    return op;
}

// Benchmark candidate that launches a real kernel on a load of its scratch, optionally zeroed first
struct kernel_candidate
{
    migraphx::operation code_object;
    int id    = 0;
    bool fill = false;
    // Trace output, to observe whether the candidate was timed as a graph
    std::shared_ptr<std::stringstream> log = std::make_shared<std::stringstream>();

    std::vector<std::pair<std::string, migraphx::shape>>
    generate_argument_keys(const migraphx::program& p) const
    {
        const auto* mm = p.get_main_module();
        auto names     = mm->get_parameter_names();
        std::vector<std::pair<std::string, migraphx::shape>> keys;
        std::transform(names.begin(), names.end(), std::back_inserter(keys), [&](const auto& name) {
            return std::make_pair(name, mm->get_parameter_shape(name));
        });
        return keys;
    }

    migraphx::argument generate_argument(migraphx::gpu::context& ctx,
                                         const std::string& key,
                                         const migraphx::shape& s) const
    {
        return migraphx::gpu::gpu_generate_random(ctx, s, std::hash<std::string>{}(key));
    }

    migraphx::program make_program() const
    {
        migraphx::program p;
        auto* mm     = p.get_main_module();
        auto x       = mm->add_parameter("x", busy_shape());
        auto scratch = mm->add_parameter(
            "scratch", migraphx::shape{migraphx::shape::int8_type, {busy_shape().bytes()}});
        auto y = mm->add_instruction(
            migraphx::make_op("load", {{"shape", migraphx::to_value(busy_shape())}, {"offset", 0}}),
            scratch);
        if(fill)
            y = mm->add_instruction(migraphx::make_op("hip::fill", {{"value", 0}}), y);
        mm->add_return({mm->add_instruction(code_object, x, y)});
        return p;
    }

    migraphx::tracer trace() const { return {*log}; }

    migraphx::value solution() const { return id; }

    void before_run(const migraphx::program&) const {}
};

static bool timed_as_graph(const kernel_candidate& c)
{
    return c.log->str().find("Timing as a HIP graph") != std::string::npos;
}

TEST_CASE(simple_benchmark_times_kernel_candidates_as_a_graph)
{
    migraphx::gpu::context ctx{};
    kernel_candidate slow{slow_kernel(), 0};
    kernel_candidate fast{fast_kernel(), 1};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {slow, fast};
    const auto& winner =
        migraphx::gpu::simple_benchmark{/* bundle */ 4, /* nruns */ 4}.run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
    EXPECT(timed_as_graph(slow));
    EXPECT(timed_as_graph(fast));
}

TEST_CASE(adaptive_benchmark_times_fill_and_load_candidates_as_a_graph)
{
    migraphx::gpu::context ctx{};
    kernel_candidate slow{slow_kernel(), 0, true};
    kernel_candidate fast{fast_kernel(), 1, true};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {slow, fast};
    const auto& winner = small_adaptive_benchmark(2).run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
    EXPECT(timed_as_graph(slow));
    EXPECT(timed_as_graph(fast));
}

TEST_CASE(adaptive_benchmark_host_times_every_candidate_when_one_is_not_a_kernel)
{
    migraphx::gpu::context ctx{};
    kernel_candidate slow{slow_kernel(), 0};
    kernel_candidate fast{fast_kernel(), 1};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {
        slow, fast, test_candidate{5000, 2}};
    const auto& winner = small_adaptive_benchmark(3).run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
    EXPECT(not timed_as_graph(slow));
    EXPECT(not timed_as_graph(fast));
}

TEST_CASE(adaptive_benchmark_host_times_every_candidate_when_one_has_a_partial_workgroup)
{
    migraphx::gpu::context ctx{};
    kernel_candidate slow{slow_kernel(), 0};
    kernel_candidate fast{partial_workgroup_kernel(), 1};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {slow, fast};
    const auto& winner = small_adaptive_benchmark(2).run(ctx, candidates);
    EXPECT(winner.solution().to<int>() == 1);
    EXPECT(not timed_as_graph(slow));
    EXPECT(not timed_as_graph(fast));
}

// Graph timing builds its nodes with add_to_graph, so a cluster kernel's node must carry the
// cluster size; without it the workgroups run as separate size-1 clusters and wait forever
TEST_CASE(kernel_graph_node_carries_the_cluster_size)
{
    using graph_ptr = MIGRAPHX_MANAGE_PTR(hipGraph_t, hipGraphDestroy);
    const auto& co  = migraphx::any_cast<migraphx::gpu::code_object_op>(fast_kernel());
    migraphx::gpu::kernel k{co.code_object, co.symbol_name};
    k.set_cluster_size(2);
    hipGraph_t raw_graph = nullptr;
    EXPECT(hipGraphCreate(&raw_graph, 0) == hipSuccess);
    graph_ptr graph{raw_graph};
    // The node is only inspected, never launched, so zeroed pointer arguments are enough
    migraphx::gpu::graph_kernargs kernargs{std::vector<char>(2 * sizeof(void*))};
    auto node = k.add_to_graph(graph.get(), {}, co.global, co.local, kernargs);
    hipLaunchAttributeValue value{};
    EXPECT(hipGraphKernelNodeGetAttribute(node, hipLaunchAttributeClusterDimension, &value) ==
           hipSuccess);
    EXPECT(value.clusterDim.x == 2);
    EXPECT(value.clusterDim.y == 1);
    EXPECT(value.clusterDim.z == 1);
}

TEST_CASE(kernel_graph_node_rejects_a_partial_cluster_and_leaves_the_graph_unchanged)
{
    using graph_ptr = MIGRAPHX_MANAGE_PTR(hipGraph_t, hipGraphDestroy);
    const auto& co  = migraphx::any_cast<migraphx::gpu::code_object_op>(fast_kernel());
    migraphx::gpu::kernel k{co.code_object, co.symbol_name};
    k.set_cluster_size(2);
    hipGraph_t raw_graph = nullptr;
    EXPECT(hipGraphCreate(&raw_graph, 0) == hipSuccess);
    graph_ptr graph{raw_graph};
    migraphx::gpu::graph_kernargs kernargs{std::vector<char>(2 * sizeof(void*))};
    // 3 workgroups cannot form clusters of 2
    EXPECT(
        test::throws([&] { k.add_to_graph(graph.get(), {}, 3 * co.local, co.local, kernargs); }));
    std::size_t nodes = 1;
    EXPECT(hipGraphGetNodes(graph.get(), nullptr, &nodes) == hipSuccess);
    EXPECT(nodes == 0);
}

TEST_CASE(simple_benchmark_rejects_a_bundle_below_one_for_kernel_candidates)
{
    migraphx::gpu::context ctx{};
    std::vector<migraphx::gpu::benchmark_candidate> candidates = {
        kernel_candidate{fast_kernel(), 0}};
    EXPECT(test::throws([&] {
        migraphx::gpu::simple_benchmark{/* bundle */ 0, /* nruns */ 2}.run(ctx, candidates);
    }));
}

TEST_CASE(time_loop_runs_the_bundle_and_runs_of_each_call)
{
    migraphx::gpu::context ctx{};
    for(auto [bundle, nruns] : {std::pair{1, 1}, std::pair{4, 3}, std::pair{2, 5}})
    {
        int calls = 0;
        (void)migraphx::gpu::time_loop(ctx, bundle, nruns, [&] { ++calls; });
        // One warmup call, then bundle calls per run
        EXPECT(calls == 1 + bundle * nruns);
    }
}

int main(int argc, const char* argv[]) { test::run(argc, argv); }
