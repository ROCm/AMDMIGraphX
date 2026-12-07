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

#include <onnx_test.hpp>
#include <migraphx/iterator_for.hpp>
#include <migraphx/value_origin.hpp>

namespace {

using origin_at = std::pair<migraphx::instruction_ref, migraphx::value_origin>;

std::vector<origin_at> all_origins(migraphx::program& p)
{
    std::vector<origin_at> result;
    for(auto* mod : p.get_modules())
        for(auto ins : migraphx::iterator_for(*mod))
            for(const auto& origin : ins->get_value_origins())
                result.emplace_back(ins, origin);
    return result;
}

origin_at find_origin(migraphx::program& p, const std::string& scope, const std::string& name)
{
    auto all = all_origins(p);
    auto it  = std::find_if(all.begin(), all.end(), [&](const origin_at& o) {
        return o.second.scope == scope and o.second.name == name;
    });
    EXPECT(it != all.end());
    return *it;
}

migraphx::program read_with_symbols(const std::string& name)
{
    migraphx::onnx_options options;
    options.use_debug_symbols = true;
    return read_onnx(name, options);
}

} // namespace

TEST_CASE(value_origin_names_every_node_output)
{
    auto p = read_with_symbols("conv_relu_maxpool_test.onnx");
    // Conv makes several instructions (convolution, broadcast, add); only the one that is the
    // ONNX value "3" is named.
    EXPECT(all_origins(p).size() == 6);
    for(const std::string name : {"0", "1", "2"})
    {
        auto [ins, origin] = find_origin(p, "main", name);
        EXPECT(ins->name() == "@param");
        EXPECT(origin.status == migraphx::value_origin_status::verified_value);
        EXPECT(origin.output_index == 0);
        EXPECT(origin.producer == "input");
    }
    auto [conv, conv_origin] = find_origin(p, "main", "3");
    EXPECT(conv->name() == "add");
    EXPECT(conv_origin.status == migraphx::value_origin_status::verified_value);
    EXPECT(conv_origin.producer == "migx_uid:main_Conv_3");
    EXPECT(find_origin(p, "main", "4").first->name() == "relu");
    EXPECT(find_origin(p, "main", "5").first->name() == "pooling");
}

TEST_CASE(value_origin_is_off_without_debug_symbols)
{
    auto p = read_onnx("conv_relu_maxpool_test.onnx");
    EXPECT(all_origins(p).empty());
}

TEST_CASE(value_origin_numbers_the_outputs_of_a_node)
{
    auto p = read_with_symbols("topk_attrk_test.onnx");
    auto [val, val_origin] = find_origin(p, "main", "val");
    auto [ind, ind_origin] = find_origin(p, "main", "indices");
    EXPECT(val_origin.output_index == 0);
    EXPECT(ind_origin.output_index == 1);
    EXPECT(val != ind);
    EXPECT(val_origin.producer == ind_origin.producer);
}

TEST_CASE(value_origin_numbers_the_outputs_of_split)
{
    auto p = read_with_symbols("split_test.onnx");
    std::size_t index = 0;
    for(const std::string name : {"y1", "y2", "y3"})
    {
        auto [ins, origin] = find_origin(p, "main", name);
        EXPECT(origin.output_index == index++);
        EXPECT(ins->name() == "slice");
    }
}

TEST_CASE(value_origin_names_values_of_subgraphs_by_scope)
{
    auto p = read_with_symbols("if_else_test.onnx");
    EXPECT(find_origin(p, "main", "res").second.output_index == 0);
    // the branch outputs are values of the graphs of the branches, not of the main graph
    EXPECT(find_origin(p, "main_If_5_if", "then_out").first->name() == "add");
    EXPECT(find_origin(p, "main_If_5_else", "else_out").first->name() == "mul");
    auto all = all_origins(p);
    EXPECT(std::none_of(all.begin(), all.end(), [](const origin_at& o) {
        return o.second.scope == "main" and
               (o.second.name == "then_out" or o.second.name == "else_out");
    }));
}
