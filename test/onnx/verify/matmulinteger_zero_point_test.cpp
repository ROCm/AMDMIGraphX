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

#include <migraphx/program.hpp>
#include <migraphx/register_target.hpp>
#include <onnx_test.hpp>
#include <cstdint>
#include <vector>

// Expected values follow the ONNX MatMulInteger spec, computed in int64 with NumPy. Inputs sit at
// the type limits so that subtracting the zero points overflows 8 bits.

TEST_CASE(matmulinteger_zp_batched_test)
{
    auto p = read_onnx("matmulinteger_zp_batched_test.onnx");
    p.compile(migraphx::make_target("ref"));
    std::vector<uint8_t> a    = {0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255,
                                 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255};
    std::vector<uint8_t> b    = {0, 255, 255, 0, 255, 255, 0, 255};
    std::vector<uint8_t> za   = {0, 1, 255, 1, 255, 0};
    std::vector<uint8_t> zb   = {255, 0};
    auto shapes               = p.get_parameter_shapes();
    auto result               = p.eval({{"a", {shapes.at("a"), a.data()}},
                                        {"b", {shapes.at("b"), b.data()}},
                                        {"za", {shapes.at("za"), za.data()}},
                                        {"zb", {shapes.at("zb"), zb.data()}}})
                                    .back();
    std::vector<int32_t> gold = {
        -65025, 65025, -64515, 64260, 65025, -130050, -64515, 64260, 65025, -130050, -65025, 65025};
    std::vector<int32_t> result_vector;
    result.visit([&](auto v) { result_vector.assign(v.begin(), v.end()); });
    EXPECT(result_vector == gold);
}

TEST_CASE(matmulinteger_zp_per_axis_test)
{
    auto p = read_onnx("matmulinteger_zp_per_axis_test.onnx");
    p.compile(migraphx::make_target("ref"));
    std::vector<int8_t> a     = {-128, 127, -128, 127, -128, 127, -128, 127, -128, 127, -128, 127,
                                 -128, 127, -128, 127, -128, 127, -128, 127, -128, 127, -128, 127};
    std::vector<int8_t> b     = {-128, 127, 127, -128, 127, 127, -128, 127};
    std::vector<int8_t> za    = {-128, 1, 127};
    std::vector<int8_t> zb    = {127, -128};
    auto shapes               = p.get_parameter_shapes();
    auto result               = p.eval({{"a", {shapes.at("a"), a.data()}},
                                        {"b", {shapes.at("b"), b.data()}},
                                        {"za", {shapes.at("za"), za.data()}},
                                        {"zb", {shapes.at("zb"), zb.data()}}})
                                    .back();
    std::vector<int32_t> gold = {
        -65025, 65025, 765, -33660, 65025, -130050, -65025, 65025, 765, -33660, 65025, -130050};
    std::vector<int32_t> result_vector;
    result.visit([&](auto v) { result_vector.assign(v.begin(), v.end()); });
    EXPECT(result_vector == gold);
}

TEST_CASE(matmulinteger_zp_vector_lhs_test)
{
    auto p = read_onnx("matmulinteger_zp_vector_lhs_test.onnx");
    p.compile(migraphx::make_target("ref"));
    std::vector<uint8_t> a    = {0, 255, 0, 255};
    std::vector<int8_t> b     = {-128, 127, 127, -128, 127, 127, -128, 127};
    uint8_t za                = 255;
    int8_t zb                 = -128;
    auto shapes               = p.get_parameter_shapes();
    auto result               = p.eval({{"a", {shapes.at("a"), a.data()}},
                                        {"b", {shapes.at("b"), b.data()}},
                                        {"za", {shapes.at("za"), &za}},
                                        {"zb", {shapes.at("zb"), &zb}}})
                                    .back();
    std::vector<int32_t> gold = {-65025, -130050};
    std::vector<int32_t> result_vector;
    result.visit([&](auto v) { result_vector.assign(v.begin(), v.end()); });
    EXPECT(result.get_shape().lens() == std::vector<std::size_t>{2});
    EXPECT(result_vector == gold);
}

TEST_CASE(matmulinteger_zp_vector_rhs_test)
{
    auto p = read_onnx("matmulinteger_zp_vector_rhs_test.onnx");
    p.compile(migraphx::make_target("ref"));
    std::vector<int8_t> a     = {-128, 127, -128, 127, -128, 127, -128, 127};
    std::vector<uint8_t> b    = {0, 255, 255, 0};
    int8_t za                 = 127;
    uint8_t zb                = 1;
    auto shapes               = p.get_parameter_shapes();
    auto result               = p.eval({{"a", {shapes.at("a"), a.data()}},
                                        {"b", {shapes.at("b"), b.data()}},
                                        {"za", {shapes.at("za"), &za}},
                                        {"zb", {shapes.at("zb"), &zb}}})
                                    .back();
    std::vector<int32_t> gold = {-64515, -64515};
    std::vector<int32_t> result_vector;
    result.visit([&](auto v) { result_vector.assign(v.begin(), v.end()); });
    EXPECT(result.get_shape().lens() == std::vector<std::size_t>{2});
    EXPECT(result_vector == gold);
}

TEST_CASE(matmulinteger_empty_a_zp_test)
{
    auto p = read_onnx("matmulinteger_empty_a_zp_test.onnx");
    p.compile(migraphx::make_target("ref"));
    std::vector<uint8_t> a    = {0, 1, 2, 253, 254, 255};
    std::vector<int8_t> b     = {5, -2, -4, 3, 2, 7};
    int8_t zb                 = 3;
    auto shapes               = p.get_parameter_shapes();
    auto result               = p.eval({{"a", {shapes.at("a"), a.data()}},
                                        {"b", {shapes.at("b"), b.data()}},
                                        {"zb", {shapes.at("zb"), &zb}}})
                                    .back();
    std::vector<int32_t> gold = {-9, 8, -1527, -245};
    std::vector<int32_t> result_vector;
    result.visit([&](auto v) { result_vector.assign(v.begin(), v.end()); });
    EXPECT(result_vector == gold);
}

TEST_CASE(matmulinteger_int32_correction_test)
{
    auto p = read_onnx("matmulinteger_int32_correction_test.onnx");
    p.compile(migraphx::make_target("ref"));
    std::vector<uint8_t> a    = {0, 1, 128, 255};
    auto shapes               = p.get_parameter_shapes();
    auto result               = p.eval({{"a", {shapes.at("a"), a.data()}}}).back();
    std::vector<int32_t> gold = {-5, 129};
    std::vector<int32_t> result_vector;
    result.visit([&](auto v) { result_vector.assign(v.begin(), v.end()); });
    EXPECT(result_vector == gold);
}
