#####################################################################################
# The MIT License (MIT)
#
# Copyright (c) 2015-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#####################################################################################
import numpy as np
from onnx import helper

from ..recipe import ModelSpec, TensorSpec, random_array, recipe

SHAPE = (16, 16, 32)
OUT_SHAPE = (16, 16)


@recipe
def add_relu_reduce() -> ModelSpec:
    # JIT kernels only, which keep their recipes: no GEMM, since hipBLASLt and rocBLAS
    # kernels cannot be retargeted. Opset 11 keeps the ReduceSum axes an attribute instead
    # of an extra int64 initializer.
    w = random_array(SHAPE, seed=501)
    return ModelSpec(
        name="add_relu_reduce",
        description="Y = ReduceSum(Relu(X + W), axes=[2]), float32 [16,16,32] -> [16,16]; "
        "W is 32 KiB",
        inputs=[TensorSpec("X", SHAPE)],
        outputs=[TensorSpec("Y", OUT_SHAPE)],
        initializers={"W": w},
        nodes=[
            helper.make_node("Add", ["X", "W"], ["A"]),
            helper.make_node("Relu", ["A"], ["R"]),
            helper.make_node("ReduceSum", ["R"], ["Y"], axes=[2], keepdims=0),
        ],
        reference=lambda inputs:
        [np.maximum(inputs["X"] + w, 0.0).sum(axis=2, dtype=np.float32)],
        opset=11,
        tags=frozenset({"recompile"}),
    )
