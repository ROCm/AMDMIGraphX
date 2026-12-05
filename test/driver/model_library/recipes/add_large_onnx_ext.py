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
from onnx import helper

from ..recipe import ModelSpec, TensorSpec, random_array, recipe

SHAPE = (16, 16, 32)


@recipe
def add_large_onnx_ext() -> ModelSpec:
    w = random_array(SHAPE, seed=601)
    return ModelSpec(
        name="add_large_onnx_ext",
        description="Y = X + W, float32 [16,16,32]; W (32 KiB) is stored in ONNX external "
        "data, add_large_onnx_ext.weight",
        inputs=[TensorSpec("X", SHAPE)],
        outputs=[TensorSpec("Y", SHAPE)],
        initializers={"W": w},
        nodes=[helper.make_node("Add", ["X", "W"], ["Y"])],
        reference=lambda inputs: [inputs["X"] + w],
        external=frozenset({"W"}),
        tags=frozenset({"external_data"}),
    )
