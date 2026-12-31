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
def mixed_onnx_ext() -> ModelSpec:
    # Independent outputs, so neither weight is folded into a new constant
    w_ext = random_array(SHAPE, seed=701)
    w_emb = random_array(SHAPE, seed=702)
    return ModelSpec(
        name="mixed_onnx_ext",
        description="Y0 = X + W_ext and Y1 = Z * W_emb, float32 [16,16,32]; W_ext is in ONNX "
        "external data (mixed_onnx_ext.weight), W_emb (32 KiB) is embedded in the model",
        inputs=[TensorSpec("X", SHAPE), TensorSpec("Z", SHAPE)],
        outputs=[TensorSpec("Y0", SHAPE),
                 TensorSpec("Y1", SHAPE)],
        initializers={
            "W_ext": w_ext,
            "W_emb": w_emb
        },
        nodes=[
            helper.make_node("Add", ["X", "W_ext"], ["Y0"]),
            helper.make_node("Mul", ["Z", "W_emb"], ["Y1"]),
        ],
        reference=lambda inputs: [inputs["X"] + w_ext, inputs["Z"] * w_emb],
        external=frozenset({"W_ext"}),
        tags=frozenset({"external_data", "multi_output"}),
    )
