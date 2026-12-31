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

EXT_SHAPE = (64, 32, 32)
MID_SHAPE = (32, 32, 32)


@recipe
def add_mul_default_threshold() -> ModelSpec:
    # Two independent outputs, as in add_mul_mixed, so simplify_algebra cannot fold the weights
    # into one literal. Compiled with --external-weights 256K only W_ext is external, and W_mid
    # sits exactly at the 128K default threshold
    w_ext = random_array(EXT_SHAPE, seed=801)
    w_mid = random_array(MID_SHAPE, seed=802)
    return ModelSpec(
        name="add_mul_default_threshold",
        description="Y0 = X + W_ext (float32 [64,32,32], exactly 256 KiB) and Y1 = Z * W_mid "
        "(float32 [32,32,32], exactly 128 KiB, the default threshold)",
        inputs=[TensorSpec("X", EXT_SHAPE),
                TensorSpec("Z", MID_SHAPE)],
        outputs=[TensorSpec("Y0", EXT_SHAPE),
                 TensorSpec("Y1", MID_SHAPE)],
        initializers={
            "W_ext": w_ext,
            "W_mid": w_mid
        },
        nodes=[
            helper.make_node("Add", ["X", "W_ext"], ["Y0"]),
            helper.make_node("Mul", ["Z", "W_mid"], ["Y1"]),
        ],
        reference=lambda inputs: [inputs["X"] + w_ext, inputs["Z"] * w_mid],
        tags=frozenset({"multi_output"}),
    )
