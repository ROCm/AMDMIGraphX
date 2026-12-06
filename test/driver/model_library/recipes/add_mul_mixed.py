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

BIG_SHAPE = (16, 16, 32)
SMALL_SHAPE = (24, )


@recipe
def add_mul_mixed() -> ModelSpec:
    # Two independent outputs rather than (X + W_big) * W_small: simplify_algebra rewrites the
    # latter to X * W_small + W_big * W_small and folds the constant product into a new literal,
    # which would hide W_big from the threshold checks
    w_big = random_array(BIG_SHAPE, seed=401)
    w_small = random_array(SMALL_SHAPE, seed=402)
    return ModelSpec(
        name="add_mul_mixed",
        description="Y0 = X + W_big (float32 [16,16,32], exactly 32 KiB) and Y1 = Z * W_small "
        "(float32 [24], 96 bytes): one literal on each side of the threshold boundaries",
        inputs=[TensorSpec("X", BIG_SHAPE),
                TensorSpec("Z", SMALL_SHAPE)],
        outputs=[TensorSpec("Y0", BIG_SHAPE),
                 TensorSpec("Y1", SMALL_SHAPE)],
        initializers={
            "W_big": w_big,
            "W_small": w_small
        },
        nodes=[
            helper.make_node("Add", ["X", "W_big"], ["Y0"]),
            helper.make_node("Mul", ["Z", "W_small"], ["Y1"]),
        ],
        reference=lambda inputs: [inputs["X"] + w_big, inputs["Z"] * w_small],
        tags=frozenset({"multi_output"}),
    )
