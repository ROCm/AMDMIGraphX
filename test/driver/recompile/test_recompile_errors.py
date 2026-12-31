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
"""Inputs the recompile command rejects."""
import pytest

from verifiers import assert_file_set


def test_recompile_requires_output(migx, model, case_dir):
    m = model("add_small")

    migx.run_fails("recompile", m.onnx.name, match=r"an output file is required")

    assert_file_set(case_dir, m.file_names)


@pytest.mark.parametrize("source", ["onnx", "uncompiled_mxr"])
def test_recompile_rejects_uncompiled_program(migx, model, case_dir, source):
    m = model("add_small")
    expected = set(m.file_names)
    if source == "onnx":
        program = m.onnx.name
    else:
        migx.run_ok("read", m.onnx.name, "--binary", "-o", "raw.mxr")
        program = "raw.mxr"
        expected.add("raw.mxr")

    migx.run_fails("recompile", program, "-o", "b.mxr",
                   match=r"is not a compiled program")

    assert_file_set(case_dir, expected)


@pytest.mark.gpu_device
def test_recompile_rejects_program_without_recompilable(migx, model, case_dir):
    m = model("add_relu_reduce")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--binary", "-o", "a.mxr")

    migx.run_fails("recompile", "a.mxr", "--gpu", "-o", "b.mxr",
                   match=r"compile the model again with recompilable")

    assert_file_set(case_dir, m.file_names | {"a.mxr"})
