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
"""compile --recompilable records what the recompile command needs."""
import pytest

from program_file import ProgramFile
from verifiers import assert_file_set, assert_inline_program

pytestmark = pytest.mark.gpu_device


def test_recompilable_records_metadata(migx, model, case_dir, local_gpu_arch,
                                       migx_perf):
    m = model("add_relu_reduce")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable", "--binary",
                "-o", "a.mxr")

    assert_file_set(case_dir, m.file_names | {"a.mxr"})
    pf = ProgramFile.load(case_dir / "a.mxr")
    assert pf.target_names == ["gpu"]
    assert pf.gpu_arch() == local_gpu_arch
    options = pf.compile_options()
    assert options is not None, "no gpu_compile_options comment"
    assert options["recompilable"] is True
    assert_inline_program(pf)
    migx_perf(case_dir / "a.mxr", "gpu")


def test_without_recompilable_records_nothing(migx, model, case_dir, migx_perf):
    m = model("add_relu_reduce")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--binary", "-o", "a.mxr")

    assert_file_set(case_dir, m.file_names | {"a.mxr"})
    pf = ProgramFile.load(case_dir / "a.mxr")
    assert pf.comment("gpu_target") is None
    assert pf.comment("gpu_compile_options") is None
    migx_perf(case_dir / "a.mxr", "gpu")
