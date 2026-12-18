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
"""recompile on the local GPU, with inline weights."""
import re

import pytest

from program_file import ProgramFile
from verifiers import (assert_file_set, assert_inline_program, check_numerics,
                       file_md5)

pytestmark = pytest.mark.gpu_device

RECOMPILING_RE = re.compile(r"recompile: recompiling (\d+) kernels for (\S+)")


def test_recompile_same_device(migx, model, case_dir, migx_perf):
    m = model("add_relu_reduce")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable", "--binary",
                "-o", "a.mxr")
    source_md5 = file_md5(case_dir / "a.mxr")

    r = migx.run_ok("recompile", "a.mxr", "--gpu", "-o", "b.mxr",
                    "--log-level", "info")

    found = RECOMPILING_RE.search(r.output)
    assert found, "no 'recompiling N kernels' log line"
    assert int(found.group(1)) >= 1
    assert "Recompile time:" in r.output
    assert_file_set(case_dir, m.file_names | {"a.mxr", "b.mxr"})
    assert file_md5(case_dir / "a.mxr") == source_md5
    a = ProgramFile.load(case_dir / "a.mxr")
    b = ProgramFile.load(case_dir / "b.mxr")
    assert b.gpu_arch() == a.gpu_arch()
    assert_inline_program(b)
    migx_perf(case_dir / "b.mxr", "gpu")
    check_numerics(case_dir / "b.mxr", m.spec, "gpu")


def test_recompile_exhaustive_tune(migx, model, case_dir, migx_perf):
    m = model("add_relu_reduce")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable", "--binary",
                "-o", "a.mxr")

    r = migx.run_ok("recompile", "a.mxr", "--gpu", "--exhaustive-tune", "-o",
                    "b.mxr", "--log-level", "info")

    assert "with exhaustive tuning" in r.output
    assert_file_set(case_dir, m.file_names | {"a.mxr", "b.mxr"})
    migx_perf(case_dir / "b.mxr", "gpu")


@pytest.mark.parametrize("output_type, output", [("--binary", "b.mxr"),
                                                 ("--json", "b.json")])
def test_recompile_output_formats(migx, model, case_dir, migx_perf,
                                  output_type, output):
    m = model("add_relu_reduce")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable", "--binary",
                "-o", "a.mxr")

    migx.run_ok("recompile", "a.mxr", "--gpu", output_type, "-o", output)

    assert_file_set(case_dir, m.file_names | {"a.mxr", output})
    pf = ProgramFile.load(case_dir / output)
    assert pf.format == ("json" if output_type == "--json" else "msgpack")
    assert pf.gpu_arch() is not None
    migx.run_ok("read", output)
    migx_perf(case_dir / output, "gpu")


def test_recompile_cross_compiled_for_local_device(migx, model, case_dir,
                                                   local_gpu_arch, migx_perf):
    # The local architecture without feature flags (gfx942:sramecc+:xnack- -> gfx942) is a
    # cross-compile target of the same generation as the device
    gfx = local_gpu_arch.split(":")[0]
    m = model("add_relu_reduce")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--gpu-arch", gfx,
                "--recompilable", "--binary", "-o", "a.mxr")
    assert ProgramFile.load(case_dir / "a.mxr").gpu_arch() == gfx

    migx.run_ok("recompile", "a.mxr", "--gpu", "-o", "b.mxr")

    assert ProgramFile.load(case_dir / "b.mxr").gpu_arch() == local_gpu_arch
    migx_perf(case_dir / "b.mxr", "gpu")
    check_numerics(case_dir / "b.mxr", m.spec, "gpu")
