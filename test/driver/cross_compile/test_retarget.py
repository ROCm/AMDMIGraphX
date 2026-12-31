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
"""Cross-compiling with --gpu-arch and retargeting with recompile --gpu-arch, no device needed.

The programs target GPUs that may not be present, so they are checked by read, not perf.
"""
import re

import pytest

from program_file import ProgramFile
from verifiers import assert_file_set, assert_inline_program, file_md5

pytestmark = pytest.mark.gpu_target

RECOMPILING_RE = re.compile(r"recompile: recompiling (\d+) kernels for (\S+)")
OLDER_WARNING_RE = re.compile(r"\[WARN\].*recompile: retargeting from gfx(\d+) "
                              r"\(([^)]+)\) to the older gfx(\d+) \(([^)]+)\)")
NOTE = "note: graph decisions were made for"


def _cross_compile(migx, model, arch, *extra):
    m = model("add_relu_reduce")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--gpu-arch", arch, *extra,
                "--binary", "-o", "a.mxr")
    return m


def test_cross_compile_records_target(migx, model, case_dir, default_gpu_arch):
    m = _cross_compile(migx, model, default_gpu_arch, "--recompilable")

    assert_file_set(case_dir, m.file_names | {"a.mxr"})
    pf = ProgramFile.load(case_dir / "a.mxr")
    assert pf.target_names == ["gpu"]
    assert pf.gpu_arch() == default_gpu_arch
    assert pf.compile_options()["recompilable"] is True
    assert_inline_program(pf)
    migx.run_ok("read", "a.mxr")


@pytest.mark.parametrize("kind", ["newer_generation", "same_generation"])
def test_retarget(migx, model, case_dir, default_gpu_arch, gpu_retarget_newer, kind):
    if kind == "newer_generation":
        (source, target), extra, note = gpu_retarget_newer, (), True
    else:
        # Same arch, so a different CU count is what makes the device a new target
        source, target = default_gpu_arch, default_gpu_arch
        extra, note = ("--gpu-num-cus", "40"), False
    m = _cross_compile(migx, model, source, "--recompilable")
    source_md5 = file_md5(case_dir / "a.mxr")

    r = migx.run_ok("recompile", "a.mxr", "--gpu", "--gpu-arch", target, *extra,
                    "-o", "b.mxr", "--log-level", "info")

    found = RECOMPILING_RE.search(r.output)
    assert found, "no 'recompiling N kernels' log line"
    assert int(found.group(1)) >= 1
    assert found.group(2) == target
    assert (NOTE in r.output) == note
    assert_file_set(case_dir, m.file_names | {"a.mxr", "b.mxr"})
    assert file_md5(case_dir / "a.mxr") == source_md5
    b = ProgramFile.load(case_dir / "b.mxr")
    assert b.gpu_arch() == target
    assert b.compile_options()["recompilable"] is True
    migx.run_ok("read", "b.mxr")


def test_retarget_to_older_generation_ok(migx, model, case_dir, gpu_retarget_older):
    source, target = gpu_retarget_older
    m = _cross_compile(migx, model, source, "--recompilable")
    source_md5 = file_md5(case_dir / "a.mxr")

    r = migx.run_ok("recompile", "a.mxr", "--gpu", "--gpu-arch", target, "-o", "b.mxr",
                    "--log-level", "info")

    warned = OLDER_WARNING_RE.search(r.output)
    assert warned, "no 'retargeting from ... to the older ...' warning"
    from_gen, from_gfx, to_gen, to_gfx = warned.groups()
    assert (from_gfx, to_gfx) == (source, target)
    assert int(to_gen) < int(from_gen)
    found = RECOMPILING_RE.search(r.output)
    assert found, "no 'recompiling N kernels' log line"
    assert int(found.group(1)) >= 1
    assert found.group(2) == target
    assert f"{NOTE} {source};" in r.output
    assert_file_set(case_dir, m.file_names | {"a.mxr", "b.mxr"})
    assert file_md5(case_dir / "a.mxr") == source_md5
    b = ProgramFile.load(case_dir / "b.mxr")
    assert b.gpu_arch() == target
    assert b.compile_options()["recompilable"] is True
    # A code object names its target in its amdhsa.target metadata
    target_id = f"amdgcn-amd-amdhsa--{target}".encode()
    kernels = [(node["operator"]["symbol_name"], node["operator"]["code_object"])
               for _, node in b.nodes() if node["name"] == "gpu::code_object"]
    assert kernels, "b.mxr has no kernels"
    stale = [name for name, code in kernels if target_id not in code]
    assert not stale, f"kernels not built for {target}: {stale}"
    migx.run_ok("read", "b.mxr")


def test_retarget_requires_recompilable(migx, model, case_dir, gpu_retarget_newer):
    source, target = gpu_retarget_newer
    m = _cross_compile(migx, model, source)

    migx.run_fails("recompile", "a.mxr", "--gpu", "--gpu-arch", target, "-o",
                   "b.mxr", match=r"compile the model again with recompilable")

    assert_file_set(case_dir, m.file_names | {"a.mxr"})


def test_recompile_gpu_program_for_ref_fails(migx, model, case_dir, default_gpu_arch):
    m = _cross_compile(migx, model, default_gpu_arch, "--recompilable")

    migx.run_fails("recompile", "a.mxr", "--ref", "-o", "b.mxr",
                   match=r"the program was not compiled for the ref target")

    assert_file_set(case_dir, m.file_names | {"a.mxr"})


def test_backend_options_must_be_object(migx, model, case_dir, gpu_retarget_newer):
    source, target = gpu_retarget_newer
    m = _cross_compile(migx, model, source, "--recompilable")

    migx.run_fails("recompile", "a.mxr", "--gpu", "--gpu-arch", target,
                   "--backend-options", "[1]", "-o", "b.mxr",
                   match=r"--backend-options must be a JSON object")

    assert_file_set(case_dir, m.file_names | {"a.mxr"})
