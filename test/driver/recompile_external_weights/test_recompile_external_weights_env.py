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
"""recompile with MIGRAPHX_RECOMPILE_INLINE_MXR set, which saves weights as the options say."""
import pytest

from program_file import ProgramFile
from verifiers import (assert_contains_initializers, assert_external_program,
                       assert_external_refs_valid, assert_file_set,
                       assert_inline_program, assert_threshold_split,
                       check_numerics, file_md5, weights_generation)

pytestmark = pytest.mark.gpu_device

INLINE_MXR_ENV = {"MIGRAPHX_RECOMPILE_INLINE_MXR": "1"}


def _compile_external(migx, model):
    m = model("add_huge")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable",
                "--external-weights", "-o", "a.mxr")
    return m


def test_env_recompile_saves_weights_inline(migx, model, case_dir, migx_perf):
    m = _compile_external(migx, model)
    a_weights = weights_generation(case_dir, "a.mxr.data")
    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights})
    assert_external_program(ProgramFile.load(case_dir / "a.mxr"))

    migx.run_ok("recompile",
                "a.mxr",
                "--gpu",
                "-o",
                "b.mxr",
                env=INLINE_MXR_ENV)

    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights, "b.mxr"})
    b = ProgramFile.load(case_dir / "b.mxr")
    assert_inline_program(b)
    assert_contains_initializers(b, m)
    (case_dir / a_weights).unlink()
    migx_perf(case_dir / "b.mxr", "gpu")
    check_numerics(case_dir / "b.mxr", m.spec, "gpu")


def test_env_recompile_external_weights_writes_new_file(
        migx, model, case_dir, migx_perf):
    m = _compile_external(migx, model)
    a_weights = weights_generation(case_dir, "a.mxr.data")
    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights})
    a = ProgramFile.load(case_dir / "a.mxr")
    assert_external_program(a)

    migx.run_ok("recompile",
                "a.mxr",
                "--gpu",
                "--external-weights",
                "-o",
                "b.mxr",
                env=INLINE_MXR_ENV)

    b_weights = weights_generation(case_dir, "b.mxr.data")
    assert_file_set(case_dir,
                    m.file_names | {"a.mxr", a_weights, "b.mxr", b_weights})
    b = ProgramFile.load(case_dir / "b.mxr")
    assert {r.file_path for r in b.external_refs()} == {b_weights}
    assert {r.checksum for r in b.external_refs()} == {
        r.checksum
        for r in a.external_refs()
    }
    assert_threshold_split(b, 128 * 1024)
    assert_external_refs_valid(b)
    (case_dir / a_weights).unlink()
    migx_perf(case_dir / "b.mxr", "gpu")
    check_numerics(case_dir / "b.mxr", m.spec, "gpu")


def test_env_recompile_explicit_reuse_keeps_references(
        migx, model, case_dir, migx_perf):
    m = _compile_external(migx, model)
    a_weights = weights_generation(case_dir, "a.mxr.data")
    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights})
    data_md5 = file_md5(case_dir / a_weights)
    a_refs = sorted(r.key() for r in ProgramFile.load(case_dir /
                                                      "a.mxr").external_refs())
    assert a_refs

    # The variable only turns off the defaults; explicit options still apply
    migx.run_ok("recompile",
                "a.mxr",
                "--gpu",
                "--external-weights",
                "--reuse-external-data",
                "-o",
                "b.mxr",
                env=INLINE_MXR_ENV)

    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights, "b.mxr"})
    assert file_md5(case_dir / a_weights) == data_md5
    b = ProgramFile.load(case_dir / "b.mxr")
    assert sorted(r.key() for r in b.external_refs()) == a_refs
    assert_threshold_split(b, 128 * 1024)
    assert_external_refs_valid(b)
    migx_perf(case_dir / "b.mxr", "gpu")
    check_numerics(case_dir / "b.mxr", m.spec, "gpu")
