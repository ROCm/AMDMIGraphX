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
"""Retargeting a cross-compiled program that keeps its weights in an external file."""
import pytest

from program_file import ProgramFile
from verifiers import (assert_external_program, assert_external_refs_valid,
                       assert_file_set, assert_threshold_split, file_md5,
                       refs_in_file, weights_generation)

pytestmark = pytest.mark.gpu_target


def _cross_compile(migx, model, arch):
    m = model("add_mul_mixed")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--gpu-arch", arch,
                "--recompilable", "--external-weights", "4K", "--binary", "-o",
                "a.mxr")
    return m


def test_retarget_reuse_keeps_weights_file(migx, model, case_dir, gpu_retarget_newer):
    source, target = gpu_retarget_newer
    m = _cross_compile(migx, model, source)
    a_weights = weights_generation(case_dir, "a.mxr.data")
    data_md5 = file_md5(case_dir / a_weights)
    a_refs = sorted(r.key() for r in ProgramFile.load(case_dir /
                                                      "a.mxr").external_refs())

    migx.run_ok("recompile", "a.mxr", "--gpu", "--gpu-arch", target,
                "--reuse-external-data", "-o", "b.mxr")

    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights, "b.mxr"})
    assert file_md5(case_dir / a_weights) == data_md5
    b = ProgramFile.load(case_dir / "b.mxr")
    assert b.gpu_arch() == target
    assert_external_program(b)
    assert sorted(r.key() for r in b.external_refs()) == a_refs
    assert_external_refs_valid(b)
    migx.run_ok("read", "b.mxr", "--verify-external-weights")


def test_retarget_keeps_weights_file_by_default(migx, model, case_dir,
                                                gpu_retarget_newer):
    source, target = gpu_retarget_newer
    m = _cross_compile(migx, model, source)
    a_weights = weights_generation(case_dir, "a.mxr.data")
    data_md5 = file_md5(case_dir / a_weights)
    a_refs = sorted(r.key() for r in ProgramFile.load(case_dir /
                                                      "a.mxr").external_refs())

    migx.run_ok("recompile", "a.mxr", "--gpu", "--gpu-arch", target, "-o",
                "b.mxr")

    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights, "b.mxr"})
    assert file_md5(case_dir / a_weights) == data_md5
    b = ProgramFile.load(case_dir / "b.mxr")
    assert b.gpu_arch() == target
    assert_external_program(b)
    assert sorted(r.key() for r in b.external_refs()) == a_refs
    assert_external_refs_valid(b)
    migx.run_ok("read", "b.mxr", "--verify-external-weights")


def test_retarget_writes_named_weights_file(migx, model, case_dir, gpu_retarget_newer):
    source, target = gpu_retarget_newer
    m = _cross_compile(migx, model, source)
    a_weights = weights_generation(case_dir, "a.mxr.data")
    a = ProgramFile.load(case_dir / "a.mxr")

    migx.run_ok("recompile", "a.mxr", "--gpu", "--gpu-arch", target,
                "--external-weights", "64", "--external-weights-file",
                "b.weights", "--binary", "-o", "b.mxr")

    # The file option is a base name: b.weights becomes b.<id>.weights. W_big keeps its
    # reference, so only W_small, which had none, is written there
    b_weights = weights_generation(case_dir, "b.weights")
    assert_file_set(case_dir,
                    m.file_names | {"a.mxr", a_weights, "b.mxr", b_weights})
    b = ProgramFile.load(case_dir / "b.mxr")
    assert b.gpu_arch() == target
    assert sorted(r.key()
                  for r in refs_in_file(b, case_dir / a_weights)) == sorted(
                      r.key() for r in a.external_refs())
    assert m.initializer("W_small")["md5"] in {
        r.checksum
        for r in refs_in_file(b, case_dir / b_weights)
    }
    assert_threshold_split(b, 64)
    assert_external_refs_valid(b)
    migx.run_ok("read", "b.mxr", "--verify-external-weights")
