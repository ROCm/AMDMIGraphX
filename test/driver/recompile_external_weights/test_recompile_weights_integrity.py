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
"""recompile with damaged, moved or wrongly saved external weights."""
import os
import shutil

import pytest

from program_file import ProgramFile
from verifiers import (assert_external_refs_valid, assert_file_set,
                       weights_generation)

pytestmark = pytest.mark.gpu_device


def _compile_recompilable(migx, model):
    m = model("add_mul_mixed")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable",
                "--external-weights", "4K", "--binary", "-o", "a.mxr")
    return m


def test_recompile_verify_rejects_corrupted_weights(migx, model, case_dir):
    m = _compile_recompilable(migx, model)
    weights = weights_generation(case_dir, "a.mxr.data")
    ref = ProgramFile.load(case_dir / "a.mxr").external_refs()[0]
    with open(case_dir / weights, "r+b") as f:
        f.seek(ref.offset)
        byte = f.read(1)
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([byte[0] ^ 0xFF]))

    migx.run_fails("recompile", "a.mxr", "--gpu", "--verify-external-weights",
                   "-o", "b.mxr", match=r"checksum mismatch")

    assert_file_set(case_dir, m.file_names | {"a.mxr", weights})


def test_recompile_external_weights_requires_file_output(migx, model, case_dir):
    m = _compile_recompilable(migx, model)

    migx.run_fails("recompile", "a.mxr", "--gpu", "--external-weights",
                   "--text", "-o", "b.txt",
                   match=r"requires binary or json output to a file")

    assert_file_set(
        case_dir,
        m.file_names | {"a.mxr", weights_generation(case_dir, "a.mxr.data")})


def test_recompile_moved_program_and_weights(migx, model, case_dir, migx_perf):
    _compile_recompilable(migx, model)
    weights = weights_generation(case_dir, "a.mxr.data")
    (case_dir / "moved").mkdir()
    shutil.move(str(case_dir / "a.mxr"), str(case_dir / "moved" / "a.mxr"))
    shutil.move(str(case_dir / weights), str(case_dir / "moved" / weights))

    migx.run_ok("recompile", "moved/a.mxr", "--gpu", "--verify-external-weights",
                "-o", "b.mxr")

    # The weights are kept where they were moved to, under the output's folder
    b = ProgramFile.load(case_dir / "b.mxr")
    assert {r.file_path for r in b.external_refs()} == {f"moved/{weights}"}
    assert_external_refs_valid(b)
    migx_perf(case_dir / "b.mxr", "gpu")


def test_recompile_text_output_with_external_weights(migx, model, case_dir):
    m = _compile_recompilable(migx, model)
    weights = weights_generation(case_dir, "a.mxr.data")

    # Only a program file can keep external weights, so text output writes no weights file
    migx.run_ok("recompile", "a.mxr", "--gpu", "--text", "-o", "b.txt")

    assert_file_set(case_dir, m.file_names | {"a.mxr", weights, "b.txt"})


def test_recompile_output_outside_weights_folder(migx, model, case_dir,
                                                 migx_perf):
    m = _compile_recompilable(migx, model)
    weights = weights_generation(case_dir, "a.mxr.data")
    (case_dir / "out").mkdir()

    migx.run_ok("recompile", "a.mxr", "--gpu", "-o", "out/b.mxr")

    assert_file_set(case_dir, m.file_names | {"a.mxr", weights, "out/b.mxr"})
    b = ProgramFile.load(case_dir / "out" / "b.mxr")
    refs = b.external_refs()
    assert refs
    for ref in refs:
        assert ref.is_absolute, f"{ref.file_path} is not absolute"
    assert_external_refs_valid(b)
    migx.run_fails("read", "out/b.mxr", match=r"is outside")
    migx.run_ok("read", "out/b.mxr", "--external-data-allow", str(case_dir))
    migx_perf(case_dir / "out" / "b.mxr", "gpu", "--external-data-allow",
              str(case_dir))
