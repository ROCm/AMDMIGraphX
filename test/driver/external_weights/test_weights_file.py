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
"""--external-weights-file chooses where the weights go."""
from pathlib import Path

import pytest

from program_file import ProgramFile
from verifiers import (assert_external_program, assert_external_refs_valid,
                       assert_file_set, assert_inline_program,
                       assert_weights_layout, refs_in_file,
                       weights_generation)


@pytest.mark.parametrize("weights", ["w.bin", "sub/w.bin"])
def test_weights_file_inside_program_dir(migx, model, case_dir, default_target,
                                         migx_perf, weights):
    m = model("add_huge")
    (case_dir / weights).parent.mkdir(parents=True, exist_ok=True)
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "--external-weights-file", weights,
                "--binary", "-o", "a.mxr")

    generation = weights_generation(case_dir, weights)
    assert_file_set(case_dir, m.file_names | {"a.mxr", generation})
    pf = ProgramFile.load(case_dir / "a.mxr")
    assert_external_program(pf)
    assert {r.file_path for r in pf.external_refs()} == {generation}
    assert_external_refs_valid(pf)
    assert_weights_layout(case_dir / generation,
                          refs_in_file(pf, case_dir / generation))
    migx_perf(case_dir / "a.mxr")


def test_weights_file_outside_program_dir_is_absolute(migx, model, case_dir,
                                                      default_target, migx_perf):
    m = model("add_huge")
    (case_dir / "prog").mkdir()
    (case_dir / "elsewhere").mkdir()
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "--external-weights-file",
                "elsewhere/w.bin", "--binary", "-o", "prog/a.mxr")

    generation = weights_generation(case_dir, "elsewhere/w.bin")
    assert_file_set(case_dir, m.file_names | {"prog/a.mxr", generation})
    pf = ProgramFile.load(case_dir / "prog" / "a.mxr")
    refs = pf.external_refs()
    assert refs
    for ref in refs:
        assert ref.is_absolute, f"{ref.file_path} is not absolute"
        assert Path(ref.file_path).resolve() == (case_dir / generation).resolve()
    assert_external_refs_valid(pf)

    migx.run_fails("read", "prog/a.mxr", match=r"external-data-allow")
    migx_perf(case_dir / "prog" / "a.mxr", None, "--external-data-allow",
              str(case_dir / "elsewhere"))


def test_missing_weights_folder_fails_cleanly(migx, model, case_dir,
                                              default_target):
    m = model("add_huge")

    migx.run_fails("compile", m.onnx.name, f"--{default_target}",
                   "--external-weights", "--external-weights-file",
                   "missing/w.bin", "--binary", "-o", "a.mxr",
                   match=r"Failure opening file")

    assert_file_set(case_dir, m.file_names)


def test_weights_file_alone_keeps_weights_inline(migx, model, case_dir,
                                                 default_target, migx_perf):
    m = model("add_huge")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights-file", "w.bin", "--binary", "-o", "a.mxr")

    assert_file_set(case_dir, m.file_names | {"a.mxr"})
    assert_inline_program(ProgramFile.load(case_dir / "a.mxr"))
    migx_perf(case_dir / "a.mxr")
