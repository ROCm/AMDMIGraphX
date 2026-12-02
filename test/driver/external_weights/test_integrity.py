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
"""Moving, corrupting, truncating and overwriting a program with external weights."""
import os
import shutil

from program_file import ProgramFile
from verifiers import (assert_external_refs_valid, assert_file_set,
                       assert_no_tmp_files, assert_weights_layout,
                       refs_in_file, weights_generation)


def _compile_huge(migx, model, default_target):
    m = model("add_huge")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "--binary", "-o", "a.mxr")
    return m


def test_program_and_weights_move_together(migx, model, case_dir,
                                           default_target, migx_perf):
    m = _compile_huge(migx, model, default_target)
    weights = weights_generation(case_dir, "a.mxr.data")
    (case_dir / "moved").mkdir()
    shutil.move(str(case_dir / "a.mxr"), str(case_dir / "moved" / "a.mxr"))
    shutil.move(str(case_dir / weights), str(case_dir / "moved" / weights))

    migx.run_ok("read", "moved/a.mxr", "--verify-external-weights")
    migx_perf(case_dir / "moved" / "a.mxr")

    (case_dir / "alone").mkdir()
    shutil.copy2(case_dir / "moved" / "a.mxr", case_dir / "alone" / "a.mxr")
    migx.run_fails("read", "alone/a.mxr", match=r"does not exist")
    assert_file_set(
        case_dir,
        m.file_names | {"moved/a.mxr", f"moved/{weights}", "alone/a.mxr"})


def test_corrupted_weights_fail_verification(migx, model, case_dir,
                                             default_target):
    _compile_huge(migx, model, default_target)
    ref = ProgramFile.load(case_dir / "a.mxr").external_refs()[0]
    weights = case_dir / weights_generation(case_dir, "a.mxr.data")
    with open(weights, "r+b") as f:
        f.seek(ref.offset + ref.size // 2)
        byte = f.read(1)
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([byte[0] ^ 0xFF]))

    # Without verification the checksum is not computed
    migx.run_ok("read", "a.mxr")
    migx.run_fails("read", "a.mxr", "--verify-external-weights",
                   match=r"checksum mismatch")
    migx.run_fails("perf", "a.mxr", f"--{default_target}", "-n", "1",
                   "--verify-external-weights", match=r"checksum mismatch")


def test_truncated_weights_fail_to_load(migx, model, case_dir, default_target):
    _compile_huge(migx, model, default_target)
    weights = case_dir / weights_generation(case_dir, "a.mxr.data")
    with open(weights, "r+b") as f:
        f.truncate(weights.stat().st_size // 2)

    migx.run_fails("read", "a.mxr", match=r"exceeds size of file")


def test_compiling_twice_replaces_both_files(migx, model, case_dir,
                                             default_target, migx_perf):
    m = _compile_huge(migx, model, default_target)
    first = weights_generation(case_dir, "a.mxr.data")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "--binary", "-o", "a.mxr")

    # The second save writes a new generation and removes the one it replaced
    weights = weights_generation(case_dir, "a.mxr.data")
    assert weights != first
    assert_file_set(case_dir, m.file_names | {"a.mxr", weights})
    assert_no_tmp_files(case_dir)
    pf = ProgramFile.load(case_dir / "a.mxr")
    assert_external_refs_valid(pf)
    assert_weights_layout(case_dir / weights,
                          refs_in_file(pf, case_dir / weights))
    migx_perf(case_dir / "a.mxr")
