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
"""Which literals --external-weights [N] moves to the weights file."""
import pytest

from program_file import ProgramFile
from verifiers import (assert_contains_initializers, assert_external_program,
                       assert_external_refs_valid, assert_file_set,
                       assert_inline_program, assert_threshold_split,
                       assert_weights_layout, refs_in_file,
                       weights_generation)


def test_default_threshold_keeps_small_weights_inline(migx, model, case_dir,
                                                      default_target, migx_perf):
    m = model("add_large")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "--binary", "-o", "a.mxr")

    assert_file_set(case_dir, m.file_names | {"a.mxr"})
    pf = ProgramFile.load(case_dir / "a.mxr")
    assert_inline_program(pf)
    assert_contains_initializers(pf, m)
    migx_perf(case_dir / "a.mxr")


def test_default_threshold_moves_large_weights(migx, model, case_dir,
                                               default_target, migx_perf):
    m = model("add_huge")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "--binary", "-o", "a.mxr")

    weights = weights_generation(case_dir, "a.mxr.data")
    assert_file_set(case_dir, m.file_names | {"a.mxr", weights})
    pf = ProgramFile.load(case_dir / "a.mxr")
    assert_external_program(pf)
    assert all(r.file_path == weights for r in pf.external_refs())
    assert_external_refs_valid(pf)
    assert_weights_layout(case_dir / weights,
                          refs_in_file(pf, case_dir / weights))
    assert_contains_initializers(pf, m)
    migx_perf(case_dir / "a.mxr")


# W_big is exactly 32 KiB and W_small 96 bytes; a literal of at least N bytes goes external
@pytest.mark.parametrize("value, threshold", [
    ("4096", 4096),
    ("4K", 4 * 1024),
    ("4k", 4 * 1024),
    ("32K", 32 * 1024),
    ("33K", 33 * 1024),
    ("1M", 1024 * 1024),
])
def test_threshold_values(migx, model, case_dir, default_target, migx_perf,
                          value, threshold):
    m = model("add_mul_mixed")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", value, "--binary", "-o", "a.mxr")

    pf = ProgramFile.load(case_dir / "a.mxr")
    assert_threshold_split(pf, threshold)
    if threshold <= m.initializer("W_big")["nbytes"]:
        assert_file_set(
            case_dir,
            m.file_names | {"a.mxr", weights_generation(case_dir, "a.mxr.data")})
        assert_external_program(pf)
        assert_external_refs_valid(pf)
    else:
        assert_file_set(case_dir, m.file_names | {"a.mxr"})
        assert_inline_program(pf)
    assert_contains_initializers(pf, m)
    migx_perf(case_dir / "a.mxr")


def test_threshold_one_moves_every_literal(migx, model, case_dir,
                                           default_target, migx_perf):
    m = model("add_mul_mixed")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "1", "--binary", "-o", "a.mxr")

    weights = weights_generation(case_dir, "a.mxr.data")
    assert_file_set(case_dir, m.file_names | {"a.mxr", weights})
    pf = ProgramFile.load(case_dir / "a.mxr")
    assert_threshold_split(pf, 1)
    assert len(pf.external_refs()) >= 2
    assert_external_refs_valid(pf)
    # W_small is 96 bytes, so whatever follows it starts after zero padding
    assert_weights_layout(case_dir / weights,
                          refs_in_file(pf, case_dir / weights))
    assert_contains_initializers(pf, m)
    migx_perf(case_dir / "a.mxr")
