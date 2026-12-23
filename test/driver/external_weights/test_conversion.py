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
"""read converts saved programs between inline and external weights.

compile ignores -o for a program that is already compiled, so read does the conversion.
"""
from program_file import ProgramFile
from verifiers import (assert_contains_initializers, assert_external_program,
                       assert_external_refs_valid, assert_file_set,
                       assert_inline_program, assert_threshold_split,
                       literal_md5s, weights_generation)


def test_read_moves_weights_out(migx, model, case_dir, default_target,
                                migx_perf):
    m = model("add_mul_mixed")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}", "--binary", "-o",
                "a.mxr")
    assert_inline_program(ProgramFile.load(case_dir / "a.mxr"))

    migx.run_ok("read", "a.mxr", "--external-weights", "4K", "--binary", "-o",
                "b.mxr")

    assert_file_set(
        case_dir,
        m.file_names | {"a.mxr", "b.mxr", weights_generation(case_dir, "b.mxr.data")})
    b = ProgramFile.load(case_dir / "b.mxr")
    assert_external_program(b)
    assert_threshold_split(b, 4 * 1024)
    assert_external_refs_valid(b)
    assert_contains_initializers(b, m)
    migx_perf(case_dir / "b.mxr")


def test_read_moves_weights_back_inline(migx, model, case_dir, default_target,
                                        migx_perf):
    m = model("add_mul_mixed")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "4K", "--binary", "-o", "b.mxr")
    b = ProgramFile.load(case_dir / "b.mxr")
    assert_external_program(b)

    migx.run_ok("read", "b.mxr", "--binary", "-o", "c.mxr")

    assert_file_set(
        case_dir,
        m.file_names | {"b.mxr", weights_generation(case_dir, "b.mxr.data"), "c.mxr"})
    c = ProgramFile.load(case_dir / "c.mxr")
    assert_inline_program(c)
    checksums = {r.checksum for r in b.external_refs()}
    assert checksums <= literal_md5s(c), "inline data differs from the external weights"
    assert_contains_initializers(c, m)
    migx_perf(case_dir / "c.mxr")
