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
"""Where recompile stores the weights of a program saved with external weights."""
import pytest

from program_file import ProgramFile
from verifiers import (assert_contains_initializers, assert_external_program,
                       assert_external_refs_valid, assert_file_set,
                       assert_inline_program, assert_threshold_split,
                       check_numerics, file_md5, refs_in_file,
                       weights_generation)

pytestmark = pytest.mark.gpu_device


def _compile_recompilable(migx, model):
    m = model("add_mul_mixed")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable",
                "--external-weights", "4K", "--binary", "-o", "a.mxr")
    return m


def test_recompilable_program_with_external_weights(migx, model, case_dir,
                                                    migx_perf):
    m = _compile_recompilable(migx, model)

    assert_file_set(
        case_dir,
        m.file_names | {"a.mxr", weights_generation(case_dir, "a.mxr.data")})
    pf = ProgramFile.load(case_dir / "a.mxr")
    assert pf.gpu_arch() is not None
    assert pf.compile_options().get("recompilable") is True
    assert_external_program(pf)
    assert_threshold_split(pf, 4 * 1024)
    assert_external_refs_valid(pf)
    migx_perf(case_dir / "a.mxr", "gpu")


def test_recompile_inline_program_stays_inline(migx, model, case_dir,
                                               migx_perf):
    # W is 1 MiB, so a weights file would appear if recompile wrongly turned on
    # --external-weights for a program without external weights
    m = model("add_huge")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable", "-o",
                "a.mxr")
    assert_file_set(case_dir, m.file_names | {"a.mxr"})
    assert_inline_program(ProgramFile.load(case_dir / "a.mxr"))

    migx.run_ok("recompile", "a.mxr", "--gpu", "-o", "b.mxr")

    assert_file_set(case_dir, m.file_names | {"a.mxr", "b.mxr"})
    b = ProgramFile.load(case_dir / "b.mxr")
    assert_inline_program(b)
    assert_contains_initializers(b, m)
    migx_perf(case_dir / "b.mxr", "gpu")
    check_numerics(case_dir / "b.mxr", m.spec, "gpu")


@pytest.mark.parametrize("output_args, output", [([], "b.mxr"),
                                                 (["--json"], "b.json")],
                         ids=["binary", "json"])
def test_recompile_keeps_external_weights_by_default(migx, model, case_dir,
                                                     migx_perf, output_args,
                                                     output):
    m = model("add_huge")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable",
                "--external-weights", "-o", "a.mxr")
    a_weights = weights_generation(case_dir, "a.mxr.data")
    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights})
    data_md5 = file_md5(case_dir / a_weights)
    a_refs = sorted(r.key() for r in ProgramFile.load(case_dir /
                                                      "a.mxr").external_refs())
    assert a_refs

    migx.run_ok("recompile", "a.mxr", "--gpu", *output_args, "-o", output)

    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights, output})
    assert file_md5(case_dir / a_weights) == data_md5
    b = ProgramFile.load(case_dir / output)
    assert sorted(r.key() for r in b.external_refs()) == a_refs
    assert_threshold_split(b, 128 * 1024)
    assert_external_refs_valid(b)
    assert_contains_initializers(b, m)
    migx_perf(case_dir / output, "gpu")
    check_numerics(case_dir / output, m.spec, "gpu")

    (case_dir / a_weights).unlink()
    migx.run_fails("read", output, match=r"does not exist")


def test_recompile_reuse_keeps_references(migx, model, case_dir, migx_perf):
    m = _compile_recompilable(migx, model)
    a_weights = weights_generation(case_dir, "a.mxr.data")
    data_md5 = file_md5(case_dir / a_weights)
    a_refs = sorted(r.key() for r in ProgramFile.load(case_dir /
                                                      "a.mxr").external_refs())

    migx.run_ok("recompile", "a.mxr", "--gpu", "--reuse-external-data", "-o",
                "b.mxr")

    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights, "b.mxr"})
    assert file_md5(case_dir / a_weights) == data_md5
    b = ProgramFile.load(case_dir / "b.mxr")
    assert_external_program(b)
    assert sorted(r.key() for r in b.external_refs()) == a_refs
    assert_external_refs_valid(b)
    migx_perf(case_dir / "b.mxr", "gpu")

    (case_dir / a_weights).unlink()
    migx.run_fails("read", "b.mxr", match=r"does not exist")


def test_recompile_writes_new_weights_file(migx, model, case_dir, migx_perf):
    m = _compile_recompilable(migx, model)
    a_weights = weights_generation(case_dir, "a.mxr.data")
    a = ProgramFile.load(case_dir / "a.mxr")

    migx.run_ok("recompile", "a.mxr", "--gpu", "--external-weights", "64",
                "--binary", "-o", "b.mxr")

    # W_big keeps its reference; only W_small, which had none, is written anew
    b_weights = weights_generation(case_dir, "b.mxr.data")
    assert_file_set(case_dir,
                    m.file_names | {"a.mxr", a_weights, "b.mxr", b_weights})
    b = ProgramFile.load(case_dir / "b.mxr")
    assert sorted(r.key()
                  for r in refs_in_file(b, case_dir / a_weights)) == sorted(
                      r.key() for r in a.external_refs())
    assert m.initializer("W_small")["md5"] in {
        r.checksum
        for r in refs_in_file(b, case_dir / b_weights)
    }
    assert_threshold_split(b, 64)
    assert_external_refs_valid(b)
    migx_perf(case_dir / "b.mxr", "gpu")


def test_recompile_default_threshold_writes_new_weights(
        migx, model, case_dir, migx_perf):
    m = model("add_mul_default_threshold")
    migx.run_ok("compile", m.onnx.name, "--gpu", "--recompilable",
                "--external-weights", "256K", "-o", "a.mxr")
    a_weights = weights_generation(case_dir, "a.mxr.data")
    a = ProgramFile.load(case_dir / "a.mxr")

    migx.run_ok("recompile", "a.mxr", "--gpu", "-o", "b.mxr")

    # W_ext keeps its reference; W_mid, inline in a.mxr, is at the default 128K
    b_weights = weights_generation(case_dir, "b.mxr.data")
    assert_file_set(case_dir,
                    m.file_names | {"a.mxr", a_weights, "b.mxr", b_weights})
    b = ProgramFile.load(case_dir / "b.mxr")
    assert sorted(r.key()
                  for r in refs_in_file(b, case_dir / a_weights)) == sorted(
                      r.key() for r in a.external_refs())
    assert m.initializer("W_mid")["md5"] in {
        r.checksum
        for r in refs_in_file(b, case_dir / b_weights)
    }
    assert_threshold_split(b, 128 * 1024)
    assert_external_refs_valid(b)
    migx_perf(case_dir / "b.mxr", "gpu")
    check_numerics(case_dir / "b.mxr", m.spec, "gpu")


def test_recompile_reuse_with_threshold(migx, model, case_dir, migx_perf):
    m = _compile_recompilable(migx, model)
    a_weights = weights_generation(case_dir, "a.mxr.data")
    a_refs = sorted(r.key() for r in ProgramFile.load(case_dir /
                                                      "a.mxr").external_refs())

    migx.run_ok("recompile", "a.mxr", "--gpu", "--reuse-external-data",
                "--external-weights", "4K", "--binary", "-o", "b.mxr")

    # Every literal above the threshold already has a reference, so nothing is written
    assert_file_set(case_dir, m.file_names | {"a.mxr", a_weights, "b.mxr"})
    b = ProgramFile.load(case_dir / "b.mxr")
    assert sorted(r.key() for r in b.external_refs()) == a_refs
    assert_threshold_split(b, 4 * 1024)
    assert_external_refs_valid(b)
    migx_perf(case_dir / "b.mxr", "gpu")
