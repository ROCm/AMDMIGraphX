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
"""--external-weights with each output type."""
import pytest

from program_file import ProgramFile
from verifiers import (assert_contains_initializers, assert_external_program,
                       assert_external_refs_valid, assert_file_set,
                       weights_generation)


def test_json_output_with_external_weights(migx, model, case_dir,
                                           default_target, migx_perf):
    m = model("add_huge")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}", "--json", "-o",
                "a.json", "--external-weights", "4K")

    weights = weights_generation(case_dir, "a.json.data")
    assert_file_set(case_dir, m.file_names | {"a.json", weights})
    pf = ProgramFile.load(case_dir / "a.json")
    assert pf.format == "json"
    assert_external_program(pf)
    assert {r.file_path for r in pf.external_refs()} == {weights}
    assert_external_refs_valid(pf)
    assert_contains_initializers(pf, m)
    migx.run_ok("read", "a.json", "--verify-external-weights")
    migx_perf(case_dir / "a.json")


@pytest.mark.parametrize("output_args", [
    ["--binary"],
    ["--text", "-o", "a.txt"],
    ["--py", "-o", "a.py"],
],
                         ids=["binary_without_o", "text", "py"])
def test_external_weights_requires_file_output(migx, model, case_dir,
                                               default_target, output_args):
    m = model("add_huge")

    migx.run_fails("compile", m.onnx.name, f"--{default_target}",
                   "--external-weights", *output_args,
                   match=r"requires binary or json output to a file")

    assert_file_set(case_dir, m.file_names)
