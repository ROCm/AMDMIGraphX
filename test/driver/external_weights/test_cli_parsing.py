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
"""How the driver parses --external-weights [N], including known issues (strict xfails).

A strict xfail fails the run once the driver is fixed, which is the signal to drop its marker.
"""
import pytest

from verifiers import assert_file_set


# Values of at least 8 characters: a short value starting with '-' can be taken for a
# misspelt flag, and the parser then prints "Did you mean" instead of the size error
@pytest.mark.parametrize("value, message", [
    ("12345XYZ", r"Invalid size: 12345XYZ"),
    ("-1234567", r"Invalid size: -1234567"),
    ("18446744073709551615G", r"Size too large: 18446744073709551615G"),
])
def test_invalid_sizes_are_rejected(migx, model, case_dir, value, message):
    m = model("add_small")

    migx.run_fails("compile", m.onnx.name, "--external-weights", value,
                   "--binary", "-o", "a.mxr", match=message, kind="argument")

    assert_file_set(case_dir, m.file_names)


def test_flag_before_model_takes_the_model_as_size(migx, model, case_dir,
                                                   default_target):
    m = model("add_small")

    migx.run_fails("compile", "--external-weights", m.onnx.name, "-o", "a.mxr",
                   match=r"Invalid size: .*put it after the input file",
                   kind="argument")
    assert_file_set(case_dir, m.file_names)

    # The documented form: without N, follow the flag with another flag
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "--binary", "-o", "a.mxr")
    assert_file_set(case_dir, m.file_names | {"a.mxr"})


@pytest.mark.xfail(strict=True,
                   reason="known issue: argument errors print 'error:' but exit with code 0")
def test_argument_error_exit_code(migx, model):
    m = model("add_small")

    r = migx.run("compile", m.onnx.name, "--external-weights", "12345XYZ",
                 "--binary", "-o", "a.mxr")

    assert r.argument_errors, "expected an argument error"
    assert r.returncode != 0


@pytest.mark.xfail(strict=True,
                   reason="known issue: compile returns before saving an already compiled "
                   "program, so -o is ignored")
def test_compile_compiled_program_saves_output(migx, model, case_dir,
                                               default_target):
    m = model("add_huge")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}", "--binary", "-o",
                "a.mxr")

    migx.run_ok("compile", "a.mxr", f"--{default_target}", "--external-weights",
                "4K", "--binary", "-o", "b.mxr")

    assert (case_dir / "b.mxr").is_file()


def test_external_weights_without_output_is_rejected(migx, model,
                                                     default_target):
    m = model("add_large")

    migx.run_fails("compile", m.onnx.name, f"--{default_target}",
                   "--external-weights",
                   match=r"requires binary or json output to a file")
