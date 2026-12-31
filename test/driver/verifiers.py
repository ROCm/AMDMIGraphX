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
"""Checks on the files the driver writes, the perf smoke run, and the optional numerics."""
import hashlib
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np

from migx_driver import MIGX_LOG_DIR, MIGXDriver
from model_library import CaseModel, ModelSpec
from program_file import ExternalRef, ProgramFile, shape_bytes

# external_data_alignment in src/include/migraphx/external_data.hpp
EXTERNAL_DATA_ALIGNMENT = 64


def file_md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_files(directory) -> Set[str]:
    """Relative POSIX paths of every file under directory, except the driver logs."""
    root = Path(directory)
    return {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and MIGX_LOG_DIR not in p.relative_to(root).parts
    }


def weights_generations(directory, base) -> List[str]:
    """Relative POSIX paths of the generations of the weights base name in directory.

    Each save writes <stem>.<16 hex digits><suffix> beside the base, e.g. a.mxr.<id>.data for
    a.mxr.data (weights_generation_path in src/external_data.cpp).
    """
    base = Path(base)
    pattern = re.compile(
        re.escape(base.stem) + r"\.[0-9a-f]{16}" + re.escape(base.suffix) + r"\Z")
    parent = base.parent.as_posix()
    return sorted(f for f in list_files(directory)
                  if Path(f).parent.as_posix() == parent
                  and pattern.match(Path(f).name))


def weights_generation(directory, base) -> str:
    """The relative POSIX path of the only generation of base in directory."""
    found = weights_generations(directory, base)
    assert len(found) == 1, (
        f"expected one generation of {base} in {directory}, found {found}")
    return found[0]


def snapshot_hashes(directory) -> Dict[str, str]:
    root = Path(directory)
    return {f: file_md5(root / f) for f in sorted(list_files(root))}


def assert_no_tmp_files(directory):
    leftovers = sorted(f for f in list_files(directory) if f.endswith(".tmp"))
    assert not leftovers, f"temporary files left behind: {leftovers}"


def assert_file_set(directory, expected: Iterable[str]):
    """The folder holds exactly these files (relative POSIX paths) and no *.tmp file."""
    assert_no_tmp_files(directory)
    actual = list_files(directory)
    expected = set(expected)
    assert actual == expected, (
        f"unexpected files in {directory}: missing {sorted(expected - actual)}, "
        f"extra {sorted(actual - expected)}")


def assert_inline_program(pf: ProgramFile):
    refs = pf.external_refs()
    assert not refs, f"{pf.path.name} has external references: {refs}"


def assert_external_program(pf: ProgramFile):
    assert pf.external_refs(), f"{pf.path.name} has no external references"


def assert_threshold_split(pf: ProgramFile, threshold: int):
    """Every literal of at least threshold bytes is external and every smaller one inline."""
    literals = [l for l in pf.literals() if l.nbytes > 0]
    assert literals, f"{pf.path.name} has no literals"
    wrong = [(l.output, l.nbytes, "external" if l.is_external else "inline")
             for l in literals if l.is_external != (l.nbytes >= threshold)]
    assert not wrong, f"literals on the wrong side of {threshold} bytes: {wrong}"


def refs_in_file(pf: ProgramFile, weights_path) -> List[ExternalRef]:
    """The references of pf that resolve to weights_path."""
    target = Path(weights_path).resolve()
    return [r for r in pf.external_refs() if r.resolve(pf.path).resolve() == target]


def assert_external_refs_valid(pf: ProgramFile) -> int:
    """Each reference: file exists, range in bounds, aligned, size matches shape, md5 matches."""
    checked = 0
    for lit in pf.literals():
        ref = lit.external
        if ref is None:
            continue
        path = ref.resolve(pf.path)
        assert path.is_file(), f"{lit.output}: weights file {path} does not exist"
        file_size = path.stat().st_size
        assert ref.offset + ref.size <= file_size, (
            f"{lit.output}: {ref.size} bytes at {ref.offset} exceed {path} ({file_size} bytes)")
        assert ref.offset % EXTERNAL_DATA_ALIGNMENT == 0, (
            f"{lit.output}: offset {ref.offset} is not {EXTERNAL_DATA_ALIGNMENT}-aligned")
        expected_size = shape_bytes(lit.shape)
        if expected_size is not None:
            assert ref.size == expected_size, (
                f"{lit.output}: size {ref.size} != shape bytes {expected_size}")
        assert ref.checksum, f"{lit.output}: reference has no checksum"
        with open(path, "rb") as f:
            f.seek(ref.offset)
            actual = hashlib.md5(f.read(ref.size)).hexdigest()
        assert actual == ref.checksum, (
            f"{lit.output}: md5 of {path} [{ref.offset}, +{ref.size}) is {actual}, "
            f"reference says {ref.checksum}")
        checked += 1
    assert checked, f"{pf.path.name} has no external references to check"
    return checked


def assert_weights_layout(weights_path, refs: Sequence[ExternalRef]):
    """References don't overlap, gaps are zero padding below the alignment, no trailing data."""
    data = Path(weights_path).read_bytes()
    assert refs, f"no references into {weights_path}"
    pos = 0
    for ref in sorted(set(refs), key=lambda r: (r.offset, r.size)):
        assert ref.offset >= pos, f"reference at {ref.offset} overlaps data ending at {pos}"
        gap = data[pos:ref.offset]
        assert len(gap) < EXTERNAL_DATA_ALIGNMENT, (
            f"{len(gap)}-byte gap before offset {ref.offset}")
        assert gap == bytes(len(gap)), f"padding before offset {ref.offset} is not zero"
        pos = ref.offset + ref.size
    assert pos == len(data), (
        f"{weights_path} is {len(data)} bytes but the last literal ends at {pos}")


def literal_md5s(pf: ProgramFile) -> Set[str]:
    return {l.md5 for l in pf.literals()}


def assert_contains_initializers(pf: ProgramFile,
                                 model: CaseModel,
                                 names: Optional[Iterable[str]] = None):
    """Each initializer's md5 (from manifest.json) is the checksum or data md5 of a literal."""
    present = literal_md5s(pf)
    wanted = model.manifest["initializers"]
    if names is not None:
        names = set(names)
        wanted = [i for i in wanted if i["name"] in names]
    missing = [i["name"] for i in wanted if i["md5"] not in present]
    assert not missing, f"initializers not found in {pf.path.name}: {missing}"


@dataclass
class MIGXPerfReport:
    batch_size: int
    rate: float
    total_time_ms: float
    summary: str


_BATCH_RE = re.compile(r"^Batch size:\s*(\d+)", re.MULTILINE)
_RATE_RE = re.compile(r"^Rate:\s*([-+0-9.eE]+|inf)\s*inferences/sec", re.MULTILINE)
_TOTAL_RE = re.compile(r"^Total time:\s*([-+0-9.eE]+)ms", re.MULTILINE)


def parse_migx_perf(stdout: str) -> MIGXPerfReport:
    """Fields of program::perf_report (src/program.cpp)."""
    assert "Summary:" in stdout, "perf output has no Summary section"
    batch, rate, total = (r.search(stdout) for r in (_BATCH_RE, _RATE_RE, _TOTAL_RE))
    assert batch and rate and total, "perf output lacks Batch size, Rate or Total time"
    return MIGXPerfReport(batch_size=int(batch.group(1)),
                          rate=float(rate.group(1)),
                          total_time_ms=float(total.group(1)),
                          summary=stdout.split("Summary:", 1)[1])


def run_migx_perf(migx: MIGXDriver,
                  program,
                  target: str,
                  iterations: int = 10,
                  extra: Sequence[str] = ()) -> MIGXPerfReport:
    """Smoke-run a saved program; perf must use the target the program was compiled for."""
    result = migx.run_ok("perf", str(program), f"--{target}", "-n", str(iterations),
                         *extra)
    report = parse_migx_perf(result.stdout)
    assert report.rate > 0, f"perf rate is {report.rate}"
    assert report.total_time_ms > 0, f"perf total time is {report.total_time_ms}"
    return report


def check_numerics(program,
                   spec: ModelSpec,
                   target: str,
                   seed: int = 0,
                   rtol: float = 1e-4,
                   atol: float = 1e-4) -> bool:
    """Run the program through the migraphx module and compare with spec.reference.

    Returns False, with a warning, when the module cannot be imported (it comes from the ROCm
    install, not pip; see README.md).
    """
    try:
        import migraphx
    except ImportError as e:
        warnings.warn(f"numerics not checked, cannot import migraphx: {e}")
        return False
    program = Path(program)
    fmt = "json" if program.suffix == ".json" else "msgpack"
    p = migraphx.load(str(program), format=fmt)
    inputs = spec.make_inputs(seed)
    expected = spec.reference(inputs)
    params = {}
    for name, shape in p.get_parameter_shapes().items():
        if name in inputs:
            arg = migraphx.argument(np.ascontiguousarray(inputs[name]))
            params[name] = migraphx.to_gpu(arg) if target == "gpu" else arg
        elif target == "gpu":
            # Output buffers of a program compiled without offload copy
            params[name] = migraphx.allocate_gpu(shape)
        else:
            raise AssertionError(f"unexpected parameter {name} in {program.name}")
    outputs = p.run(params)
    if target == "gpu":
        outputs = [migraphx.from_gpu(o) for o in outputs]
    assert len(outputs) == len(expected), (
        f"{program.name} returns {len(outputs)} outputs, expected {len(expected)}")
    for i, (got, want) in enumerate(zip(outputs, expected)):
        actual = np.asarray(got.tolist(), dtype=want.dtype).reshape(want.shape)
        np.testing.assert_allclose(actual,
                                   want,
                                   rtol=rtol,
                                   atol=atol,
                                   err_msg=f"output {i} of {program.name}")
    return True
