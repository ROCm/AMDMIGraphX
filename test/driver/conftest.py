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
"""Options, folder markers, capability gates and fixtures of the migraphx-driver e2e suite.

See README.md for the architecture. Only the standard library and migx_driver are imported at
module level, so a missing package is reported by pytest_configure instead of an import error.
"""
import importlib.util
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pytest

from migx_driver import MIGXDriver, find_default_gpu_arch, find_migx_driver

HERE = Path(__file__).resolve().parent
LOG = logging.getLogger("migx")
REQUIRED_PACKAGES = ("numpy", "onnx", "msgpack")

# Markers added to every test in a folder. A new category folder is registered here and its
# markers in pytest.ini.
CATEGORY_MARKERS = {
    "recompile": ("recompile", ),
    "external_weights": ("external_weights", ),
    "recompile_external_weights": ("recompile", "external_weights"),
    "cross_compile": ("cross_compile", "recompile", "gpu_target"),
}

# The model every capability probe compiles
PROBE_MODEL = "add_small"
# One architecture per generation, oldest first; retarget pairs are picked from it
GPU_ARCHES = ("gfx942", "gfx1151", "gfx1201")
# Used when amdgpu-arch fails or reports an architecture that is not in GPU_ARCHES
DEFAULT_GPU_ARCH = "gfx942"

_KEPT_DIRS: List[Path] = []


def pytest_addoption(parser):
    group = parser.getgroup("migx", "migraphx-driver e2e tests")
    group.addoption(
        "--keep-artifacts",
        action="store_true",
        help="Keep every case folder, the model library and the probe folder")
    group.addoption(
        "--artifacts-dir",
        default=None,
        help="Root of the case folders (default: <system temp>/migx-driver-tests)")
    group.addoption(
        "--migx-driver",
        default=None,
        help="migraphx-driver to test (default: $MIGX_DRIVER, then PATH, then "
        "<ROCm root>/bin/migraphx-driver)")
    group.addoption("--migx-driver-timeout",
                    type=float,
                    default=900.0,
                    help="Seconds one migraphx-driver call may take (default: 900)")
    group.addoption(
        "--target",
        choices=("auto", "gpu", "ref"),
        default="auto",
        help="Target of the tests that work on any target (default: auto, which is gpu "
        "when a GPU device is found and ref otherwise)")
    group.addoption("--perf-iterations",
                    type=int,
                    default=10,
                    help="Iterations of each perf smoke run (default: 10)")


def pytest_configure(config):
    missing = [
        name for name in REQUIRED_PACKAGES if importlib.util.find_spec(name) is None
    ]
    if missing:
        raise pytest.UsageError(
            f"missing Python packages: {', '.join(missing)}. Install them with: "
            f"pip install -r {HERE / 'requirements.txt'}")


def _category(path: Path) -> str:
    try:
        parts = Path(path).resolve().relative_to(HERE).parts
    except ValueError:
        return ""
    return parts[0] if len(parts) > 1 else ""


# tryfirst: the markers must exist before `-m` deselects tests
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    for item in items:
        for name in CATEGORY_MARKERS.get(_category(item.path), ()):
            item.add_marker(name)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    setattr(item, "rep_" + report.when, report)


def pytest_terminal_summary(terminalreporter):
    if not _KEPT_DIRS:
        return
    terminalreporter.write_sep("-", "migraphx-driver test artifacts kept")
    for d in _KEPT_DIRS:
        terminalreporter.write_line(str(d))


def _reset_dir(d: Path) -> Path:
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _finish_dir(d: Path, keep: bool):
    if keep:
        _KEPT_DIRS.append(d)
    else:
        shutil.rmtree(d, ignore_errors=True)


def _sanitize(name: str) -> str:
    # Short enough to keep the case folder well under the Windows path limit
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")[:96] or "case"


@dataclass(frozen=True)
class MIGXProbe:
    """Outcome of compiling the probe model to find out what the driver can do."""
    ok: bool
    detail: str = ""
    value: Optional[str] = None


def _failure_detail(result) -> str:
    lines = [line.strip() for line in result.output.splitlines() if line.strip()]
    last = lines[-1][:200] if lines else "no output"
    return f"exit code {result.returncode}: {last} (log: {result.log_path})"


def _run_probe(migx_driver, library_dir, probe_dir, name, *args):
    from model_library import copy_materialized
    d = probe_dir / name
    LOG.info("probe dir: %s", d)
    _reset_dir(d)
    copy_materialized(library_dir, PROBE_MODEL, d)
    result = migx_driver.bind(d).run("compile", f"{PROBE_MODEL}.onnx", *args,
                                     "--binary", "-o", "probe.mxr")
    return d / "probe.mxr", result


@pytest.fixture(scope="session")
def keep_artifacts(pytestconfig) -> bool:
    return pytestconfig.getoption("--keep-artifacts")


@pytest.fixture(scope="session")
def perf_iterations(pytestconfig) -> int:
    return pytestconfig.getoption("--perf-iterations")


@pytest.fixture(scope="session")
def artifacts_root(pytestconfig) -> Path:
    option = pytestconfig.getoption("--artifacts-dir")
    root = Path(option) if option else Path(
        tempfile.gettempdir()) / "migx-driver-tests"
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture(scope="session")
def migx_driver(pytestconfig) -> MIGXDriver:
    path, tried = find_migx_driver(pytestconfig.getoption("--migx-driver"))
    if path is None:
        pytest.exit(
            "migraphx-driver not found. Looked in: " + "; ".join(tried) +
            ". Pass --migx-driver PATH or set MIGX_DRIVER.",
            returncode=4)
    return MIGXDriver(path,
                      timeout=pytestconfig.getoption("--migx-driver-timeout"))


@pytest.fixture(scope="session")
def model_library(artifacts_root, keep_artifacts) -> Path:
    """Folder with one materialized subfolder per recipe, built once per session."""
    import model_library as library
    d = _reset_dir(artifacts_root / "_model_library")
    library.materialize(d)
    yield d
    _finish_dir(d, keep_artifacts)


@pytest.fixture(scope="session")
def migx_probe_dir(artifacts_root, keep_artifacts) -> Path:
    d = _reset_dir(artifacts_root / "_probes")
    yield d
    _finish_dir(d, keep_artifacts)


@pytest.fixture(scope="session")
def default_gpu_arch_source() -> Tuple[str, str]:
    """The default architecture and how it was chosen."""
    arch, source = find_default_gpu_arch()
    if arch is None:
        return DEFAULT_GPU_ARCH, f"{source}, using {DEFAULT_GPU_ARCH}"
    if arch not in GPU_ARCHES:
        return DEFAULT_GPU_ARCH, (f"{source} reported {arch}, which is not in GPU_ARCHES, "
                                  f"using {DEFAULT_GPU_ARCH}")
    return arch, f"reported by {source}"


@pytest.fixture(scope="session")
def default_gpu_arch(default_gpu_arch_source) -> str:
    """The local GPU architecture from amdgpu-arch when it is in GPU_ARCHES, else gfx942."""
    return default_gpu_arch_source[0]


@pytest.fixture(scope="session")
def gpu_retarget_newer(default_gpu_arch) -> Tuple[str, str]:
    """(source, target) one generation apart: default -> newer, or older -> default."""
    i = GPU_ARCHES.index(default_gpu_arch)
    if i + 1 < len(GPU_ARCHES):
        return GPU_ARCHES[i], GPU_ARCHES[i + 1]
    return GPU_ARCHES[i - 1], GPU_ARCHES[i]


@pytest.fixture(scope="session")
def gpu_retarget_older(default_gpu_arch) -> Tuple[str, str]:
    """(source, target) one generation apart: default -> older, or newer -> default."""
    i = GPU_ARCHES.index(default_gpu_arch)
    if i > 0:
        return GPU_ARCHES[i], GPU_ARCHES[i - 1]
    return GPU_ARCHES[i + 1], GPU_ARCHES[i]


@pytest.fixture(scope="session")
def gpu_target_probe(migx_driver, model_library, migx_probe_dir,
                     default_gpu_arch_source) -> MIGXProbe:
    arch, source = default_gpu_arch_source
    program, result = _run_probe(migx_driver, model_library, migx_probe_dir,
                                 "gpu_target", "--gpu", "--gpu-arch", arch)
    if result.returncode == 0 and program.is_file():
        return MIGXProbe(True, value=arch)
    return MIGXProbe(
        False,
        f"cross-compiling for {arch} ({source}) failed, {_failure_detail(result)}")


@pytest.fixture(scope="session")
def gpu_device_probe(migx_driver, model_library, migx_probe_dir) -> MIGXProbe:
    program, result = _run_probe(migx_driver, model_library, migx_probe_dir,
                                 "gpu_device", "--gpu", "--recompilable")
    if result.returncode != 0 or not program.is_file():
        return MIGXProbe(
            False,
            f"compiling for a local GPU failed, {_failure_detail(result)}")
    from program_file import ProgramFile
    arch = ProgramFile.load(program).gpu_arch()
    if not arch:
        return MIGXProbe(
            False, "the program compiled with --recompilable records no gpu_target")
    return MIGXProbe(True, value=arch)


@pytest.fixture(scope="session")
def gpu_target_available(gpu_target_probe) -> bool:
    return gpu_target_probe.ok


@pytest.fixture(scope="session")
def local_gpu_arch(gpu_device_probe) -> Optional[str]:
    """Architecture recorded for the local GPU, e.g. gfx942:sramecc+:xnack-, or None."""
    return gpu_device_probe.value


@pytest.fixture(scope="session")
def default_target(pytestconfig, request) -> str:
    target = pytestconfig.getoption("--target")
    if target != "auto":
        return target
    return "gpu" if request.getfixturevalue("local_gpu_arch") else "ref"


@pytest.fixture(autouse=True)
def _migx_capabilities(request):
    if request.node.get_closest_marker("gpu_device"):
        probe = request.getfixturevalue("gpu_device_probe")
        if not probe.ok:
            pytest.skip(f"needs a GPU device: {probe.detail}")
    elif request.node.get_closest_marker("gpu_target"):
        probe = request.getfixturevalue("gpu_target_probe")
        if not probe.ok:
            pytest.skip(f"needs the GPU target in migraphx-driver: {probe.detail}")


@pytest.fixture
def case_dir(request, artifacts_root, keep_artifacts) -> Path:
    """Empty folder for this test only; kept when the test fails or with --keep-artifacts."""
    path = Path(request.node.path)
    category = _category(path) or "_root"
    d = artifacts_root / category / path.stem / _sanitize(request.node.name)
    # Logged before the reset so the path is reported even when the reset fails
    LOG.info("case dir: %s", d)
    _reset_dir(d)
    yield d
    reports = (getattr(request.node, "rep_setup",
                       None), getattr(request.node, "rep_call", None))
    failed = any(r is not None and r.failed for r in reports)
    _finish_dir(d, keep_artifacts or failed)


@pytest.fixture
def migx(migx_driver, case_dir) -> MIGXDriver:
    """The driver running in case_dir and logging to case_dir/_migx_logs."""
    return migx_driver.bind(case_dir)


@pytest.fixture
def model(model_library, case_dir):
    """model(name) copies a recipe's files into case_dir and returns a CaseModel."""
    from model_library import copy_materialized

    def copy(name):
        return copy_materialized(model_library, name, case_dir)

    return copy


@pytest.fixture
def migx_perf(migx, default_target, perf_iterations):
    """migx_perf(program, target=None, *extra) smoke-runs perf and returns MIGXPerfReport."""
    from verifiers import run_migx_perf

    def run(program, target=None, *extra):
        return run_migx_perf(migx, program, target or default_target,
                             perf_iterations, extra)

    return run
