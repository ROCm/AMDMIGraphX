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
"""Run migraphx-driver as a subprocess, log every call, and check its outcome."""
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

IS_WINDOWS = os.name == "nt"
EXE_SUFFIX = ".exe" if IS_WINDOWS else ""


def _version_key(path: Path) -> Tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else -1 for p in path.name.split("."))


def _find_rocm_root() -> Optional[Path]:
    """The ROCm install root, or None when there is no default for this platform."""
    if not IS_WINDOWS:
        return Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
    # The HIP SDK installer sets HIP_PATH; the root itself is versioned
    hip_path = os.environ.get("HIP_PATH")
    if hip_path:
        return Path(hip_path)
    sdk_dir = Path(os.environ.get("ProgramFiles", r"C:\Program Files"), "AMD", "ROCm")
    versions = [p for p in sdk_dir.glob("*") if p.is_dir()] if sdk_dir.is_dir() else []
    return max(versions, key=_version_key) if versions else None


ROCM_ROOT_DEFAULT = _find_rocm_root()

# Not MIGRAPHX_DRIVER: the driver warns about every MIGRAPHX* variable it does not know
MIGX_DRIVER_ENV = "MIGX_DRIVER"
MIGX_DRIVER_DEFAULT = (ROCM_ROOT_DEFAULT / "bin" / f"migraphx-driver{EXE_SUFFIX}"
                       if ROCM_ROOT_DEFAULT else None)
MIGX_LOG_DIR = "_migx_logs"

# The Windows HIP SDK ships the LLVM tools in bin; Linux ROCm keeps them in llvm/bin
AMDGPU_ARCH_DEFAULT = (ROCM_ROOT_DEFAULT / ("bin" if IS_WINDOWS else "llvm/bin") /
                       f"amdgpu-arch{EXE_SUFFIX}" if ROCM_ROOT_DEFAULT else None)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_GFX_RE = re.compile(r"^gfx[0-9a-f]+$")

# get_compiler_warnings() probes optional warnings with hip_has_flags; when hipRTC does not know
# one it prints "error: unknown warning option" to stdout, which is not an argument error
_WARNING_PROBES_SRC = (Path(__file__).resolve().parents[2] / "src" / "targets" / "gpu" /
                       "compile_hip_code_object.cpp")
_WARNING_PROBE_RE = re.compile(r'hip_has_flags\(\{\s*"-Werror"\s*,\s*"(-W[^"]+)"\s*\}\)')
# clang may append "; did you mean ...?" and "[-Werror,...]", so only the prefix is matched
_UNKNOWN_WARNING_RE = re.compile(r"^error: unknown warning option '(-W[^']+)'")


def _probed_warning_flags() -> frozenset:
    """The warning flags probed by hip_has_flags, or none when the source tree is absent."""
    if not _WARNING_PROBES_SRC.is_file():
        return frozenset()
    flags = frozenset(
        _WARNING_PROBE_RE.findall(_WARNING_PROBES_SRC.read_text(encoding="utf-8")))
    if not flags:
        raise RuntimeError(
            f"no hip_has_flags warning probes found in {_WARNING_PROBES_SRC}")
    return flags


_PROBED_WARNING_FLAGS = _probed_warning_flags()


def _is_ignored_error(line: str) -> bool:
    m = _UNKNOWN_WARNING_RE.match(line)
    return m is not None and m.group(1) in _PROBED_WARNING_FLAGS


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def find_migx_driver(explicit: Optional[str] = None
                     ) -> Tuple[Optional[Path], List[str]]:
    """The driver to test and the places that were tried, in lookup order."""
    tried = []
    if explicit:
        tried.append(f"--migx-driver {explicit}")
        path = Path(explicit)
        return (path.resolve() if path.is_file() else None), tried
    env = os.environ.get(MIGX_DRIVER_ENV)
    if env:
        tried.append(f"${MIGX_DRIVER_ENV}={env}")
        path = Path(env)
        return (path.resolve() if path.is_file() else None), tried
    tried.append("PATH")
    found = shutil.which("migraphx-driver")
    if found:
        return Path(found).resolve(), tried
    if MIGX_DRIVER_DEFAULT is None:
        tried.append("no ROCm install found ($HIP_PATH, %ProgramFiles%\\AMD\\ROCm)")
        return None, tried
    tried.append(str(MIGX_DRIVER_DEFAULT))
    if MIGX_DRIVER_DEFAULT.is_file():
        return MIGX_DRIVER_DEFAULT, tried
    return None, tried


def find_default_gpu_arch() -> Tuple[Optional[str], str]:
    """The architecture of the first local GPU reported by amdgpu-arch, or None, and its source."""
    found = shutil.which("amdgpu-arch")
    if found is None and AMDGPU_ARCH_DEFAULT and AMDGPU_ARCH_DEFAULT.is_file():
        found = str(AMDGPU_ARCH_DEFAULT)
    if found is None:
        where = f"at {AMDGPU_ARCH_DEFAULT}" if AMDGPU_ARCH_DEFAULT else "in a ROCm install"
        return None, f"amdgpu-arch not found in PATH or {where}"
    try:
        proc = subprocess.run([found],
                              capture_output=True,
                              timeout=30,
                              check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"{found} failed: {e}"
    if proc.returncode != 0:
        return None, f"{found} exited with code {proc.returncode}"
    # One line per GPU; the first one is used
    for line in proc.stdout.decode(errors="replace").splitlines():
        line = line.strip()
        if _GFX_RE.match(line):
            return line, found
    return None, f"{found} printed no gfx architecture"


def _command_line(args: Sequence[str]) -> str:
    if IS_WINDOWS:
        return subprocess.list2cmdline(args)
    return shlex.join(args)


def _env_lines(env: Dict[str, str]) -> List[str]:
    """The env: log line for the variables a call added, or none."""
    if not env:
        return []
    return ["env: " + " ".join(f"{k}={v}" for k, v in sorted(env.items()))]


@dataclass
class MIGXDriverResult:
    """One driver call; stdout and stderr are stored with ANSI colour codes removed."""
    args: List[str]
    cwd: Path
    returncode: Optional[int]
    stdout: str
    stderr: str
    duration: float
    log_path: Optional[Path]
    timed_out: bool = False
    # Variables added to the inherited environment for this call
    env: Dict[str, str] = field(default_factory=dict)

    @property
    def output(self) -> str:
        return self.stdout + "\n" + self.stderr

    @property
    def argument_errors(self) -> List[str]:
        # Argument errors are printed to stdout as "error: ..." while the exit code stays 0
        return [
            line for line in self.stdout.splitlines()
            if line.startswith("error:") and not _is_ignored_error(line)
        ]

    def describe(self, tail: int = 40) -> str:
        lines = self.output.strip().splitlines()[-tail:]
        header = [f"command: {_command_line(self.args)}"]
        header += _env_lines(self.env)
        header += [
            f"cwd: {self.cwd}",
            f"exit code: {self.returncode}" +
            (" (timed out)" if self.timed_out else ""),
            f"log: {self.log_path}",
            f"last {len(lines)} lines of output:",
            f"argument errors: {self.argument_errors}",
        ]
        return "\n".join(header + lines)


class MIGXDriver:
    """migraphx-driver bound to a working folder and a log folder."""

    def __init__(self,
                 path: Path,
                 timeout: float = 900.0,
                 cwd: Optional[Path] = None,
                 log_dir: Optional[Path] = None):
        self.path = Path(path)
        self.timeout = timeout
        self.cwd = Path(cwd) if cwd else None
        self.log_dir = Path(log_dir) if log_dir else None

    def bind(self, case_dir: Path) -> "MIGXDriver":
        """A driver running in case_dir and logging to case_dir/_migx_logs."""
        case_dir = Path(case_dir)
        return MIGXDriver(self.path, self.timeout, case_dir,
                          case_dir / MIGX_LOG_DIR)

    def run(self,
            cmd: str,
            *args,
            cwd: Optional[Path] = None,
            env: Optional[Dict[str, str]] = None) -> MIGXDriverResult:
        """env adds variables to the inherited environment of this call only."""
        cwd = Path(cwd) if cwd else (self.cwd or Path.cwd())
        argv = [str(self.path), cmd] + [str(a) for a in args]
        start = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(argv,
                                  cwd=cwd,
                                  env={**os.environ, **env} if env else None,
                                  capture_output=True,
                                  timeout=self.timeout,
                                  check=False)
            returncode, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            returncode, out, err = None, e.stdout or b"", e.stderr or b""
        result = MIGXDriverResult(
            args=argv,
            cwd=cwd,
            returncode=returncode,
            stdout=strip_ansi(out.decode(errors="replace")),
            stderr=strip_ansi(err.decode(errors="replace")),
            duration=time.monotonic() - start,
            log_path=None,
            timed_out=timed_out,
            env=dict(env or {}))
        result.log_path = self._write_log(cmd, result)
        if timed_out:
            raise AssertionError(
                f"migraphx-driver timed out after {self.timeout}s\n" +
                result.describe())
        return result

    def run_ok(self,
               cmd: str,
               *args,
               cwd: Optional[Path] = None,
               env: Optional[Dict[str, str]] = None) -> MIGXDriverResult:
        """Run and require exit code 0 with no argument error."""
        result = self.run(cmd, *args, cwd=cwd, env=env)
        if result.returncode != 0 or result.argument_errors:
            raise AssertionError("migraphx-driver failed\n" + result.describe())
        return result

    def run_fails(self,
                  cmd: str,
                  *args,
                  match: Optional[str] = None,
                  kind: str = "runtime",
                  cwd: Optional[Path] = None,
                  env: Optional[Dict[str, str]] = None) -> MIGXDriverResult:
        """Run and require a failure.

        kind="runtime": an error thrown after parsing, so a non-zero exit code; match is
        searched in stdout and stderr.
        kind="argument": an option the parser rejects, reported on stdout as "error: ..." with
        exit code 0 (a known issue); match is searched in stdout and the exit code is ignored.
        """
        if kind not in ("runtime", "argument"):
            raise ValueError(f"unknown failure kind: {kind}")
        result = self.run(cmd, *args, cwd=cwd, env=env)
        if kind == "runtime":
            if result.returncode == 0:
                raise AssertionError(
                    "migraphx-driver was expected to fail\n" + result.describe())
            text = result.output
        else:
            if not result.argument_errors:
                raise AssertionError(
                    "migraphx-driver was expected to report an argument error\n" +
                    result.describe())
            text = result.stdout
        if match is not None and not re.search(match, text):
            raise AssertionError(
                f"migraphx-driver failed without matching {match!r}\n" +
                result.describe())
        return result

    def _write_log(self, cmd: str, result: MIGXDriverResult) -> Optional[Path]:
        if self.log_dir is None:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        index = len(list(self.log_dir.glob("*.txt"))) + 1
        path = self.log_dir / f"{index:02d}-{cmd}.txt"
        path.write_text("\n".join([
            f"cwd: {result.cwd}",
            f"command: {_command_line(result.args)}",
        ] + _env_lines(result.env) + [
            f"exit code: {result.returncode}" +
            (" (timed out)" if result.timed_out else ""),
            f"duration: {result.duration:.2f}s",
            "--- stdout ---",
            result.stdout,
            "--- stderr ---",
            result.stderr,
        ]),
                        encoding="utf-8")
        return path
