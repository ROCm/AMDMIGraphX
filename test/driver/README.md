# migraphx-driver end-to-end tests

A standalone pytest suite that runs `migraphx-driver` as a subprocess and checks the files it
writes. It is not built or registered by CMake; run it by hand against any driver binary.

## 1. Purpose and scope

Covered, through command-line arguments only:

- **Recompile**: the `--recompilable` compiler flag, and the `recompile <in> -o <out>`
  subcommand with `--gpu`, `--ref`, `--gpu-arch`, `--exhaustive-tune` and `--backend-options`.
- **External weights**: the loader flags `--external-weights [N]`, `--external-weights-file`,
  `--reuse-external-data` and `--verify-external-weights`, on `compile`, `read`, `perf` and
  `recompile`.
- Their combinations: recompiling programs with external weights, and retargeting
  cross-compiled programs.

Not covered: the C++/Python APIs for these features (see `test/` and `test/py/`), the
correctness of kernels (`test/verify/`), and driver commands unrelated to the features above.

Each test checks the exact set of files produced, parses the saved programs (versions,
literals, external references, recipe comments), compares MD5s against the model manifest,
smoke-runs `perf` on every program the local machine can execute, and optionally compares
outputs with a numpy reference.

## 2. Setup

Python 3.8 or later. Create a venv at the repo root (`.venv` is already gitignored):

```bash
# Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r test/driver/requirements.txt
```

```powershell
# Windows
py -m venv .venv
.venv\Scripts\activate
pip install -r test\driver\requirements.txt
```

`requirements.txt` installs `pytest`, `numpy`, `onnx` and `msgpack`. If one of them is missing
the session stops at start-up with the `pip install` command to run.

**Optional numerics check.** `check_numerics` needs the `migraphx` Python module, which comes
with ROCm or the build, not with pip. Put its folder on `PYTHONPATH`:

```bash
export PYTHONPATH=/opt/rocm/lib:$PYTHONPATH     # or <build>/lib
python -c "import migraphx"
```

Without it the numerics step emits a warning and the rest of the test still runs.

**Driver lookup**, first match wins:

1. `--migx-driver PATH`
2. the `MIGX_DRIVER` environment variable
3. `migraphx-driver` on `PATH` (`.exe` on Windows)
4. `<ROCm root>/bin/migraphx-driver` (`.exe` on Windows)

The ROCm root is `$ROCM_PATH`, else `/opt/rocm`, on Linux. On Windows it is the HIP SDK
root: `%HIP_PATH%`, else the newest `%ProgramFiles%\AMD\ROCm\<version>`.

If none is found the session exits with the list of places tried. The variable is
`MIGX_DRIVER`, not `MIGRAPHX_DRIVER`, because the driver warns about every `MIGRAPHX*`
variable it does not know.

**Capabilities.** At session start two probes compile `add_small`:

| Capability | Probe | Unlocks |
|---|---|---|
| GPU target | `compile --gpu --gpu-arch <default arch>` | `gpu_target` tests: cross-compiling and retargeting, no device needed |
| GPU device | `compile --gpu --recompilable`, reads the recorded arch | `gpu_device` tests: running and recompiling on the local GPU; `--target auto` picks `gpu` |

**Default GPU architecture.** The `gpu_target` probe and the `cross_compile/` tests take their
architectures from `GPU_ARCHES` in `conftest.py`. It holds one architecture per generation,
oldest first (`gfx942`, `gfx1151`, `gfx1201`). The default architecture is the first `gfx...`
line printed by `amdgpu-arch` (`amdgpu-arch.exe` on Windows), found on `PATH` or at
`<ROCm root>/llvm/bin/amdgpu-arch` (`<ROCm root>\bin\amdgpu-arch.exe` on Windows). If the tool fails, or reports an architecture that is not in
`GPU_ARCHES`, the default is `gfx942`. Retarget tests pick their pairs from the list, starting
at the default:

- Newer generation: default -> next newer; if the default is the newest, next older -> default.
- Older generation (allowed, with a warning): default -> next older; if the default is the
  oldest, next newer -> default.
- Same generation: default -> default, recompiled with a different `--gpu-num-cus`.

To support another architecture, add it to `GPU_ARCHES` in generation order.

## 3. Running

Run from the repo root (or `cd test/driver` and drop the path).

```bash
pytest test/driver -v                                  # everything
pytest test/driver/external_weights                    # one category folder
pytest test/driver -m recompile                        # by marker
pytest test/driver -m "recompile and not gpu_device"   # device-less recompile coverage
pytest test/driver -m "not gpu_device" --target ref    # what runs without a GPU
pytest test/driver -k threshold                        # by name
pytest test/driver --keep-artifacts --artifacts-dir ./tmp/driver-tests \
       --migx-driver build/bin/migraphx-driver
pytest test/driver -rsx                                # show skip and xfail reasons
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--migx-driver PATH` | lookup above | driver binary to test |
| `--migx-driver-timeout S` | `900` | seconds one driver call may take |
| `--target {auto,gpu,ref}` | `auto` | target of target-independent tests; `auto` is `gpu` when a device is found, else `ref` |
| `--perf-iterations N` | `10` | `-n` of each `perf` smoke run |
| `--keep-artifacts` | off | keep every case folder, `_model_library` and `_probes` |
| `--artifacts-dir DIR` | `<system temp>/migx-driver-tests` | root of all artifacts |

## 4. Layout

```text
test/driver/
  README.md                 this file
  pytest.ini                pythonpath = ., importlib import mode, strict markers, marker registry
  requirements.txt          pytest, numpy, onnx, msgpack
  conftest.py               options, folder markers, capability probes and gating, fixtures
  migx_driver.py            MIGXDriver / MIGXDriverResult: run, log and check one driver call
  program_file.py           ProgramFile: reads a saved .mxr (msgpack) or .json program
  verifiers.py              file-set, hash, layout and threshold checks; perf; numerics
  model_library/
    __init__.py             names(), get(), materialize(), copy_materialized()
    __main__.py             python -m model_library --out DIR [--only NAME ...] [--list]
    recipe.py               ModelSpec, TensorSpec, @recipe registry, ONNX writer, manifest
    recipes/
      __init__.py           imports every module in the folder (auto-registration)
      add_small.py          X + W, [4,8,8], 1 KiB; the probe model
      add_large.py          X + W, [16,16,32], 32 KiB (below the 128K default threshold)
      add_huge.py           X + W, [64,64,64], 1 MiB (above the default threshold)
      add_mul_mixed.py      Y0 = X + W_big (32 KiB), Y1 = Z * W_small (96 B)
      add_mul_default_threshold.py  Y0 = X + W_ext (256 KiB), Y1 = Z * W_mid (128 KiB)
      add_relu_reduce.py    ReduceSum(Relu(X + W)), several JIT kernels, no GEMM
      add_large_onnx_ext.py add_large with W in ONNX external data (.weight)
      mixed_onnx_ext.py     W_ext in ONNX external data, W_emb (32 KiB) embedded
  recompile/                --recompilable and recompile, inline weights
  external_weights/         the external-weights flags on their own
  recompile_external_weights/  recompile of programs with external weights
  cross_compile/            --gpu-arch cross-compiling and retargeting
```

Category folders have no `__init__.py`: `--import-mode=importlib` plus `pythonpath = .` let
every test import the helpers by plain name (`from verifiers import ...`). Keep test file
basenames unique anyway.

## 5. Lifecycle

```mermaid
flowchart TD
    session["Session: find driver, materialize model library, probe capabilities lazily"] --> setup
    setup["case_dir: wipe and create artifacts-dir/category/module/test"] --> copyModel["model(name) copies the recipe files into case_dir"]
    copyModel --> runCmd["migx.run compile / recompile / read, logged to case_dir/_migx_logs"]
    runCmd --> checkFiles["assert_file_set: exact files, no *.tmp"]
    checkFiles --> deepCheck["ProgramFile: version, literals, refs, comments; md5 and layout of weights"]
    deepCheck --> perfRun["migx_perf on each runnable program"]
    perfRun --> numerics["check_numerics (optional, needs the migraphx module)"]
    numerics --> teardown{"Passed and no --keep-artifacts?"}
    teardown -->|yes| cleanup["remove case_dir"]
    teardown -->|no| keep["keep case_dir, list it in the terminal summary"]
```

- **Session.** `model_library` writes every recipe once to `<artifacts-dir>/_model_library`.
  Probes run on first use in `<artifacts-dir>/_probes/<probe>`; their results are cached for
  the session.
- **Capability gating.** The autouse `_migx_capabilities` fixture skips a test marked
  `gpu_device` when the device probe failed, else a test marked `gpu_target` when the target
  probe failed. The skip reason contains the probe's exit code, last output line and log path.
- **Case folders.** `<artifacts-dir>/<category>/<module stem>/<test name>`, with the test name
  (including parameters) reduced to `[A-Za-z0-9_.-]` and 96 characters. The folder is wiped
  before the test, so reruns start clean.
- **Case folder in the log.** At setup each test logs `case dir: <path>` (logger `migx`, level
  INFO; `pytest.ini` sets `log_level = INFO`), and each probe logs `probe dir: <path>`. A
  failed test's report shows the line under "Captured log setup"; `--log-cli-level=INFO`
  prints it live for every test, and `--log-file FILE` writes it to a file.
- **Keep policy.** A folder is kept when the setup or call phase failed, or with
  `--keep-artifacts`; kept folders are listed under "migraphx-driver test artifacts kept" at the
  end of the run. `_model_library` and `_probes` are kept only with `--keep-artifacts`.
- **Logs.** Each driver call writes `case_dir/_migx_logs/NN-<command>.txt`:

  ```text
  cwd: /tmp/migx-driver-tests/external_weights/test_threshold/test_threshold_values_4K-4096_
  command: /opt/rocm/bin/migraphx-driver compile add_mul_mixed.onnx --gpu --external-weights 4K --binary -o a.mxr
  exit code: 0
  duration: 3.21s
  --- stdout ---
  ...
  --- stderr ---
  ...
  ```

  A call made with `env=` has an `env: NAME=value ...` line after `command:`. Files under
  `_migx_logs` are ignored by every file-set check.

## 6. Helper APIs

### `migx_driver.py`

- `MIGXDriver(path, timeout, cwd, log_dir)`; `.bind(case_dir)` returns a driver that runs in
  `case_dir` and logs to `case_dir/_migx_logs`. The `migx` fixture is the bound driver.
- `.run(cmd, *args, cwd=None, env=None) -> MIGXDriverResult`. Raises on timeout; otherwise never
  raises. `env` adds variables to the inherited environment of that call only (use it rather
  than `monkeypatch.setenv`, which would reach every call of the test and is not logged);
  `run_ok` and `run_fails` take it too.
- `.run_ok(...)`: requires exit code 0 and no `error:` line on stdout.
- `.run_fails(..., match=regex, kind="runtime")`:
  - `kind="runtime"`: an error thrown after parsing; requires a non-zero exit code and `match`
    in stdout or stderr.
  - `kind="argument"`: an option the parser rejects; requires an `error:` line and `match` in
    stdout. The exit code is not checked, because the driver returns 0 (see section 9).
- `MIGXDriverResult`: `args`, `cwd`, `returncode`, `stdout`, `stderr` (ANSI codes stripped),
  `duration`, `log_path`, `timed_out`, `env`; `.output` is stdout plus stderr; `.argument_errors` lists
  the `error:` lines; `.describe()` is the text shown when an assertion fails.
  `error: unknown warning option` lines for the flags probed with `hip_has_flags` in
  `src/targets/gpu/compile_hip_code_object.cpp` are not counted as argument errors.
- `find_migx_driver(explicit) -> (path or None, places tried)`; `MIGX_LOG_DIR = "_migx_logs"`.

### `program_file.py`

`ProgramFile.load(path)` detects JSON (leading `{`) or msgpack and normalizes binary blobs
(msgpack `bin` chunks, JSON `{"bytes": [...]}`) to `bytes`.

- `.format` (`"json"` or `"msgpack"`), `.version`, `.migraphx_version`, `.target_names`,
  `.is_compiled`, `.modules()`, `.nodes(module=None)`.
- `.literals()`: every literal, both `@literal` nodes and literal data nested in operators
  (such as `gpu::literal`). Each `Literal` has `module`, `output`, `op`, `shape`, inline `data`
  or an `external` `ExternalRef`, plus `.is_external`, `.nbytes` and `.md5` (the reference
  checksum, or the MD5 of the inline bytes).
- `.external_refs()`, `.inline_literals()`.
- `ExternalRef(file_path, offset, size, checksum)`: `.is_absolute`, `.resolve(program_path)`
  (relative paths resolve against the program's folder), `.key()` for comparisons.
- `.comment(tag)`, `.gpu_target()`, `.gpu_arch()`, `.compile_options()`: the `@comment`
  metadata that `--recompilable` records (`gpu_target`, `gpu_compile_options`).

### `verifiers.py`

| Function | Checks |
|---|---|
| `assert_file_set(dir, expected)` | exactly these relative POSIX paths exist, and no `*.tmp` |
| `assert_no_tmp_files(dir)` | no staging file left behind |
| `file_md5(path)`, `snapshot_hashes(dir)` | prove inputs were not modified |
| `assert_inline_program(pf)` | no external references |
| `assert_external_program(pf)` | has external references |
| `assert_threshold_split(pf, n)` | literals of at least `n` bytes are external, smaller ones inline |
| `assert_external_refs_valid(pf)` | each ref: file exists, range in bounds, 64-byte aligned (not for ONNX `.weight` files), size equals the shape's bytes, MD5 matches; at least one ref |
| `refs_in_file(pf, path)` | the refs that resolve to one weights file |
| `assert_weights_layout(path, refs)` | no overlap, gaps are zero bytes shorter than 64, no trailing data |
| `literal_md5s(pf)` | set of literal MD5s |
| `assert_contains_initializers(pf, model, names=None)` | each manifest initializer MD5 is among the literal MD5s |
| `run_migx_perf(migx, program, target, iterations, extra)` | runs `perf`, returns `MIGXPerfReport(batch_size, rate, total_time_ms, summary)`, asserts rate and time are positive |
| `check_numerics(program, spec, target)` | runs the program through the `migraphx` module and compares with `spec.reference`; returns False with a warning if the module is missing |

The `migx_perf(program, target=None, *extra)` fixture wraps `run_migx_perf` with the session's
`--perf-iterations` and `default_target`.

### Fixtures

| Fixture | Scope | Provides |
|---|---|---|
| `migx_driver` | session | unbound `MIGXDriver` |
| `model_library` | session | folder with every materialized recipe |
| `gpu_target_probe`, `gpu_device_probe` | session | `MIGXProbe(ok, detail, value)` |
| `gpu_target_available` | session | bool |
| `default_gpu_arch` | session | default architecture from `amdgpu-arch` when it is in `GPU_ARCHES`, else `gfx942` |
| `default_gpu_arch_source` | session | `(arch, how it was chosen)`, shown in the probe's skip reason |
| `gpu_retarget_newer`, `gpu_retarget_older` | session | `(source, target)` one generation apart, picked from `GPU_ARCHES` |
| `local_gpu_arch` | session | recorded arch of the local GPU (e.g. `gfx942:sramecc+:xnack-`) or `None` |
| `default_target` | session | `gpu` or `ref` |
| `keep_artifacts`, `perf_iterations`, `artifacts_root` | session | option values |
| `case_dir` | test | the empty case folder |
| `migx` | test | driver bound to `case_dir` |
| `model` | test | `model(name) -> CaseModel` copied into `case_dir` |
| `migx_perf` | test | perf smoke runner |

## 7. Model library

A recipe is a function decorated with `@recipe` that returns a `ModelSpec`; the model is named
after the function.

`ModelSpec` fields: `name`, `description`, `inputs` and `outputs` (`TensorSpec(name, shape,
dtype)`), `initializers` (name to seeded numpy array), `nodes` (ONNX nodes), `reference`
(numpy function from inputs to outputs), `opset` (11 or 13), `external` (initializer names
stored in ONNX external data) and `tags`.

`materialize(out_dir)` writes `<out_dir>/<name>/` with `<name>.onnx`, `<name>.weight` when the
recipe has external initializers (written by hand: consecutive from offset 0, with `location`,
`offset`, `length` entries), and `manifest.json`:

```json
{
  "name": "add_large_onnx_ext", "description": "Y = X + W, ...",
  "onnx": "add_large_onnx_ext.onnx",
  "weight": "add_large_onnx_ext.weight", "opset": 13, "tags": ["external_data"],
  "inputs": [{"name": "X", "shape": [16, 16, 32], "dtype": "float32"}],
  "outputs": [{"name": "Y", "shape": [16, 16, 32], "dtype": "float32"}],
  "initializers": [{"name": "W", "shape": [16, 16, 32], "dtype": "float32",
                    "nbytes": 32768, "md5": "...", "external": true,
                    "offset": 0, "length": 32768}]
}
```

`copy_materialized(library_dir, name, dest)` (behind the `model` fixture) returns a `CaseModel`
with `spec`, `onnx`, `weight`, `manifest`, `files`, `.file_names` and `.initializer(name)`.

Inspect the models outside pytest:

```bash
cd test/driver
python -m model_library --list
python -m model_library --out ../../tmp/migx-model-library [--only add_huge add_mul_mixed]
```

**Adding a recipe:**

1. Create `model_library/recipes/<name>.py` with the MIT header and a function `<name>()`
   decorated with `@recipe`; `recipes/__init__.py` imports it automatically.
2. Use `random_array(shape, seed)` with a seed unique to each initializer, so MD5s are stable
   and distinct.
3. Keep initializers independent of each other in the graph: MIGraphX folds chains of constants
   (for example `(X + c1) * c2`), which would replace them with new literals whose MD5s match
   nothing in the manifest.
4. Give `reference` the exact numpy equivalent of the graph.
5. Run `python -m model_library --out ... --only <name>` on the test machine and check the
   files.

## 8. Test categories and markers

| Folder | Covers | Markers added from the folder |
|---|---|---|
| `recompile/` | `--recompilable` metadata, recompiling on the local device, recompile errors | `recompile` |
| `external_weights/` | threshold values, weights file location, output types, integrity (move, corrupt, truncate), `read` conversions, argument parsing | `external_weights` |
| `recompile_external_weights/` | where recompile stores weights (kept external by default, inline, reused, new file, `MIGRAPHX_RECOMPILE_INLINE_MXR`), verification and moves | `recompile`, `external_weights` |
| `cross_compile/` | `--gpu-arch` compile and retarget, generation rules, retarget errors, with external weights | `cross_compile`, `recompile`, `gpu_target` |

Capability markers, set with `pytestmark` or per test:

- `gpu_device`: needs a physical GPU (implies the GPU target).
- `gpu_target`: needs the GPU target in the driver, no device.

Tests with neither run on any machine, using `default_target`. All markers are registered in
`pytest.ini`; `--strict-markers` rejects anything else.

## 9. Driver behaviours and gotchas

- **Argument errors exit with code 0.** Options the parser rejects (`Invalid size`, unknown
  values) print `error: ...` to stdout and the process returns 0. Use
  `run_fails(kind="argument")`.
- **Spellcheck.** An invalid value starting with `-` that is within edit distance 5 of a flag
  is reported as "Did you mean ...?" instead of the real error; test values are at least 8
  characters long.
- **Runtime errors** (`MIGRAPHX_THROW` after parsing) exit non-zero with the message on stderr.
- **Logs go to stderr**, and `info` lines appear only with `--log-level info`; tests that match
  log lines pass it.
- **`--external-weights` takes an optional value**, so it consumes the next token that is not a
  flag: `compile --external-weights model.onnx` reads `model.onnx` as the size. Without N,
  follow the flag with another flag.
- **`--external-weights` needs `--binary` or `--json` output to a file (`-o`).** A non-file
  output fails at runtime, except no output type and no `-o`, which prints text and ignores
  the flag.
- **`compile` ignores `-o` for an already compiled program**, so conversions of a saved
  program use `read` (which loads without finalizing).
- **`perf` must use the target the program was compiled for.** Cross-compiled programs for a
  GPU that is not present are checked with `read`, not `perf`.
- **`recompile` targets the current context**: the local GPU, or the `--gpu-arch` cross target.
  Retargeting to an older generation (by the gfx number: gfx9 < gfx11 < gfx12) works but logs
  the warning `recompile: retargeting from gfxN (...) to the older gfxM (...)`; crossing a
  generation either way logs `note: graph decisions were made for ...`.
- **Weights file naming.** The weights file option is a base name (default `<output>.data`):
  each save writes a new generation `<stem>.<16 hex><suffix>` beside it (for example
  `a.mxr.<id>.data`), so tests find it with `weights_generation(case_dir, base)`. Saves stage
  through `*.tmp` files and rename them, the weights before the program; a missing folder fails
  with `Failure opening file`. Saving over a program removes the generations it referenced
  unless the new program still uses them.
- **`recompile` keeps external weights.** For an input with external weights and a binary or
  JSON output, recompile turns on `--reuse-external-data` and `--external-weights` (128K unless
  N is given): the output references the input's weights files, so deleting them breaks it, and
  an output in another folder needs `--external-data-allow` to load. With
  `MIGRAPHX_RECOMPILE_INLINE_MXR=1` the weights are saved as the given flags say (inline without
  flags); the driver warns that the variable is unused when the run never reads it.
- **External data confinement.** References are relative when the weights file is under the
  program's folder, otherwise absolute. Loading follows symlinks and rejects any external file
  outside the program's folder unless its folder is passed with `--external-data-allow`.
- **Known issues** are `xfail(strict=True)` tests in `external_weights/test_cli_parsing.py`:
  `test_argument_error_exit_code` and `test_compile_compiled_program_saves_output`. When the
  driver is fixed the test
  XPASSes, which strict mode reports as a failure: delete the marker (and update the affected
  tests and this section).

## 10. Adding a test or a category

Rules:

- A test is independent: it calls `model(name)` for its own copy, writes only in `case_dir`,
  and reads nothing another test wrote. Shared setup inside one file is a module-level
  function that runs the driver for that test (as in `test_integrity.py`), never a cached
  artifact.
- Driver calls go through `migx` (`run_ok` / `run_fails`), so every call is logged.
- Paths in arguments are relative to `case_dir`; build expected sets from `m.file_names`.

Pattern:

```python
def test_something(migx, model, case_dir, default_target, migx_perf):
    m = model("add_huge")
    migx.run_ok("compile", m.onnx.name, f"--{default_target}",
                "--external-weights", "--binary", "-o", "a.mxr")

    weights = weights_generation(case_dir, "a.mxr.data")
    assert_file_set(case_dir, m.file_names | {"a.mxr", weights})        # exact files
    pf = ProgramFile.load(case_dir / "a.mxr")                           # deep checks
    assert_external_program(pf)
    assert_external_refs_valid(pf)
    assert_contains_initializers(pf, m)
    migx_perf(case_dir / "a.mxr")                                       # smoke run
```

Mark tests that need a GPU with `pytestmark = pytest.mark.gpu_device` (or `gpu_target`), and
pass `"gpu"` to `migx_perf` explicitly in them.

New category: create the folder, add it to `CATEGORY_MARKERS` in `conftest.py`, register any
new marker in `pytest.ini`, and add a row to section 8.

Naming: anything that wraps or describes migraphx-driver uses the `migx` prefix (`MIGXDriver`,
`migx_perf`, `--migx-driver`, `MIGX_DRIVER`, `_migx_logs`).

Every `.py` and `.txt` file carries the MIT header (`tools/check_stamped.py`), and Python is
formatted with `python3 tools/format.py -i origin/develop` after staging.

## 11. Troubleshooting

- **A test failed.** Open its case folder: the `case dir:` line under "Captured log setup" in
  the failure report, also listed at the end of the run. `_migx_logs`
  has every call in order with its exit code and output; `cd` into the folder and paste the
  `command:` line, with the assignments of its `env:` line if it has one, to replay it. The model files and outputs are next to it.
- **Rerun with everything kept:** `pytest <test id> --keep-artifacts -v`.
- **See every case folder as tests run:** `pytest test/driver --log-cli-level=INFO`.
- **Skipped `needs a GPU device` / `needs the GPU target`:** the reason includes the probe log
  under `<artifacts-dir>/_probes/<probe>/_migx_logs`; rerun with `--keep-artifacts` to keep it.
  Typical causes: no ROCm device visible, a driver built without the GPU target, or the
  default architecture not supported by the installed compiler. The skip reason names the
  architecture and how it was chosen; check the output of `amdgpu-arch`.
- **`migraphx-driver not found`:** pass `--migx-driver` or set `MIGX_DRIVER`.
- **`missing Python packages`:** activate the venv and install `requirements.txt`.
- **`numerics not checked` warning:** set `PYTHONPATH` to the folder with the `migraphx`
  module.
- **Timeouts:** raise `--migx-driver-timeout`; exhaustive tuning is the slowest test.

## 12. Validating harness changes

After changing `conftest.py`, the helpers or the model library:

1. `pytest test/driver --collect-only -q`: no import errors and no unknown markers.
2. `python -m model_library --out <dir>` from `test/driver`: each recipe folder has its
   `.onnx` and `manifest.json`, and the `*_onnx_ext` recipes their `.weight`.
3. `pytest test/driver -v -rsx` on a GPU machine: the known issues report `XFAIL`, and every
   skip names the missing capability.
4. `pytest test/driver -m "not gpu_device" --target ref`: runs without a device; `cross_compile`
   still runs when the driver has the GPU target.
5. Keep policy: a passing test leaves no case folder; `--keep-artifacts` keeps all of them plus
   `_model_library`; a deliberately broken assertion keeps that case folder, lists it in the
   summary, shows `case dir: <path>` under "Captured log setup" in its report, and its logged
   commands replay by hand.
6. Selection: `pytest test/driver/external_weights`, `-m recompile` and
   `-m "recompile and not gpu_device"` select the expected tests.
