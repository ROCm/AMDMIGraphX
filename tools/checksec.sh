#!/usr/bin/env bash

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
# Verify Linux hardening flags on shipped MIGraphX binaries (SEC-00802 / SEC-00469).
set -euo pipefail

build_dir="${BUILD_DIR:-build}"
require_checksec="${CHECKSEC_REQUIRED:-0}"

if ! command -v checksec >/dev/null 2>&1; then
    if [[ "${require_checksec}" == "1" ]]; then
        echo "checksec is required but not installed"
        exit 1
    fi
    echo "checksec not installed; skipping hardening gate"
    exit 0
fi

if ! command -v readelf >/dev/null 2>&1; then
    echo "readelf is required for hardening verification"
    exit 1
fi

shopt -s nullglob
driver_bins=("${build_dir}/bin/migraphx-driver")
library_bins=("${build_dir}/lib/libmigraphx.so"*)
binaries=("${driver_bins[@]}" "${library_bins[@]}")

# Returns success when at least one of the given paths is a regular file.
any_exists() {
    local path
    for path in "$@"; do
        [[ -f "${path}" ]] && return 0
    done
    return 1
}

missing=()
any_exists "${driver_bins[@]}" || missing+=("${build_dir}/bin/migraphx-driver")
any_exists "${library_bins[@]}" || missing+=("${build_dir}/lib/libmigraphx.so*")

run_checksec() {
    local bin="$1"
    if checksec file "${bin}" --output json >/dev/null 2>&1; then
        checksec file "${bin}" --output json
        return 0
    fi
    if checksec --file="${bin}" --output json >/dev/null 2>&1; then
        checksec --file="${bin}" --output json
        return 0
    fi
    return 1
}

verify_with_readelf() {
    local bin="$1"
    local is_shared="$2"
    local failed=0

    if ! readelf -s "${bin}" 2>/dev/null | grep -q '__stack_chk_fail'; then
        echo "Missing stack canary for ${bin}"
        failed=1
    fi

    if ! readelf -l "${bin}" 2>/dev/null | grep -q 'GNU_RELRO'; then
        echo "Missing GNU_RELRO for ${bin}"
        failed=1
    elif ! readelf -d "${bin}" 2>/dev/null | grep -q 'BIND_NOW'; then
        echo "Missing BIND_NOW (full RELRO) for ${bin}"
        failed=1
    fi

    local elf_type
    elf_type="$(readelf -h "${bin}" 2>/dev/null | awk '/Type:/ {print $2}')"
    if [[ "${elf_type}" != "DYN" ]]; then
        if [[ "${is_shared}" == "1" ]]; then
            echo "Expected shared object (Type DYN) for ${bin}, got ${elf_type}"
        else
            echo "Missing PIE (Type DYN) for ${bin}, got ${elf_type}"
        fi
        failed=1
    fi

    return "${failed}"
}

verify_with_checksec_json() {
    local bin="$1"
    local is_shared="$2"
    local json="$3"

    python3 - "${json}" "${is_shared}" "${bin}" <<'PY'
import json
import sys

payload = json.loads(sys.argv[1])
is_shared = sys.argv[2] == "1"
path = sys.argv[3]

if isinstance(payload, list):
    entry = next((item for item in payload if item.get("name") == path), payload[0])
else:
    entry = payload

checks = entry.get("checks", entry)

def field(value):
    # checksec 3.x JSON reports {"value": "...", "status": "..."} per check.
    # Older output is a plain string.
    if isinstance(value, dict):
        value = value.get("value", "")
    return "" if value is None else str(value)

canary = field(checks.get("canary", ""))
relro = field(checks.get("relro", ""))
pie = field(checks.get("pie", ""))

failed = False
if "Canary Found" not in canary:
    print(f"Missing stack canary for {path}: {canary!r}")
    failed = True
if "Full RELRO" not in relro:
    print(f"Missing full RELRO for {path}: {relro!r}")
    failed = True
if is_shared:
    if "DSO" not in pie.upper():
        print(f"Expected DSO for shared library {path}, got {pie!r}")
        failed = True
elif "PIE Enabled" not in pie and "Static PIE" not in pie:
    print(f"Missing PIE for {path}: {pie!r}")
    failed = True

sys.exit(1 if failed else 0)
PY
}

found=0
failed=0
for bin in "${binaries[@]}"; do
    [[ -f "${bin}" ]] || continue
    found=1

    is_shared=0
    if [[ "${bin}" == *.so* ]]; then
        is_shared=1
    fi

    echo "Checking ${bin}"
    json=""
    if ! command -v python3 >/dev/null 2>&1; then
        echo "python3 unavailable; falling back to readelf for ${bin}"
        if ! verify_with_readelf "${bin}" "${is_shared}"; then
            failed=1
        fi
    elif json="$(run_checksec "${bin}" 2>/dev/null)"; then
        echo "${json}"
        if ! verify_with_checksec_json "${bin}" "${is_shared}" "${json}"; then
            failed=1
        fi
    else
        echo "checksec JSON unavailable; falling back to readelf for ${bin}"
        if ! verify_with_readelf "${bin}" "${is_shared}"; then
            failed=1
        fi
    fi
done

if ((${#missing[@]} > 0)); then
    if [[ "${require_checksec}" == "1" ]]; then
        printf 'Expected artifact not found: %s
' "${missing[@]}"
        exit 1
    fi
    if ((found == 0)); then
        echo "No MIGraphX binaries found under ${build_dir}; skipping"
        exit 0
    fi
    printf 'Artifact not found, not checked: %s
' "${missing[@]}"
fi

exit "${failed}"
