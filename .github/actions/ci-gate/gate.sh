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

# CI gate for ci.yaml and windows.yaml; see action.yml for what it decides.
# Writes mode=full|docs-only|blocked plus lint=/build= to $GITHUB_OUTPUT.
set -euo pipefail

# Paths that never affect the build or the tests. docs/CMakeLists.txt is part
# of the CMake build (add_subdirectory(docs)), so CMake files are never
# documentation. Keep in sync with isDocFile() in the Jenkinsfile.
is_doc() {
    case "$1" in
        CMakeLists.txt | */CMakeLists.txt | *.cmake) return 1 ;;
        docs/* | *.md | *.rst | .readthedocs.yaml) return 0 ;;
        *) return 1 ;;
    esac
}

# Prints the login of an owner, member or collaborator whose latest review
# state is APPROVED. Comments don't change a reviewer's state; a later
# CHANGES_REQUESTED or DISMISSED review does.
trusted_approver() {
    gh api --paginate "repos/${REPO}/pulls/${PR_NUMBER}/reviews?per_page=100" --jq '.[]
        | select(.author_association == "OWNER" or .author_association == "MEMBER" or .author_association == "COLLABORATOR")
        | select(.state == "APPROVED" or .state == "CHANGES_REQUESTED" or .state == "DISMISSED")
        | "\(.user.login) \(.state)"' |
        awk '{ last[$1] = $2 } END { for (u in last) if (last[u] == "APPROVED") { print u; exit } }'
}

# Succeeds when every file the PR adds, changes, removes or renames (both
# names) is documentation. The files endpoint returns at most 3000 files, so
# larger PRs are never docs-only. Any API error also counts as "not docs-only".
docs_only() {
    local count files f
    count=$(gh api "repos/${REPO}/pulls/${PR_NUMBER}" --jq '.changed_files') || return 1
    [ "${count}" -ge 1 ] && [ "${count}" -le 3000 ] || return 1
    files=$(gh api --paginate "repos/${REPO}/pulls/${PR_NUMBER}/files?per_page=100" \
        --jq '.[] | .filename, (.previous_filename // empty)') || return 1
    [ -n "${files}" ] || return 1
    while IFS= read -r f; do
        is_doc "${f}" || return 1
    done <<< "${files}"
}

mode=full
reason="Push to ${GITHUB_REF_NAME:-a branch}: running all jobs."
if [ "${EVENT_NAME}" = pull_request ]; then
    reason="Running all jobs."
    if [ "${PR_AUTHOR}" = "dependabot[bot]" ]; then
        # Fail closed: an API error leaves the PR blocked until a re-run.
        approver=$(trusted_approver) || approver=""
        if [ -z "${approver}" ]; then
            mode=blocked
            reason="Dependabot PR: CI runs after an owner, member or collaborator approves the PR."
        else
            reason="Dependabot PR approved by ${approver}: running all jobs."
        fi
    fi
    if [ "${mode}" = full ] && docs_only; then
        mode=docs-only
        reason="Only documentation changed: running the lint, format and spelling checks; build and test jobs are skipped."
    fi
fi

case "${mode}" in
    full) lint=true build=true ;;
    docs-only) lint=true build=false ;;
    blocked) lint=false build=false ;;
esac
{
    echo "mode=${mode}"
    echo "lint=${lint}"
    echo "build=${build}"
} >> "${GITHUB_OUTPUT}"
{
    echo "### CI gate: ${mode}"
    echo
    echo "${reason}"
} >> "${GITHUB_STEP_SUMMARY}"

if [ "${mode}" = blocked ]; then
    echo "::error title=Waiting for approval::${reason}"
    exit 1
fi
echo "::notice title=CI gate: ${mode}::${reason}"
