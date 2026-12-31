# Workflows

## `add-to-project.yaml`

<p>
This workflow adds pull requests and issues to a specific GitHub project board when they are opened.
</p>

- ## Trigger
    The workflow is triggered by the following events:

     - A pull request being opened.

     - An issue being opened.

- ## Jobs
    The workflow has a single job named `add-to-project`. The following step is executed in this job:
     - The `add-to-project` job uses the `actions/add-to-project@v0.4.0` action to add pull requests and issues to a specific project board. The `with` parameters are `project-url` and `github-token`, which specify the URL of the project board and the GitHub token used to authenticate the action.

    For more details, please refer to the [add-to-project.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/add-to-project.yaml) file in the repository.

---
## `benchmark.yaml`

<p>
This workflow runs the `MiGraphX performance benchmarks` and generates reports by comparing the results with the reference data.
</p>

- ## Trigger
    TODO: Update [benchmarks.yml (archived)](https://github.com/ROCmSoftwarePlatform/actions/blob/main/.github/workflows/benchmarks.yml) link after workflow is updated
     - The workflow is triggered manually through the "Run workflow" button in the Actions tab of the repository and it will run reusable workflow [benchmarks.yml (archived)](https://github.com/ROCmSoftwarePlatform/actions/blob/main/.github/workflows/benchmarks.yml)

- ## Input Parameters
    The workflow uses the following input parameters:

     - `rocm_version`: the version of ROCm to use for running the benchmarks.

     - `script_repo`: repository that contains the benchmark scripts.

     - `result_path`: the path where benchmark results will be stored.

     - `result_repo`: the repository where the benchmark results will be pushed for comparison.

    For more details, please refer to the [benchmark.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/benchmark.yaml) file in the repository.

---
## `bump-rocmlirtriton.yaml`

<p>
Keeps rocmlirTriton in `requirements.txt` on the newest release of <a href="https://github.com/ROCm/rocmlirTriton/releases">ROCm/rocmlirTriton</a>: when there is a newer one, it opens a pull request that moves the pin to it.
</p>

- ## Trigger
    - `repository_dispatch` of type `rocmlirtriton-release`: sent by the `notify-migraphx` job of rocmlirTriton's [Source Archive](https://github.com/ROCm/rocmlirTriton/blob/develop/.github/workflows/source-archive.yml) workflow after it publishes a release from `develop`, so the PR opens right away. The event's payload is not used.

    - Schedule: every hour at 23 minutes past, for releases whose event was not sent or was lost.

    - Manually through the "Run workflow" button in the Actions tab.

- ## Jobs
     - `bump`: reads the rocmlirTriton commit pinned on `develop` (the `source-<commit>` release archive in `requirements.txt`). It then looks for the newest published `source-<commit>` release whose `rocmlirTriton.tar.xz` has finished uploading, whose commit is on rocmlirTriton's `develop` and is ahead of the pinned one. It never moves the pin back, and it leaves alone a pin that has diverged from rocmlirTriton's `develop`. The PR (branch `rocmlirtriton-bump`, labels `dependencies` and `rocMLIR`) is opened with the `gh-app-migraphx-bot-pr-write` GitHub App token, so `ci.yaml` and the other pull request workflows run on it; a PR opened with `GITHUB_TOKEN` would not start them. CODEOWNERS are requested as reviewers.
         - If the PR is already open and a newer release comes out, the workflow moves the PR to it. It does not touch the PR when nothing changed, so CI is not re-run every hour, and it never overwrites commits that people pushed to the PR branch (merges from `develop` don't count).
         - If `develop` already has the newest release, for example after someone bumped it by hand, the workflow closes its open PR with a comment and deletes the branch.
         - Closing the PR without merging it turns that release down: the workflow does not open another PR until a newer release comes out.

    For more details, please refer to the [bump-rocmlirtriton.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/bump-rocmlirtriton.yaml) file in the repository.

---

## `ci.yaml`

<p>
Overall, this workflow automates the process of building and testing the AMDMIGraphX project across multiple platforms and versions.
</p>

- ## Trigger
    The workflow is triggered by the following events:

     - A pull request being opened, synchronized or closed.

     - On push to the `develop`, `master`, and `release/**` branches.

- ## CI gate
    The first job, `gate` ("CI gate", shared with `windows.yaml` through `.github/actions/ci-gate`), decides how much of the workflow a run needs:

     - Pushes and ordinary pull requests run every job.

     - A pull request that only changes documentation (`docs/**` except CMake files, `*.md`, `*.rst`, `.readthedocs.yaml`) runs the lint, format and spelling jobs (`format`, `pyflakes`, `licensing`, `misspell`) and skips the build, test and static-analysis jobs. Small stand-in jobs report the required `linux (...)`, `linux-fpga (...)` and `windows-cpu (...)` checks as passed, because a skipped matrix job is reported under its unexpanded name and would leave those checks waiting.

     - A Dependabot pull request runs nothing until an owner, member or collaborator approves it. Until then the gate job fails with "Waiting for approval" and every other job is skipped. `ci-on-approval.yaml` then re-runs the blocked runs.

- ## Jobs
    The following jobs are executed in the workflow:
     - `cancel`: This job is responsible for canceling any previous runs of the workflow that may still be running. It runs on an `ubuntu-latest` runner and uses the `styfle/cancel-workflow-action` action to cancel any previous runs of the workflow.

     - `tidy`: It runs on an `ubuntu-20.04` runner and runs `clang-tidy` for the codebase in a Docker container with the MIGraphX build environment.

     - `cppcheck`: It runs on an `ubuntu-20.04` runner and performs static analysis on code in a Docker container, and caches the results for faster subsequent runs.

     - `format`: It runs on an `ubuntu-20.04` runner and includes steps for freeing up disk space, caching Docker layers, and checking code formatting.

     - `pyflakes`: It runs on an `ubuntu-20.04` runner and runs the Pyflakes static analysis tool to detect and report Python code issues.

     - `licensing`: It runs on an `ubuntu-20.04` runner and includes steps to free up space, checkout the code, set up Python and run a license check using a Python script.


    We have 2 jobs with multiple matrix configurations, both of them are running on `ubuntu-20.04` runner but right now only `linux` works on all 3 configurations (debug, release, codecov) ,`linux-fpga` works just on (debug).


     - `linux`: this job runs continuous integration tests for AMDMIGraphX on a Linux operating system. It tests a variety of build configurations to ensure code quality and compatibility.

     - `linux-fpga`: this job builds and tests AMDMIGraphX on a Linux operating system with support for FPGA acceleration. It includes additional steps to verify FPGA functionality and performance.

    For more details, please refer to the [ci.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/ci.yaml) file in the repository.

---
## `ci-on-approval.yaml`

<p>
Re-runs the CI of a Dependabot pull request once it is approved.
</p>

- ## Trigger
    A pull request review is submitted. The job only runs when the review approves a Dependabot PR and the reviewer is an owner, member or collaborator.

- ## Jobs
     - `rerun`: finds the `ci.yaml` and `windows.yaml` runs for the PR's head commit whose `CI gate` job failed (blocked waiting for approval) and re-runs them. The gate then sees the approval and runs every job. If the gate already passed, for example on a re-approval while CI is running, it stops right away; it waits up to 15 minutes in total for runs that are still queued.

---
## `clean-closed-pr-caches.yaml`

<p>
This workflow cleans up after a pull request is closed or merged: it stops the PR's workflow runs and deletes its caches.
</p>

- ## Trigger
    The workflow is triggered by `pull_request_target` when a pull request is closed (including when it is merged). `pull_request_target` gives the token write access to Actions for PRs from forks too; the workflow never checks out or runs code from the pull request.

- ## Jobs
     - `cancel-runs`: cancels every queued or in-progress run started by the PR before it was closed (`pull_request` and review events on the PR's head branch), so closing or merging a PR stops all of its workflows. It does nothing if the PR was reopened in the meantime, and it leaves alone runs that may belong to another open PR from the same branch. It then waits for the cancelled runs to finish, because their `if: always()` steps still save caches.

     - `delete-caches`: runs after `cancel-runs` and deletes the Actions caches saved for `refs/pull/<number>/merge`, unless the PR was reopened.

    For more details, please refer to the [clean-closed-pr-caches.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/clean-closed-pr-caches.yaml) file in the repository.

---

## `copilot-review.yaml`

<p>
This workflow runs the repository's <code>/migraphx-code-review</code> Claude Code skill on a pull request with the GitHub Copilot CLI, so the model comes from the Copilot plan instead of the LLM gateway. Findings are posted as inline review comments plus a summary comment, and the session transcript is added to the job summary. The skill's subagents run as the <code>general-purpose</code> custom agent in <code>.github/agents/</code>.
</p>

- ## Trigger
    The workflow is triggered by the following events:

     - A comment containing `/code-review` on a pull request, written by a repository owner, organization member, or collaborator. An optional effort level (`low`, `medium`, `high`, `xhigh`, `max`) can follow the phrase; the default is `xhigh`.

     - The label `code-review` (xhigh) or `code-review-<level>` being added to a same-repo pull request. This runs the workflow file from the PR branch, so it can be used to test changes to the workflow before merging. The label is removed again when the job finishes.

- ## Jobs
    The workflow has a single job named `review`. The following steps are executed in this job:
     - `Pick the PR and effort level from the trigger`: reads the PR number and the optional effort level from the comment or the label.

     - `actions/checkout`: checks out the pull request head with full history so the skill can diff against `origin/develop`.

     - `Install Copilot CLI`: installs the `@github/copilot` npm package.

     - `Copilot review`: runs the skill with `copilot -p`, with the model set by `COPILOT_MODEL`, the reasoning effort set to the review level, and only read-only git, grep, find, and gh commands allowed.

     - `Add the session transcript to the job summary`: appends the exported transcript to the job summary.

     - `Remove the trigger label`: for label-triggered runs, removes the label so the PR can be labeled again.

- ## Requirements
     - The organization policy "Allow use of Copilot CLI billed to the organization" must be enabled so the workflow can authenticate with `GITHUB_TOKEN`.

     - The model named in `COPILOT_MODEL` must be enabled in the organization's Copilot model policy.

    GitHub runs `issue_comment` workflows from the default branch, so the comment trigger only takes effect once this file is on `develop`.

---

## `history.yaml`

<p>
This workflow generates a report of the MiGraphX benchmark results between two dates and sends it to a specified email address. The report is also uploaded to a specified repository.
</p>

- ## Trigger
     - The workflow is triggered manually through the "Run workflow" button in the Actions tab of the repository and it will run reusable workflow [history.yml](https://github.com/ROCm/migraphx-benchmark/blob/main/.github/workflows/history.yml)

- ## Input Parameters
    The workflow requires the following inputs:

     - `start_date`: Start date for results analysis.

     - `end_date`: End date for results analysis.

     - `history_repo`: Repository for history results between dates.

     - `benchmark_utils_repo`: Repository where benchmark utils are stored.

     - `organization`: Organization based on which location of files will be different.

    For more details, please refer to the [history.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/history.yaml) file in the repository.

---
## `performance.yaml`

<p>
This workflow runs performance tests on the MIGraphX repository and generates a report of the results.
</p>

- ## Trigger
    The workflow will run reusable workflow [perf-test.yml](https://github.com/ROCm/migraphx-benchmark/blob/main/.github/workflows/perf-test.yml) by the following events:

     - Pull requests opened, synchronized or closed on the `develop` branch.

     - Schedule: Runs every day of the week from Monday to Saturday at 6:00 AM.

     - Manual trigger through the "Run workflow" button in the Actions tab of the repository.

- ## Input Parameters
    The workflow requires the following inputs:

     - `rocm_release`: ROCm version to use for the performance tests.

     - `performance_reports_repo`: Repository where the performance reports are stored.

     - `benchmark_utils_repo`: Repository where the benchmark utilities are stored.

     - `organization`: Organization based on which location of files will be different.

     - `result_number`: Last N results.

     - `model_timeout`: If a model in the performance test script passes this threshold, it will be skipped.

     - `flags`: Command line arguments to be passed to the performance test script. Default is `-r`.

    For more details, please refer to the [performance.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/performance.yaml) file in the repository.

---
## `rocm-image-release.yaml`

<p>
This workflow builds a Docker image for a specified ROCm release version and pushes it to the specified repository. If image already exists nothing will happen, and there is also option to overwrite existing image.
</p>

- ## Trigger
     - The workflow is triggered manually through the "Run workflow" button in the Actions tab of the repository and it will run reusable workflow [rocm-release.yml](https://github.com/ROCm/migraphx-benchmark/blob/main/.github/workflows/rocm-release.yml)

- ## Input Parameters
    The workflow requires the following inputs:

     - `rocm_release`: ROCm release version to build Docker image for.

     - `benchmark_utils_repo`: Repository where benchmark utils are stored.

     - `base_image`: Base image for ROCm Docker build.

     - `docker_image`: Docker image name for ROCm Docker build.

     - `build_navi`: Build number for the Navi architecture.

     - `organization`: The organization name used to determine the location of files.

     - `overwrite`: Specify whether to overwrite the Docker image if it already exists.

    For more details, please refer to the [rocm-image-release.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/rocm-image-release.yaml) file in the repository.

---

## `sync-onnxrt-main.yaml`

<p>
This workflow updates a file with the latest commit hash then creates a pull request using the updated commit hash and adds labels, assignees, reviewers, and a title and body to describe the changes.
</p>

- ## Trigger
    The workflow is triggered by the following events:

     - Schedule: Runs every week on Friday at 05:07 PM.

- ## Jobs
    The workflow has a single job named `Update and create pull request`. The following steps are executed in this job:
     - `get_date`: step sets an environment variable to the current date in the format 'YYYY-MM-DD'.

     - `extract_sha1`: step fetches the latest SHA1 commit hash of the HEAD branch of the `microsoft/onnxruntime` repository and sets it as an environment variable.

     - `echo_sha1`: step prints the SHA1 commit hash set in step `extract_sha1`.

     - `actions/checkout@v4.1.1`: step checks out the codebase from the repository.

     - `update_file`: step updates a file in the repository with the SHA1 commit hash fetched in step `extract_sha1`.

     - `Make changes to pull request`: step uses the `peter-evans/create-pull-request` action to create a pull request.

    For more details, please refer to the [sync-onnxrt-main.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/sync-onnxrt-main.yaml) file in the repository.

---
