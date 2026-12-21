# Workflows

## `ci.yaml`

<p>
Overall, this workflow automates the process of building and testing the AMDMIGraphX project across multiple platforms and versions.
</p>

- ## Trigger
    The workflow is triggered by the following events:

     - A pull request being opened, synchronized or closed.

     - On push to the `develop`, `master`, and `release/**` branches.

- ## Jobs
    Previous runs of the workflow for the same pull request or branch are cancelled by the workflow's `concurrency` setting.

    The jobs run their scripts in the CI Docker image through the local `docker-run` action in `.github/actions/docker-run`. The action logs in to the registry, runs the container as the runner's user with the workspace mounted at `/data`, and passes the variables from the workflow's `env` blocks to the container. The container is removed when the job is cancelled, and a container left by an earlier job on the same runner is removed before a new one starts. With the `cache` input it mounts a directory at `/cache` that is kept on the runner between jobs, under the runner's tool cache directory. This is used for `ccache`, the `clang-tidy` cache and the `cppcheck` build directory.

    The following jobs are executed in the workflow:
     - `tidy`: It runs on a self-hosted `linux`, `nogpu` runner and runs `clang-tidy` for the codebase in a Docker container with the MIGraphX build environment.

     - `cppcheck`: It runs on a self-hosted `linux`, `nogpu` runner and performs static analysis on code in a Docker container, and keeps the results on the runner for faster subsequent runs.

     - `format`: It runs on a self-hosted `linux`, `nogpu` runner and checks code formatting in a Docker container with the MIGraphX build environment.

     - `pyflakes`: It runs on a self-hosted `linux`, `nogpu` runner and runs the Pyflakes static analysis tool to detect and report Python code issues.

     - `licensing`: It runs on a self-hosted `linux`, `nogpu` runner and runs a license check using a Python script in a Docker container with the MIGraphX build environment.

     - `linux-libstdcxx-debug`: It runs on a self-hosted `linux`, `nogpu` runner. It builds a debug configuration with clang, UBSan and the libstdc++ debug mode (`-D_GLIBCXX_DEBUG`), with the GPU and CPU targets turned off, and runs the tests.


    We have 2 jobs with multiple matrix configurations (debug, release).


     - `linux`: this job runs continuous integration tests for AMDMIGraphX on a Linux operating system. It tests a variety of build configurations to ensure code quality and compatibility. It runs on a self-hosted `linux`, `nogpu` runner.

     - `linux-gpu`: this job builds MIGraphX with the GPU target and runs the tests on a self-hosted `linux`, `gfx1151` runner. The release configuration compiles the GPU kernels with hipRTC. The debug configuration compiles them with clang, and is built with UBSan and `MIGRAPHX_GPU_DEBUG=1`. Both configurations check that `make generate` leaves the repository unchanged. Before the build, the local `gpu-check` action in `.github/actions/gpu-check` runs `rocminfo` in the image. If that fails, it resets the GPU with `sudo -n /usr/local/sbin/amdgpu-reset` and checks again, so the runner needs that script and a sudoers rule for it.

    For more details, please refer to the [ci.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/ci.yaml) file in the repository.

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

## `windows.yaml`

<p>
This workflow builds MIGraphX on Windows with clang on self-hosted `Windows`, `gfx1151` runners. Both the CPU build and the GPU build are tested.
</p>

- ## Trigger
    The workflow is triggered by the following events:

     - A pull request being opened or synchronized.

     - On push to the `develop`, `master`, and `release/**` branches.

- ## Jobs
    Previous runs of the workflow for the same pull request or branch are cancelled by the workflow's `concurrency` setting.

    The following jobs are executed in the workflow:
     - `windows-cpu`: It runs for the `Release` and `Debug` configurations. It installs LLVM/Clang, builds the dependencies with `rbuild` using the `gh-win-cpu` session, builds the tests and the driver with the CPU target enabled, and runs the tests with `ctest`. A few tests are excluded from the run.

     - `windows-gpu`: It installs ROCm from TheRock Python wheels, builds the dependencies with `rbuild` using the `gh-win-gpu` session, builds the tests and the driver with the GPU target enabled for `gfx1151`, and runs the tests with `ctest` on the runner's GPU. The same tests are excluded as in `windows-cpu`.

    Both jobs cache the `cget` dependency directory between runs.

- ## Requirements
     - The runner must have Git for Windows, so that `bash` is available, and the VS 2022 build tools with the C++ x64 toolset.

     - The runner is persistent, so the jobs install Python packages, LLVM and the dependency build directory under the runner's temp directory, which is wiped for every job.

    For more details, please refer to the [windows.yaml](https://github.com/ROCm/AMDMIGraphX/blob/develop/.github/workflows/windows.yaml) file in the repository.

---
