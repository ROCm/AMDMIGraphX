DOCKER_IMAGE = 'rocm/migraphx-ci-jenkins-ubuntu'
DOCKER_IMAGE_ORT = 'rocm/migraphx-ci-jenkins-ubuntu-ort'

def getgputargets() {
    targets="gfx908;gfx90a;gfx942;gfx950;gfx1030;gfx1100;gfx1101;gfx1201"
    return targets
}

def getnavi3xtargets() {
    targets="gfx1100;gfx1101"
    return targets
}

def getnavi4xtargets() {
    targets="gfx1201"
    return targets
}

def rocmnodename(name) {
    def rocmtest_name = "(rocmtest || migraphx)"
    def node_name = "${rocmtest_name}"
    if(name == "fiji") {
        node_name = "${rocmtest_name} && fiji";
    } else if(name == "vega") {
        node_name = "${rocmtest_name} && vega";
    } else if(name == "navi21") {
        node_name = "${rocmtest_name} && navi21";
    } else if(name == "mi100+") {
        node_name = "${rocmtest_name} && (gfx908 || gfx90a || gfx942 || gfx950) && !vm";
    } else if(name == "mi200+") {
        node_name = "${rocmtest_name} && (gfx90a || gfx942 || gfx950) && !vm";
    } else if(name == "mi300+") {
        node_name = "${rocmtest_name} && (gfx942 || gfx950) && !vm";
    } else if(name == "cdna") {
        node_name = "${rocmtest_name} && (gfx908 || gfx90a || vega20) && !vm";
    } else if(name == "navi32") {
        node_name = "${rocmtest_name} && gfx1101 && !vm";
    } else if(name == "navi4x") {
        node_name = "${rocmtest_name} && gfx1201 && !vm";
    } else if(name == "nogpu") {
        node_name = "${rocmtest_name} && nogpu";
    } else if(name == "onnxrt") {
        node_name = "${rocmtest_name} && onnxrt";
    }
    return node_name
}

// `checkout scm` without fetching every branch: by default the initial clone ignores the
// refspec. Not shallow, so later stages still find the build's commit if the branch moves.
def checkoutSource() {
    retry(3) {
        checkout([
            $class: 'GitSCM',
            branches: scm.branches,
            userRemoteConfigs: scm.userRemoteConfigs,
            extensions: scmExtensionsWithoutCloneOption(scm) + [
                [$class: 'CloneOption', shallow: false, noTags: true, honorRefspec: true, timeout: 30]
            ],
        ])
    }
}

// A second CloneOption would conflict with the job's own.
@NonCPS
def scmExtensionsWithoutCloneOption(def scm) {
    return scm.extensions.findAll { !(it instanceof hudson.plugins.git.extensions.impl.CloneOption) }
}

def setupdocker(Map conf) {
    def options = conf.get("docker_options", "")
    def ccache = "/workspaces/.cache/ccache"
    
    env.CCACHE_COMPRESSLEVEL = 7
    env.CCACHE_DIR = ccache
    env.HSA_ENABLE_SDMA = 0
    
    sh 'printenv'
    
    def video_id = sh(returnStdout: true, script: 'getent group video | cut -d: -f3').trim()
    def render_id = sh(returnStdout: true, script: 'getent group render | cut -d: -f3').trim()
    def docker_opts = "--device=/dev/kfd --device=/dev/dri --cap-add SYS_PTRACE -v=${env.WORKSPACE}/../:/workspaces:rw,z"
    docker_opts = docker_opts + " --group-add=${video_id} --group-add=${render_id}" + options
    echo "Docker flags: ${docker_opts}"
    
    withCredentials([usernamePassword(credentialsId: 'docker_test_cred', passwordVariable: 'DOCKERHUB_PASS', usernameVariable: 'DOCKERHUB_USER')]) {
        sh "echo $DOCKERHUB_PASS | docker login --username $DOCKERHUB_USER --password-stdin"
        sh "docker pull ${DOCKER_IMAGE}:${env.IMAGE_TAG}"
    }
    
    return docker_opts
}

// The driver exits non-zero when verification fails. Check its log as well as
// its exit status: a crash or sanitizer error after the success message must fail.
def driver_test(String driver) {
    return """
        status=0
        ${driver} verify --test > driver.log 2>&1 || status=\$?
        cat driver.log
        test \$status -eq 0
        grep -q "verification passed successfully" driver.log
    """
}

def cmake_build = { bconf ->
    def compiler = bconf.get("compiler", "/opt/rocm/llvm/bin/clang++")
    def flags = bconf.get("flags", "")
    def gpu_debug = bconf.get("gpu_debug", "0")
    def skip_package = bconf.get("skip_package", false)
    def targets =  "all package check"
    if(skip_package)
        targets = "all check"
    def cmd = """
        ulimit -c unlimited
        echo "leak:dnnl::impl::malloc" > suppressions.txt
        echo "leak:libtbb.so" >> suppressions.txt
        cat suppressions.txt
        export LSAN_OPTIONS="suppressions=\$(pwd)/suppressions.txt"
        export ASAN_OPTIONS="detect_container_overflow=0:detect_odr_violation=0"
        export MIGRAPHX_GPU_DEBUG=${gpu_debug}
        export CXX=${compiler}
        export CXXFLAGS='-Werror'
        /opt/rocm/bin/rocminfo
        env
        rm -rf build
        mkdir build
        cd build
        # Pin the package's per-GPU dependency to the arch of the GPU in this node
        # so the generated .deb is installable here (empty on nogpu -> device-all deps).
        THEROCK_GPU_ARCH=\$(/opt/rocm/bin/rocminfo 2>/dev/null | grep -o -m1 'gfx[0-9a-z]*' || true)
        cmake -DCMAKE_TOOLCHAIN_FILE=../cmake/hermetic.cmake -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DBUILD_DEV=On -DCMAKE_EXECUTE_PROCESS_COMMAND_ECHO=STDOUT -DMIGRAPHX_DISABLE_VIRTUAL_ENV=ON -DMIGRAPHX_THEROCK_GPU_ARCH="\${THEROCK_GPU_ARCH}" ${flags} ..
        git diff
        git diff-index --quiet HEAD || (echo "Git repo is not clean after running cmake." && exit 1)
        make -j\$(nproc) generate VERBOSE=1
        git diff
        git diff-index --quiet HEAD || (echo "Generated files are different. Please run make generate and commit the changes." && exit 1)
        make -j\$(nproc) ${targets} VERBOSE=1
        if [ -n "\$(ls ./*.deb 2>/dev/null)" ]; then md5sum ./*.deb; fi
        ${driver_test('./bin/migraphx-driver')}
    """
    echo cmd
    sh cmd
    // Only archive from master or develop
    if (!skip_package && (env.BRANCH_NAME == "develop" || env.BRANCH_NAME == "master")) {
        archiveArtifacts artifacts: "build/*.deb", allowEmptyArchive: true, fingerprint: true
    }
}

// failOnError: throw on an HTTP error instead of ignoring it, so the caller can retry.
def setCommitStatus(String sha, String state, String context, String description = '', boolean failOnError = false) {
    def GITHUB_API_URL="https://api.github.com/repos/ROCm/AMDMIGraphX/statuses/${sha}"
    def failFlag = failOnError ? '--fail' : ''
    withCredentials([usernamePassword(credentialsId: "${env.migraphx_ci_creds}", usernameVariable: 'USERNAME', passwordVariable: 'TOKEN')]) {
        sh """curl -L ${failFlag} --connect-timeout 10 --max-time 60 \
              -X POST \
              -H "Accept: application/vnd.github+json" \
              -H "Authorization: Bearer \$TOKEN" \
              -H "X-GitHub-Api-Version: 2022-11-28" \
              -d '{"state":"${state}", \
                   "description":"${description}", \
                   "context":"${context}", \
                   "target_url":"${env.BUILD_URL}"}' \
              ${GITHUB_API_URL} \
        """
    }
}

@NonCPS
def shaFromSCMRevisionAction() {
    def action = currentBuild.rawBuild.getAction(jenkins.scm.api.SCMRevisionAction.class)
    if (action == null) return null
    def rev = action.revision

    // GitSCMSource branch builds:
    //   jenkins.plugins.git.AbstractGitSCMSource$SCMRevisionImpl  -> .hash
    // GitHub Branch Source PR builds (merge strategy):
    //   org.jenkinsci.plugins.github_branch_source.PullRequestSCMRevision -> .pullHash / .mergeHash
    if (rev.hasProperty('pullHash')) return rev.pullHash   // PR head — what you want for status
    if (rev.hasProperty('hash'))     return rev.hash       // plain branch
    return rev.toString()
}

def resolveSha() {
    if (env.GIT_COMMIT) return env.GIT_COMMIT

    if (env.CHANGE_ID) {
        try { return pullRequest.head } catch (ignored) { /* plugin missing */ }
    }

    def sha = shaFromSCMRevisionAction()
    if (sha) return sha

    if (fileExists('.git')) {
        return sh(script: 'git rev-parse HEAD', returnStdout: true).trim()
    }
    return null
}

def autoSetGitStatus = { Map conf = [:], Closure body ->
    def statusContext = conf.get("gitHubContext", "Unknown")
    def description = conf.get("description", "Building")
    def failureDescription = conf.get("failureDescription", "Failed")
    def successDescription = conf.get("successDescription", "Succeeded")
    def commitSha = resolveSha()
    try {
        setCommitStatus(commitSha, 'pending', statusContext, description)
        body()
    }
    catch (Exception ex) {
        setCommitStatus(commitSha, 'failure', statusContext, failureDescription)
        throw ex
    }
    setCommitStatus(commitSha, 'success', statusContext, successDescription)
}

@NonCPS
def parseStageSuccess(String jsonText, String context) {
    def json = new groovy.json.JsonSlurper().parseText(jsonText)
    // Statuses are returned newest-first; only the latest for this context is authoritative.
    def latest = json.statuses?.find { it.context == context }
    return latest?.state == "success"
}

def isStageCompleted(String stageName) {
    if (params.FORCE_REBUILD) {
        return false
    }
    def commitSha = resolveSha()
    if (!commitSha) {
        return false
    }
    def context = "Jenkins - ${stageName}"
    def result = false
    try {
        withCredentials([usernamePassword(credentialsId: "${env.migraphx_ci_creds}", usernameVariable: 'USERNAME', passwordVariable: 'TOKEN')]) {
            def response = ''
            for (int attempt = 1; attempt <= 3; attempt++) {
                response = sh(
                    script: """
                        curl -s -L \
                            -H "Accept: application/vnd.github+json" \
                            -H "Authorization: Bearer \$TOKEN" \
                            -H "X-GitHub-Api-Version: 2022-11-28" \
                            "https://api.github.com/repos/ROCm/AMDMIGraphX/commits/${commitSha}/status"
                    """,
                    returnStdout: true
                ).trim()
                if (response) {
                    break
                }
                echo "Warning: empty response from GitHub API for '${stageName}' (attempt ${attempt}/3)"
                sleep(time: 5 * attempt, unit: 'SECONDS')
            }
            if (!response) {
                echo "Warning: GitHub API returned empty response for '${stageName}' after 3 attempts"
                return false
            }
            result = parseStageSuccess(response, context)
        }
    } catch (Exception e) {
        echo "Warning: could not query GitHub status for '${stageName}': ${e.message}"
        return false
    }
    if (result) {
        echo "Stage '${stageName}' already succeeded for commit ${commitSha}. Skipping."
    }
    return result
}

def rocmtest = { Map conf = [:], Closure body ->
    def variant = conf.get("variant", env.STAGE_NAME)
    def setup = conf.get("setup", {})
    def skip_also_requires = conf.get("skip_also_requires", [])

    if (isStageCompleted(variant) && skip_also_requires.every { isStageCompleted(it) }) {
        return
    }

    def docker_args = conf.get("docker_args", "")
    def image = conf.get("image", DOCKER_IMAGE)
    def imageTag = conf.get("imageTag", env.IMAGE_TAG)
    def ccache = "/workspaces/.cache/ccache"
    def comgr_cache = "/workspaces/.cache/comgr_cache"
    
    env.AMD_COMGR_CACHE = 1
    env.AMD_COMGR_CACHE_DIR = comgr_cache
    env.CCACHE_COMPRESSLEVEL = 7
    env.CCACHE_DIR = ccache
    env.HSA_ENABLE_SDMA = 0

    autoSetGitStatus(credentialsId: "${env.migraphx_ci_creds}", gitHubContext: "Jenkins - ${variant}", account: 'ROCm', repo: 'AMDMIGraphX') {
        def docker_opts
        stage("setup ${variant}") {
            sh 'printenv'
            checkoutSource()
            setup()

            def video_id = sh(returnStdout: true, script: 'getent group video | cut -d: -f3').trim()
            def render_id = sh(returnStdout: true, script: 'getent group render | cut -d: -f3').trim()
            docker_opts = "--device=/dev/kfd --device=/dev/dri --cap-add SYS_PTRACE -v=${env.WORKSPACE}/../:/workspaces:rw,z"
            docker_opts = docker_opts + " --group-add=${video_id} --group-add=${render_id} "
            echo "Docker flags: ${docker_opts}"

            withCredentials([usernamePassword(credentialsId: 'docker_test_cred', passwordVariable: 'DOCKERHUB_PASS', usernameVariable: 'DOCKERHUB_USER')]) {
                sh "echo $DOCKERHUB_PASS | docker login --username $DOCKERHUB_USER --password-stdin"
                sh "docker pull ${image}:${imageTag}"
            }
        }

        stage("build ${variant}") {
            try {
                sh "mkdir -p '${env.WORKSPACE}/../.cache/ccache' '${env.WORKSPACE}/../.cache/comgr_cache'"
                withDockerContainer(image: "${image}:${imageTag}", args: docker_opts + docker_args) {
                    timeout(time: 4, unit: 'HOURS') {
                        sh """
                            ls -l /workspaces/
                            ls -l /workspaces/.cache/
                        """
                        body()
                    }
                }
            }
            catch (java.io.IOException ex) {
                // `docker stop --time=1` fails when a process cannot be reaped in time, which
                // happens on the GPU nodes when a thread is stuck in the kernel driver. The body
                // has already passed by then, so a lost container should not fail the build.
                if (!ex.message?.startsWith('Failed to kill container')) {
                    throw ex
                }
                echo "WARNING: ignoring container teardown failure: ${ex.message}"
            } finally {
                sh 'rm -rf build'
            }
        }
    }
}

def setuppackage = {
    sh 'rm -rf ./build/*.deb'
    unstash 'migraphx-package'
}

def setupstaticdriver = {
    sh 'rm -rf ./build/bin ./build/lib'
    unstash 'migraphx-static-driver'
}

// ---- PR approval gate: fork and Dependabot PRs ---------------------------------------------
// A PR from a fork runs only after a maintainer has approved it on GitHub. It is the same
// approval that lets the PR's GitHub Actions run, so one approval covers both CIs:
//   - "Approve and run" on the PR's GitHub Actions run, when GitHub held it for approval, or
//   - "Re-run all jobs" on the PR's GitHub Actions ci run, when GitHub did not hold it.
// Either creates a new attempt of the ci run, triggered by the maintainer. Both need write
// access, so the PR author cannot approve their own PR. Every new commit needs a new approval.
// PRs from branches of this repository, and forks by org members and collaborators, run
// without approval, as in GitHub Actions.
//
// Dependabot PRs come from branches of this repository but run only after an owner, member or
// collaborator approves the PR in a review (see trustedApprover()).
//
// The gate always checks the commit this build checks out (the revision branch indexing pinned
// it to), never the PR's current head, so approving a newer commit cannot release an older one.
//
// A waiting build holds no executor: every GATE_POLL_MINUTES it checks GitHub on any node for a
// few seconds. It stops as NOT_BUILT when the PR is closed or gets a newer commit (Jenkins
// builds that commit separately), and gives up GATE_MAX_WAIT_HOURS after the build started. Fork
// and Dependabot PRs show the gate's state in the "Jenkins - CI gate" commit status.
//
// If GitHub can't be reached GATE_API_ERRORS_BEFORE_FALLBACK times in a row, a PR from a branch
// of this repository (not Dependabot) runs anyway, since it needs no approval; fork and
// Dependabot PRs keep waiting.
//
// "Restart from Stage" skips the gate; see ciAllowed().
GITHUB_REPO = 'ROCm/AMDMIGraphX'
GATE_NODE_LABEL = '(rocmtest || migraphx)'
GATE_STATUS_CONTEXT = 'Jenkins - CI gate'
GATE_POLL_MINUTES = 10
GATE_MAX_WAIT_HOURS = 168
GATE_API_ERRORS_BEFORE_FALLBACK = 3
TRUSTED_ASSOCIATIONS = ['OWNER', 'MEMBER', 'COLLABORATOR']
DEPENDABOT_LOGIN = 'dependabot[bot]'

def githubGet(String path) {
    def response = ''
    withCredentials([usernamePassword(credentialsId: "${env.migraphx_ci_creds}", usernameVariable: 'USERNAME', passwordVariable: 'TOKEN')]) {
        response = sh(returnStdout: true, script: """
            curl -sSf -L --retry 3 --connect-timeout 10 --max-time 60 \
                -H "Accept: application/vnd.github+json" \
                -H "Authorization: Bearer \$TOKEN" \
                -H "X-GitHub-Api-Version: 2022-11-28" \
                "https://api.github.com/repos/${GITHUB_REPO}/${path}"
        """).trim()
    }
    return response
}

@NonCPS
def parsePullRequest(String text) {
    def pr = new groovy.json.JsonSlurper().parseText(text)
    return [
        state        : pr.state as String,
        headSha      : pr.head?.sha as String,
        headRepo     : pr.head?.repo?.full_name as String,  // null when the fork was deleted
        author       : pr.user?.login as String,
        trustedAuthor: TRUSTED_ASSOCIATIONS.contains(pr.author_association),
    ]
}

// The owner, member or collaborator whose latest review approves the PR, or null. Comments
// don't change a reviewer's state; a later "changes requested" or a dismissal does.
@NonCPS
def trustedApprover(String text) {
    def latest = [:]
    (new groovy.json.JsonSlurper().parseText(text) ?: []).each { review ->
        if (TRUSTED_ASSOCIATIONS.contains(review.author_association) &&
                ['APPROVED', 'CHANGES_REQUESTED', 'DISMISSED'].contains(review.state)) {
            latest[review.user?.login as String] = review.state as String
        }
    }
    return latest.find { it.value == 'APPROVED' }?.key
}

// The maintainer who approved or re-ran a GitHub Actions ci run of this commit from this fork,
// or null. GitHub reports a run that waits for approval as completed / action_required.
@NonCPS
def githubActionsApprover(String text, String author, String headRepo) {
    def runs = new groovy.json.JsonSlurper().parseText(text).workflow_runs ?: []
    def approved = runs.find { run ->
        run.head_repository?.full_name == headRepo &&
            run.conclusion != 'action_required' && (run.run_attempt ?: 1) > 1 &&
            run.triggering_actor?.login && run.triggering_actor.login != author
    }
    return approved?.triggering_actor?.login as String
}

// [action: 'run' | 'wait' | 'stop', notify: bool, reason: ...] for the PR build of commit `sha`.
// `notify` posts the decision as the "Jenkins - CI gate" commit status.
def gateDecision(String sha) {
    def pr = parsePullRequest(githubGet("pulls/${env.CHANGE_ID}"))
    if (pr.state != 'open') {
        return [action: 'stop', notify: false, reason: 'PR is closed']
    }
    if (pr.headSha != sha) {
        return [action: 'stop', notify: false, reason: "PR has a newer commit ${pr.headSha}, built separately"]
    }
    if (pr.author == DEPENDABOT_LOGIN) {
        def reviewer = trustedApprover(githubGet("pulls/${env.CHANGE_ID}/reviews?per_page=100"))
        return reviewer
            ? [action: 'run', notify: true, reason: "Dependabot PR approved by ${reviewer}"]
            : [action: 'wait', notify: true, reason: 'Dependabot PR: waiting for a maintainer to approve the PR']
    }
    if (pr.headRepo == GITHUB_REPO) {
        return [action: 'run', notify: false, reason: 'PR from a branch of this repository']
    }
    if (pr.trustedAuthor) {
        return [action: 'run', notify: true, reason: 'Fork PR by an org member or collaborator']
    }
    def runs = githubGet("actions/workflows/ci.yaml/runs?event=pull_request&head_sha=${pr.headSha}&per_page=20")
    def approver = githubActionsApprover(runs, pr.author, pr.headRepo)
    return approver
        ? [action: 'run', notify: true, reason: "Fork PR approved by ${approver}"]
        : [action: 'wait', notify: true, reason: 'Fork PR: waiting for a maintainer to approve its GitHub Actions ci run']
}

// Whether the stages after the CI gate may run. "Restart from Stage" skips the gate, so CI_RUN
// is unset then: allow that only for branch builds and PRs from branches of this repository,
// so a restart can never run unapproved fork code. A fork PR restart ends as NOT_BUILT; rebuild
// the PR instead, and the gate lets it through at once if its commit is approved.
def ciAllowed() {
    if (env.CI_RUN != null) {
        return env.CI_RUN == 'true'
    }
    if (env.CHANGE_FORK) {
        echo 'CI gate: "Restart from Stage" skips the gate, so it is not allowed for fork PRs. Rebuild the PR instead.'
        currentBuild.result = 'NOT_BUILT'
        env.CI_RUN = 'false'
        return false
    }
    return true
}

// Posts the gate's commit status, trying 3 times. Returns whether it was posted. A failure must
// neither fail nor hold the build: a waiting build posts again on its next check.
def postGateStatus(String sha, String state, String description) {
    for (int attempt = 1; attempt <= 3; attempt++) {
        try {
            setCommitStatus(sha, state, GATE_STATUS_CONTEXT, description, true)
            return true
        } catch (InterruptedException ex) {
            throw ex   // aborted
        } catch (Exception ex) {
            echo "CI gate: could not post the commit status (attempt ${attempt} of 3): ${ex.message}"
            if (attempt < 3) {
                sleep(time: 10, unit: 'SECONDS')
            }
        }
    }
    return false
}

// Waits until this build may run; returns the final decision.
def ciGate() {
    if (!env.CHANGE_ID) {
        return [action: 'run', reason: "Branch build of ${env.BRANCH_NAME}"]
    }

    def sha = null
    def posted = null
    int apiErrors = 0
    // Wall-clock deadline, so time spent waiting for a node or retrying GitHub counts too.
    long deadline = currentBuild.startTimeInMillis + GATE_MAX_WAIT_HOURS * 3600L * 1000L
    while (true) {
        def decision = null
        node(GATE_NODE_LABEL) {
            try {
                // This build's pinned commit. Not resolveSha(): with the pipeline-github plugin it
                // returns the PR's current head, which may be a newer commit than the one built.
                sha = sha ?: shaFromSCMRevisionAction()
                if (!sha) {
                    decision = [action: 'retry', notify: false, reason: 'Commit of this build not known yet']
                    return
                }
                decision = gateDecision(sha)
                apiErrors = 0
                if (decision.notify && decision.reason != posted &&
                        postGateStatus(sha, decision.action == 'run' ? 'success' : 'pending', decision.reason)) {
                    posted = decision.reason
                }
            } catch (InterruptedException ex) {
                throw ex   // aborted
            } catch (Exception ex) {
                // A GitHub API error must not fail the build, nor start a build that needs approval:
                // check again soon. A PR from a branch of this repository needs no approval, so it
                // runs after GATE_API_ERRORS_BEFORE_FALLBACK errors in a row (e.g. an expired token).
                apiErrors++
                echo "CI gate: could not check the PR (${apiErrors} error(s) in a row): ${ex.message}"
                if (apiErrors >= GATE_API_ERRORS_BEFORE_FALLBACK && !env.CHANGE_FORK && env.CHANGE_AUTHOR != DEPENDABOT_LOGIN) {
                    decision = [action: 'run', notify: false, reason: 'GitHub API unavailable; a PR from a branch of this repository needs no approval']
                } else {
                    decision = [action: 'retry', notify: false, reason: 'GitHub API error']
                }
            }
        }
        if (decision.action == 'run' || decision.action == 'stop') {
            return decision
        }
        if (System.currentTimeMillis() >= deadline) {
            def reason = "Gave up after waiting ${GATE_MAX_WAIT_HOURS}h: push a commit or rebuild"
            if (sha && posted) {
                node(GATE_NODE_LABEL) {
                    if (!postGateStatus(sha, 'error', reason)) {
                        echo 'CI gate: the gate status still shows the last state'
                    }
                }
            }
            return [action: 'stop', reason: reason]
        }
        def minutes = decision.action == 'retry' ? 1 : GATE_POLL_MINUTES
        echo "CI gate: ${decision.reason}. Checking again in ${minutes} minute(s)."
        sleep(time: minutes, unit: 'MINUTES')
    }
}

pipeline {
    // No pipeline-wide agent: a fork PR can wait days for approval in the CI gate and must not
    // hold an executor meanwhile. Every stage that needs a node asks for its own.
    agent none

    options {
        skipDefaultCheckout()
    }

    parameters {
        booleanParam(name: 'FORCE_DOCKER_IMAGE_BUILD', defaultValue: false)
        booleanParam(name: 'FORCE_REBUILD', defaultValue: false)
    }

    stages {
        stage('CI gate') {
            steps {
                script {
                    def decision = ciGate()
                    echo "CI gate: ${decision.reason}"
                    env.CI_RUN = decision.action == 'run' ? 'true' : 'false'
                    if (env.CI_RUN == 'false') {
                        currentBuild.result = 'NOT_BUILT'
                    }
                }
            }
        }

        // Later stages run only if ciAllowed(), which also covers "Restart from Stage".
        stage('Check image') {
            agent {
                label "(rocmtest || migraphx)"
            }
            when {
                beforeAgent true
                expression { ciAllowed() }
            }
            steps {
                script {
                    autoSetGitStatus(credentialsId: "${env.migraphx_ci_creds}", gitHubContext: "Jenkins - Check image", account: 'ROCm', repo: 'AMDMIGraphX', description: 'Checking image', failureDescription: 'Failed to check image', successDescription: 'Image check succeeded') {
                        withCredentials([usernamePassword(credentialsId: 'docker_test_cred', passwordVariable: 'DOCKERHUB_PASS', usernameVariable: 'DOCKERHUB_USER')]) {
                            sh "echo $DOCKERHUB_PASS | docker login --username $DOCKERHUB_USER --password-stdin"
                            sh 'printenv'
                            checkoutSource()
                            def calculateImageTagScript = """
                                shopt -s globstar
                                sha256sum Dockerfile cmake/hermetic.cmake **/*requirements.txt tools/requirements-py.txt **/install_prereqs.sh **/rbuild.ini **/test/onnx/.onnxrt-commit | sha256sum | cut -d " " -f 1
                            """
                            env.IMAGE_TAG = sh(script: "bash -c '${calculateImageTagScript}'", returnStdout: true).trim()
                            env.IMAGE_EXISTS = sh(script: "docker manifest inspect ${DOCKER_IMAGE}:${IMAGE_TAG}", returnStatus: true) == 0 ? 'true' : 'false'
                        }
                    }
                }
            }
            post {
                always {
                    cleanWs()
                }
            }
        }


        stage('Build image') {
            agent {
                label "(rocmtest || migraphx)"
            }
            when {
                beforeAgent true
                expression { ciAllowed() && (env.IMAGE_EXISTS == 'false' || params.FORCE_DOCKER_IMAGE_BUILD) }
            }
            steps {
                script {
                    autoSetGitStatus(credentialsId: "${env.migraphx_ci_creds}", gitHubContext: "Jenkins - Build image", account: 'ROCm', repo: 'AMDMIGraphX', description: 'Building image', failureDescription: 'Failed to build image', successDescription: 'Image build succeeded') {
                        withCredentials([usernamePassword(credentialsId: 'docker_test_cred', passwordVariable: 'DOCKERHUB_PASS', usernameVariable: 'DOCKERHUB_USER')]) {
                            sh "echo $DOCKERHUB_PASS | docker login --username $DOCKERHUB_USER --password-stdin"
                            checkoutSource()
                            def builtImage

                            try {
                                sh "docker pull ${DOCKER_IMAGE}:latest"
                                builtImage = docker.build("${DOCKER_IMAGE}:${IMAGE_TAG}", "--cache-from ${DOCKER_IMAGE}:latest .")
                            } catch(Exception ex) {
                                builtImage = docker.build("${DOCKER_IMAGE}:${IMAGE_TAG}", " --no-cache .")
                            }
                            builtImage.push("${IMAGE_TAG}")
                            builtImage.push("latest")
                        }
                    }
                }
            }
            post {
                always {
                    cleanWs()
                }
            }
        }


        stage('Tests') {
            when {
                expression { ciAllowed() }
            }
            parallel {
                stage('All Targets Release') {
                    agent {
                        label rocmnodename('mi300+')
                    }
                    steps {
                        script {
                            rocmtest([:]) {
                                cmake_build(flags: "-DCMAKE_BUILD_TYPE=release -DMIGRAPHX_ENABLE_GPU=On -DMIGRAPHX_ENABLE_CPU=On -DMIGRAPHX_ENABLE_FPGA=On -DGPU_TARGETS='${getgputargets()}'")
                            }
                        }
                    }
                }

                stage('Clang ASAN') {
                    agent {
                        label rocmnodename('nogpu')
                    }
                    steps {
                        script {
                            rocmtest([:]) {
                                def sanitizers = "undefined,address"
                                def debug_flags = "-g -O2 -fno-omit-frame-pointer -fsanitize=${sanitizers} -fno-sanitize-recover=${sanitizers}"
                                cmake_build(flags: "-DCMAKE_BUILD_TYPE=debug -DMIGRAPHX_ENABLE_C_API_TEST=Off -DMIGRAPHX_ENABLE_PYTHON=Off -DMIGRAPHX_ENABLE_GPU=Off -DMIGRAPHX_ENABLE_CPU=On -DCMAKE_CXX_FLAGS_DEBUG='${debug_flags}'")
                            }
                        }
                    }
                }

                stage('Clang libstdc++ Debug') {
                    agent {
                        label rocmnodename('nogpu')
                    }
                    steps {
                        script {
                            rocmtest([:]) {
                                def sanitizers = "undefined"
                                def debug_flags = "-g -O2 -fno-omit-frame-pointer -fsanitize=${sanitizers} -fno-sanitize-recover=${sanitizers} -D_GLIBCXX_DEBUG"
                                cmake_build(flags: "-DCMAKE_BUILD_TYPE=debug -DMIGRAPHX_ENABLE_C_API_TEST=Off -DMIGRAPHX_ENABLE_PYTHON=Off -DMIGRAPHX_ENABLE_GPU=Off -DMIGRAPHX_ENABLE_CPU=Off -DCMAKE_CXX_FLAGS_DEBUG='${debug_flags}'")
                            }
                        }
                    }
                }

                stage('HIP Clang Release') {
                    agent {
                        label rocmnodename('mi300+')
                    }
                    steps {
                        script {
                            rocmtest(skip_also_requires: ['ONNX Runtime Tests']) {
                                // The ONNX Runtime image that installs this package has no libtriton_amd_codegen.so,
                                // so the package must carry the one rocMLIR dlopens.
                                cmake_build(flags: "-DCMAKE_BUILD_TYPE=release -DGPU_TARGETS='${getgputargets()}' -DMIGRAPHX_BUNDLE_TRITON_AMD_CODEGEN=ON")
                                stash includes: 'build/*.deb', name: 'migraphx-package'
                            }
                        }
                    }
                }

                stage('HIP Clang Release Serial Compile Diagnostic') {
                    agent {
                        label rocmnodename('mi300+')
                    }
                    environment {
                        MIGRAPHX_TRACE_BENCHMARKING = '2'
                        MIGRAPHX_GPU_COMPILE_PARALLEL = '1'
                    }
                    steps {
                        script {
                            rocmtest([:]) {
                                cmake_build(skip_package: true, flags: "-DCMAKE_BUILD_TYPE=release -DGPU_TARGETS='${getgputargets()}'")
                            }
                        }
                    }
                }

                stage('HIP Clang Release No MLIR Attention Diagnostic') {
                    agent {
                        label rocmnodename('mi300+')
                    }
                    environment {
                        MIGRAPHX_TRACE_BENCHMARKING = '2'
                        MIGRAPHX_MLIR_USE_SPECIFIC_OPS = '!attention'
                    }
                    steps {
                        script {
                            rocmtest([:]) {
                                cmake_build(skip_package: true, flags: "-DCMAKE_BUILD_TYPE=release -DGPU_TARGETS='${getgputargets()}'")
                            }
                        }
                    }
                }

                stage('HIP Clang Static') {
                    agent {
                        label rocmnodename('mi300+')
                    }
                    steps {
                        script {
                            rocmtest(skip_also_requires: ['Static Driver Tests']) {
                                cmake_build(skip_package: true, flags: "-DBUILD_SHARED_LIBS=Off -DMIGRAPHX_ENABLE_PYTHON=Off -DCMAKE_BUILD_TYPE=release -DGPU_TARGETS='${getgputargets()}'")
                                // The driver dlopens libtriton_amd_codegen.so, and rocmlirTriton installs it
                                // to /usr/local/lib, which does not exist in the ORT image used by Static Driver Tests.
                                // Copy it into the workspace so the stash can carry it:
                                sh '''
                                    mkdir -p build/lib
                                    cp -L /usr/local/lib/libtriton_amd_codegen.so build/lib/
                                '''
                                stash includes: 'build/bin/migraphx-driver,build/lib/libtriton_amd_codegen.so', name: 'migraphx-static-driver'
                            }
                        }
                    }
                }

                stage('HIP Clang Release Navi32') {
                    agent {
                        label rocmnodename('navi32')
                    }
                    steps {
                        script {
                            rocmtest([:]) {
                                cmake_build(flags: "-DCMAKE_BUILD_TYPE=release -DGPU_TARGETS='${getnavi3xtargets()}' -DMIGRAPHX_DISABLE_ONNX_TESTS=On")
                            }
                        }
                    }
                }

                stage('HIP Clang Release Navi4x') {
                    agent {
                        label rocmnodename('navi4x')
                    }
                    steps {
                        script {
                            rocmtest([:]) {
                                cmake_build(flags: "-DCMAKE_BUILD_TYPE=release -DGPU_TARGETS='${getnavi4xtargets()}' -DMIGRAPHX_DISABLE_ONNX_TESTS=On")
                            }
                        }
                    }
                }

                stage('HIP RTC Debug') {
                    agent {
                        label rocmnodename('mi300+')
                    }
                    steps {
                        script {
                            rocmtest([:]) {
                                def sanitizers = "undefined"
                                def debug_flags = "-g -O2 -Xarch_host -fsanitize=${sanitizers} -Xarch_host -fno-sanitize=vptr,function -Xarch_host -fno-sanitize-recover=${sanitizers}"
                                cmake_build(flags: "-DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_BUILD_TYPE=debug -DMIGRAPHX_ENABLE_PYTHON=Off -DCMAKE_CXX_FLAGS_DEBUG='${debug_flags}' -DCMAKE_C_FLAGS_DEBUG='${debug_flags}' -DMIGRAPHX_USE_HIPRTC=On -DGPU_TARGETS='${getgputargets()}'", gpu_debug: '1')
                            }
                        }
                    }
                }

                stage('MLIR Debug') {
                    agent {
                        label rocmnodename('mi300+')
                    }
                    environment {
                        // Since the purpose of this run is to verify all things MLIR supports,
                        // enabling all possible types of offloads
                        MIGRAPHX_ENABLE_EXTRA_MLIR = '1'
                        MIGRAPHX_MLIR_USE_SPECIFIC_OPS = 'fused,attention,convolution,dot,convolution_backwards'
                        MIGRAPHX_ENABLE_MLIR_INPUT_FUSION = '1'
                        MIGRAPHX_MLIR_ENABLE_SPLITK = '1'
                        MIGRAPHX_ENABLE_MLIR_REDUCE_FUSION = '1'
                        MIGRAPHX_ENABLE_MLIR_CEG_FUSION = '1'
                        MIGRAPHX_ENABLE_SPLIT_REDUCE = '1'
                    }
                    steps {
                        script {
                            rocmtest([:]) {
                                // Note: the -fno-sanitize= is copied from upstream LLVM_UBSAN_FLAGS.
                                def sanitizers = "undefined"
                                def debug_flags = "-g -O2 -Xarch_host -fsanitize=${sanitizers} -Xarch_host -fno-sanitize=vptr,function -Xarch_host -fno-sanitize-recover=${sanitizers}"
                                cmake_build(flags: "-DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_BUILD_TYPE=debug -DMIGRAPHX_ENABLE_PYTHON=Off -DMIGRAPHX_ENABLE_MLIR=On -DCMAKE_CXX_FLAGS_DEBUG='${debug_flags}' -DCMAKE_C_FLAGS_DEBUG='${debug_flags}' -DGPU_TARGETS='${getgputargets()}'")
                            }
                        }
                    }
                }
            }
        }
        stage('Check ORT image') {
            agent {
                label "(rocmtest || migraphx)"
            }
            when {
                beforeAgent true
                expression { ciAllowed() }
            }
            steps {
                script {
                    autoSetGitStatus(credentialsId: "${env.migraphx_ci_creds}", gitHubContext: "Jenkins - Check ORT image", account: 'ROCm', repo: 'AMDMIGraphX', description: 'Checking ORT image', failureDescription: 'Failed to check ORT image', successDescription: 'ORT image check succeeded') {
                        withCredentials([usernamePassword(credentialsId: 'docker_test_cred', passwordVariable: 'DOCKERHUB_PASS', usernameVariable: 'DOCKERHUB_USER')]) {
                            sh "echo $DOCKERHUB_PASS | docker login --username $DOCKERHUB_USER --password-stdin"
                            sh 'printenv'
                            checkoutSource()
                            def calculateOrtImageTagScript = """
                                sha256sum tools/docker/ort.dockerfile test/onnx/.onnxrt-commit tools/build_and_test_onnxrt.sh tools/pai_test_launcher.sh tools/pai_provider_test_launcher.sh | sha256sum | cut -d " " -f 1
                            """
                            env.IMAGE_TAG_ORT = sh(script: "bash -c '${calculateOrtImageTagScript}'", returnStdout: true).trim()
                            env.IMAGE_EXISTS_ORT = sh(script: "docker manifest inspect ${DOCKER_IMAGE_ORT}:${IMAGE_TAG_ORT}", returnStatus: true) == 0 ? 'true' : 'false'
                        }
                    }
                }
            }
            post {
                always {
                    cleanWs()
                }
            }
        }

        stage('Build ORT image') {
            agent {
                label "(rocmtest || migraphx)"
            }
            when {
                beforeAgent true
                expression { ciAllowed() && (env.IMAGE_EXISTS_ORT == 'false' || params.FORCE_DOCKER_IMAGE_BUILD) }
            }
            steps {
                script {
                    autoSetGitStatus(credentialsId: "${env.migraphx_ci_creds}", gitHubContext: "Jenkins - Build ORT image", account: 'ROCm', repo: 'AMDMIGraphX', description: 'Building ORT image', failureDescription: 'Failed to build ORT image', successDescription: 'ORT image build succeeded') {
                        withCredentials([usernamePassword(credentialsId: 'docker_test_cred', passwordVariable: 'DOCKERHUB_PASS', usernameVariable: 'DOCKERHUB_USER')]) {
                            sh "echo $DOCKERHUB_PASS | docker login --username $DOCKERHUB_USER --password-stdin"
                            checkoutSource()
                            def builtOrtImage

                            try {
                                sh "docker pull ${DOCKER_IMAGE_ORT}:latest"
                                builtOrtImage = docker.build("${DOCKER_IMAGE_ORT}:${IMAGE_TAG_ORT}", "-f tools/docker/ort.dockerfile --cache-from ${DOCKER_IMAGE_ORT}:latest .")
                            } catch(Exception ex) {
                                builtOrtImage = docker.build("${DOCKER_IMAGE_ORT}:${IMAGE_TAG_ORT}", "-f tools/docker/ort.dockerfile --no-cache .")
                            }
                            builtOrtImage.push("${IMAGE_TAG_ORT}")
                            builtOrtImage.push("latest")
                        }
                    }
                }
            }
            post {
                always {
                    cleanWs()
                }
            }
        }

        stage('ONNX Runtime Tests') {
            when {
                expression { ciAllowed() }
            }
            parallel {
                stage('ONNX Runtime Tests') {
                    agent {
                        label rocmnodename('onnxrt')
                    }
                    steps {
                        script {
                            rocmtest(setup: setuppackage, docker_args: '-u root', image: DOCKER_IMAGE_ORT, imageTag: env.IMAGE_TAG_ORT) {
                                sh '''
                                    apt-get update
                                    md5sum ./build/*.deb
                                    apt-get install -y --allow-unauthenticated ./build/*.deb
                                    env
                                    cd /onnxruntime && ./build_and_test_onnxrt.sh
                                '''
                            }
                        }
                    }
                }

                stage('Static Driver Tests') {
                    agent {
                        label rocmnodename('mi300+')
                    }
                    steps {
                        script {
                            rocmtest(setup: setupstaticdriver, image: DOCKER_IMAGE_ORT, imageTag: env.IMAGE_TAG_ORT) {
                                // The ORT image only has ROCm installed, so the static
                                // driver must run without anything from rbuild or the build tree,
                                // except libtriton_amd_codegen.so which comes from the stash.
                                sh """
                                    export LD_LIBRARY_PATH=\$PWD/build/lib:\$LD_LIBRARY_PATH
                                    ${driver_test('./build/bin/migraphx-driver')}
                                """
                            }
                        }
                    }
                }
            }
        }
    }
}
