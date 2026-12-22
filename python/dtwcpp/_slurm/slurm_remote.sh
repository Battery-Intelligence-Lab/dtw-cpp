#!/usr/bin/env bash
# @file slurm_remote.sh
# @brief Packaged SLURM remote job management helper backing dtwcpp device='hpc'.
# @author Volkan Kumtepeli
# @date 24 Sep 2026

# SLURM remote helper behind device='hpc': test the connection, submit a run
# directory, watch the queue, download results.
#
# Requires: ssh and scp (both shipped with Git Bash on Windows); rsync is used when present.
# Reads configuration from .env in the project directory: $DTWC_REPO_ROOT, else
# the working directory. This file ships inside the dtwcpp package, which is how
# device='hpc' finds it from an installed wheel; in a checkout,
# scripts/slurm/slurm_remote.sh runs it with the checkout as the project, and
# holds upload, build, submit-smoke, submit-benchmark-cpu and
# submit-benchmark-gpu, which send that checkout's files and so are not here.
# Sourced rather than run, this file defines the helpers and commands below and
# stops before its dispatch.
#
# Usage:
#   bash scripts/slurm/slurm_remote.sh test
#   bash scripts/slurm/slurm_remote.sh submit-job <rundir> [--gpu | --gpu-device <type>]
#   bash scripts/slurm/slurm_remote.sh status
#   bash scripts/slurm/slurm_remote.sh download
#   bash scripts/slurm/slurm_remote.sh download-cluster <job-id>
#   bash scripts/slurm/slurm_remote.sh ssh "command"
#   bash scripts/slurm/slurm_remote.sh interactive

set -euo pipefail

# ── Locate project root and load .env ────────────────────────────────────
# The project directory (.env, results/) is not this script's
# directory: the same DTWC_REPO_ROOT-else-working-directory rule as dtwcpp.
# cluster_generic.slurm ships beside this script.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(CDPATH='' cd -- "${DTWC_REPO_ROOT:-.}" && pwd)"

ENV_FILE="${PROJECT_ROOT}/.env"
if [[ ! -f "${ENV_FILE}" ]]; then
    echo "ERROR: .env not found at ${ENV_FILE}"
    echo "       Create it with SLURM_USER, SLURM_HOST and SLURM_REMOTE_BASE"
    echo "       (template: scripts/slurm/env.example in a source checkout)."
    exit 1
fi

# Source .env (simple key=value, no shell expansion). Whitespace surrounding
# keys/values is ignored so the documented `KEY=   # comment` form is empty.
while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line%$'\r'}"          # strip Windows \r
    line="${line%%#*}"            # strip comments
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "${line}" ]] && continue
    [[ "${line}" != *=* ]] && continue
    key="${line%%=*}"
    value="${line#*=}"
    key="${key#"${key%%[![:space:]]*}"}"
    key="${key%"${key##*[![:space:]]}"}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    [[ "${key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || {
        echo "ERROR: invalid .env key: ${key}" >&2
        exit 1
    }
    # Only the keys this script reads: another tool's key, or PATH, LD_PRELOAD,
    # RSYNC_RSH, SCRIPT_DIR, ..., is skipped, so it cannot change what runs here.
    case "${key}" in
        SLURM_USER|SLURM_HOST|SLURM_REMOTE_BASE|SLURM_PARTITION|SLURM_CLUSTER|SLURM_EMAIL|SLURM_ACCOUNT|SLURM_QOS|SLURM_MODULES|SLURM_GPU_GRES)
            export "${key}=${value}" ;;
    esac
done < "${ENV_FILE}"

# ── Validate required variables ──────────────────────────────────────────
for var in SLURM_USER SLURM_HOST SLURM_REMOTE_BASE; do
    if [[ -z "${!var:-}" ]]; then
        echo "ERROR: ${var} is not set in .env" >&2
        exit 1
    fi
done

transport_config_error() {
    echo "ERROR: unsafe $1 in .env: $2" >&2
    exit 1
}

# These values cross local argv, rsync/scp's host:path grammar, remote shell
# argv, and Slurm option parsing. Keep the accepted language deliberately
# narrower than those consumers rather than relying on one layer's quoting.
(( ${#SLURM_USER} <= 64 )) \
    && [[ "${SLURM_USER}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] \
    || transport_config_error SLURM_USER "${SLURM_USER}"
(( ${#SLURM_HOST} <= 253 )) \
    && [[ "${SLURM_HOST}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] \
    || transport_config_error SLURM_HOST "${SLURM_HOST}"
(( ${#SLURM_REMOTE_BASE} <= 1024 )) \
    && [[ "${SLURM_REMOTE_BASE}" =~ ^/[A-Za-z0-9_+@%=-][A-Za-z0-9_+@%=.-]*(/[A-Za-z0-9_+@%=-][A-Za-z0-9_+@%=.-]*)*$ ]] \
    || transport_config_error SLURM_REMOTE_BASE "${SLURM_REMOTE_BASE}"

SLURM_PARTITION="${SLURM_PARTITION:-short}"
(( ${#SLURM_PARTITION} <= 64 )) \
    && [[ "${SLURM_PARTITION}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] \
    || transport_config_error SLURM_PARTITION "${SLURM_PARTITION}"
if [[ -n "${SLURM_CLUSTER:-}" ]]; then
    (( ${#SLURM_CLUSTER} <= 64 )) \
        && [[ "${SLURM_CLUSTER}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] \
        || transport_config_error SLURM_CLUSTER "${SLURM_CLUSTER}"
fi
if [[ -n "${SLURM_EMAIL:-}" ]]; then
    (( ${#SLURM_EMAIL} <= 254 )) \
        && [[ "${SLURM_EMAIL}" =~ ^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}$ ]] \
        || transport_config_error SLURM_EMAIL "${SLURM_EMAIL}"
fi
if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    (( ${#SLURM_ACCOUNT} <= 64 )) \
        && [[ "${SLURM_ACCOUNT}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] \
        || transport_config_error SLURM_ACCOUNT "${SLURM_ACCOUNT}"
fi
if [[ -n "${SLURM_QOS:-}" ]]; then
    (( ${#SLURM_QOS} <= 64 )) \
        && [[ "${SLURM_QOS}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] \
        || transport_config_error SLURM_QOS "${SLURM_QOS}"
fi
MODULES_EXPORT=""
if [[ -n "${SLURM_MODULES:-}" ]]; then
    (( ${#SLURM_MODULES} <= 512 )) \
        && [[ "${SLURM_MODULES}" =~ ^[A-Za-z0-9_./+-]+([[:space:]:][A-Za-z0-9_./+-]+)*$ ]] \
        || transport_config_error SLURM_MODULES "${SLURM_MODULES}"
    MODULES_EXPORT=",DTWC_MODULES=$(printf '%s' "${SLURM_MODULES}" | tr -s '[:space:]' ':')"
fi
[[ -z "${SLURM_GPU_GRES:-}" ]] || { echo "ERROR: SLURM_GPU_GRES in .env is no longer read: a run names its GPU with gpu_device= (Python) or --gpu-device (slurm_remote.sh); remove the line" >&2; exit 1; }

SSH_TARGET="${SLURM_USER}@${SLURM_HOST}"
REMOTE="${SLURM_REMOTE_BASE}"
PARTITION="${SLURM_PARTITION}"
CLUSTER_FLAG=""
if [[ -n "${SLURM_CLUSTER:-}" ]]; then
    CLUSTER_FLAG="--clusters=${SLURM_CLUSTER}"
fi
ACCOUNT_FLAG=""
if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    ACCOUNT_FLAG="--account=${SLURM_ACCOUNT}"
fi
QOS_FLAG=""
if [[ -n "${SLURM_QOS:-}" ]]; then
    QOS_FLAG="--qos=${SLURM_QOS}"
fi

# ── Helper ───────────────────────────────────────────────────────────────
remote() {
    # Run command on the remote host via SSH
    ssh "${SSH_TARGET}" "$@"
}

banner() {
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  $1"
    echo "════════════════════════════════════════════════════════════"
}

decimal_leq() {
    # Compare unsigned decimal strings without signed-shell-integer overflow.
    local VALUE="$1"
    local LIMIT="$2"
    local LEADING_ZEROS
    LEADING_ZEROS="${VALUE%%[!0]*}"
    VALUE="${VALUE#"${LEADING_ZEROS}"}"
    [[ -n "${VALUE}" ]] || VALUE="0"
    (( ${#VALUE} < ${#LIMIT} )) || {
        (( ${#VALUE} == ${#LIMIT} )) \
            && [[ "${VALUE}" == "${LIMIT}" || "${VALUE}" < "${LIMIT}" ]]
    }
}

shell_join() {
    # OpenSSH hands its arguments to a remote shell as one command string.
    # Quote every argv element independently before crossing that boundary.
    local DESTINATION="$1"
    shift
    local RESULT="" QUOTED ARG
    for ARG in "$@"; do
        printf -v QUOTED '%q' "${ARG}"
        RESULT+="${RESULT:+ }${QUOTED}"
    done
    printf -v "${DESTINATION}" '%s' "${RESULT}"
}

# GPU_REQUEST becomes the sbatch arguments that ask for a GPU of type $1, or,
# called without an argument, for any GPU at or above the CUDA floor (the '*'
# line), as gpu_devices.txt beside this script lists them; dtwcpp._hpc reads
# the same table. A type below the floor, an empty one, or one the table does
# not name, is refused before any SSH.
gpu_request() {
    local NAME CAPABILITY REQUEST
    (( $# == 0 )) || set -- "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"  # any case, as dtwcpp._hpc
    if (( $# == 0 )) || [[ "$1" =~ ^[a-z0-9]+$ ]]; then
        while read -r NAME CAPABILITY REQUEST; do
            REQUEST="${REQUEST%$'\r'}"  # a CRLF copy of the table reads as the LF one
            [[ "${NAME}" == "${1-*}" ]] || continue
            [[ "${REQUEST}" != - ]] || {
                echo "ERROR: GPU type '${1-}' has CUDA compute capability ${CAPABILITY}, below the 8.0 DTWC++ needs" >&2
                exit 1
            }
            read -r -a GPU_REQUEST <<< "${REQUEST}"
            return 0
        done < "${SCRIPT_DIR}/gpu_devices.txt"
    fi
    echo "ERROR: unknown GPU type '${1-}'; gpu_devices.txt lists the types" >&2
    exit 1
}

remote_argv() {
    local COMMAND
    shell_join COMMAND "$@"
    remote "${COMMAND}"
}

remote_argv_in_dir() {
    local DIRECTORY="$1"
    shift
    local CD_COMMAND COMMAND
    shell_join CD_COMMAND cd "${DIRECTORY}"
    shell_join COMMAND "$@"
    remote "${CD_COMMAND} && ${COMMAND}"
}

# ── Commands ─────────────────────────────────────────────────────────────

cmd_test() {
    banner "Testing SSH connection"
    echo "  Target: ${SSH_TARGET}"
    echo ""
    remote "echo '  Hostname: '\$(hostname); echo '  User:     '\$(whoami); echo '  Date:     '\$(date); echo ''; sinfo --summarize 2>/dev/null || echo '  sinfo not available (not on login node?)'"
    echo ""
    echo "  Connection OK."
}

# Run a directory dtwcpp's device='hpc' wrote (job.toml, and input.tsv for
# series sent from memory): upload it to a fresh directory on the cluster and
# submit cluster_generic.slurm there, which runs dtwc_cl --config job.toml.
# --gpu asks for any GPU at the CUDA floor and runs build-htc-gpu;
# --gpu-device <type> asks for that GPU and runs build-<type>; neither, a CPU
# job on build-htc-cpu.
cmd_submit_job() {
    local RUNDIR="${1:-}"
    local BUILD="htc-cpu"
    local -a GPU_REQUEST=()
    case "$#:${2:-}" in
        1:) ;;
        2:--gpu) BUILD="htc-gpu"; gpu_request ;;
        3:--gpu-device) BUILD="$(printf '%s' "$3" | tr '[:upper:]' '[:lower:]')"; gpu_request "${BUILD}" ;;
        *)
            echo "ERROR: submit-job syntax is 'submit-job <rundir> [--gpu | --gpu-device <type>]'" >&2
            exit 1
            ;;
    esac
    # The run directory crosses rsync's argv and its host:path grammar.
    [[ "${RUNDIR}" =~ ^[A-Za-z0-9_./+@%=-]+$ && "${RUNDIR}" != -* ]] || {
        echo "ERROR: run directory must be ASCII letters, digits and _./+@%=-, not starting with '-': ${RUNDIR}" >&2
        exit 1
    }
    [[ -f "${RUNDIR}/job.toml" ]] || {
        echo "ERROR: no job.toml in run directory ${RUNDIR}" >&2
        exit 1
    }

    banner "Submitting clustering job (${RUNDIR})"

    local BIN="${REMOTE}/src/build-${BUILD}/bin/dtwc_cl" BUILD_COMMAND="build ${BUILD}"
    [[ "${BUILD}" == htc-* ]] || BUILD_COMMAND="build htc-gpu --gpu-device ${BUILD}"
    remote_argv test -x "${BIN}" || {
        echo "  ERROR: no dtwc_cl at ${BIN} (or ssh failed). Build it: bash scripts/slurm/slurm_remote.sh ${BUILD_COMMAND}" >&2
        exit 1
    }

    # One fresh remote directory per submission holds the run and its job
    # script, so concurrent callers never publish through a shared pathname.
    local REMOTE_JOB_ROOT="${REMOTE}/data/userjobs"
    local MKDIR_COMMAND MKTEMP_COMMAND REMOTE_JOB_DIR REMOTE_JOB_BASENAME
    shell_join MKDIR_COMMAND mkdir -p "${REMOTE_JOB_ROOT}" "${REMOTE}/src/logs"
    remote "${MKDIR_COMMAND}"
    shell_join MKTEMP_COMMAND mktemp -d "${REMOTE_JOB_ROOT}/job.XXXXXXXX"
    REMOTE_JOB_DIR="$(remote "${MKTEMP_COMMAND}")"
    REMOTE_JOB_DIR="${REMOTE_JOB_DIR%$'\r'}"
    REMOTE_JOB_BASENAME="${REMOTE_JOB_DIR##*/}"
    [[ "${REMOTE_JOB_DIR}" == "${REMOTE_JOB_ROOT}/${REMOTE_JOB_BASENAME}" \
       && "${REMOTE_JOB_BASENAME}" =~ ^job\.[A-Za-z0-9]{8}$ ]] || {
        echo "ERROR: remote submission allocator returned an unsafe path: ${REMOTE_JOB_DIR}" >&2
        exit 1
    }

    if command -v rsync &>/dev/null; then
        rsync -az -- "${RUNDIR}/" "${SSH_TARGET}:${REMOTE_JOB_DIR}/"
    else
        scp -r -- "${RUNDIR}/." "${SSH_TARGET}:${REMOTE_JOB_DIR}/"
    fi
    scp -- "${SCRIPT_DIR}/cluster_generic.slurm" "${SSH_TARGET}:${REMOTE_JOB_DIR}/cluster_generic.slurm"

    # The .env partition, which a GPU build (build --gpu-device) uses too.
    local -a SBATCH_ARGS=(sbatch --parsable "--partition=${PARTITION}")
    [[ -n "${CLUSTER_FLAG}" ]] && SBATCH_ARGS+=("${CLUSTER_FLAG}")
    [[ -n "${ACCOUNT_FLAG}" ]] && SBATCH_ARGS+=("${ACCOUNT_FLAG}")
    [[ -n "${QOS_FLAG}" ]] && SBATCH_ARGS+=("${QOS_FLAG}")
    if [[ -n "${SLURM_EMAIL:-}" ]]; then
        SBATCH_ARGS+=("--mail-type=BEGIN,END,FAIL" "--mail-user=${SLURM_EMAIL}")
    fi
    # ${A[@]+"${A[@]}"}: bash < 4.4 (macOS ships 3.2) calls an empty array unbound under set -u.
    SBATCH_ARGS+=(${GPU_REQUEST[@]+"${GPU_REQUEST[@]}"}
        "--export=ALL,DTWC_JOB=${REMOTE_JOB_DIR},DTWC_BUILD=${BUILD}${MODULES_EXPORT}"
        "${REMOTE_JOB_DIR}/cluster_generic.slurm")

    local JOB_ID
    JOB_ID=$(remote_argv_in_dir "${REMOTE}/src" "${SBATCH_ARGS[@]}")
    echo "  Job ID: ${JOB_ID}"
    echo "  Monitor: bash scripts/slurm/slurm_remote.sh status"
}

cmd_status() {
    banner "SLURM Job Status"
    local -a STATUS_ARGS=(squeue -u "${SLURM_USER}")
    [[ -n "${CLUSTER_FLAG}" ]] && STATUS_ARGS+=("${CLUSTER_FLAG}")
    local STATUS_COMMAND
    shell_join STATUS_COMMAND "${STATUS_ARGS[@]}"
    remote "${STATUS_COMMAND}"
}

cmd_download() {
    banner "Downloading results + logs"
    local LOCAL_RESULTS="${PROJECT_ROOT}/results/slurm"
    mkdir -p "${LOCAL_RESULTS}"

    echo "  Remote: ${SSH_TARGET}:${REMOTE}/src/results/"
    echo "  Local:  ${LOCAL_RESULTS}/"
    echo ""

    if command -v rsync &>/dev/null; then
        rsync -avz --progress -- "${SSH_TARGET}:${REMOTE}/src/results/" "${LOCAL_RESULTS}/"
        echo ""
        echo "  Downloading logs..."
        rsync -avz --progress -- "${SSH_TARGET}:${REMOTE}/src/logs/" "${LOCAL_RESULTS}/logs/" 2>/dev/null || echo "  No logs found."
    else
        scp -r -- "${SSH_TARGET}:${REMOTE}/src/results/." "${LOCAL_RESULTS}/"
        echo ""
        echo "  Downloading logs..."
        scp -r -- "${SSH_TARGET}:${REMOTE}/src/logs/." "${LOCAL_RESULTS}/logs/" 2>/dev/null || echo "  No logs found."
    fi

    echo ""
    echo "  Results downloaded to: ${LOCAL_RESULTS}/"
}

cmd_download_cluster() {
    local JOB_ID="${1:?job ID required}"
    [[ "${JOB_ID}" =~ ^[1-9][0-9]*$ ]] \
        && decimal_leq "${JOB_ID}" "18446744073709551615" || {
        echo "ERROR: job ID must be a positive uint64: ${JOB_ID}" >&2
        exit 1
    }

    # A submit-job run writes results/cluster_<job id>/<name>_labels.csv;
    # only the job ID crosses the shell, so a run's name may be any file name.
    local LOCAL_DIR="${PROJECT_ROOT}/results/slurm/cluster_${JOB_ID}"
    local REMOTE_DIR="${REMOTE}/src/results/cluster_${JOB_ID}"
    mkdir -p "${LOCAL_DIR}"
    rm -f -- "${LOCAL_DIR}"/*_labels.csv "${LOCAL_DIR}"/*_medoids.csv "${LOCAL_DIR}"/*_report.txt
    if command -v rsync &>/dev/null; then
        rsync -az --include='*_labels.csv' --include='*_medoids.csv' --include='*_report.txt' --exclude='*' -- "${SSH_TARGET}:${REMOTE_DIR}/" "${LOCAL_DIR}/"
    else
        scp -- "${SSH_TARGET}:${REMOTE_DIR}/*_labels.csv" "${LOCAL_DIR}/"
        scp -- "${SSH_TARGET}:${REMOTE_DIR}/*_medoids.csv" "${LOCAL_DIR}/" 2>/dev/null || true
        scp -- "${SSH_TARGET}:${REMOTE_DIR}/*_report.txt" "${LOCAL_DIR}/" 2>/dev/null || true
    fi
    echo "  Labels downloaded to: ${LOCAL_DIR}"
}

cmd_ssh() {
    remote "cd ${REMOTE}/src 2>/dev/null; $*"
}

cmd_interactive() {
    banner "Interactive Session Guide"
    echo ""
    echo "  1. SSH to cluster:"
    echo "     ssh ${SSH_TARGET}"
    echo ""
    echo "  2. Start interactive session:"
    echo "     srun -p interactive --pty /bin/bash"
    echo ""
    echo "  3. Load modules and build:"
    echo "     module load CMake/3.27.6 GCC/13.2.0 CUDA/12.4.0"
    echo "     cd ${REMOTE}/src"
    echo "     source scripts/slurm/build-arc.sh htc-gpu"
    echo ""
    echo "  4. Test manually:"
    echo "     ./build-htc-gpu/bin/dtwc_cl -i ../data/Coffee/Coffee_TRAIN.tsv --skip-cols 1 -k 2 -v"
    echo ""
}

# ── Dispatch ─────────────────────────────────────────────────────────────

# scripts/slurm/slurm_remote.sh sources this file for the helpers and commands above.
[[ "${BASH_SOURCE[0]}" == "${0}" ]] || return 0

CMD="${1:-help}"
shift || true

case "${CMD}" in
    test)              cmd_test ;;
    submit-job)        cmd_submit_job "$@" ;;
    status)            cmd_status ;;
    download)          cmd_download ;;
    download-cluster)  cmd_download_cluster "$@" ;;
    ssh)               cmd_ssh "$@" ;;
    interactive)       cmd_interactive ;;
    help|--help|-h)
        echo "Usage: bash scripts/slurm/slurm_remote.sh <command> [args]"
        echo ""
        echo "Commands:"
        echo "  test              Test SSH connection"
        echo "  submit-job <rundir> [--gpu | --gpu-device <type>]"
        echo "                    Upload a run directory (job.toml) and cluster it (device='hpc' path)"
        echo "  status            Show SLURM queue"
        echo "  download          Download results + logs"
        echo "  download-cluster <job-id>  Download a submit-job run's labels"
        echo "  ssh \"command\"     Run arbitrary command on cluster"
        echo "  interactive       Print interactive session guide"
        echo ""
        echo "Configuration: .env in \$DTWC_REPO_ROOT, else the working directory"
        echo "(scripts/slurm/slurm_remote.sh always uses its own checkout;"
        echo " template: scripts/slurm/env.example in a source checkout)"
        ;;
    *)
        echo "Unknown command: ${CMD}"
        echo "Run 'bash scripts/slurm/slurm_remote.sh help' for usage."
        exit 1
        ;;
esac
