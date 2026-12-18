#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
CONTAINER="${ARENA_CONTAINER:-isaaclab_arena-latest}"
DOCKER_EXEC_FLAGS=(-i)
[[ -t 0 && -t 1 ]] && DOCKER_EXEC_FLAGS=(-it)
DOCKER_EXEC_FLAGS+=(-e PYTHONUNBUFFERED=1)
MODE="${1:-help}"
ANNOTATED="${MIMIC_INPUT:-/datasets/official/arena_g1_loco_manipulation_dataset_annotated.hdf5}"
RECORDED="/datasets/recorded/arena_g1_loco_manipulation_dataset_recorded.hdf5"
RECORDED_ANNOTATED="/datasets/recorded/arena_g1_loco_manipulation_dataset_annotated.hdf5"
SMOKE_OUTPUT="${MIMIC_SMOKE_OUTPUT:-/datasets/generated/arena_g1_loco_manipulation_dataset_generated_smoke.hdf5}"
FULL_OUTPUT="${MIMIC_FULL_OUTPUT:-/datasets/generated/arena_g1_loco_manipulation_dataset_generated.hdf5}"
SMOKE_TRIALS="${SMOKE_TRIALS:-1}"
MIMIC_NUM_ENVS="${MIMIC_NUM_ENVS:-1}"
REFERENCE_COUNT="${REFERENCE_COUNT:-10}"

usage() {
    cat <<'EOF'
Usage: generate_mimic.sh MODE

Modes:
  download-annotated  Download NVIDIA's annotated input dataset.
  annotate            Annotate the locally recorded dataset (interactive GUI).
  smoke               Generate SMOKE_TRIALS demos (default: 1).
  full                Generate MIMIC_TRIALS demos (default: 100).
  replay-smoke        Replay smoke-test output.
  replay-full         Replay 100-demo output.
  export-full-reference
                      Export REFERENCE_COUNT evenly spaced head-camera MP4s (default: 10).

Set MIMIC_INPUT to a container path to use a different annotated HDF5 file.
MIMIC_SMOKE_OUTPUT / MIMIC_FULL_OUTPUT select separate output files per session.
G1 PINK currently requires MIMIC_NUM_ENVS=1 (the default).
For Brev replay, set MIMIC_HOST=brev and PUBLIC_IP (see manual A-2).
EOF
}

[[ "${SMOKE_TRIALS}" =~ ^[1-9][0-9]*$ ]] || { echo "SMOKE_TRIALS must be a positive integer." >&2; exit 2; }
[[ "${MIMIC_NUM_ENVS}" =~ ^[1-9][0-9]*$ ]] || { echo "MIMIC_NUM_ENVS must be a positive integer." >&2; exit 2; }
[[ "${REFERENCE_COUNT}" =~ ^[1-9][0-9]*$ ]] || { echo "REFERENCE_COUNT must be a positive integer." >&2; exit 2; }
[[ "${MODE}" != "help" && "${MODE}" != "-h" && "${MODE}" != "--help" ]] || { usage; exit 0; }
[[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER}" 2>/dev/null || true)" == "true" ]] || {
    echo "Container '${CONTAINER}' is not running." >&2
    exit 1
}

require_file() {
    docker exec "${CONTAINER}" test -f "$1" || { echo "Required file not found: $1" >&2; exit 1; }
}

generate() {
    local trials="$1"
    local output="$2"
    docker cp "${PROJECT_ROOT}/course_runs.py" "${CONTAINER}:/tmp/course_runs.py"
    ANNOTATED="$(docker exec "${CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py latest "$ANNOTATED")"
    require_file "${ANNOTATED}"
    output="$(docker exec "${CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py new-file "$output" --reserve-only)"
    docker cp "${PROJECT_ROOT}/tools/generate_mimic_student.py" "${CONTAINER}:/tmp/generate_mimic_student.py"
    docker exec "${DOCKER_EXEC_FLAGS[@]}" -e "MIMIC_SEED=${MIMIC_SEED:-42}" -e "MIMIC_XY_RANGE=${MIMIC_XY_RANGE:-0.025}" -w /workspaces/isaaclab_arena "${CONTAINER}" \
        /isaac-sim/python.sh /tmp/generate_mimic_student.py \
        --headless \
        --enable_cameras \
        --mimic \
        --input_file "${ANNOTATED}" \
        --output_file "${output}" \
        --generation_num_trials "${trials}" \
        --num_envs "${MIMIC_NUM_ENVS}" \
        --device cpu \
        galileo_g1_locomanip_pick_and_place \
        --object brown_box \
        --embodiment g1_wbc_pink
}

replay() {
    docker cp "${PROJECT_ROOT}/course_runs.py" "${CONTAINER}:/tmp/course_runs.py"
    set -- "$(docker exec "${CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py latest "$1")"
    require_file "$1"
    local replay_args=(--viz kit --device cpu --enable_cameras)
    if [[ "${MIMIC_HOST:-local}" == brev ]]; then
        python3 -c 'import ipaddress,sys; ipaddress.IPv4Address(sys.argv[1])' "${PUBLIC_IP:-}" || {
            echo 'Set PUBLIC_IP to the current Brev server IPv4.' >&2; exit 2;
        }
        replay_args+=(--livestream 1 --kit_args "--/exts/omni.kit.livestream.app/primaryStream/publicIp=${PUBLIC_IP} --/exts/omni.kit.livestream.app/primaryStream/signalPort=49100 --/exts/omni.kit.livestream.app/primaryStream/streamPort=47998")
    elif [[ "${MIMIC_HOST:-local}" != local ]]; then
        echo 'MIMIC_HOST must be local or brev.' >&2; exit 2
    fi
    docker exec "${DOCKER_EXEC_FLAGS[@]}" -w /workspaces/isaaclab_arena "${CONTAINER}" \
        /isaac-sim/python.sh isaaclab_arena/scripts/imitation_learning/replay_demos.py \
        "${replay_args[@]}" \
        --dataset_file "$1" \
        galileo_g1_locomanip_pick_and_place \
        --object brown_box \
        --embodiment g1_wbc_pink
}

export_full_reference() {
    docker cp "${PROJECT_ROOT}/course_runs.py" "${CONTAINER}:/tmp/course_runs.py"
    FULL_OUTPUT="$(docker exec "${CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py latest "$FULL_OUTPUT")"
    local reference_dir
    reference_dir="$(docker exec "${CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py new-dir /eval/mimic/full_reference)"
    require_file "${FULL_OUTPUT}"
    local tool="${PROJECT_ROOT}/tools/export_hdf5_reference_videos.py"
    [[ -f "${tool}" ]] || { echo "Missing export tool: ${tool}" >&2; exit 1; }
    docker cp "${tool}" "${CONTAINER}:/tmp/export_hdf5_reference_videos.py"
    docker exec "${DOCKER_EXEC_FLAGS[@]}" "${CONTAINER}" \
        /isaac-sim/python.sh /tmp/export_hdf5_reference_videos.py \
        "${FULL_OUTPUT}" \
        --output-dir "$reference_dir" \
        --count "${REFERENCE_COUNT}"
}

case "${MODE}" in
    download-annotated)
        docker exec "${DOCKER_EXEC_FLAGS[@]}" "${CONTAINER}" hf download \
            nvidia/Arena-G1-Loco-Manipulation-Task \
            arena_g1_loco_manipulation_dataset_annotated.hdf5 \
            --repo-type dataset \
            --revision arena_v0.2_lab_v3.0 \
            --local-dir /datasets/official
        ;;
    annotate)
        require_file "${RECORDED}"
        docker exec "${DOCKER_EXEC_FLAGS[@]}" -w /workspaces/isaaclab_arena "${CONTAINER}" \
            /isaac-sim/python.sh isaaclab_arena/scripts/imitation_learning/annotate_demos.py \
            --viz kit \
            --device cpu \
            --input_file "${RECORDED}" \
            --output_file "${RECORDED_ANNOTATED}" \
            --mimic \
            galileo_g1_locomanip_pick_and_place
        ;;
    smoke) generate "${SMOKE_TRIALS}" "${SMOKE_OUTPUT}" ;;
    full) [[ "${MIMIC_TRIALS:-100}" =~ ^[1-9][0-9]*$ ]] || exit 2; generate "${MIMIC_TRIALS:-100}" "${FULL_OUTPUT}" ;;
    replay-smoke) replay "${SMOKE_OUTPUT}" ;;
    replay-full) replay "${FULL_OUTPUT}" ;;
    export-full-reference) export_full_reference ;;
    *) echo "Unknown mode: ${MODE}" >&2; usage >&2; exit 2 ;;
esac
