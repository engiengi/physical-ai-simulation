#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
CONTAINER="${ARENA_CONTAINER:-isaaclab_arena-latest}"
DATASET_NAME="arena_g1_loco_manipulation_dataset_generated_small.hdf5"
DATASET_IN_CONTAINER="/datasets/official/${DATASET_NAME}"
DOWNLOAD=0
HEADLESS=0
LIVESTREAM=0
EPISODE=""
DOCKER_EXEC_FLAGS=(-i)
[[ -t 0 && -t 1 ]] && DOCKER_EXEC_FLAGS=(-it)
DOCKER_EXEC_FLAGS+=(-e PYTHONUNBUFFERED=1)

usage() {
    echo "Usage: $0 [--download] [--episode N] [--headless] [--livestream]"
    echo "Replays NVIDIA's release/0.2.1 G1 demonstration in the running base container."
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --download) DOWNLOAD=1; shift ;;
        --episode) EPISODE="${2:?--episode requires an index}"; shift 2 ;;
        --headless) HEADLESS=1; shift ;;
        --livestream) LIVESTREAM=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ "${EPISODE}" =~ ^[0-9]*$ ]] || { echo "Episode must be a non-negative integer." >&2; exit 2; }
[[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER}" 2>/dev/null || true)" == "true" ]] || {
    echo "Container '${CONTAINER}' is not running. See README: Start the official Docker environment." >&2
    exit 1
}

if (( DOWNLOAD == 1 )); then
    docker exec "${DOCKER_EXEC_FLAGS[@]}" "${CONTAINER}" hf download \
        nvidia/Arena-G1-Loco-Manipulation-Task \
        "${DATASET_NAME}" \
        --repo-type dataset \
        --revision arena_v0.2_lab_v3.0 \
        --local-dir /datasets/official
fi

docker exec "${CONTAINER}" test -f "${DATASET_IN_CONTAINER}" || {
    echo "Dataset not found at ${PROJECT_ROOT}/data/official/${DATASET_NAME}." >&2
    echo "Re-run with --download after 'hf auth login' in the container." >&2
    exit 1
}

app_args=(--viz kit)
(( HEADLESS == 1 )) && app_args=(--headless)
if (( LIVESTREAM == 1 )); then
    : "${PUBLIC_IP:?Set PUBLIC_IP before --livestream}"
    app_args=(--viz kit --livestream 1 --kit_args "--/exts/omni.kit.livestream.app/primaryStream/publicIp=${PUBLIC_IP} --/exts/omni.kit.livestream.app/primaryStream/signalPort=49100 --/exts/omni.kit.livestream.app/primaryStream/streamPort=47998")
fi
episode_args=()
[[ -n "${EPISODE}" ]] && episode_args=(--select_episodes "${EPISODE}")

docker exec "${DOCKER_EXEC_FLAGS[@]}" -w /workspaces/isaaclab_arena "${CONTAINER}" \
    /isaac-sim/python.sh isaaclab_arena/scripts/imitation_learning/replay_demos.py \
    "${app_args[@]}" \
    --device cpu \
    --enable_cameras \
    "${episode_args[@]}" \
    --dataset_file "${DATASET_IN_CONTAINER}" \
    galileo_g1_locomanip_pick_and_place \
    --object brown_box \
    --embodiment g1_wbc_pink
