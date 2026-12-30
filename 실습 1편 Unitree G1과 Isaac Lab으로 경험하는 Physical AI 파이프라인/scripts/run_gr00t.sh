#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
ARENA_ROOT="${ARENA_ROOT:-${PROJECT_ROOT}/external/IsaacLab-Arena}"
GROOT_CONTAINER="${GROOT_CONTAINER:-isaaclab_arena-cuda_gr00t_gn16}"
DOCKER_EXEC_FLAGS=(-i)
[[ -t 0 && -t 1 ]] && DOCKER_EXEC_FLAGS=(-it)
DOCKER_EXEC_FLAGS+=(-e PYTHONUNBUFFERED=1)
BASE_CONTAINER="${ARENA_CONTAINER:-isaaclab_arena-latest}"
MODE="${1:-help}"
CHECKPOINT_REL="isaaclab_arena/locomanipulation_tutorial/checkpoint-20000"
CHECKPOINT="${GROOT_CHECKPOINT:-/models/${CHECKPOINT_REL}}"
HOST_CHECKPOINT="${PROJECT_ROOT}/models/${CHECKPOINT_REL}"
EVAL_HEADLESS="${EVAL_HEADLESS:-1}"
EVAL_SEED="${EVAL_SEED:-42}"
REFERENCE_OUTPUT_DIR="${REFERENCE_OUTPUT_DIR:-}"
GROOT_DEPS_PATH="${GROOT_DEPS_PATH:-/opt/groot_deps}"
GROOT_EXTRA_PYTHONPATH="${GROOT_EXTRA_PYTHONPATH:-}"
POLICY_CONFIG="isaaclab_arena_gr00t/policy/config/g1_locomanip_gr00t_closedloop_config.yaml"
POLICY_CLASS="isaaclab_arena_gr00t.policy.gr00t_closedloop_policy.Gr00tClosedloopPolicy"
REMOTE_CLIENT_CLASS="isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy.Gr00tRemoteClosedloopPolicy"
REMOTE_SERVER_CLASS="isaaclab_arena_gr00t.policy.gr00t_remote_policy.Gr00tRemoteServerSidePolicy"
GENERATED_DATASET="arena_g1_loco_manipulation_dataset_generated"
SMOKE_DATASET="arena_g1_loco_manipulation_dataset_generated_smoke"

usage() {
    cat <<'EOF'
Usage: run_gr00t.sh MODE [arguments]

Checkpoint-first modes:
  download-checkpoint       Download NVIDIA checkpoint revision gn1_6.
  eval                      Integrated, 1-env / 1-episode closed-loop evaluation.
                            Set EVAL_HEADLESS=0 to open the local Isaac Sim GUI.
  eval-trace SESSION        One episode + exact policy inputs/outputs/commands; new output only.
  eval-many [N] [EPISODES]  Integrated evaluation (defaults: 5 envs, 5 episodes).
  eval-stats [N] [EPISODES] Aggregate evaluation without video (defaults: 5 envs, 50 episodes).
  eval-reference [EPISODES] One-env evaluation with a separate 720p third-person MP4 per episode.
  eval-manuscript [EPISODES]
                            Video-matched manuscript evaluation (default: 50 episodes).
  eval-gui [EPISODES]       WebRTC live practice, recording opt-in (default: 1 episode).
  server                    Start the official remote GR00T policy server.
  eval-remote               Evaluate through the remote policy server on port 5555.

Optional post-training modes:
  convert                   Convert data/generated/...generated.hdf5 to LeRobot.
  convert-smoke             Convert the one-trial Mimic smoke dataset to LeRobot.
  convert-file FILE.hdf5     Convert a generated dataset into a fresh LeRobot run.
  smoke-train --i-understand-48gb-may-oom
                            One GPU, one step; observed to OOM on an L40S 48GB.
  one-step --i-understand-h200-cost
                            One step on the full Mimic dataset; intended for one H200 141GB.
  short-train --i-understand-h200-cost
                            Single H200, TRAIN_STEPS (2..2000), TRAIN_MINUTES wall limit.
  train --i-understand-8-gpu-cost
                            Official 8-GPU / 20,000-step training command.
EOF
}

running() {
    [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null || true)" == "true" ]]
}

require_container() {
    running "$1" || { echo "Container '$1' is not running." >&2; exit 1; }
}

require_checkpoint() {
    docker exec "$1" test -d "${CHECKPOINT}" || {
        echo "Checkpoint not found at ${HOST_CHECKPOINT}." >&2
        echo "Run '$0 download-checkpoint' first." >&2
        exit 1
    }
}

integrated_eval() {
    local num_envs="$1"
    local num_episodes="$2"
    local capture_mode="${3:-head}"
    local runner=isaaclab_arena/evaluation/policy_runner.py
    local app_args=()
    [[ "${EVAL_HEADLESS}" == "1" ]] || app_args=(--viz kit)
    local video_args=(--video --video_camera_obs_key robot_head_cam_rgb --video_dir /eval/evaluation/pretrained)
    local docker_env=(-e "GROOT_DEPS_DIR=${GROOT_DEPS_PATH}")
    if [[ "${MODE}" == eval-trace ]]; then
        docker_env+=(
            -e "PYTHONPATH=${TRACE_TOOLS_DIR}:${GROOT_DEPS_PATH}:/workspaces/isaaclab_arena"
            -e "GROOT_TRACE_DIR=${REFERENCE_OUTPUT_DIR}/trace"
            -e "GROOT_TRACE_SEED=${EVAL_SEED}"
        )
    fi
    docker cp "${PROJECT_ROOT}/course_runs.py" "${GROOT_CONTAINER}:/tmp/course_runs.py"
    case "${capture_mode}" in
        none)
            local metrics_dir
            metrics_dir="$(docker exec "${GROOT_CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py new-dir /eval/evaluation/multi_episode)"
            video_args=(
                --metrics_json "${metrics_dir}/metrics.json"
                --metrics_dataset "${metrics_dir}/episodes.hdf5"
            )
            ;;
        third-person)
            local reference_output_dir="${REFERENCE_OUTPUT_DIR:-/eval/evaluation/third_person_reference}"
            if [[ "${MODE}" != eval-trace ]]; then
            reference_output_dir="$(docker exec "${GROOT_CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py new-dir "${reference_output_dir}")"
            fi
            video_args=(
                --video
                --video_each_episode
                --third_person_camera
                --video_camera_obs_key third_person_cam_rgb
                --video_dir "${reference_output_dir}"
                --metrics_json "${reference_output_dir}/metrics.json"
                --metrics_dataset "${reference_output_dir}/episodes.hdf5"
            )
            docker_env+=(-e ARENA_G1_THIRD_PERSON_CAMERA=1)
            ;;
        gui)
            [[ -n "${PUBLIC_IP:-}" ]] || { echo "PUBLIC_IP is required for eval-gui." >&2; exit 2; }
            local gui_output_dir="${GUI_OUTPUT_DIR:-/eval/evaluation/gui_sessions/gui_$(date +%Y%m%d_%H%M%S)}"
            gui_output_dir="$(docker exec "${GROOT_CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py new-dir "${gui_output_dir}")"
            app_args=(--livestream 1 --viz kit --kit_args "--/exts/omni.kit.livestream.app/primaryStream/publicIp=${PUBLIC_IP} --/exts/omni.kit.livestream.app/primaryStream/signalPort=49100 --/exts/omni.kit.livestream.app/primaryStream/streamPort=47998")
            video_args=(
                --third_person_camera
                --video_camera_obs_key third_person_cam_rgb
                --video_dir "${gui_output_dir}"
                --metrics_json "${gui_output_dir}/metrics.json"
                --metrics_dataset "${gui_output_dir}/episodes.hdf5"
                --viewer_eye 0 -5 2.0
                --viewer_lookat 0 -0.7 0.75
            )
            if [[ "${RECORD_VIDEO:-0}" == "1" ]]; then video_args+=(--video); fi
            runner=/tmp/run_policy_live.py
            docker cp "${PROJECT_ROOT}/tools/run_policy_live.py" "${GROOT_CONTAINER}:${runner}"
            docker_env+=(-e ARENA_G1_THIRD_PERSON_CAMERA=1 -e "PUBLIC_IP=${PUBLIC_IP}")
            ;;
        head)
            local head_output_dir
            head_output_dir="$(docker exec "${GROOT_CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py new-dir /eval/evaluation/pretrained)"
            video_args=(--video --video_camera_obs_key robot_head_cam_rgb --video_dir "$head_output_dir")
            ;;
        *) echo "Unknown capture mode: ${capture_mode}" >&2; exit 2 ;;
    esac
    require_container "${GROOT_CONTAINER}"
    require_checkpoint "${GROOT_CONTAINER}"
    local selected_config="/tmp/student_groot_${EVAL_SEED}_$$.yaml"
    docker exec -i -w /workspaces/isaaclab_arena "${GROOT_CONTAINER}" /isaac-sim/python.sh - "${POLICY_CONFIG}" "${selected_config}" "${CHECKPOINT}" <<'CONFIG_PY'
import sys,yaml
from pathlib import Path
cfg=yaml.safe_load(Path(sys.argv[1]).read_text());cfg['model_path']=sys.argv[3]
Path(sys.argv[2]).write_text(yaml.safe_dump(cfg))
CONFIG_PY
    docker exec "${DOCKER_EXEC_FLAGS[@]}" \
        "${docker_env[@]}" \
        -w /workspaces/isaaclab_arena "${GROOT_CONTAINER}" \
        /isaac-sim/python.sh "${runner}" \
        "${app_args[@]}" \
        --policy_type "${POLICY_CLASS}" \
        --policy_config_yaml_path "${selected_config}" \
        --seed "${EVAL_SEED}" \
        --num_episodes "${num_episodes}" \
        --num_envs "${num_envs}" \
        --enable_cameras \
        --device cpu \
        --policy_device cuda \
        "${video_args[@]}" \
        galileo_g1_locomanip_pick_and_place \
        --object brown_box \
        --embodiment g1_wbc_joint
}

convert_dataset() {
    local dataset_stem="$1"
    local hdf5_name="${dataset_stem}.hdf5"
    require_container "${GROOT_CONTAINER}"
    docker exec "${GROOT_CONTAINER}" test -d \
        /datasets/generated || {
        echo "Generated data directory is not mounted in the container." >&2
        exit 1
    }
    docker cp "${PROJECT_ROOT}/course_runs.py" "${GROOT_CONTAINER}:/tmp/course_runs.py"
    local source_path conversion_dir conversion_stem
    source_path="$(docker exec "${GROOT_CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py latest "/datasets/generated/${hdf5_name}")"
    docker exec "${GROOT_CONTAINER}" test -f "$source_path" || { echo "Missing dataset: $source_path" >&2; exit 1; }
    conversion_dir="$(docker exec "${GROOT_CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py new-dir "/datasets/converted/${dataset_stem}" --reserve-only)"
    conversion_stem="${conversion_dir##*/}"
    docker exec "${GROOT_CONTAINER}" ln -s "$source_path" "/datasets/converted/${conversion_stem}.hdf5"
    hdf5_name="${conversion_stem}.hdf5"
    docker exec "${DOCKER_EXEC_FLAGS[@]}" \
        -e "GROOT_DEPS_DIR=${GROOT_DEPS_PATH}" \
        -e "ARENA_HDF5_NAME=${hdf5_name}" \
        -w /workspaces/isaaclab_arena "${GROOT_CONTAINER}" bash -lc '
        sed \
            -e "/^data_root:/c\data_root: \"/datasets/converted\"" \
            -e "/^hdf5_name:/c\hdf5_name: \"${ARENA_HDF5_NAME}\"" \
            isaaclab_arena_gr00t/lerobot/config/g1_locomanip_config.yaml \
            > /tmp/g1_locomanip_config.yaml
        set -e
        /isaac-sim/python.sh isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py \
            --yaml_file /tmp/g1_locomanip_config.yaml
        # The upstream info template retains a 100-episode train split for smoke data.
        /isaac-sim/python.sh - "/datasets/converted/${ARENA_HDF5_NAME%.hdf5}/lerobot/meta" <<"PY_METADATA"
import json
import sys
from pathlib import Path
meta = Path(sys.argv[1])
path = meta / "info.json"
info = json.loads(path.read_text())
episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines() if line.strip()]
if len(episodes) != info["total_episodes"] or sum(row["length"] for row in episodes) != info["total_frames"]:
    raise ValueError("Converted episode metadata disagrees with info.json; inspect output before training")
info["splits"] = {"train": f"0:{len(episodes)}"}
path.write_text(json.dumps(info, indent=2) + "\n")
print("Converted metadata:", len(episodes), "episodes,", info["total_frames"], "frames, train=" + info["splits"]["train"])
PY_METADATA
    '
}

train_command() {
    local dataset_stem="$1"
    local max_steps="$2"
    local num_gpus="$3"
    local batch_size="$4"
    local workers="$5"
    local output_dir="$6"
    local save_steps="$7"
    local save_total_limit="$8"
    local base_model_path="$9"
    local dataset_path="/datasets/converted/${dataset_stem}/lerobot"
    docker cp "${PROJECT_ROOT}/course_runs.py" "${GROOT_CONTAINER}:/tmp/course_runs.py"
    dataset_path="$(docker exec "${GROOT_CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py latest "$dataset_path")"
    output_dir="$(docker exec "${GROOT_CONTAINER}" /isaac-sim/python.sh /tmp/course_runs.py new-dir "$output_dir" --reserve-only)"
    require_container "${GROOT_CONTAINER}"
    docker exec "${GROOT_CONTAINER}" test -d "${dataset_path}" || {
        echo "Converted LeRobot dataset is missing: ${dataset_path}" >&2
        echo "Run '$0 convert-smoke' for smoke training or '$0 convert' for full training." >&2
        exit 1
    }
    local entrypoint=submodules/Isaac-GR00T/gr00t/experiment/launch_finetune.py
    if [[ "${MODE}" == "short-train" ]]; then
        entrypoint=/tmp/lecture_groot_short_train.py
        docker cp "${PROJECT_ROOT}/tools/launch_groot_short_train.py" "${GROOT_CONTAINER}:${entrypoint}"
    fi
    docker exec "${DOCKER_EXEC_FLAGS[@]}" \
        -e "TRAIN_MINUTES=${TRAIN_MINUTES:-480}" \
        -e "GROOT_DEPS_DIR=${GROOT_DEPS_PATH}" \
        -e "GROOT_EXTRA_PYTHONPATH=${GROOT_EXTRA_PYTHONPATH}" \
        -w /workspaces/isaaclab_arena "${GROOT_CONTAINER}" bash -lc \
        'export PYTHONPATH="${GROOT_EXTRA_PYTHONPATH:+${GROOT_EXTRA_PYTHONPATH}:}${GROOT_DEPS_DIR}:${PYTHONPATH:-}"; exec timeout --signal=TERM --kill-after=60s "${TRAIN_MINUTES:-480}m" /isaac-sim/python.sh -m torch.distributed.run "$@"' \
        bash \
        --nproc_per_node="${num_gpus}" \
        --standalone \
        "${entrypoint}" \
        --dataset_path="${dataset_path}" \
        --output_dir="${output_dir}" \
        --modality_config_path=isaaclab_arena_gr00t/embodiments/g1/g1_sim_wbc_data_config.py \
        --global_batch_size="${batch_size}" \
        --max_steps="${max_steps}" \
        --num_gpus="${num_gpus}" \
        --save_steps="${save_steps}" \
        --save_total_limit="${save_total_limit}" \
        --base_model_path="${base_model_path}" \
        --no_tune_llm \
        --tune_visual \
        --tune_projector \
        --tune_diffusion_model \
        --dataloader_num_workers="${workers}" \
        --color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
        --embodiment_tag=NEW_EMBODIMENT
}

[[ "${MODE}" != "help" && "${MODE}" != "-h" && "${MODE}" != "--help" ]] || { usage; exit 0; }

case "${MODE}" in
    download-checkpoint)
        require_container "${GROOT_CONTAINER}"
        docker exec "${DOCKER_EXEC_FLAGS[@]}" "${GROOT_CONTAINER}" /isaac-sim/python.sh -c '
import sys
from huggingface_hub import snapshot_download
snapshot_download("nvidia/GN1x-Tuned-Arena-G1-Loco-Manipulation", revision="gn1_6",
                  local_dir=sys.argv[1], ignore_patterns=["optimizer.pt", "global_step*/*", "scheduler.pt", "rng_state*.pth"])
' "${CHECKPOINT}"
        ;;
    eval) integrated_eval 1 1 head ;;
    eval-trace)
        session="${2:-}"
        [[ "$session" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$ ]] || {
            echo 'Provide a fresh SESSION using letters, numbers, underscore or dash.' >&2; exit 2;
        }
        require_container "${GROOT_CONTAINER}"
        require_checkpoint "${GROOT_CONTAINER}"
        mkdir -p "${PROJECT_ROOT}/outputs/evaluation/policy_trace"
        trace_path="$(python3 "${PROJECT_ROOT}/course_runs.py" new-dir "${PROJECT_ROOT}/outputs/evaluation/policy_trace/${session}")"
        session="${trace_path##*/}"
        echo "TRACE_SESSION=$session"
        REFERENCE_OUTPUT_DIR="/eval/evaluation/policy_trace/${session}"
        TRACE_TOOLS_DIR="/tmp/lecture_trace_${session}"
        docker exec "${GROOT_CONTAINER}" mkdir "${TRACE_TOOLS_DIR}"
        docker cp "${PROJECT_ROOT}/tools/gr00t_trace_io.py" "${GROOT_CONTAINER}:${TRACE_TOOLS_DIR}/"
        docker cp "${PROJECT_ROOT}/tools/traced_gr00t_policy.py" "${GROOT_CONTAINER}:${TRACE_TOOLS_DIR}/"
        POLICY_CLASS="traced_gr00t_policy.TracedGr00tPolicy"
        integrated_eval 1 1 third-person
        ;;
    eval-many)
        num_envs="${2:-5}"
        episodes="${3:-5}"
        [[ "${num_envs}" =~ ^[1-9][0-9]*$ && "${episodes}" =~ ^[1-9][0-9]*$ ]] || {
            echo "N and EPISODES must be positive integers." >&2; exit 2;
        }
        integrated_eval "${num_envs}" "${episodes}" head
        ;;
    eval-stats)
        num_envs="${2:-5}"
        episodes="${3:-50}"
        [[ "${num_envs}" =~ ^[1-9][0-9]*$ && "${episodes}" =~ ^[1-9][0-9]*$ ]] || {
            echo "N and EPISODES must be positive integers." >&2; exit 2;
        }
        integrated_eval "${num_envs}" "${episodes}" none
        ;;
    eval-reference)
        episodes="${2:-20}"
        [[ "${episodes}" =~ ^[1-9][0-9]*$ ]] || { echo "EPISODES must be a positive integer." >&2; exit 2; }
        integrated_eval 1 "${episodes}" third-person
        ;;
    eval-manuscript)
        episodes="${2:-50}"
        [[ "${episodes}" =~ ^[1-9][0-9]*$ ]] || { echo "EPISODES must be a positive integer." >&2; exit 2; }
        REFERENCE_OUTPUT_DIR="${REFERENCE_OUTPUT_DIR:-/eval/evaluation/manuscript_50_video}" \
            integrated_eval 1 "${episodes}" third-person
        ;;
    eval-gui)
        episodes="${2:-1}"
        [[ "${episodes}" =~ ^[1-9][0-9]*$ ]] || { echo "EPISODES must be a positive integer." >&2; exit 2; }
        integrated_eval 1 "${episodes}" gui
        ;;
    server)
        [[ -d "${HOST_CHECKPOINT}" ]] || {
            echo "Checkpoint not found at ${HOST_CHECKPOINT}." >&2
            exit 1
        }
        [[ -x "${ARENA_ROOT}/docker/run_gr00t_server.sh" ]] || {
            echo "Arena dependency is missing; run scripts/setup_arena.sh." >&2; exit 1;
        }
        cd "${ARENA_ROOT}"
        MODELS_DIR="${PROJECT_ROOT}/models" \
            ./docker/run_gr00t_server.sh \
            --host 0.0.0.0 \
            --port 5555 \
            --policy_type "${REMOTE_SERVER_CLASS}" \
            --policy_config_yaml_path "${POLICY_CONFIG}"
        ;;
    eval-remote)
        app_args=()
        [[ "${EVAL_HEADLESS}" == "1" ]] || app_args=(--viz kit)
        require_container "${BASE_CONTAINER}"
        docker exec "${DOCKER_EXEC_FLAGS[@]}" -w /workspaces/isaaclab_arena "${BASE_CONTAINER}" \
            /isaac-sim/python.sh isaaclab_arena/evaluation/policy_runner.py \
            "${app_args[@]}" \
            --policy_type "${REMOTE_CLIENT_CLASS}" \
            --policy_config_yaml_path "${POLICY_CONFIG}" \
            --remote_host 127.0.0.1 \
            --remote_port 5555 \
            --num_episodes 1 \
            --num_envs 1 \
            --enable_cameras \
            --device cpu \
            --policy_device cpu \
            --video \
            --video_dir /eval/evaluation/pretrained_remote \
            galileo_g1_locomanip_pick_and_place \
            --object brown_box \
            --embodiment g1_wbc_joint
        ;;
    convert) convert_dataset "${GENERATED_DATASET}" ;;
    convert-file)
        name="${2:?Provide the generated .hdf5 filename}"
        [[ "$name" =~ ^[A-Za-z0-9_-]+\.hdf5$ ]] || exit 2
        convert_dataset "${name%.hdf5}"
        ;;
    convert-smoke) convert_dataset "${SMOKE_DATASET}" ;;
    smoke-train)
        [[ "${2:-}" == "--i-understand-48gb-may-oom" ]] || {
            echo "This smoke test reached the optimizer but exhausted one L40S 48GB." >&2
            echo "It is retained only for reproducibility and is not required for the course." >&2
            echo "Re-run with: $0 smoke-train --i-understand-48gb-may-oom" >&2
            exit 2
        }
        require_checkpoint "${GROOT_CONTAINER}"
        train_command "${SMOKE_DATASET}" 1 1 1 0 \
            /workspaces/isaaclab_arena/outputs/post_training_smoke 1 2 "${CHECKPOINT}"
        ;;
    one-step)
        [[ "${2:-}" == "--i-understand-h200-cost" ]] || {
            echo "This command is intended for a single H200 141GB instance." >&2
            echo "Re-run with: $0 one-step --i-understand-h200-cost" >&2
            exit 2
        }
        require_checkpoint "${GROOT_CONTAINER}"
        train_command "${GENERATED_DATASET}" 1 1 1 0 \
            /workspaces/isaaclab_arena/outputs/post_training_one_step 1 2 "${CHECKPOINT}"
        ;;
    short-train)
        [[ "${2:-}" == --i-understand-h200-cost ]] || exit 2
        [[ "${TRAIN_STEPS:-20}" =~ ^[0-9]+$ && "${TRAIN_MINUTES:-15}" =~ ^[0-9]+$ ]] || exit 2
        (( ${TRAIN_STEPS:-20} >= 2 && ${TRAIN_STEPS:-20} <= 2000 && ${TRAIN_MINUTES:-15} >= 1 && ${TRAIN_MINUTES:-15} <= 120 )) || exit 2
        export TRAIN_MINUTES="${TRAIN_MINUTES:-15}"
        require_checkpoint "${GROOT_CONTAINER}"
        train_command "${TRAIN_DATASET:-${SMOKE_DATASET}}" "${TRAIN_STEPS:-20}" 1 1 0 \
            "/models/student_training/$(date +%Y%m%d_%H%M%S)" "${TRAIN_STEPS:-20}" 2 "${CHECKPOINT}"
        ;;
    train)
        [[ "${2:-}" == "--i-understand-8-gpu-cost" ]] || {
            echo "Full training requires 8 GPUs with >=48 GB VRAM each and 4-8 hours." >&2
            echo "Re-run with: $0 train --i-understand-8-gpu-cost" >&2
            exit 2
        }
        train_command "${GENERATED_DATASET}" 20000 8 96 16 \
            /models/post_training 5000 5 nvidia/GR00T-N1.6-3B
        ;;
    *) echo "Unknown mode: ${MODE}" >&2; usage >&2; exit 2 ;;
esac
