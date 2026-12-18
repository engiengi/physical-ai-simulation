#!/usr/bin/env bash
# One checkpoint at a time, model + simulator on the same learner GPU.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export WAM_ROOT="$PWD"
: "${WAM_RUN:?Set a new WAM_RUN first}"
WAM_MODE="${1:?isolated|action_sees_video|video_sees_action|mutual}"
WAM_EPISODES="${2:-1}"
WAM_LIVE_ARGS=()
if [[ "${WAM_LIVE:-1}" == 1 ]]; then WAM_LIVE_ARGS+=(--live); fi
if [[ "${WAM_RECORD_VIDEO:-0}" == 1 ]]; then WAM_LIVE_ARGS+=(--record-video --record-inputs); fi
[[ "$WAM_EPISODES" =~ ^[1-9][0-9]*$ ]] || exit 2
case "$WAM_MODE" in
  isolated) WAM_CKPT=robotwin_dual_system_joint_self_attention_isolated ;;
  action_sees_video) WAM_CKPT=robotwin_dual_system_joint_self_attention ;;
  video_sees_action) WAM_CKPT=robotwin_dual_system_joint_self_attention_video_sees_action ;;
  mutual) WAM_CKPT=robotwin_dual_system_joint_self_attention_mutual ;;
  *) echo 'Unknown attention mode'; exit 2 ;;
esac
WAM_OUT="$WAM_ROOT/outputs/runs/$WAM_RUN"
mkdir -p "$WAM_OUT/runtime"
while :; do
  WAM_RESULT="$(.venv_lab/bin/python course_runs.py new-dir "$WAM_OUT/O4_attention/$WAM_MODE" --reserve-only)"
  WAM_RUN_NAME="$(basename "$WAM_RESULT")"
  WAM_SERVER_OUT="$WAM_OUT/server_O4/$WAM_RUN_NAME"
  WAM_SERVER_LOG="$WAM_OUT/runtime/server_$WAM_RUN_NAME.log"
  WAM_EVAL_LOG="$WAM_OUT/runtime/eval_$WAM_RUN_NAME.log"
  [[ ! -e "$WAM_SERVER_OUT" && ! -e "$WAM_SERVER_LOG" && ! -e "$WAM_EVAL_LOG" ]] && break
done
export ROBOTWIN_PATH="$WAM_ROOT/external/robotwin_eval"
export ROBOTWIN_PYTHON="$WAM_ROOT/.venv_robotwin/bin/python"
export ROBOTWIN_DENOISER=none ROBOTWIN_CAMERA_SHADER=default
WAM_PYTHON="$WAM_ROOT/.conda/envs/wam_openwam_lecture05/bin/python"
# Refuse to share a port with another experiment's model server.
.venv_lab/bin/python -c 'import socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",8848)); s.close()'
setsid "$WAM_PYTHON" src/wam/workflows/serve.py openwam \
  --checkpoint "checkpoints/$WAM_CKPT" \
  --config "$WAM_ROOT/configs/models/openwam_inference.yaml" \
  --artifacts "$WAM_SERVER_OUT" --video-fps 8 --execute \
  > "$WAM_SERVER_LOG" 2>&1 &
WAM_SERVER_PID=$!
stop_server() {
  if kill -0 "$WAM_SERVER_PID" 2>/dev/null; then
    kill -TERM -- "-$WAM_SERVER_PID" 2>/dev/null || true
  fi
  wait "$WAM_SERVER_PID" 2>/dev/null || true
}
trap stop_server EXIT
.venv_lab/bin/python src/wam/evaluation/eval_openwam_robotwin.py \
  --checkpoint "checkpoints/$WAM_CKPT" --attention-mode "$WAM_MODE" \
  --tasks adjust_bottle --task-config demo_clean --episodes "$WAM_EPISODES" --seed 0 \
  --host 127.0.0.1 --port 8848 --server-wait 900 "${WAM_LIVE_ARGS[@]}" \
  --fixed-instructions configs/attention/fixed_instructions.json \
  --output "$WAM_RESULT" --reserved-output --execute 2>&1 | tee "$WAM_EVAL_LOG"
stop_server
trap - EXIT
if [[ "${WAM_RECORD_VIDEO:-0}" == 1 ]]; then
.venv_lab/bin/python src/wam/reporting/build_robotwin_materials.py \
  --folder "$WAM_RESULT" --server-artifacts "$WAM_SERVER_OUT"
fi
printf '%s\n' "$WAM_RESULT/robotwin_summary.json"
