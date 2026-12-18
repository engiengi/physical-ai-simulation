#!/usr/bin/env bash
# Arena release/0.2.1: local desktop and Brev share the same recorder.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER="${ARENA_CONTAINER:-isaaclab_arena-latest}"
MODE="${1:-help}"
HOST="${TELEOP_HOST:-local}"
SESSION="${TELEOP_SESSION:-}"
NUM_DEMOS="${NUM_DEMOS:-1}"
RGB="${TELEOP_RGB:-0}"
TASK=galileo_g1_locomanip_pick_and_place
WORK=/workspaces/isaaclab_arena
SCRIPTS=isaaclab_arena/scripts/imitation_learning
PY=/isaac-sim/python.sh
FLAGS=(-i -e PYTHONUNBUFFERED=1)
[[ -t 0 && -t 1 ]] && FLAGS=(-it -e PYTHONUNBUFFERED=1)

usage() {
    cat <<'EOF'
Usage: teleop.sh MODE
  doctor        Read-only host/container readiness check; no installation.
  prepare       Pin IsaacTeleop 1.1.8 in the running Base container.
  cloudxr       Start runtime; accept its EULA yourself; keep terminal open.
  test          Quest controller test without dataset recording.
  record        Record successful demonstrations; never overwrite a session.
  inspect       Validate HDF5, write JSON report, fail on invalid data.
  replay        Replay selected session (stop CloudXR before Brev replay).
  annotate      Interactive Mimic annotation for selected session.
  export-video  Export recorded RGB (requires TELEOP_RGB=1 during recording).

Environment:
  TELEOP_HOST=local|brev (default local; brev uses headless XR)
  TELEOP_SESSION=my_session (required for dataset modes; letters/digits/_/-)
  NUM_DEMOS=1 TELEOP_RGB=0|1
  PUBLIC_IP=server_public_ipv4 (Brev replay/annotation desktop streaming only)
  ARENA_CONTAINER=isaaclab_arena-latest
Read 실행방법.md section 5 before starting. No physical robot is controlled.
EOF
}
case "$MODE" in
    help|-h|--help) usage; exit 0 ;;
    doctor|prepare|cloudxr|test|record|inspect|replay|annotate|export-video) ;;
    *) usage >&2; exit 2 ;;
esac
[[ "$HOST" == local || "$HOST" == brev ]] || { echo 'TELEOP_HOST must be local or brev' >&2; exit 2; }
[[ "$NUM_DEMOS" =~ ^[1-9][0-9]*$ && "$RGB" =~ ^[01]$ ]] || { echo 'Invalid NUM_DEMOS or TELEOP_RGB' >&2; exit 2; }
if [[ "$MODE" == doctor ]]; then
    exec python3 "$ROOT/tools/quest_preflight.py" --host "$HOST" --container "$CONTAINER"
fi
case "$MODE" in
    record|inspect|replay|annotate|export-video)
        [[ "$SESSION" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || {
            echo 'Set TELEOP_SESSION (1–80 letters/digits/_/-, starting with letter/digit).' >&2; exit 2;
        }
        DATASET="/datasets/recorded/quest3s_${SESSION}.hdf5"
        REPORT_DIR="$ROOT/outputs/teleop/$SESSION"
        mkdir -p "$REPORT_DIR"
        ;;
esac
[[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null || true)" == true ]] || {
    echo "Container '$CONTAINER' is not running. See 실행방법.md 3.3." >&2; exit 1;
}
docker cp "$ROOT/course_runs.py" "$CONTAINER:/tmp/course_runs.py"
if [[ -n "${DATASET:-}" && "$MODE" != record ]]; then
    DATASET="$(docker exec "$CONTAINER" "$PY" /tmp/course_runs.py latest "$DATASET")"
fi
run() { docker exec "${FLAGS[@]}" -w "$WORK" "$CONTAINER" "$@"; }
require_file() { docker exec "$CONTAINER" test -f "$1" || { echo "Missing file: $1" >&2; exit 1; }; }
require_new() {
    if docker exec "$CONTAINER" test -e "$1" || docker exec "$CONTAINER" test -L "$1"; then
        echo "Refusing to overwrite: $1. Choose a NEW TELEOP_SESSION." >&2; exit 1
    fi
}
check_version() {
    run "$PY" -c 'from importlib.metadata import version; v=version("isaacteleop"); print("IsaacTeleop",v); assert v=="1.1.8", "Run teleop.sh prepare in this Base container"'
}
xr_run() {
    run bash -lc '
        env_file=/cloudxr/run/cloudxr.env
        [[ -f "$env_file" ]] || env_file="$HOME/.cloudxr/run/cloudxr.env"
        [[ -f "$env_file" ]] || { echo "Start teleop.sh cloudxr first" >&2; exit 1; }
        source "$env_file"
        exec "$@"
    ' bash "$@"
}
# The pinned launcher selects openxr.headless.kit and auto-starts XR on Brev.
# Desktop WebRTC and CloudXR must not compete for the same streaming ports.
XR_ARGS=(--viz kit --device cpu)
[[ "$HOST" == brev ]] && XR_ARGS=(--headless --device cpu)
desktop_args() {
    DESKTOP_ARGS=(--viz kit --device cpu)
    if [[ "$HOST" == brev ]]; then
        python3 -c 'import ipaddress,sys; ipaddress.IPv4Address(sys.argv[1])' "${PUBLIC_IP:-}" || {
            echo 'Set PUBLIC_IP to the current Brev public IPv4.' >&2; exit 2;
        }
        if ss -H -ltn 2>/dev/null | grep -q ':49100 '; then
            echo 'Port 49100 is in use. Stop CloudXR/other streaming apps before desktop replay.' >&2; exit 1
        fi
        DESKTOP_ARGS+=(--livestream 1 --kit_args "--/exts/omni.kit.livestream.app/primaryStream/publicIp=${PUBLIC_IP} --/exts/omni.kit.livestream.app/primaryStream/signalPort=49100 --/exts/omni.kit.livestream.app/primaryStream/streamPort=47998")
    elif [[ -z "${DISPLAY:-}" ]]; then
        echo 'Local desktop requires DISPLAY. Run from the GPU PC desktop terminal.' >&2; exit 1
    fi
}
case "$MODE" in
    prepare)
        [[ "$(uname -m)" == x86_64 ]] || { echo 'Kit XR requires x86_64; Spark is not supported.' >&2; exit 1; }
        run "$PY" -m pip install 'isaacteleop[retargeters,ui,cloudxr]==1.1.8' --extra-index-url https://pypi.nvidia.com
        check_version
        ;;
    cloudxr)
        check_version
        mkdir -p "$ROOT/outputs/teleop/connection_checks"
        # Brev maps a fixed UDP port; the browser uses an explicit mediaAddress.
        # ICE negotiation conflicts with this direct-media route (CloudXR API).
        CLOUDXR_ENV=(env)
        if [[ "$HOST" == brev ]]; then
            CLOUDXR_ENV+=(NV_CXR_STREAMSDK_ENABLE_ICE=false NV_CXR_MEDIA_PORT=47998)
            echo 'CloudXR Brev network: ICE=false, internal UDP media port=47998; use mapped public Media Address/Port in Quest.'
        fi
        run "${CLOUDXR_ENV[@]}" "$PY" -m isaacteleop.cloudxr --cloudxr-install-dir=/cloudxr \
            2>&1 | tee "$ROOT/outputs/teleop/connection_checks/${HOST}_cloudxr_$(date +%Y%m%d_%H%M%S).log"
        ;;
    test|record)
        check_version
        if [[ "$HOST" == local && -z "${DISPLAY:-}" ]]; then
            echo 'Run from the local GPU desktop terminal (DISPLAY required).' >&2; exit 1
        fi
        if [[ "$MODE" == test ]]; then
            mkdir -p "$ROOT/outputs/teleop/connection_checks"
            xr_run "$PY" "$SCRIPTS/teleop.py" "${XR_ARGS[@]}" "$TASK" --teleop_device openxr \
                2>&1 | tee "$ROOT/outputs/teleop/connection_checks/${HOST}_test_$(date +%Y%m%d_%H%M%S).log"
        else
            DATASET="$(docker exec "$CONTAINER" "$PY" /tmp/course_runs.py new-file "$DATASET" --reserve-only)"
            RECORD_DIR="$(python3 "$ROOT/course_runs.py" new-dir "$REPORT_DIR/recording")"
            docker exec "$CONTAINER" mkdir -p /datasets/recorded
            python3 "$ROOT/tools/quest_preflight.py" --host "$HOST" --container "$CONTAINER" \
                > "$RECORD_DIR/preflight.json" || {
                    echo "Preflight failed; inspect $RECORD_DIR/preflight.json" >&2; exit 1;
                }
            RECORD_ARGS=(--dataset_file "$DATASET" --num_demos "$NUM_DEMOS" --num_success_steps 2)
            [[ "$RGB" == 1 ]] && RECORD_ARGS+=(--enable_cameras)
            printf 'host=%s\nsession=%s\nrequested_demos=%s\nrgb=%s\ndataset=%s\nutc=%s\n' \
                "$HOST" "$SESSION" "$NUM_DEMOS" "$RGB" "$DATASET" "$(date -u +%FT%TZ)" > "$RECORD_DIR/settings.txt"
            set +e
            xr_run "$PY" "$SCRIPTS/record_demos.py" "${XR_ARGS[@]}" "${RECORD_ARGS[@]}" \
                "$TASK" --teleop_device openxr 2>&1 | tee "$RECORD_DIR/record.log"
            status="${PIPESTATUS[0]}"
            set -e
            printf '%s\n' "$status" > "$RECORD_DIR/exit_code.txt"
            [[ "$status" == 0 ]] || exit "$status"
            "$0" inspect
        fi
        ;;
    inspect)
        require_file "$DATASET"
        docker exec -i "$CONTAINER" "$PY" - "$DATASET" --expected "$NUM_DEMOS" --rgb "$RGB" \
            < "$ROOT/tools/quest_dataset.py" | tee "$(python3 "$ROOT/course_runs.py" new-file "$REPORT_DIR/dataset.json")"
        ;;
    replay)
        require_file "$DATASET"
        desktop_args
        run "$PY" "$SCRIPTS/replay_demos.py" "${DESKTOP_ARGS[@]}" --dataset_file "$DATASET" "$TASK" \
            2>&1 | tee "$(python3 "$ROOT/course_runs.py" new-file "$REPORT_DIR/replay.log")"
        ;;
    annotate)
        require_file "$DATASET"
        ANNOTATED_OUTPUT="$(docker exec "$CONTAINER" "$PY" /tmp/course_runs.py new-file "${DATASET%.hdf5}_annotated.hdf5" --reserve-only)"
        desktop_args
        run "$PY" "$SCRIPTS/annotate_demos.py" "${DESKTOP_ARGS[@]}" --input_file "$DATASET" \
            --output_file "$ANNOTATED_OUTPUT" --mimic "$TASK" \
            2>&1 | tee "$(python3 "$ROOT/course_runs.py" new-file "$REPORT_DIR/annotate.log")"
        ;;
    export-video)
        require_file "$DATASET"
        VIDEO_OUTPUT="$(docker exec "$CONTAINER" "$PY" /tmp/course_runs.py new-dir "/eval/teleop/$SESSION/videos")"
        TELEOP_RGB=1 "$0" inspect
        docker cp "$ROOT/tools/export_hdf5_reference_videos.py" "$CONTAINER:/tmp/quest_export_videos.py"
        run "$PY" /tmp/quest_export_videos.py "$DATASET" --output-dir "$VIDEO_OUTPUT" --count "$NUM_DEMOS"
        ;;
esac
