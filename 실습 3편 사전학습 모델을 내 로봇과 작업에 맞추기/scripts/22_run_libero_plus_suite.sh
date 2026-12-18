#!/usr/bin/env bash
# Run from an installed project; use tmux on an unattended GPU machine.
set -euo pipefail
unset PYTHONPATH PYTHONHOME
PI05_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PI05_ROOT"
source environment/activate.sh
export PYTHONPATH="$PI05_ROOT/external/LIBERO-plus"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
CHECKPOINT_DIR="${1:?Usage: bash scripts/22_run_libero_plus_suite.sh /absolute/checkpoint/path [output/directory]}"
# A new device/runtime needs a separate output directory. The manifest remains
# identical so the selected cases stay fixed; runtime.json prevents mixing runs.
OUTPUT_DIR="${2:-outputs/libero_plus_object_20261015}"
python scripts/21_eval_libero_plus.py manifest --output "$OUTPUT_DIR"
OUTPUT_DIR="$(python course_runs.py latest "$OUTPUT_DIR")"
python - "$OUTPUT_DIR/manifest.json" <<'PLAN'
import json,math,sys
m=json.load(open(sys.argv[1]));c=m['config'];n=len(m['cases']);lengths=c['n_action_steps']
print({'cases':n,'action_lengths':lengths,'planned_episodes':n*len(lengths),
       'maximum_requests_without_early_success':sum(n*math.ceil(c['episode_length']/a) for a in lengths)})
PLAN
[[ "${PI05_MAX_MINUTES:-120}" =~ ^[1-9][0-9]*$ ]] || { echo 'PI05_MAX_MINUTES must be a positive integer'; exit 2; }
timeout --signal=TERM --kill-after=60s "${PI05_MAX_MINUTES:-120}m" python scripts/21_eval_libero_plus.py preflight --output "$OUTPUT_DIR"
timeout --signal=TERM --kill-after=60s "${PI05_MAX_MINUTES:-120}m" python scripts/21_eval_libero_plus.py run --output "$OUTPUT_DIR" --checkpoint "$CHECKPOINT_DIR"
python scripts/21_eval_libero_plus.py report --output "$OUTPUT_DIR"
if [[ "${PHYSICAL_AI_RECORD_VIDEO:-0}" == 1 ]]; then
    python scripts/23_export_libero_plus_lecture.py "$OUTPUT_DIR"
fi
