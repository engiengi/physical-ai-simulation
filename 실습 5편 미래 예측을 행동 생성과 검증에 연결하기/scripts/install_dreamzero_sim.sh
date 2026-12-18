#!/usr/bin/env bash
# Dedicated x86_64 simulator environment; never installs a driver or rents a GPU.
set -euo pipefail
WAM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" != "--execute" ]]; then
  echo 'Plan: project-local uv + pinned sim-evals source + Isaac Sim 5.1.0 / Torch 2.7.0 cu126.'
  echo 'Requires Linux x86_64/glibc>=2.35, NVIDIA driver, ffmpeg and disk space.'
  echo 'Stop simulator processes before re-running. Pass --execute to install.'
  exit 0
fi
cd "$WAM_ROOT"
[[ "$(uname -m)" == "x86_64" ]] || { echo 'This Isaac Sim wheel route is x86_64 only.'; exit 1; }
[[ -f external/sim_evals/uv.lock ]] || { echo 'Prepare the pinned sim-evals source first.'; exit 1; }
if [[ ! -x .venv_setup/bin/python ]]; then
  python3 -m venv .venv_setup
fi
.venv_setup/bin/python -m pip install uv==0.12.11
export UV_CACHE_DIR="$WAM_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$WAM_ROOT/.cache/uv-python"
if [[ ! -x external/sim_evals/.venv/bin/python ]]; then
  .venv_setup/bin/uv venv --python 3.11.16 external/sim_evals/.venv
fi
.venv_setup/bin/uv pip install --python external/sim_evals/.venv/bin/python \
  --build-constraint scripts/constraints_dreamzero_sim_build.txt flatdict==4.0.1
.venv_setup/bin/uv sync --project external/sim_evals --frozen --python 3.11.16
.venv_setup/bin/uv pip install --python external/sim_evals/.venv/bin/python \
  "isaacsim[all,extscache]==5.1.0" \
  --extra-index-url https://pypi.nvidia.com
.venv_setup/bin/uv pip install --python external/sim_evals/.venv/bin/python \
  pillow==11.3.0 websockets==12.0 warp-lang==1.8.1
WAM_WS_PATCH="$WAM_ROOT/scripts/dreamzero_websocket_compat.patch"
if ! git -C external/dreamzero apply --reverse --check "$WAM_WS_PATCH" 2>/dev/null; then
  git -C external/dreamzero apply --check "$WAM_WS_PATCH"
  git -C external/dreamzero apply "$WAM_WS_PATCH"
fi
# Isaac Sim 5.1 pins these versions. The older editable Isaac Lab and sim-evals
# metadata disagree; the camera smoke and WebSocket client are checked separately.
external/sim_evals/.venv/bin/python -c 'import torch, warp, websockets.sync.client; from importlib.metadata import version; assert version("isaacsim")=="5.1.0.0"; assert version("pillow")=="11.3.0"; print(torch.__version__, warp.__version__)'
echo 'Installation finished. Run the separate camera/physics smoke before renting GPUs.'
