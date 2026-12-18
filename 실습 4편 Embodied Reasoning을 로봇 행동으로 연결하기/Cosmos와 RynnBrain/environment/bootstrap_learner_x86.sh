#!/usr/bin/env bash
# New dedicated learner checkout only. Does not rent GPUs or change drivers.
set -euo pipefail
ER_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ER_PROJECT"
ER_STAGE="${1:-help}"
case "$ER_STAGE" in
  system|common|cosmos|rynnbrain) ;;
  *) echo 'Usage: bash environment/bootstrap_learner_x86.sh system|common|cosmos|rynnbrain'; exit 0 ;;
esac
[[ "$(uname -m)" == x86_64 ]] || { echo 'This profile requires x86_64 Linux.' >&2; exit 1; }
. /etc/os-release
[[ "$ID" == ubuntu && ( "$VERSION_ID" == 22.04 || "$VERSION_ID" == 24.04 ) ]] || {
  echo 'This profile targets Ubuntu 22.04/24.04, not the host OS of your SSH client.' >&2; exit 1;
}
export UV_CACHE_DIR="$ER_PROJECT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$ER_PROJECT/.cache/python"
export UV_PYTHON_BIN_DIR="$ER_PROJECT/.cache/bin"
ER_UV="$ER_PROJECT/.venv_bootstrap/bin/uv"
ER_PYTHON_VERSION=3.12.11
case "$ER_STAGE" in
  system)
    sudo apt-get update
    sudo apt-get install -y ca-certificates git git-lfs curl rsync unzip ffmpeg tmux \
      python3-venv python3-dev build-essential pkg-config libgl1 libglib2.0-0 fonts-dejavu-core
    command -v nvidia-smi >/dev/null || { echo 'Select a GPU image with its NVIDIA driver installed.' >&2; exit 1; }
    nvidia-smi
    ;;
  common)
    python3 -m venv .venv_bootstrap
    .venv_bootstrap/bin/python -m pip install uv==0.12.11
    "$ER_UV" python install "$ER_PYTHON_VERSION"
    ER_PYTHON="$("$ER_UV" python find --managed-python "$ER_PYTHON_VERSION")"
    PIP_CONSTRAINT="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().as_uri())' "$ER_PROJECT/environment/requirements_x86_constraints.txt")" \
      PYTHON_BIN="$ER_PYTHON" bash environment/setup_common.sh
    .venv_common/bin/python -m pip check
    .venv_common/bin/python -c 'import numpy, PIL, cv2, huggingface_hub; print("Common runtime imports: OK")'
    ;;
  cosmos)
    [[ -x "$ER_UV" ]] || { echo 'Run the common stage first.' >&2; exit 1; }
    "$ER_UV" python install 3.13.7
    PATH="$ER_PROJECT/.venv_bootstrap/bin:$PATH" UV_PYTHON=3.13.7 \
      COSMOS_CUDA_GROUP=cu128-train bash environment/setup_cosmos.sh
    ;;
  rynnbrain)
    [[ -x "$ER_UV" ]] || { echo 'Run the common stage first.' >&2; exit 1; }
    ER_PYTHON="$("$ER_UV" python find --managed-python "$ER_PYTHON_VERSION")"
    PIP_CONSTRAINT="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().as_uri())' "$ER_PROJECT/environment/requirements_x86_constraints.txt")" \
      PYTHON_BIN="$ER_PYTHON" RYNN_TORCH_VERSION=2.10.0 RYNN_TORCHVISION_VERSION=0.25.0 \
      RYNN_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 bash environment/setup_rynnbrain.sh
    ;;
esac
