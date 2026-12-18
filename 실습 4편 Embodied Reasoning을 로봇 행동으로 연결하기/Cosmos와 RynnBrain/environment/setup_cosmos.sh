#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FRAMEWORK_DIR="${PROJECT_ROOT}/external/cosmos-framework"
ENV_DIR="${PROJECT_ROOT}/.venv_cosmos"
COSMOS_REPO="https://github.com/NVIDIA/cosmos-framework.git"
COSMOS_REVISION="18d90eacbda778e666e6978dc1ab6ba8635400e3"
case "$(uname -m)" in
  x86_64) DEFAULT_CUDA_GROUP=cu128-train; export UV_PYTHON="${UV_PYTHON:-3.13.7}" ;;
  aarch64) DEFAULT_CUDA_GROUP=cu130-train ;;
  *) echo 'Unsupported architecture: choose a supported Linux GPU host.' >&2; exit 1 ;;
esac
CUDA_GROUP="${COSMOS_CUDA_GROUP:-$DEFAULT_CUDA_GROUP}"
UV_BIN="$(command -v uv || true)"

if [[ -z "${UV_BIN}" && -x "${PROJECT_ROOT}/.venv_common/bin/uv" ]]; then
  UV_BIN="${PROJECT_ROOT}/.venv_common/bin/uv"
fi
if [[ -z "${UV_BIN}" ]]; then
  echo "uv was not found. Run environment/setup_common.sh first." >&2
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg was not found. Install the system package and rerun." >&2
  exit 1
fi
if [[ ! -d "${FRAMEWORK_DIR}/.git" ]]; then
  mkdir -p "$(dirname "${FRAMEWORK_DIR}")"
  git clone "${COSMOS_REPO}" "${FRAMEWORK_DIR}"
fi
git -C "${FRAMEWORK_DIR}" fetch origin "${COSMOS_REVISION}"
git -C "${FRAMEWORK_DIR}" checkout --detach "${COSMOS_REVISION}"

export UV_PROJECT_ENVIRONMENT="${ENV_DIR}"
"${UV_BIN}" sync --frozen --project "${FRAMEWORK_DIR}" --all-extras --group "${CUDA_GROUP}"
# This is the upstream runtime, not the common/RynnBrain project environment.
# Its x86 CUDA wheels require CPython 3.13; do not install our <3.13 project here.

"${ENV_DIR}/bin/python" -c 'import torch, transformers; print("torch", torch.__version__); print("transformers", transformers.__version__); assert tuple(map(int, transformers.__version__.split(".")[:1])) < (5,); assert torch.cuda.is_available(), "CUDA is unavailable"'
"${ENV_DIR}/bin/python" "${PROJECT_ROOT}/environment/cosmos_entry.py" -c 'import transformer_engine.pytorch; import cosmos_framework.scripts.inference; print("Cosmos inference import OK")'

echo "Cosmos environment ready: ${ENV_DIR}"
echo "Activate with: source ${PROJECT_ROOT}/environment/activate_cosmos.sh"
