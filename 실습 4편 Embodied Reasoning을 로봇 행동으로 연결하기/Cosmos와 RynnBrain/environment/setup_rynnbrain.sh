#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ENV_DIR="${PROJECT_ROOT}/.venv_rynnbrain"
case "$(uname -m)" in
  x86_64) DEFAULT_TORCH_INDEX=https://download.pytorch.org/whl/cu128 ;;
  aarch64) DEFAULT_TORCH_INDEX=https://download.pytorch.org/whl/cu130 ;;
  *) echo 'Unsupported architecture: choose a supported Linux GPU host.' >&2; exit 1 ;;
esac
TORCH_INDEX_URL="${RYNN_TORCH_INDEX_URL:-$DEFAULT_TORCH_INDEX}"
TORCH_SPEC="torch${RYNN_TORCH_VERSION:+==$RYNN_TORCH_VERSION}"
VISION_SPEC="torchvision${RYNN_TORCHVISION_VERSION:+==$RYNN_TORCHVISION_VERSION}"

# Keep the x86 learner environment independent from the optional ARM64 profile.
"${PYTHON_BIN}" -m venv "${ENV_DIR}"
"${ENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
"${ENV_DIR}/bin/python" -m pip install "$TORCH_SPEC" "$VISION_SPEC" \
  --index-url "${TORCH_INDEX_URL}" --extra-index-url https://pypi.org/simple
"${ENV_DIR}/bin/python" -m pip install "transformers==5.2.0" accelerate
"${ENV_DIR}/bin/python" -m pip install -e "${PROJECT_ROOT}"

"${ENV_DIR}/bin/python" -c 'import torch, transformers; print("torch", torch.__version__); print("transformers", transformers.__version__); assert transformers.__version__ == "5.2.0"; assert torch.cuda.is_available(), "CUDA is unavailable"; assert torch.cuda.is_bf16_supported(), "BF16 is unavailable"'

echo "RynnBrain environment ready: ${ENV_DIR}"
echo "Activate with: source ${PROJECT_ROOT}/environment/activate_rynnbrain.sh"
