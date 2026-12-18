#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ENV_DIR="${PROJECT_ROOT}/.venv_common"

"${PYTHON_BIN}" -m venv "${ENV_DIR}"
"${ENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
"${ENV_DIR}/bin/python" -m pip install -e "${PROJECT_ROOT}[test,download]"

echo "Common environment ready: ${ENV_DIR}"
echo "Activate with: source ${PROJECT_ROOT}/environment/activate_common.sh"
