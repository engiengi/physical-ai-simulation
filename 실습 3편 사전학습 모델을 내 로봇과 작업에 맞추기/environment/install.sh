#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${PROJECT_ROOT}/LeRobot_env"
if [[ "$(uname -m)" == x86_64 && -z "${PIP_CONSTRAINT:-}" ]]; then
  export PIP_CONSTRAINT="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().as_uri())' "${PROJECT_ROOT}/environment/constraints_x86.txt")"
fi

if [[ -z "${PYTHON_BIN:-}" && -x "$PROJECT_ROOT/.venv_bootstrap/bin/uv" ]]; then
  export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.cache/python"
  PYTHON_BIN="$("$PROJECT_ROOT/.venv_bootstrap/bin/uv" python find --managed-python 3.12.11)"
fi
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Run environment/install_system_ubuntu.sh and environment/install_python.sh first." >&2
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 required"'

"$PYTHON_BIN" -m venv "${ENV_DIR}"
source "${ENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel
# LeRobot requires CMake >=3.29; egl_probe still needs compatibility removed in CMake 4.
# Keep the build tool inside this venv; do not put /usr/bin before venv Python.
python -m pip install "cmake==3.31.6"
hash -r
python - <<'PY'
import shutil
import subprocess
import sys
from pathlib import Path

cmake = shutil.which("cmake")
expected = Path(sys.executable).parent / "cmake"
if cmake is None or Path(cmake) != expected:
    raise SystemExit(f"Expected venv CMake {expected}; found {cmake}")
print(f"Build Python: {sys.executable}")
subprocess.run([cmake, "--version"], check=True)
PY

if [[ ! -e "${PROJECT_ROOT}/external/lerobot/.git" ]]; then
  git clone --depth 1 --branch v0.6.0 https://github.com/huggingface/lerobot.git \
    "${PROJECT_ROOT}/external/lerobot"
fi
if [[ ! -e "${PROJECT_ROOT}/external/LIBERO-plus/.git" ]]; then
  git clone --depth 1 https://github.com/sylvestf/LIBERO-plus.git \
    "${PROJECT_ROOT}/external/LIBERO-plus"
fi

# v0.6.0's own extras are the source of truth. LIBERO-plus replaces hf-libero's
# `libero` import while LeRobot continues to supply the Gym/processor adapter.
python -m pip install -e "${PROJECT_ROOT}/external/lerobot[pi,libero,evaluation]"
python -m pip install "robosuite==1.4.1" bddl easydict mujoco wand scikit-image gym
python -m pip uninstall -y hf-libero || true
python -m pip install --no-deps -e "${PROJECT_ROOT}/external/LIBERO-plus"
# LIBERO-plus commit 4976dc3 has a namespace-style outer `libero/` directory
# without __init__.py, so its setup.py may produce an empty editable mapping
# with recent setuptools. Register the repository root explicitly: LeRobot and
# LIBERO-plus both import the inner package as `libero.libero`.
LIBERO_SOURCE="${PROJECT_ROOT}/external/LIBERO-plus" python - <<'PY'
import os
import sysconfig
from pathlib import Path

source = Path(os.environ["LIBERO_SOURCE"]).resolve()
pth = Path(sysconfig.get_paths()["purelib"]) / "libero_plus_source.pth"
pth.write_text(f"{source}\n", encoding="utf-8")
print(f"Registered LIBERO-plus source: {pth} -> {source}")
PY
python -m pip install -e "${PROJECT_ROOT}[test]"

cat <<EOF
Environment created at ${ENV_DIR}
Next:
  1. Download assets.zip from https://huggingface.co/datasets/Sylvest/LIBERO-plus
  2. Run: python environment/prepare_assets.py /path/to/assets.zip
  3. source ${ENV_DIR}/bin/activate
  4. python scripts/00_check_runtime.py --load-checkpoint
EOF
