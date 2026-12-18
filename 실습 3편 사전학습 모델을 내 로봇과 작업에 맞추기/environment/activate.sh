#!/usr/bin/env bash

# Source this file from the project root (or any directory):
#   source environment/activate.sh

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Use: source environment/activate.sh" >&2
  exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${PROJECT_ROOT}/LeRobot_env"
if [[ ! -f "${ENV_DIR}/bin/activate" ]]; then
  echo "Missing ${ENV_DIR}; run bash environment/install.sh first." >&2
  return 1
fi

source "${ENV_DIR}/bin/activate"
export PI05_PROJECT_ROOT="${PROJECT_ROOT}"
export LIBERO_CONFIG_PATH="${PROJECT_ROOT}/outputs/runtime/libero_config"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
# Keep first-inference compilation results on the persistent project disk.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${PROJECT_ROOT}/.cache/torchinductor}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

mkdir -p "${LIBERO_CONFIG_PATH}"
PI05_LIBERO_ROOT="${PROJECT_ROOT}/external/LIBERO-plus/libero/libero" python - <<'PY'
import os
from pathlib import Path

import yaml

root = Path(os.environ["PI05_LIBERO_ROOT"]).resolve()
config = {
    "benchmark_root": str(root),
    "bddl_files": str(root / "bddl_files"),
    "init_states": str(root / "init_files"),
    "datasets": str(root.parent / "datasets"),
    "assets": str(root / "assets"),
}
path = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
PY

IMAGEMAGICK_ROOT="${PROJECT_ROOT}/.runtime/imagemagick/usr"
MULTIARCH="$(dpkg-architecture -qDEB_HOST_MULTIARCH 2>/dev/null || true)"
if [[ -n "${MULTIARCH}" && -d "${IMAGEMAGICK_ROOT}/lib/${MULTIARCH}" ]]; then
  export MAGICK_HOME="${IMAGEMAGICK_ROOT}"
  export LD_LIBRARY_PATH="${IMAGEMAGICK_ROOT}/lib/${MULTIARCH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  # Debian's shared libraries otherwise look for their system-wide coder path.
  # Keep extracted PNG/JPEG modules paired with this user-space runtime.
  for coder_directory in "${IMAGEMAGICK_ROOT}/lib/${MULTIARCH}"/ImageMagick-*/modules-*/coders; do
    if [[ -d "${coder_directory}" ]]; then
      export MAGICK_CODER_MODULE_PATH="${coder_directory}"
      break
    fi
  done
  export MAGICK_CONFIGURE_PATH="${IMAGEMAGICK_ROOT}/../etc/ImageMagick-6"
fi

echo "Activated ${ENV_DIR}"
echo "LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH}"
echo "MUJOCO_GL=${MUJOCO_GL}"
