#!/usr/bin/env bash
# Install a project-local interpreter without changing Ubuntu's system Python.
set -euo pipefail
PI05_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export UV_CACHE_DIR="$PI05_PROJECT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PI05_PROJECT/.cache/python"
export UV_PYTHON_BIN_DIR="$PI05_PROJECT/.cache/bin"
python3 -m venv "$PI05_PROJECT/.venv_bootstrap"
"$PI05_PROJECT/.venv_bootstrap/bin/python" -m pip install uv==0.12.11
"$PI05_PROJECT/.venv_bootstrap/bin/uv" python install 3.12.11
PI05_PYTHON="$("$PI05_PROJECT/.venv_bootstrap/bin/uv" python find --managed-python 3.12.11)"
"$PI05_PYTHON" --version
"$PI05_PYTHON" -m venv --help >/dev/null
