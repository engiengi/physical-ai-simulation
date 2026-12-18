#!/usr/bin/env bash
set -euo pipefail
WAM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 -m venv "$WAM_ROOT/.venv_lab"
"$WAM_ROOT/.venv_lab/bin/python" -m pip install --upgrade pip setuptools wheel
"$WAM_ROOT/.venv_lab/bin/python" -m pip install -e "$WAM_ROOT[test]"
