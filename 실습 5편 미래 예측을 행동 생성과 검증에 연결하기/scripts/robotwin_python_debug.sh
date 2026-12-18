#!/usr/bin/env bash
set -euo pipefail
: "${WAM_ROBOTWIN_REAL_PYTHON:?Set the actual RoboTwin Python interpreter}"
exec "$WAM_ROBOTWIN_REAL_PYTHON" -u -c 'import faulthandler, runpy, sys; faulthandler.dump_traceback_later(60, repeat=True); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' "$@"
