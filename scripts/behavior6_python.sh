#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
unset LD_LIBRARY_PATH PYTHONPATH ROS_PACKAGE_PATH CMAKE_PREFIX_PATH EXP_PATH CARB_APP_PATH ISAAC_PATH
export OMNI_KIT_ACCEPT_EULA=YES OMNIGIBSON_HEADLESS=1
export OMNIGIBSON_DATA_PATH="${B1K_DATA_PATH:-$ROOT/data}"
export BEHAVIOR_SOURCE="${B1K_SOURCE:-$ROOT/upstream/BEHAVIOR-isaac6}"
export PYTHONUNBUFFERED=1
export OMNIGIBSON_APPDATA_PATH="${OMNIGIBSON_APPDATA_PATH:-$ROOT/local/runtime}"
TASK_PYTHON=${B1K_PYTHON:-python}
if [[ ! -x "$TASK_PYTHON" ]]; then TASK_PYTHON=python; fi
if [[ $# -gt 0 && "$1" != -* && -f "$1" ]]; then
  exec "$TASK_PYTHON" "$ROOT/scripts/behavior6_runtime.py" "$@"
fi
exec "$TASK_PYTHON" "$@"
