#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
unset LD_LIBRARY_PATH PYTHONPATH
if [[ -d "$ROOT/tools/policy-ffmpeg/usr/lib/x86_64-linux-gnu" ]]; then
  export LD_LIBRARY_PATH="$ROOT/tools/policy-ffmpeg/usr/lib/x86_64-linux-gnu"
fi
TASK_POLICY_SOURCE=${B1K_PI05_SOURCE:-$ROOT/upstream/openpi-b1k}
TASK_POLICY_PYTHON=${B1K_PI05_PYTHON:-$TASK_POLICY_SOURCE/.venv/bin/python}
TASK_POLICY_ENV=${B1K_PI05_SERVE_ENV:-$ROOT/optional/known_goal_demo/policy_service_adapter/serve.env}
TASK_POLICY_GRIPPER=${B1K_PI05_GRIPPER_TABLE:-$ROOT/optional/known_goal_demo/policy_service_adapter/gripper_table.json}
TASK_POLICY_CHECKPOINT=${B1K_PI05_CHECKPOINT:-$ROOT/models/pi05-behavior-2026-dexterity/checkpoint}
source "$TASK_POLICY_ENV"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$ROOT/models/openpi-cache}
export B1K_LOG_INFER=1
export HF_HUB_OFFLINE=1
cd "$TASK_POLICY_SOURCE"
exec "$TASK_POLICY_PYTHON" scripts/b1k/serve_b1k.py \
  --robot b1k/R1Pro --task "b1k/${B1K_TASK:-picking_up_trash}" \
  --repo_id behavior-1k/2026-challenge-rgb224 --port "${PORT:-8000}" \
  --action_horizon 26 --compress_from 26 --compress_to 20 \
  --gripper_table "$TASK_POLICY_GRIPPER" \
  --policy.config pi05_b1k \
  --policy.dir "$TASK_POLICY_CHECKPOINT" "$@"
