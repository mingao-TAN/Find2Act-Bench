#!/usr/bin/env bash
set -euo pipefail

TASK_ADAPTER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "${F2A_PI05_REAL_PYTHON:-}" ]]; then
  echo 'F2A_PI05_REAL_PYTHON must name the original pi05 environment Python executable.' >&2
  exit 2
fi
if [[ ! -x "$F2A_PI05_REAL_PYTHON" ]]; then
  echo 'F2A_PI05_REAL_PYTHON is not an executable file.' >&2
  exit 2
fi
if [[ -z "${F2A_PI05_STATIC_PROMPT:-}" ]]; then
  echo 'F2A_PI05_STATIC_PROMPT must contain the static task instruction.' >&2
  exit 2
fi
if [[ $# -lt 1 ]]; then
  echo 'Expected the original serve_b1k.py entrypoint followed by its arguments.' >&2
  exit 2
fi

exec "$F2A_PI05_REAL_PYTHON" "$TASK_ADAPTER_DIR/pi05_static_prompt_adapter.py" "$@"
