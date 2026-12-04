#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd "$(dirname "$0")/.." && pwd)
export OMP_NUM_THREADS=${B1K_CPU_THREADS:-4}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
if [[ $# -eq 0 || "$1" == "help" || "$1" == "--help" || "$1" == "-h" ]]; then
  cat <<'USAGE'
Find2Act-Bench (F2A-Bench)
Usage:
  fetch_dispose.sh list [--root TASKS]
  fetch_dispose.sh run --track V1|V2 --episode ID --output DIR --policy MODULE:CLASS [OPTIONS]
  fetch_dispose.sh V1 --episode ID --output DIR --policy MODULE:CLASS [OPTIONS]
  fetch_dispose.sh V2 --episode ID --output DIR --policy MODULE:CLASS [OPTIONS]
  fetch_dispose.sh two-tracks [--tracks V1 V2] [--episodes ID ...] [--v1-output DIR] [--v2-output DIR]

V1 Search & Grasp: grasp, lift at least 10 cm, hold for 2 simulation seconds; 600 wall-clock seconds.
V2 Search & Dispose: put the target fully inside the designated bin; 1000 wall-clock seconds.
V1/V2 forward to run --track; easy/hard remain legacy aliases. Use run --help for policy options.
two-tracks defaults to V1 only; V2 runs only when explicitly selected with --tracks.
It uses existing fixed-100 manifests and preserves every existing attempt.
USAGE
  exit 0
fi
case "$1" in
  V1|V2|easy|hard)
    TASK_TRACK=$1
    shift
    set -- run --track "$TASK_TRACK" "$@"
    ;;
  two-tracks)
    shift
    exec "${B1K_PYTHON:-python}" "$TASK_ROOT/scripts/run_fetch_dispose_two_tracks.py" "$@"
    ;;
esac
exec bash "$TASK_ROOT/scripts/behavior6_python.sh" "$TASK_ROOT/scripts/run_fetch_dispose.py" "$@"
