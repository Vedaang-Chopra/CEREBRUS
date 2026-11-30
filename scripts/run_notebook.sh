#!/usr/bin/env bash
# Run one notebook on the GPU host with the learning_env kernel and save its outputs.
# Usage: scripts/run_notebook.sh <notebook.ipynb> [NAME=VALUE ...]
#   No NAME=VALUE: the notebook runs in place (outputs saved in it, for viewing).
#   With NAME=VALUE: a copy with those top-level assignments replaced runs under
#   execution_results/notebook_runs/<date>/ (the source notebook is not changed).
# Log: execution_results/logs/notebook_runs/<notebook name>.log
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NB="$1"; shift
PY="${LEARNING_PY:-/coc/scratch/vchopra/learning_env/learning_env/bin/python}"
export HF_HOME="${HF_HOME:-/coc/scratch/vchopra/learning_env/Deep-Learning/model_training/.hf}"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

NAME="$(basename "$NB" .ipynb)"
if [ -n "${RUN_NAME:-}" ]; then NAME="${NAME}__${RUN_NAME}"; fi
LOGDIR="$ROOT/execution_results/logs/notebook_runs"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/$NAME.log"
TARGET="$ROOT/$NB"

if [ "$#" -gt 0 ]; then
  RUNDIR="$ROOT/execution_results/notebook_runs/$(date +%Y%m%d)/$(dirname "$NB")"; mkdir -p "$RUNDIR"
  TARGET="$RUNDIR/$NAME.ipynb"
  "$PY" "$ROOT/scripts/set_notebook_flags.py" "$ROOT/$NB" "$TARGET" "$@"
fi

echo "[$(date '+%F %T')] start $NB -> $TARGET | HF_HOME=$HF_HOME" | tee -a "$LOG"
cd "$ROOT/$(dirname "$NB")"
if "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=learning_env --ExecutePreprocessor.timeout=-1 "$TARGET" >>"$LOG" 2>&1; then
  echo "[$(date '+%F %T')] PASS $NB" | tee -a "$LOG"
else
  echo "[$(date '+%F %T')] FAIL $NB (see $LOG)" | tee -a "$LOG"; exit 1
fi
