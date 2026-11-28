#!/bin/bash
# H3 grounding, small: (1) attention on the gold box at R = 1..5 for 32 items each of ScreenSpot, V* and AndroidControl
# clicks, (2) the never-right and always-right item of each task (configs/loop_inspect_tasks.json).
# Writes only execution_results/mvp/validation1/h3_grounding and .../h3_tasks. Resumable: saved items are skipped.
# Estimate: 480 + 110 answers at 0.3-1.9 s = 3-19 min, plus two model loads and data loading, 10-15 min.
#
# SYNC (cerebrus_extra only; commit first). Sends code and configs, never configs/splits, so the PACE split
# manifests are neither deleted nor overwritten; nothing is deleted. From the Mac, repo root:
#   git archive HEAD -- adaloop utils scripts configs ':(exclude)configs/splits' \
#     | ssh pace-compute 'tar -x -C ~/scratch/projects/cerebrus_extra'
#   git rev-parse --short HEAD | ssh pace-compute 'cat > ~/scratch/projects/cerebrus_extra/REVISION'
# The queued batch 7392663 runs from the same checkout: the changes only add options, its behaviour is the same.
#
# GPU: any type with >= 70 GB. Submit ONE of these from ~/scratch/projects/cerebrus_extra (the log folder must exist):
#   sbatch --gres=gpu:h200:1 scripts/pace/v1b_grounding.sbatch
#   sbatch --gres=gpu:h100:1 scripts/pace/v1b_grounding.sbatch
#   sbatch --gres=gpu:rtx_pro_6000_blackwell:1 -p ice-bw-gpu scripts/pace/v1b_grounding.sbatch   # only if torch runs on sm_120
# A folder keeps the GPU type of its first rows: a resubmit on another type is refused for that folder.
#SBATCH --job-name=v1b_grounding
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=cuda13
#SBATCH --time=01:00:00
#SBATCH --output=/home/hice1/vchopra37/scratch/projects/cerebrus_extra/execution_results/logs/v1b_grounding_%j.log

set -uo pipefail
SCRATCH=/home/hice1/vchopra37/scratch
export ADALOOP_SERVER=pace PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export HF_HOME=$SCRATCH/hf_home
export HF_DATASETS_CACHE=$SCRATCH/hf_datasets
export TRANSFORMERS_CACHE=$SCRATCH/hf_models
export XDG_CACHE_HOME=$SCRATCH/models
export TORCH_HOME=$SCRATCH/torch
export HF_HUB_DISABLE_TELEMETRY=1
PYTHON=$SCRATCH/envs/adaloop/bin/python
cd $SCRATCH/projects/cerebrus_extra || exit 1
echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

# the model needs about 50 GB plus the batch: refuse a small GPU instead of failing later
MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MIB" -lt 70000 ]; then echo "GPU has $MIB MiB, need 70000: resubmit with a type from the header"; exit 1; fi

status=0
stage() {  # stage <name> <command...>: one failing stage does not stop the next
  local name=$1; shift
  echo "START $name $(date +%T)"
  if "$@"; then echo "${name}_OK $(date +%T)"; else echo "${name}_FAILED $(date +%T)"; status=1; fi
}

stage GROUNDING $PYTHON -u scripts/loop_capture.py --grounding --limit 32 --out validation1/h3_grounding --whole-gpu

# the task capture has no GPU-type check of its own
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
DIR=execution_results/mvp/validation1/h3_tasks
mkdir -p "$DIR"
[ -f "$DIR/gpu_type.txt" ] || echo "$GPU" > "$DIR/gpu_type.txt"
if [ "$(cat "$DIR/gpu_type.txt")" = "$GPU" ]; then
  stage TASKS $PYTHON -u scripts/loop_capture.py --tasks configs/loop_inspect_tasks.json --per-task 3 \
    --labels never_right always_right --n-summary 0 --out validation1/h3_tasks --whole-gpu
else
  echo "TASKS_SKIPPED rows are from $(cat "$DIR/gpu_type.txt")"
fi
exit $status
