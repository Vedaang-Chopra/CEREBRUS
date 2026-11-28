#!/bin/bash
# H1 noise check: the first 32 dev items of ScreenSpot, MMStar, CLEVR, MathVista, RealWorldQA, POPE (control), GQA
# (control) and MuirBench once more, k = 1, R = 1..5, as rerun_id = 1. Batched sets get new batch-mates; MuirBench runs
# at batch 1, so its repeat only shows whether a run reproduces itself, not noise from batch composition.
# Writes only execution_results/mvp/validation1/h1_noise/<set>. Reads first-run rows: extra sets and MuirBench from
# cerebrus_extra, GQA from ../cerebrus (the main grid). Resumable: resubmit the same command.
# The first-run rows are from an H200: on another type the flips mix hardware and batch composition. Use h200 for the
# clean noise number (the report prints both GPU types).
# Estimate: 1120 batched + 160 batch-1 answers at 0.3-1.9 s = 6-40 min, plus 5-10 min model and data loading.
# Report again on CPU: python scripts/validation1.py noise-report
#
# SYNC (cerebrus_extra only; commit first). Sends code and configs, never configs/splits, so the PACE split
# manifests are neither deleted nor overwritten; nothing is deleted. From the Mac, repo root:
#   git archive HEAD -- adaloop utils scripts configs ':(exclude)configs/splits' \
#     | ssh pace-compute 'tar -x -C ~/scratch/projects/cerebrus_extra'
#   git rev-parse --short HEAD | ssh pace-compute 'cat > ~/scratch/projects/cerebrus_extra/REVISION'
# The queued batch 7392663 runs from the same checkout: the changes only add options, its behaviour is the same.
#
# GPU: any type with >= 70 GB. Submit ONE of these from ~/scratch/projects/cerebrus_extra (the log folder must exist):
#   sbatch --gres=gpu:h200:1 scripts/pace/v1a_noise.sbatch
#   sbatch --gres=gpu:h100:1 scripts/pace/v1a_noise.sbatch
#   sbatch --gres=gpu:rtx_pro_6000_blackwell:1 -p ice-bw-gpu scripts/pace/v1a_noise.sbatch   # only if torch runs on sm_120
# A folder keeps the GPU type of its first rows: a resubmit on another type is refused for that folder.
#SBATCH --job-name=v1a_noise
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=cuda13
#SBATCH --time=01:15:00
#SBATCH --output=/home/hice1/vchopra37/scratch/projects/cerebrus_extra/execution_results/logs/v1a_noise_%j.log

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

exec $PYTHON -u scripts/validation1.py noise
