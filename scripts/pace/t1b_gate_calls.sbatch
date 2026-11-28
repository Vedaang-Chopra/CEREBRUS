#!/bin/bash
# t1b, gate training data, batch-1 sources: 128 further MuirBench questions (no image of the 32 probe ones) and 128
# AndroidControl steps of further episodes. Downloads the further screenshots (about 0.25 GB) into the HF cache.
# Rows (k = 1, R = 1..5) and pass features in the grid's layout, split "ctrl_train", one folder per source under
# execution_results/mvp/gate_train_t1/<set>. Writes nowhere else. Resumable: resubmit the same command.
# H200 only (the grid features are H200 ones); a folder started on another GPU type is refused.
#
# SYNC (cerebrus_extra; commit first). Code and configs, never configs/splits, nothing deleted. From the Mac, repo root:
#   git archive HEAD -- adaloop utils scripts configs ':(exclude)configs/splits' \
#     | ssh pace-compute 'tar -x -C ~/scratch/projects/cerebrus_extra'
#   git rev-parse --short HEAD | ssh pace-compute 'cat > ~/scratch/projects/cerebrus_extra/REVISION'
#
# Submit from ~/scratch/projects/cerebrus_extra:
#   sbatch scripts/pace/t1b_gate_calls.sbatch
# Estimate: 1280 batch-1 answers at 0.3-1.9 s = 6-40 min, plus 5-10 min model and data loading.
#SBATCH --job-name=t1b_gate_calls
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --constraint=cuda13
#SBATCH --time=01:00:00
#SBATCH --output=/home/hice1/vchopra37/scratch/projects/cerebrus_extra/execution_results/logs/t1b_gate_calls_%j.log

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

exec $PYTHON -u scripts/gate_train.py --sets muirbench,androidcontrol
