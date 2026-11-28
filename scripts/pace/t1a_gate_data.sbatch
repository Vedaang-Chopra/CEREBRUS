#!/bin/bash
# t1a, gate training data, single-image sources: ScreenSpot, POPE (further questions, images not in dev), and the first
# 128 rule-graded ctrl_train items of MMStar, CLEVR, MathVista, RealWorldQA, DocVQA.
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
#   sbatch --dependency=afterany:7392663 scripts/pace/t1a_gate_data.sbatch      # while the batch job is queued or running
# The batch job runs the full ctrl_train of the last five sets into extra_b8_padded; items it finished are not run again
# (listed as "reused" in <set>/items.json), so after it t1a only has ScreenSpot and POPE. Submitted without the
# dependency it also works, but runs those items itself.
# Estimate: 1280 batched answers if the batch job finished (3-10 min), 4480 if not (about 20-30 min at the measured
# 0.11-0.56 s), plus 10-15 min for the model, data and image hashing.
#SBATCH --job-name=t1a_gate_data
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --constraint=cuda13
#SBATCH --time=01:00:00
#SBATCH --output=/home/hice1/vchopra37/scratch/projects/cerebrus_extra/execution_results/logs/t1a_gate_data_%j.log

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

exec $PYTHON -u scripts/gate_train.py --sets screenspot,pope,mmstar,clevr,mathvista,realworldqa,docvqa
