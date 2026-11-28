#!/bin/bash
# Loop capture on PACE: (1) per-task and summary items, (2) the grounding set (items with a gold box).
# Both resume: rerunning skips what is saved.
#
# Estimates (from the Nov 27 PACE runs, 0.3-1.9 s per answer):
#   (1) 33 task items + 32 summary items x R = 1..5: at most 325 answers (110 if the first 11 tasks and the summary
#       are already in the folder), 2-10 GPU minutes
#   (2) ScreenSpot 32 + V* 64 + AndroidControl 64 = 160 items x 5 = 800 answers, 8-25 GPU minutes
#   Total 910-1125 answers; with two model loads and data loading about 25-50 minutes.
#   Output: loop_grounding/ about 0.25 GB (at most 0.5 GB); loop_inspect/ under 0.05 GB.
# V* beyond the 32 questions of the agentic run downloads about 45 MB more images.
#
# Submit from the Mac or a login node (the log folder must exist before sbatch):
#   mkdir -p ~/scratch/projects/cerebrus_extra/execution_results/logs && sbatch scripts/pace/loop_capture.sbatch
#SBATCH --job-name=loop_capture
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=02:00:00
#SBATCH --output=/home/hice1/vchopra37/scratch/projects/cerebrus_extra/execution_results/logs/loop_capture_%j.log

set -uo pipefail
SCRATCH=/home/hice1/vchopra37/scratch
export ADALOOP_SERVER=pace
export HF_HOME=$SCRATCH/hf_home
export HF_DATASETS_CACHE=$SCRATCH/hf_datasets
export TRANSFORMERS_CACHE=$SCRATCH/hf_models
export XDG_CACHE_HOME=$SCRATCH/models
export TORCH_HOME=$SCRATCH/torch
PYTHON=$SCRATCH/envs/adaloop/bin/python
cd $SCRATCH/projects/cerebrus_extra || exit 1
echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

# the second run goes ahead even if the first fails
status=0
$PYTHON -u scripts/loop_capture.py --tasks configs/loop_inspect_tasks.json --per-task 3 --n-summary 32 || status=1
$PYTHON -u scripts/loop_capture.py --grounding || status=1
exit $status
