#!/bin/bash
# The main grid's noise re-run (rerun_id = 1, reshuffled batches): `mvp.py grid` in the `cerebrus` checkout, folder
# execution_results/mvp/grid_b8_padded, as the batch job's GRID_NOISE stage. Resumable: finished rows are skipped.
# Estimate: 256 items x 15 cells = 3840 answers (fewer if some exist) at 0.1-0.5 s batched = 7-32 min (up to 2 h at
# 1.9 s: then resubmit), plus loading the model and 1280 items.
#
# SYNC: none (use the code that made the grid, in ~/scratch/projects/cerebrus; copy only this file there, or submit it
# from anywhere: it changes into cerebrus itself). The log goes to cerebrus_extra/execution_results/logs.
#
# SHARES FOLDERS WITH THE QUEUED BATCH JOB 7392663. Two writers use the SAME row file names
# (grid_base_shard0of1_copy0_9a2efe447ebd.jsonl, rows_<hash>.jsonl) and each rewrites the file when it opens it, so
# running together loses rows. Submit c1 and n1 only while 7392663 is still PENDING:
#   squeue -j 7392663 -h -o %T                      # must print PENDING
#   c1=$(sbatch --parsable --hold scripts/pace/c1_cauldron.sbatch)       # in ~/scratch/projects/cerebrus_extra
#   n1=$(sbatch --parsable --hold <path to>/n1_grid_noise.sbatch)
#   scontrol update jobid=7392663 dependency=afterany:$c1:$n1
#   scontrol release $c1 $n1
# If 7392663 is not PENDING any more, scancel the held jobs. Submitting only one of the two: leave the other id out.
#SBATCH --job-name=n1_grid_noise
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --constraint=cuda13
#SBATCH --time=01:30:00
#SBATCH --output=/home/hice1/vchopra37/scratch/projects/cerebrus_extra/execution_results/logs/n1_grid_noise_%j.log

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
cd $SCRATCH/projects/cerebrus || exit 1
echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

exec $PYTHON -u scripts/mvp.py grid
