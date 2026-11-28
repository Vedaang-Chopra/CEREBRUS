#!/bin/bash
# The Cauldron 32-item probe exactly as the queued batch runs it: `extra-grid --dev 32` on the sets of
# execution_results/logs/cauldron_sets.txt that have a manifest, then the multi-image Cauldron sets. Same folders
# (extra_b8_padded/<set>, multiimage_b1_<set>). Resumable. The judge pass for screen2words stays with the batch job.
# Estimate: 18 sets x 480 = 8640 batched answers (15-130 min at 0.1-0.9 s, as measured) plus 960 batch-1 answers
# (5-30 min). If it hits the wall time, resubmit (or let the batch job finish the rest).
#
# SYNC: none (cerebrus_extra already holds what the batch runs; copy only this file into its scripts/pace/).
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
#SBATCH --job-name=c1_cauldron
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --constraint=cuda13
#SBATCH --time=02:00:00
#SBATCH --output=/home/hice1/vchopra37/scratch/projects/cerebrus_extra/execution_results/logs/c1_cauldron_%j.log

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

status=0
stage() {  # stage <name> <command...>: one failing stage does not stop the next
  local name=$1; shift
  echo "START $name $(date +%T)"
  if "$@"; then echo "${name}_OK $(date +%T)"; else echo "${name}_FAILED $(date +%T)"; status=1; fi
}

L=execution_results/logs
C=$(for d in $(tr ',' ' ' < "$L/cauldron_sets.txt"); do [ -f configs/splits/extra_$d.json ] && echo -n "$d,"; done); C=${C%,}
echo "CAULDRON_SETS $C"
# an empty --datasets would mean every set
if [ -n "$C" ]; then
  stage CAULDRON $PYTHON -u scripts/mvp.py extra-grid --datasets "$C" --dev 32
else
  echo "no Cauldron manifest found"; status=1
fi
stage CAULDRON_MULTI $PYTHON -u scripts/mvp.py multiimage --config configs/multiimage_cauldron.yaml
exit $status
