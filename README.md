# AdaLoop-VLM

AdaLoop-VLM studies a frozen, weight-shared looped vision-language model.
Its loop state can decide to exit, loop again, or look again; visual-token budget and loop count trade accuracy for compute.
The project evaluates accuracy, FLOPs, latency, evidence selection, and post-training methods.

## Hardware and software

Experiments run on Inara: 8 NVIDIA A40 GPUs with 46 GB each. Training-free runs use GPU pairs 0–5 (`[0,1]`, `[2,3]`, `[4,5]`); GPUs 6–7 are reserved for post-training. Check availability and approval before launching runs. The working environment is the `learning_env` Jupyter kernel; `environment.yml` describes a recreatable Python 3.13 environment. `pyproject.toml` pins Transformers to commit `2f1bc5e321b9a736200a590d6e7743ccdeb60772`.

## Setup

On Inara, use the existing environment documented in `docs/OPERATIONS.md`. To create a separate environment:

```bash
conda env create -f environment.yml
conda activate adaloop
```

Run commands from the repository root. `scripts/run_notebook.sh` uses the `learning_env` kernel by default. To select another Python executable, set `LEARNING_PY`.

## Prepare data

Build the additional splits, then run the dataset preparation notebook to create the configured sets (including A and B):

```bash
python scripts/mvp.py extra-splits --grow
scripts/run_notebook.sh notebooks/00_dataset_prep/01_set_a.ipynb
scripts/run_notebook.sh notebooks/00_dataset_prep/02_set_b.ipynb
```

For training-free overnight experiments, Set B is the full configured evaluation set. The queue runners resume from already-saved rows.

## Overnight training-free queue

Start or attach to the Inara tmux session:

```bash
tmux new -s cerebrus_runs
/coc/scratch/vchopra/learning_env/learning_env/bin/python scripts/run_queue.py configs/queue_overnight.yaml --dry-run
```

Launch one process per GPU group, in three separate tmux panes/windows:

```bash
/coc/scratch/vchopra/learning_env/learning_env/bin/python scripts/run_queue.py configs/queue_overnight.yaml --group 0
/coc/scratch/vchopra/learning_env/learning_env/bin/python scripts/run_queue.py configs/queue_overnight.yaml --group 1
/coc/scratch/vchopra/learning_env/learning_env/bin/python scripts/run_queue.py configs/queue_overnight.yaml --group 2
```

The queue writes job status JSON files under `execution_results/logs/queue/queue_overnight/`. Notebook logs are under `execution_results/logs/notebook_runs/`; follow an individual log with `tail -f execution_results/logs/notebook_runs/<notebook>__<job>.log`. Inspect status with `cat execution_results/logs/queue/queue_overnight/<job>.json`. Failed jobs are recorded and do not block independent jobs. After resolving the cause, retry failed jobs with `--retry-failed`; completed jobs are skipped on restart. To run a smoke test first, use `configs/queue_smoke.yaml`.

Prepare additional data if needed with `python scripts/mvp.py extra-splits --grow`; run all paper analyses after the saved rows are available:

```bash
scripts/run_notebook.sh notebooks/mvp_results.ipynb
```

The results notebook rebuilds its paper tables and figures from saved artifacts. Run outputs, status records, notebook copies, logs, tables, and figures are stored under `execution_results/`.

## Seeds

The configured experiment seed is 42. Random token selection uses the split seed plus CRC32 of the item ID, so selection is stable per item and independent of processing order.

## Headline number

The current headline is the accuracy-versus-compute result in Table T1 of `notebooks/mvp_results.ipynb`. Rebuild it, together with the other paper tables and figures, from saved rows with:

```bash
scripts/run_notebook.sh notebooks/mvp_results.ipynb
```

This command regenerates analysis; it does not launch missing GPU experiments. No single headline value is stated here because the required final table is not yet verified as complete.

## Legacy references

- Previous project (CEREBRUS): branch `cerebrus-v0`, tag `cerebrus-v1-final`.
- Legacy code notes: `docs/reference/old_code.md`.
- Active development branch: `main`; legacy branch `master` remains untouched.
