# Operations guide

## Hosts and paths
- **Mac:** worktree `../cerebrus-restructure`; branch `agent/restructure`.
- **Inara (main GPU host):** `ssh inara`; checkout `/coc/scratch/vchopra/cerberus_v2`; Python `/coc/scratch/vchopra/learning_env/learning_env/bin/python`; HF cache `/coc/scratch/vchopra/learning_env/Deep-Learning/model_training/.hf`.
- **PACE-ICE (secondary):** synced project path `~/scratch/projects/cerebrus`; use only under the project's run-approval rules. Slurm jobs require Vedaang's approval.

## Sync
The handoff workflow is Mac commit → push `agent/restructure` to GitHub → Inara fetch and `git merge --ff-only`. Check the scripts before using them: `scripts/sync_inara.sh` currently syncs `main` only, while `scripts/sync_server.sh inara` delegates to that script and rejects a non-main revision. Do not assume these scripts implement the handoff's branch workflow without updating them separately. The Inara sync script backs up modified executed notebooks before its fast-forward and aborts if a touched notebook changed in the last 20 minutes. It may reset backed-up notebooks as part of its own flow; never manually reset the 16 current executed notebooks or the two stashes noted in `docs/session_state.md`.

## Notebook runner and logs
Run on Inara with `scripts/run_notebook.sh <notebook.ipynb> [NAME=VALUE ...]`. Without overrides, it executes in place and saves notebook outputs. With `NAME=VALUE`, it executes a flagged copy under `execution_results/notebook_runs/<date>/`. Logs are at `execution_results/logs/notebook_runs/<notebook-name>.log`; use timestamped `PASS|FAIL` lines, not bare matches. The runner uses the `learning_env` Jupyter kernel with no execution timeout.

The active tmux session used in the Nov 29 run is `cerebrus_runs` on Inara. Check the session before attaching or starting jobs.

## GPU groups and memory
Training config pairs GPUs as `[0,1]`, `[2,3]`, `[4,5]`, `[6,7]`; `gpu_groups` usually refers to 0–3, and `full_gpu_groups` to 0–7 for large approved jobs. All 8 A40 GPUs were reported free at 08:20 EST on Nov 29; recheck live before use. `06_set_compare` had an A40 out-of-memory event at batch size 8 on table images, so its notebook uses a smaller `BATCH_SIZE`. Do not infer a safe batch size for other work from this adjustment.

## Hermes workflow and quirks
The Nov 29 handoff used `hermes-delegate` scripts from `~/agent-governance/skills/optional/hermes-delegate/`, copied into session scratch with `models.json` set to profile `cerberus`. Commands were `python3 $D start --batch <id> --spec .hermes/plans/NNN.md --target luna [--group g]` and `resume --kind answer|fix`. The approval system may deny `python -c`, `git show`, or reads of governance files. Supply raw notebook JSON copies and approved context instead of repeatedly trying blocked commands. Hermes may write `<name>.new.ipynb` when it cannot overwrite a notebook; review before replacing. Static notebook checks do not catch runtime errors, wrong arguments, scorer issues, or OOM; the GPU-host notebook run remains the runtime verification. Do not bypass a denied command.

## Outputs
Run outputs go under `execution_results/`, not beside source notebooks or in the repository root. Executed notebooks are preserved in place for review or backed up under `execution_results/notebook_runs/`; notebook logs use `execution_results/logs/notebook_runs/`. Paper figures/tables use the paths specified in `docs/FIGURES.md`.

## Operations files

| File | Purpose | State |
|---|---|---|
| `agents_md_execution_folders.patch` | Proposed AGENTS.md execution-folder rules; **unapplied** and needs Vedaang's review/approval. | Current proposal |
| `archive/2026-11/docs/operations/restructure_plan.md` | Notebook rewrite and restructure plan, Nov 28. | History / plan snapshot |
| `inference_server_setup_generic.md` | Generic Rivertam inference-server setup guide, not Inara run instructions. | Reference |
| `results_inventory.md` | Results storage inventory and cleanup proposal; no move/delete is authorized by the note. | History / proposal |
