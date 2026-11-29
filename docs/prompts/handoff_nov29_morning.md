# Handoff: Nov 29, 2026, ~08:30 EST — restructure fixed, set-B experiments done, adaptor next

Paste everything below into the new session.

---

You take over **main-discussion** for AdaLoop-VLM (repo `cerebrus`). Course paper due **Dec 3**. You are the
supervisor: code changes go to **Hermes `gpt-6-luna`** (profile `cerberus`); you review, test, commit, run on Inara.
Use the `clear-answers` skill for every reply.

## Read first (in order)
1. `docs/STATUS.md` (branch `agent/restructure`) — vision, phases, work done, ALL set-B results, next decisions.
2. `docs/session_state.md` — verified facts, live-run history, open issues.
3. `docs/04_post_training_encoder/adaptor_readiness.md` — what the adaptor is, data/training paths, ordered GPU steps.
4. `AGENTS.md` — project rules (one new exception: set-A quick tests may run the model live behind `RUN_LIVE`).

## Where things are
| Place | State |
|---|---|
| Mac worktree `../cerebrus-restructure` | branch `agent/restructure` @ `33609c6`, pushed to GitHub. Untracked `.hermes_audit/` (scratch, not committed). |
| Mac `../cerebrus` | `main` @ `32e4f17` (old layout). Not merged. Its main-only docs were copied into the branch. |
| Inara `/coc/scratch/vchopra/cerberus_v2` | on `agent/restructure` @ `33609c6`. 16 notebooks modified = executed outputs for Vedaang to view (do not reset). `git stash` @{0}, @{1} = Vedaang's older run outputs (also copied to `execution_results/notebook_runs/pre_pull_20261129/`). |
| GitHub | `Vedaang-Chopra/CEREBRUS` (public). |

## Mandate from Vedaang (Nov 29, ~03:50)
"Run them over inara ssh ... take control of inara and do the work." Agent may run notebooks and GPU jobs on Inara.
HF datasets go to `/coc/scratch/vchopra/learning_env/Deep-Learning/model_training/.hf`. Goal now: **prepare the
training dataset and post-train the adaptor layer.** Pushing to `agent/restructure` and syncing Inara were approved
in this session; ask again before merging to `main`, deleting data, or changing `AGENTS.md`.

## Done (all verified by running on Inara)
- Notebooks 00 (5), 01 (6), 02 (4 + `execution/06_set_compare`) all PASS start to end.
- Set A (2/dataset) and set B (32/dataset) built: `execution_results/sets/A.jsonl`, `B.jsonl`, 32 datasets.
- Set-B method comparison: stage 1 (8 methods x k 0.25/0.5, R=1, 14,336 rows) and stage 2 (lowres, divprune x R 1..5,
  8,192 rows) in `execution_results/02_pruning/set_compare/`.
- Headline results (details + caveats in STATUS): loops +9 pts R1->R3 at full image (51.2 -> 60.1); lowres best
  pruning method (k=0.5 R=1 49.9 vs DivPrune 45.1); pruned+loops beats full image only below ~3 TFLOPs/item.

## Next (blocked on Vedaang's decisions — ask first)
1. **Role of set C.** Trainer accepts only `lora_train` (GQA/TextVQA). Draft set C (`configs/sets.yaml` `set_c`,
   2,176 items) is built from `dev` ids -> would leak eval items. Recommended: first smoke on current `lora_train`.
2. **Adaptor compressor.** `configs/train_lora.yaml` uses DivPrune; set B says lowres is better. Recommended: lowres.
3. Then GPU steps (`notebooks/04_post_training_encoder/execution/02-05`): teacher-cache sample -> full cache
   (4 shards, one per A40 pair) -> LoRA checks -> one-step + 100-step smoke -> eval probe on dev.

## How to run things
- Inara: `ssh inara` (BatchMode works). Kernel/env `/coc/scratch/vchopra/learning_env/learning_env/bin/python`.
- Runner: `scripts/run_notebook.sh <notebook> [NAME=VALUE ...]` — in place without flags; with flags it runs a copy
  under `execution_results/notebook_runs/<date>/`. Logs `execution_results/logs/notebook_runs/<name>.log`
  (timestamped `[YYYY-MM-DD HH:MM:SS] PASS|FAIL` lines; grep those, not bare PASS).
- tmux session `cerebrus_runs` on Inara. GPUs: `gpu_groups` [[0,1],[2,3]]; big runs may use `full_gpu_groups`
  (0-7). Another user used GPUs 0-1 earlier; all 8 were free at 08:20. A40 OOM at batch 8 on table images ->
  `06_set_compare` has `BATCH_SIZE` (not in config hash).
- Sync: commit on Mac -> `git push origin agent/restructure` -> on Inara `git fetch && git merge --ff-only`.
  If an executed notebook blocks the merge, copy it to `execution_results/logs/notebook_runs/` and `git checkout` it.
- Mac tests: `PY=/opt/homebrew/Caskroom/miniconda/base/envs/default_env/bin/python`,
  `PT=/private/tmp/claude-501/-Users-vedaangchopra-all-data-complete-technical-work-all-projects-implemented-cerebrus/26e06d89-9a8b-4eb2-afc9-5128d8b8ab7a/scratchpad/pt`,
  `PYTHONPATH=$PT:. $PY -m pytest -p no:cacheprovider tests/adaloop -q --ignore=tests/adaloop/test_pool.py` (209 pass).
  Notebook static check: `... -m pytest .hermes_audit/test_nb_check.py -q -s --nb <nb> [--show]`.

## Hermes (how it worked tonight)
- Supervisor script: `~/agent-governance/skills/optional/hermes-delegate/` copied to the session scratchpad with
  `models.json` `profile: cerberus` (the governance copy has a placeholder profile). Re-copy and set it.
- `python3 $D start --batch <id> --spec .hermes/plans/NNN.md --target luna [--group g]`; `resume --kind answer|fix`.
- Hermes's approval system denies `python -c`, `git show`, reading `~/agent-governance`. Give it: raw `.json` copies
  of notebooks in `.hermes_audit/raw/`, the global rules at `.hermes_audit/raw/global_AGENTS.md`, the pytest checker
  above. It often cannot overwrite a notebook: it writes `<name>.new.ipynb`; you `mv` it into place.
- Static checks miss runtime faults (wrong arg, NameError, wrong scorer, OOM). Always run on Inara after review.
- Specs used tonight: `.hermes/plans/023-042`.

## Open issues (not fixed)
- `headroom_gate.py` reads `mvp/grid_b8_padded` instead of `result_path`.
- `02_thinking` uses older-config `nb04` files (res512) with a warning; current-config P/T batch not run.
- `02_thinking` Step-3 has ~30 lines of logic in a cell; `API_REFERENCE.md` "used by" columns stale.
- Folders 03, 04 not audited against requests and not run.
- `test_pool.py` 5 errors (old fixture).
