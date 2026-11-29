# Session state (Nov 29, 2026, ~04:15 EST) — branch `agent/restructure`

## Mandate from Vedaang (Nov 29, ~03:50)
- Agent controls Inara (ssh `inara`, repo `/coc/scratch/vchopra/cerberus_v2`, kernel `learning_env`). Runs notebooks
  itself with `scripts/run_notebook.sh` in tmux `cerebrus_runs`; logs `execution_results/logs/notebook_runs/`.
- Today: looping, pruning, pruning x loops results on ALL 32 datasets (set B = 32 dev items each). Skip finished work.
- HF datasets: download/build on Inara under `/coc/scratch/vchopra/learning_env/Deep-Learning/model_training/.hf`.
- Morning: analysis notebooks executed and viewable; docs structured (phases, vision, work done, current results);
  main-branch features ported. Next: build set C (training set), post-train the adaptor.
- Code via Hermes `gpt-6-luna` (profile `cerberus`, supervisor script copy in the session scratchpad
  `hermes-delegate/` with `profile: cerberus`). Specs in `.hermes/plans/023-040`.

## Commits on the branch today
303c5f5 00_dataset_prep · 97d1b0e 01_looping (+ sets.yaml keys restored) · 1dcc403 restored main checks,
06_loop_inspection, nb07/loop_inspect paths, pruning analysis · affa135 notebook runner. All pushed; Inara at affa135.

## Verified facts (Inara)
- Set-B grid complete for all 32 datasets: divprune, k {0.25,0.5,1.0} x R 1..5, 480 rows each (`api.load_b_grid`).
- Method comparison (8 methods) only for GQA/TextVQA n100 (`mvp/nb07/compare_dev`). Set-B method comparison = new run
  (`02_pruning_effects/execution/06_set_compare`, stage 1 then stage 2 with top-2 methods).
- `nb04` thinking files are an older config (res512); current config expects res768.
- Saved captures: `pace_pull/cerebrus_extra/mvp/loop_inspect` (30 curated + 32 summary).
- GPUs: 0,1 used by another process (pid 468297); 2-7 free at 04:00.
- Vedaang's earlier run outputs: `execution_results/notebook_runs/pre_pull_20261129/` + `git stash` @{0}, @{1}.

## Done by 08:20 EST: all 00/01/02 notebooks PASS on Inara; set-compare stage 1 (14,336 rows) + stage 2 (8,192 rows) done; results in docs/STATUS.md. Next decisions: docs/STATUS.md "Next".

## Live runs on Inara (Nov 29, 04:31 EST, historical) — tmux `cerebrus_runs`
- PASS: all of 00 (sets A 64 rows, B), 01/01, 01/03 (set A live), 01/04, 01/05, 01/06.
- Running: 01/02_thinking (GPUs 2-3) -> then 02/01_pruning_one_example (window gpu2).
- Running: 02/execution/06_set_compare stage 1 (window stage1, GPUs [4,5],[6,7], 2 copies), 14,336 rows,
  ~1.1 rows/s -> ~3.5-4 h (done ~08:00-08:30). Output `execution_results/02_pruning/set_compare/`; flagged copy
  `execution_results/notebook_runs/20261129/notebooks/02_pruning_effects/execution/06_set_compare.ipynb`.
- After stage 1: run 02/02_best_method -> put top-2 in `configs/set_compare.yaml` stage2.top_methods (commit) ->
  stage 2 (`RUN_STAGE2=True`) -> 02/03, 02/04 -> fill `docs/STATUS.md` "Nov 29 set-B results".
- Runner: `scripts/run_notebook.sh <nb> [NAME=VALUE ...]`; logs `execution_results/logs/notebook_runs/`.

## In progress (older)
- Hermes pp-x (set_compare package + execution/06), pp-01 (02/01 set-A pruning live), then pp-03 (needs pp-x).
- Inara: `00_dataset_prep/01_set_a` running.

## Run plan (Inara)
1. 00: 01_set_a -> 02_set_b -> 04_verifiers -> 03_set_c -> 05_datasets (CPU)
2. 01: 01_load_model, 03_loop_set_a, 02_thinking (GPU live) ; 04, 05, 06 (CPU)
3. 02: 01_pruning_one_example (GPU live) ; execution/06_set_compare stage 1 (GPU, big) ; 02_best_method -> pick top-2
   into configs/set_compare.yaml ; stage 2 ; 03, 04 (CPU)
4. 01/execution/04_thinking_run set B (GPU, ~1.6 h) if time.

## Open issues
- `headroom_gate.py` reads `mvp/grid_b8_padded` instead of `result_path` (not fixed).
- `02_thinking` Step-3 has ~30 lines of logic in a cell (should move to a helper).
- `docs/ai_context/API_REFERENCE.md` "used by" columns stale project-wide.
- Docs restructure (phases / vision / work done / results) not started.
