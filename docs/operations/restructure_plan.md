# Notebook rewrite plan (Nov 28, 2026, 21:00 EST)

Approved by Vedaang: "Yes keep a simple plan, rewrite all notebooks properly. The dataset check etc. have to be
added, no gpu runs are needed. keep them simple." This replaces earlier versions (see git history).

## Job
Rewrite all notebooks so that each one is simple, short and answers one question.

## Rules
- Each notebook: question, data, one real example, result, what we learned.
- Notebooks read saved results. Only `execution/` runs the model on many items.
- Reuse existing code. Small helpers for one folder go in its `src/`; the core stays in `adaloop/`.
- No GPU runs, no server sync, no push, no deletions.
- Vedaang runs and tests the notebooks. Agents do static checks and CPU tests only.
- Branch `agent/restructure` (folder `../cerebrus-restructure`), one folder at a time. Stop and report after each.
- Hermes only (profile `cerberus`): `gpt-5.6-terra` writes, `gpt-6-luna` audits. Two failures on a task: stop.

## Step 1: `00_dataset_prep`
1. `01_set_a`: build and view the first two dev items from every manifest; save `A.jsonl`.
2. `02_set_b`: build and view up to 32 dev items per manifest; confirm Set A ids are prefixes; save `B.jsonl`.
3. `03_set_c`: show available and proposed training counts only; build after Vedaang approves.
4. `04_verifiers`: read `A.jsonl`, check every deterministic grader, and optionally call the Mac-local judge.
5. `05_datasets`: inventory datasets, split sizes, graders and saved-grid coverage.

## Step 2: `01_looping` (full image only)
The approved `AGENTS.md` exception allows quick Set-A checks to run live in a main notebook behind `RUN_LIVE`; Set A has two dev items per dataset. Execution notebooks check a Set-A sample before Set-B full runs. GQA/TextVQA grid runs use 128 dev items per dataset; loop captures cover 11 curated tasks plus GQA and TextVQA. Set C is not built.

1. `01_load_model`: one-item model and loop-control check.
2. `02_thinking`: one-item prompt check; batch rows come from `execution/04_thinking_run`.
3. `03_loop_set_a`: live Set-A loop effects at full image resolution (`RUN_LIVE`).
4. `04_loop_results`: accuracy and cost by task from saved results.
5. `05_loop_signals`: pass-signal analysis from saved features.
6. `execution/01_grid_run`, `02_loop_captures`, `03_cost_timing`, `04_thinking_run`: Set-A sample first, then configured Set-B full runs.

## Step 3: `02_pruning_effects`
1. `01_pruning_one_example`
2. `02_best_method`
3. `03_pruning_with_loops`
4. `04_pruning_results`

## Step 4: `03_training_adaptor`
1. `01_stop_or_loop`
2. `02_stop_loop_look`
3. `03_low_k_and_grounding`

## Step 5: `04_post_training_encoder`
Simplify the three existing notebooks. No new experiments.

## Not part of this job
Dataset ledger system, judge hand-label study, results clean-up, GPU runs, PACE folder merge, run safeguards,
per-loop latency code, `AGENTS.md` changes without Vedaang's OK. Each can be a separate task later.
