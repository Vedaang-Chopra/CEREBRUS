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
1. `01_datasets`: which datasets we have, items and results per dataset (a plain table read from the saved files).
2. `02_verifiers`: does each dataset's grader work (right answer passes, wrong answer fails). Judge datasets: a
   small cell that calls the judge at `localhost:8001` on the Mac.

## Step 2: `01_looping` (full image only)
1. `01_load_model`
2. `02_thinking`
3. `03_loop_one_example`
4. `04_loop_results`: accuracy and cost by task.
5. `05_loop_signals`: the existing signals notebook, simplified.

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
