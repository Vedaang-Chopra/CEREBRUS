# Phase 02: Pruning
This phase asks which visual-token reduction method preserves answers and when looping compensates for fewer tokens.
Notebooks: `notebooks/02_pruning_effects/` · DEC3 stages: S4–S6, S7 · IMPLEMENTATION steps: 1.2, 3–5

## 1. Why this phase
The project vision in `docs/STATUS.md` trades visual evidence against repeated computation. This phase compares smaller-resolution inputs and token selectors, then measures how each interacts with loop count. Its results inform the student input for later post-training and the controller's budget choices.

## 2. How it is built
| Step | Notebook | Code (`adaloop.api` names / module) | Config | Output (`execution_results/...`) |
|---|---|---|---|---|
| Check pruning methods on one example | `notebooks/02_pruning_effects/01_pruning_one_example.ipynb` | `inspect_pruning_selectors`, `compress`, `generate_answers`, `score` | `configs/mvp.yaml` | Notebook output |
| Compare set-B methods, stage 1 and selected methods at R=1..5, stage 2 | `notebooks/02_pruning_effects/execution/06_set_compare.ipynb` | `comparison_cells`, `run_comparison`, `pick_winner` | `configs/set_compare.yaml` | `execution_results/02_pruning/set_compare/` |
| Choose best method from saved results | `notebooks/02_pruning_effects/02_best_method.ipynb` | `pareto_front`, `read_results`, `pick_winner` | `configs/set_compare.yaml` | `execution_results/02_pruning/set_compare/` |
| Analyze pruning x loops | `notebooks/02_pruning_effects/03_pruning_with_loops.ipynb` | `load_b_grid` | `configs/mvp.yaml` | `execution_results/` saved grid and comparison rows |
| Report broader pruning results | `notebooks/02_pruning_effects/04_pruning_results.ipynb` | `load_grid`, `cell_table`, `headroom_table` | `configs/mvp.yaml` | `execution_results/` saved result tables |

Run a one-example check before a full comparison. Set-B stage 1 compared 8 methods at k=0.25 and 0.5 at R=1; stage 2 compared lowres and DivPrune across R=1..5. `BATCH_SIZE` is set in `execution/06_set_compare.ipynb` after an A40 out-of-memory event at batch 8. GPU work runs in the execution notebook; analysis notebooks read saved results.

## 3. Status (Nov 29, 2026)
| Item | State | Evidence |
|---|---|---|
| One-example pruning check | Done (verified) | Nov 29 handoff; `notebooks/README.md` |
| Set-B stage 1 and stage 2 | Done (verified) | `docs/STATUS.md`; `execution_results/02_pruning/set_compare/` |
| Best-method analysis | Done (verified) | `docs/STATUS.md` §“Pruning method choice (02/02)” |
| Pruning x loops | Done (verified) | `docs/STATUS.md` §“Pruning x loops (02/03)” |
| Frozen-method pick | Historical pick changed by Set B | `compression_baselines.md`; `docs/STATUS.md` |

## 4. Results
At R=1, mean accuracy over 30 rule-graded datasets was 51.2% for full image (k=1), 45.1% for DivPrune k=0.5, and 39.1% for DivPrune k=0.25. In the Set-B method comparison at R=1, lowres scored 43.4% at k=0.25 and 49.9% at k=0.5 (mean 46.6%); DivPrune scored 39.1% and 45.1% (mean 42.1%). In the top-method loop comparison, lowres k=0.5 scored 49.9%, 52.9%, 55.8%, 56.3%, and 56.1% at R=1..5; full image scored 51.2%, 56.2%, 60.1%, 59.3%, and 60.4%. Source: `docs/STATUS.md` sections “Pruning at R = 1”, “Pruning x loops”, and “Pruning method choice”. Caveats: 32 items per dataset; means cover 30 rule-graded datasets; no confidence intervals. DivPrune was frozen Nov 27 from S5 GQA/TextVQA evidence, but Nov 29 Set B ranks lowres first. `configs/train_lora.yaml` still uses DivPrune.

## 5. Missing and next
- Vedaang decides whether to change the adaptor's DivPrune student input to lowres.
- Treat the earlier DivPrune freeze as historical, not as confirmation from the broader Set-B comparison.
- Interpret equal-compute comparisons with the table's stated budgets and caveats; above about 3 TFLOPs/item, full image plus loops performs better in the reported comparison.

## 6. Notes in this folder
| File | What it holds | Current or history |
|---|---|---|
| `compression_baselines.md` | Method implementations, deviations, protocols, and comparison record | Current technical record; includes superseded Nov 27 pick |
