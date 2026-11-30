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
| Compare compression at k=0.75 and lowres/divprune k × R at k=0.75 | `notebooks/02_pruning_effects/execution/07_kr_and_compress_run.ipynb` | `run_comparison`, `run_grid` | `configs/exp_compress_k075.yaml`, `configs/exp_kr_k075.yaml` | `execution_results/02_pruning/k075/`, `execution_results/02_pruning/kr_k075/` |
| Measure batch-1 latency | `notebooks/02_pruning_effects/execution/08_latency_run.ipynb` | `run_latency_pass` | `configs/exp_latency.yaml` | `execution_results/02_pruning/latency_b1/` |
| Build paper analysis tables and plots | `notebooks/mvp_results.ipynb` | `load_paper_rows`, `accuracy_by_r`, `loop_gain_table`, `transition_table`, `plot_kr_accuracy`, `plot_retention_scatter` | `configs/paper_analysis.yaml` | `execution_results/tables/`, `execution_results/figures/` |

Run a one-example check before a full comparison. Set-B stage 1 compared 8 methods at k=0.25 and 0.5 at R=1; stage 2 compared lowres and DivPrune across R=1..5. `BATCH_SIZE` is set in `execution/06_set_compare.ipynb` after an A40 out-of-memory event at batch 8. GPU work runs in the execution notebook; analysis notebooks read saved results.

## 3. Status (Nov 29, 2026)
| Item | State | Evidence |
|---|---|---|
| One-example pruning check | Done (verified) | Nov 29 handoff; `notebooks/README.md` |
| Set-B stage 1 and stage 2 | Done (verified) | `docs/STATUS.md`; `execution_results/02_pruning/set_compare/` |
| Best-method analysis | Done (verified) | `docs/STATUS.md` §“Pruning method choice (02/02)” |
| Pruning x loops | Done (verified) | `docs/STATUS.md` §“Pruning x loops (02/03)” |
| Frozen-method pick | Historical pick changed by Set B | `DETAILS.md`, compression baselines section; `docs/STATUS.md` |
| k=0.75 compression, k × R, batch-1 latency, paper analysis | Built, smoke pending | Experiment configs and `notebooks/mvp_results.ipynb` |

## 4. Results
The broader Set-B comparison ranks lowres first; the earlier DivPrune pick is historical, and the adaptor config still uses DivPrune. Accuracy trades off against token reduction and loop compute.

See [pruning results](../RESULTS.md#pruning) and [DETAILS.md](DETAILS.md) for numerical results, method definitions, protocols, and implementation deviations.

## 5. Missing and next
- Vedaang decides whether to change the adaptor's DivPrune student input to lowres.
- Treat the earlier DivPrune freeze as historical, not as confirmation from the broader Set-B comparison.
- Interpret equal-compute comparisons with the table's stated budgets and caveats; above about 3 TFLOPs/item, full image plus loops performs better in the reported comparison.

## 6. Notes in this folder
| File | What it holds | Current or history |
|---|---|---|
| `DETAILS.md` | Method implementations, deviations, protocols, and comparison record | Merged technical reference; includes superseded Nov 27 pick |
