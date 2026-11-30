# Figures and tables plan (Dec 3 paper)
> Status (Nov 29, 2026): figure plan; notebook paths were reorganized into phase folders. Current state and results: `docs/STATUS.md` and `docs/RESULTS.md`; use phase READMEs for current notebook locations. Planned figures are not evidence of completed results.

Updated Nov 29, 2026: F15-F20 and T7-T8 remain planned items from the controller redesign (`docs/03_training_adaptor/DETAILS.md`, “Controller roadmap”); planned does not mean implemented or generated. Use phase READMEs for current notebook locations and `docs/STATUS.md` / `docs/RESULTS.md` for live status and evidence. The plot-function inventory below is a design snapshot, not a verified current API list.

Every paper figure is made by a notebook, from saved results, through one plotting function in the package.
Notebooks show the figure inline and save it. Small-sample runs save drafts; full runs save the paper version.

**How a figure is made**
- Plot code lives in `adaloop/core/plots/` (one small function per figure: takes a DataFrame, returns a matplotlib `fig`), exposed through `adaloop.api`.
- `api.save_figure(fig, "F05_kr_surface", final=False)` writes PDF + PNG: drafts to `execution_results/figures/`, finals (`final=True`, only from full runs) to `paper/figures/`.
- One shared style (`api.set_paper_style()`): one font, consistent colours per method across all figures (controller, heuristic, each baseline, oracle always the same colour), colour-blind safe, readable at one-column width.
- Tables: `api.save_table(df, "T1_headline")` → CSV + LaTeX in `paper/tables/` (finals) or `execution_results/tables/` (drafts).

## Figures

| ID | Figure | Paper section | Made in | Data | Main / appendix |
|---|---|---|---|---|---|
| F01 | Method diagram: prelude → core pass → controller {exit, loop, look} → coda | Method | hand-made (not a notebook) | — | main |
| F02 | Answer path: parse rate, accuracy, s/item for P (no thinking) vs T (thinking, budget 256); resolution panel from the resolution check | Setup | `01_looping/02_thinking` | nb04 results | appendix |
| F03 | Pass-state check: cosine and answer agreement of pass p (in R=5) vs fresh R=p, per p | Setup (tree assumption) | archived pass-state workflow | nb05 table | appendix |
| F04 | Cost model: FLOPs per (k, R) heatmap; analytic vs measured time ratio | Cost | `01_looping/execution/03_cost_timing` → `scripts/cost_timing.py` | flops + timing | appendix |
| F04b | Prefill time and decode time per step vs visual tokens (all tokens vs random at 0 / 16 / 32 / 64 / 126), per R and batch size | Cost | archived profiling workflow | `execution_results/full_baseline/profile/token_scan_*.jsonl` | appendix |
| F05 | Accuracy vs R at full tokens, per benchmark (the loop-depth sweep) | Measurement | `02_pruning_effects/04_pruning_results` | full baseline | main |
| F06 | Compression Pareto (S5b): accuracy vs GFLOPs, vs kept tokens, vs KV cache bytes (rows: GQA, TextVQA, both); one line per method (random, uniform, text_mean, lowres, crisp_lite, rediprune, divprune, visionzip at k ∈ {10, 25, 50, 75}% and full; `cls_iqr` = TRIM IQR rule on CLS attention at m ∈ {0, 0.5, 1, 1.5, 3}), R=3, Pareto front ringed (`plot_pareto`) | Measurement | `02_pruning_effects/02_best_method` (rows: `execution/04_pareto_sweep`) | `execution_results/mvp/nb07/pareto*` + S5 25 / 50 / 100% rows | main |
| F07 | k × R accuracy surface (heatmap) per benchmark | Measurement | `02_pruning_effects/04_pruning_results` (step 5) | `grid.parquet` | main |
| F08 | Accuracy vs FLOPs for the 15 cells, with the Pareto front | Measurement | `02_pruning_effects/04_pruning_results` (step 5) | `grid.parquet` | main |
| F09 | Headroom: oracle per cost cap vs best fixed vs noise oracle | Measurement | `02_pruning_effects/04_pruning_results` (step 7) | grid + reruns | main |
| F09b | Resolution: accuracy vs visual tokens for 512 / 768 / 1024 px, full and DivPrune at matched tokens | Measurement | `01_looping/02_thinking` (step 5) | `execution_results/mvp/nb04/resolution*` + S5 512 px rows | main |
| F10 | **Iso-cost curves**: controller, heuristic, 4 baselines, oracle (accuracy vs mean FLOPs), headline cost marked | Results (headline) | S14 analysis notebook | `policy_eval.parquet` | main |
| F11 | Base vs LoRA: surface difference (LoRA − base) and controller curve on each | Post-training | S10/S14 notebooks | base + lora grids | main |
| F12 | Policy behaviour: exit-pass and look-rate histograms per benchmark and GQA question type | Analysis | S12/S14 notebook | `policy_eval.parquet` | main |
| F13 | Ablations A1–A6 (bars with CIs) | Ablations | S15 notebook | ablations | main |
| F15 | Accuracy vs R (R = 1..5) per task at k = 100%, one line per task (which tasks gain from loops; gains stop at R = 3) | Measurement (loop effect) | task-variety notebook in `03_training_adaptor/` (to build) | `execution_results/mvp/probe_extra_b8_padded.csv` and the 128-item runs | main |
| F16 | k x R accuracy heatmap per task (k = 10 / 25 / 50 / 75 / 100% x R); k = 10 / 75% cells not built yet | Measurement | `03_training_adaptor/` (to build, after Phase 3) | extra grids | main |
| F17 | AndroidControl step accuracy vs R (per step; R = 1 copies the earlier action 75% of the time) | Measurement (agentic) | `03_training_adaptor/` (to build) | `agentic` run folder | main |
| F18 | Loop-inspection overlays: attention on the image per pass, patch-change map, and readout KL for one Set-A item captured live | Analysis | `01_looping/03_loop_set_a` | Live capture in the notebook; score rows at `execution_results/01_looping/set_a_loops.jsonl` | appendix |
| F19 | Grounding per pass: AIR and lift vs pass for needs-loop vs always / never-right items; AUROC of AIR / lift / align for "correct now" | Analysis (Phase 4b) | `03_training_adaptor/` (to build) | `loop_grounding/` (capture script ready, not run) | main if the hypothesis holds |
| F20 | Key-patch cut test: accuracy keeping the top 25% of patches by the attention map vs DivPrune at the same k vs random (Phase 4c; proposed, not approved to run) | Analysis | `03_training_adaptor/` or `04_post_training_encoder/` (to build) | key-patch maps | appendix |
| F14 | Qualitative examples: image, question, path taken, answers (exit-early correct, look rescued, look wasted, loop helped) | Analysis | S15 notebook | tree + items | appendix |

## Tables

| ID | Table | Made in |
|---|---|---|
| T1 | Headline at 0.5 × cost_ref: accuracy (mean ± std over seeds), Δ vs best fixed, 95% CI, p-value, prereg verdict | S14 |
| T2 | Headroom per benchmark (oracle, best fixed, noise oracle, headroom) | `02_pruning_effects/04_pruning_results` (step 7) |
| T3 | Baselines at matched cost | S14 |
| T4 | Ablations A1–A6 | S15 |
| T5 | Per-question-type accuracy (GQA) | S15 |
| T7 | Per-task loop gain: accuracy at R = 1 / 3 / 5, k = 100%, by task, with n and CI (frozen task list pending) | `03_training_adaptor/` (to build) |
| T8 | Headline with the new baseline: controller vs best fixed vs best fixed R per task vs oracle | S14 |
| T6 | Setup and reproducibility (model, precision BF16, GPUs, hours, seeds, hyperparameters) | S16 |
|| T6 | Setup and reproducibility (model, precision BF16, GPUs, hours, seeds, hyperparameters) | S16 |

### Training-free experiment plots and tables

The IDs below extend the existing plan. They name analysis targets, not completed or measured results.

| ID | Figure / table | Plot or analysis function | Source notebook / data |
|---|---|---|---|
| F05, F15 | Accuracy by loop depth and capability | `plot_accuracy_by_capability` | `mvp_results.ipynb`; loop-depth and noise rows |
| F07, F16 | k × R accuracy surfaces and task heatmaps | `plot_kr_accuracy`, `plot_kr_heatmaps` | `mvp_results.ipynb`; grid and k=0.75 rows |
| F06, F08 | Compression Pareto panels | `plot_pareto_panels` | `mvp_results.ipynb`; compression rows |
| F09 | Headroom by compute cap | `plot_headroom_paper` | `mvp_results.ipynb`; grid and reruns |
| F21 | Evidence-condition accuracy and evidence recall | `plot_evidence_accuracy`, `plot_recall_accuracy` | `04_evidence_patches`; evidence rows |
| F22 | Evidence image, gold box, selected patches, and attention overlay | `plot_evidence_overlay` | `04_evidence_patches`; selected examples |
| F23 | QAFE condition accuracy against vision and total FLOPs | `qafe.api.plot_cost` | `05_qafe_d1`; QAFE D1 rows |
| F24 | QAFE qualitative global view and crop | `qafe.api.plot_qualitative` | `05_qafe_d1`; selected examples |
| T7 | Loop gain by task with confidence intervals | `loop_gain_table` | `mvp_results.ipynb`; loop rows |
| T9 | Evidence accuracy, recall, attention, and cost | `evidence_tables` | `04_evidence_patches`; evidence rows |
| T10 | QAFE matched-budget comparisons and ablations | `qafe.api.qafe_tables` | `05_qafe_d1`; QAFE D1 rows |
| T11 | Controller policies, signal AUROC, and headroom | `controller_tables` | `mvp_results.ipynb`; controller inputs |

## Rules
- A notebook that produces a figure has a `### Step-N:- Figure Fxx` section near the end: build the DataFrame, call the plot function, show it, save it.
- Small-sample notebooks (01–05 series) save drafts only. Paper finals come from full runs.
- Changing a figure means changing its plot function; notebooks stay thin.
