# AdaLoop-VLM status

Updated Nov 29, 2026. This is the project entry point. The Dec 3 build follows `docs/DEC3_MVP.md`; `docs/IMPLEMENTATION.md` is the full-project master reference.

## Vision

AdaLoop-VLM uses a weight-shared vision-language model whose middle block runs repeatedly.
After each pass, the loop state can choose to exit, loop again, or look again for visual evidence.
The research measures answer accuracy against FLOPs and measured latency, with safety evaluations.
The frozen-model work establishes when more loops or more image tokens help.
Post-training has three parts: PT-1 LoRA-insert/adaptor, PT-2 the question-aware encoder (QAFE), and PT-3 joint reinforcement learning.
The goal is to test whether these choices improve the accuracy-cost trade-off over fixed budgets and simple rules.
Sources: `AGENTS.md`; `docs/IMPLEMENTATION.md`; `docs/DEC3_MVP.md`.

## Phases

| Phase | Notebooks folder | DEC3_MVP stages | Main question | Status | Results |
|---|---|---|---|---|---|
| 00 Datasets (sets A/B/C) | `notebooks/00_dataset_prep/` | S1, S3; C supports S8–S10 | Are datasets, splits, and verifiers ready? | Running: A/B built or running; C counts await approval | `execution_results/sets/`; `docs/session_state.md` |
| 01 Looping (full image) | `notebooks/01_looping/` | S0–S3b, S6–S7 | Do full-image answers improve with more passes, and what do passes cost? | Running: Set-B grid verified; analyses and remaining runs in progress | `execution_results/`; `docs/session_state.md` |
| 02 Pruning | `notebooks/02_pruning_effects/` | S4–S6, S7 | Which pruning method should be used, and how do pruning and loop count interact? | Running: DivPrune is the existing frozen method; Set-B comparison is planned/in progress | `execution_results/`; `docs/notes/compression_baselines.md` |
| 03 Training adaptor | `notebooks/03_training_adaptor/` | S11–S15 | Can a controller stop, loop, or look better than fixed settings and simple rules? | Next: build set C, then post-train the adaptor; controller redesign follows the evidence | `execution_results/`; `docs/notes/gate_signal_review.md` |
| 04 Post-training encoder | `notebooks/04_post_training_encoder/` | S8–S10 | Can QAFE select useful visual evidence, and can joint training improve the trade-off? | Next, after adaptor data/training work | `execution_results/`; `docs/03_encoder/` |

The stage mapping is a practical grouping of DEC3_MVP's S0–S17 sequence into the current notebook phases. DEC3_MVP also has S16 results and S17 reproduction deliverables, which span the phases rather than forming a separate experiment folder. Sources: `docs/DEC3_MVP.md`, `notebooks/README.md`, `docs/session_state.md`.

## Work done

- **Nov 29, 2026:** Dataset preparation and notebook restructure on `agent/restructure`: commits `303c5f5` (00 dataset prep), `97d1b0e` (01 looping and restored set keys), `1dcc403` (restored checks, loop inspection, and pruning analysis), and `affa135` (notebook runner). Inara was reported at `affa135`. Source: `docs/session_state.md`.
- **Nov 29, 2026:** Set-B full-image DivPrune grid verified for all 32 datasets: 480 rows per dataset across k = 0.25, 0.5, 1.0 and R = 1..5. Set-B method comparison is a separate new run; it is not yet reported complete. Source: `docs/session_state.md`.
- **Nov 28, 2026:** Review of controller evidence found no demonstrated learned-gate advantage over simple rules. The current review recommends treating a learned gate as an open test, not an established win. Sources: `docs/notes/gate_signal_review.md`; `docs/notes/gpt_brief_nov28.md`.
- **Nov 28, 2026:** Loop benefits were observed on some pointing/reasoning tasks, while gains were weak or absent on yes/no, chart, and document tasks; estimates from 32-item task samples have wide uncertainty. Source: `docs/notes/gate_signal_review.md`.
- **Nov 27, 2026:** Restructure plan set the four experiment phases, separated model-running execution notebooks from CPU analysis notebooks, and left set C pending approval. Source: `docs/notes/restructure_plan.md`.

## Current results

- The Set-B looping grid is verified complete for 32 datasets: DivPrune at k = 0.25, 0.5, 1.0 and R = 1..5, with 480 rows per dataset. This establishes the saved grid coverage, not that every analysis notebook has been reviewed. Source: `docs/session_state.md`.
- In small loop re-runs, ScreenSpot, MMStar, and CLEVR showed repeatable R1-to-R3 improvements; several other task changes were close to the run-to-run variation. The 32-item samples are not precise per-task estimates. Source: `docs/notes/gate_signal_review.md`.
- The layer-17 state predicts whether the current answer is right on GQA and TextVQA (AUROC 0.76 and 0.78), but prediction of whether more looping will fix a wrong answer is weak (within-task AUROC 0.54 across tasks; CI 0.41–0.68). Sources: `docs/notes/gate_signal_review.md`; `docs/notes/gpt_brief_nov28.md`.
- At k = 1, the interim gate comparison reports **0 clear wins, 8 unclear comparisons, and 9 clear losses** for the learned gate against simple rules, using the review's 95% confidence-interval criterion. This is not evidence that the gate wins. Source: `docs/notes/gate_signal_review.md` (gate steps 1–3, interim, without t1; comparison table and text).
- The Nov 28 brief reports the best interim probe-threshold variant at **−1.7 points** versus best fixed R per task (95% CI −4.8 to 1.4); the comparison is exploratory because the threshold was selected after seeing those results. Source: `docs/notes/gpt_brief_nov28.md`.
- No Set-B pruning-method result is claimed here; the method comparison is a new run identified in the session state. Source: `docs/session_state.md`.

## Nov 29 set-B results (filled after the runs)

Data: set-B grid on Inara (`api.load_b_grid`), 32 dev items per dataset, DivPrune selector, R = 1..5.
30 of 32 datasets have rule grades (judge-only sets left out; babyvision has 10 graded items). Accuracy in %.
"Best R" is the best of R = 1..5 on the same items, so it is an optimistic upper bound, not a policy.
Computed by main-discussion on Inara, Nov 29 05:20 EST; per-dataset table in `notebooks/01_looping/04_loop_results.ipynb`
(executed) and `notebooks/02_pruning_effects/03_pruning_with_loops.ipynb`.

### Looping (01), full image (k = 1)
| Mean over 30 datasets | R=1 | R=3 | R=5 | best R |
|---|---|---|---|---|
| Accuracy | 51.2 | 60.1 | 60.4 | 62.4 |
| Mean GFLOPs per item (`04_loop_results` Step-4) | 2332 | 4193 | 6059 | — |
| Batch-1 latency, ms (Inara timing, GQA/TextVQA) | 450 | 994 | 1539 | — |

- R=1 -> R=3 adds about 9 points on average for 1.8x FLOPs and 2.2x latency; R=5 adds almost nothing over R=3.
- Largest gains R1 -> best: screenspot 18.8 -> 53.1, figureqa 62.5 -> 87.5, tabmwp 40.6 -> 59.4, mmstar 53.1 -> 71.9,
  iconqa 71.9 -> 90.6, finqa 15.6 -> 31.2. No gain: pope (75.0 at R=1 is best), geomverse (9.4 flat).
- 32 items per dataset: one item = 3.1 points, so per-dataset differences below ~10 points are noise-level.

### Pruning at R = 1 (DivPrune)
| Mean over 30 datasets | k=1 | k=0.5 | k=0.25 |
|---|---|---|---|
| Accuracy at R=1 | 51.2 | 45.1 | 39.1 |

- Halving the image tokens costs about 6 points; keeping a quarter costs about 12. Text/table/OCR tasks lose most
  (robut_wtq 18.8 -> 3.1, tabmwp 40.6 -> 9.4, hitab 31.2 -> 9.4, ocrbench 65.6 -> 34.4 at k=0.25).

### Pruning x loops (02/03)
- At k=0.25 the best R reaches 45.7 on average: loops win back about half of the 12 points pruning lost, but stay
  below the full image at R=1 (51.2).

### Pruning method choice (02/02)
- Running: set-B method comparison stage 1 (8 methods x k 0.25/0.5 x R=1, 14,336 new rows), see
  `notebooks/02_pruning_effects/execution/06_set_compare.ipynb`. Filled after the run.

## Compute

- **Inara is back and is the main host:** 8 × A40; repository `/coc/scratch/vchopra/cerberus_v2`, branch `agent/restructure`.
- HF cache: `/coc/scratch/vchopra/learning_env/Deep-Learning/model_training/.hf`.
- Notebook runner: `scripts/run_notebook.sh`; runs are tracked in `execution_results/logs/notebook_runs/`.
- PACE-ICE is secondary. Use it only as needed under the project's run-approval rules.
- Source for host, paths, branch, and runner: `docs/session_state.md`. The GPU count is also stated in the Nov 29 run context supplied for this update.

## Next

1. Get approval for the proposed set-C counts; the `03_set_c` notebook is counts-only and does not build data before approval.
2. Build set C after approval.
3. Post-train the adaptor in `notebooks/03_training_adaptor/`; use its saved results to decide the controller path.

For notebook status and execution instructions, see `notebooks/README.md`. For the controlling build sequence, see `docs/DEC3_MVP.md`.
