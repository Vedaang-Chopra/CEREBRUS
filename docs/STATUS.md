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
| 02 Pruning | `notebooks/02_pruning_effects/` | S4–S6, S7 | Which pruning method should be used, and how do pruning and loop count interact? | Running: DivPrune is the existing frozen method; Set-B comparison is planned/in progress | `execution_results/`; `docs/02_pruning/compression_baselines.md` |
| 03 Training adaptor | `notebooks/03_training_adaptor/` | S11–S15 | Can a controller stop, loop, or look better than fixed settings and simple rules? | Next: build set C, then post-train the adaptor; controller redesign follows the evidence | `execution_results/`; `docs/03_training_adaptor/gate_signal_review.md` |
| 04 Post-training encoder | `notebooks/04_post_training_encoder/` | S8–S10 | Can QAFE select useful visual evidence, and can joint training improve the trade-off? | Next, after adaptor data/training work | `execution_results/`; `docs/04_post_training_encoder/` |

The stage mapping is a practical grouping of DEC3_MVP's S0–S17 sequence into the current notebook phases. DEC3_MVP also has S16 results and S17 reproduction deliverables, which span the phases rather than forming a separate experiment folder. Sources: `docs/DEC3_MVP.md`, `notebooks/README.md`, `docs/session_state.md`.

## Work done

- **Nov 29, 2026:** Dataset preparation and notebook restructure on `agent/restructure`: commits `303c5f5` (00 dataset prep), `97d1b0e` (01 looping and restored set keys), `1dcc403` (restored checks, loop inspection, and pruning analysis), and `affa135` (notebook runner). Inara was reported at `affa135`. Source: `docs/session_state.md`.
- **Nov 29, 2026:** Set-B full-image DivPrune grid verified for all 32 datasets: 480 rows per dataset across k = 0.25, 0.5, 1.0 and R = 1..5. Set-B method comparison is a separate new run; it is not yet reported complete. Source: `docs/session_state.md`.
- **Nov 28, 2026:** Review of controller evidence found no demonstrated learned-gate advantage over simple rules. The current review recommends treating a learned gate as an open test, not an established win. Sources: `docs/03_training_adaptor/gate_signal_review.md`; `docs/03_training_adaptor/gpt_brief_nov28.md`.
- **Nov 28, 2026:** Loop benefits were observed on some pointing/reasoning tasks, while gains were weak or absent on yes/no, chart, and document tasks; estimates from 32-item task samples have wide uncertainty. Source: `docs/03_training_adaptor/gate_signal_review.md`.
- **Nov 27, 2026:** Restructure plan set the four experiment phases, separated model-running execution notebooks from CPU analysis notebooks, and left set C pending approval. Source: `docs/operations/restructure_plan.md`.

## Current results

- The Set-B looping grid is verified complete for 32 datasets: DivPrune at k = 0.25, 0.5, 1.0 and R = 1..5, with 480 rows per dataset. This establishes the saved grid coverage, not that every analysis notebook has been reviewed. Source: `docs/session_state.md`.
- In small loop re-runs, ScreenSpot, MMStar, and CLEVR showed repeatable R1-to-R3 improvements; several other task changes were close to the run-to-run variation. The 32-item samples are not precise per-task estimates. Source: `docs/03_training_adaptor/gate_signal_review.md`.
- The layer-17 state predicts whether the current answer is right on GQA and TextVQA (AUROC 0.76 and 0.78), but prediction of whether more looping will fix a wrong answer is weak (within-task AUROC 0.54 across tasks; CI 0.41–0.68). Sources: `docs/03_training_adaptor/gate_signal_review.md`; `docs/03_training_adaptor/gpt_brief_nov28.md`.
- At k = 1, the interim gate comparison reports **0 clear wins, 8 unclear comparisons, and 9 clear losses** for the learned gate against simple rules, using the review's 95% confidence-interval criterion. This is not evidence that the gate wins. Source: `docs/03_training_adaptor/gate_signal_review.md` (gate steps 1–3, interim, without t1; comparison table and text).
- The Nov 28 brief reports the best interim probe-threshold variant at **−1.7 points** versus best fixed R per task (95% CI −4.8 to 1.4); the comparison is exploratory because the threshold was selected after seeing those results. Source: `docs/03_training_adaptor/gpt_brief_nov28.md`.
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

### Pruning x loops (02/03), set B, top-2 methods (stage 2 done Nov 29 08:15)
Mean accuracy over 30 rule-graded datasets, % (mean GFLOPs per item in brackets; `06_set_compare` rows + set-B grid):

| Input | R=1 | R=2 | R=3 | R=4 | R=5 |
|---|---|---|---|---|---|
| full image (k=1) | 51.2 (2320) | 56.2 (3255) | 60.1 (4195) | 59.3 (5135) | 60.4 (6074) |
| lowres k=0.5 | 49.9 (1669) | 52.9 (2402) | 55.8 (3136) | 56.3 (3873) | 56.1 (4614) |
| lowres k=0.25 | 43.4 (1360) | 46.2 (1992) | 47.9 (2628) | 48.0 (3263) | 48.4 (3900) |
| divprune k=0.5 | 45.1 (1923) | 46.8 (2654) | 48.6 (3387) | 48.2 (4122) | 47.9 (4863) |
| divprune k=0.25 | 39.1 (1725) | 41.8 (2355) | 43.3 (2987) | 43.3 (3621) | 42.0 (4256) |

- Loops help every input; most of the gain is by R=3, R=4-5 add ~0.
- At equal compute, lowres + loops matches or beats the full image only at LOW budgets: ~2.4 TFLOPs ->
  lowres k=0.5 R=2 52.9 vs full R=1 51.2; ~3.2 TFLOPs -> lowres k=0.5 R=3 55.8 vs full R=2 56.2 (tie);
  ~4.2 TFLOPs -> full R=3 60.1 beats every pruned cell (best 56.3).
- DivPrune + loops is dominated by lowres + loops at every budget.
- Implication for the controller / adaptor: "look less, loop more" pays only under a tight budget; above ~3 TFLOPs
  keep the full image and loop. The adaptor config still trains with DivPrune; lowres is the better student input.
- Caveats: 32 items per dataset; means over datasets, no CIs here; "best R" not used in this table.

### Pruning method choice (02/02), set B, R = 1
Stage 1 of `notebooks/02_pruning_effects/execution/06_set_compare.ipynb` (14,336 new rows, done Nov 29 06:00; DivPrune
and k=1 rows from the grid). Mean accuracy over the 30 rule-graded datasets, %:

| Method | k=0.25 | k=0.5 | mean |
|---|---|---|---|
| none (full image, k=1) | — | — | 51.2 |
| **lowres** | **43.4** | **49.9** | **46.6** |
| divprune | 39.1 | 45.1 | 42.1 |
| rediprune | 38.4 | 45.7 | 42.0 |
| random | 36.8 | 44.2 | 40.5 |
| uniform | 36.9 | 43.6 | 40.2 |
| visionzip | 36.4 | 43.3 | 39.8 |
| crisp_lite | 36.2 | 43.1 | 39.7 |
| text_mean | 33.8 | 40.1 | 37.0 |

- lowres (a smaller image, all its tokens) beats every token-selection method on set B, by 4-5 points over
  DivPrune; at k=0.5 it is within 1.3 points of the full image. It is also the cheapest per item in the GQA S5 run
  (1981 vs ~2230 GFLOPs, `02_best_method` Step-2).
- Selection methods are close to `random` (within ~2 points): on set B, which tokens are kept matters less than how
  many. Per-dataset winners: `notebooks/02_pruning_effects/02_best_method.ipynb` Step-3.
- On the older GQA/TextVQA S5 run (n=100, R=3) the saved pick was visionzip; set B (32 tasks) does not confirm it.
- Stage 2 (top-2 = lowres, divprune, x R 1..5): done, see "Pruning x loops".

## Compute

- **Inara is back and is the main host:** 8 × A40; repository `/coc/scratch/vchopra/cerberus_v2`, branch `agent/restructure`.
- HF cache: `/coc/scratch/vchopra/learning_env/Deep-Learning/model_training/.hf`.
- Notebook runner: `scripts/run_notebook.sh`; runs are tracked in `execution_results/logs/notebook_runs/`.
- PACE-ICE is secondary. Use it only as needed under the project's run-approval rules.
- Source for host, paths, branch, and runner: `docs/session_state.md`. The GPU count is also stated in the Nov 29 run context supplied for this update.

## Next (decisions for Vedaang, Nov 29 morning)

Readiness report: `docs/04_post_training_encoder/adaptor_readiness.md` (what the adaptor is, data and training paths, ordered steps).
1. **Role of set C.** The trainer accepts only `lora_train` items (GQA/TextVQA). The draft set C (2,176 items in
   `configs/sets.yaml`) is built from `dev` ids, so training on it would leak eval items. Decide: set C = training
   rows from `ctrl_train`/`lora_train` (needs a loader change), or keep the current GQA/TextVQA `lora_train`.
2. **Adaptor student input.** `configs/train_lora.yaml` compresses with DivPrune; set B says lowres is 4-5 points
   better at the same k. Decide which compressor the adaptor trains with.
3. Then, on GPU: teacher-cache sample -> full teacher cache (4 shards, one per A40 pair) -> LoRA checks ->
   one-step + 100-step smoke (first measured A40 memory/speed) -> eval probe on dev
   (`notebooks/04_post_training_encoder/execution/02-05`).

Executed notebooks with outputs (view on Inara, `/coc/scratch/vchopra/cerberus_v2/notebooks/`): all of 00, 01
(01-06), 02 (01-04); the flagged set-compare run is
`execution_results/notebook_runs/20261129/notebooks/02_pruning_effects/execution/06_set_compare.ipynb`.
For notebook status see `notebooks/README.md`; build sequence `docs/DEC3_MVP.md`.
