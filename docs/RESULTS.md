# Verified results

Updated Nov 29, 2026. These are reported run results, not a claim that every analysis has been independently re-audited. Set-B means 32 development items per dataset; accuracy is averaged over 30 rule-graded datasets unless stated otherwise. No confidence intervals are reported for the Set-B aggregate tables. See [STATUS](STATUS.md) for live state and phase READMEs for methods.

## Phase 00 — Datasets

- Set A: 2 items per dataset; Set B: up to 32 dev items per dataset across 32 datasets. Set C is a draft of 2,176 rows drawn from dev IDs, not approved for training. Source: `docs/00_datasets/README.md` and `docs/prompts/handoff_nov29_morning.md`. Caveat: Set C may leak evaluation items; it is not plug-compatible with the current `lora_train` teacher/trainer path.
- Verifier checks completed; judge-graded VisionThink/BabyVision rows are excluded from headline grades. ChartQA uses `correct_clean` in the relevant training path. Source: `docs/00_datasets/README.md`; see `docs/00_datasets/evaluation.md` and `docs/00_datasets/grader_spotcheck.md` for limits.

## Phase 01 — Looping

Set-B full-image loop grid, k=1, mean over 30 rule-graded datasets:

| Metric | R=1 | R=3 | R=5 | Best R |
|---|---:|---:|---:|---:|
| Accuracy (%) | 51.2 | 60.1 | 60.4 | 62.4 |
| Mean GFLOPs/item | 2332 | 4193 | 6059 | — |
| Batch-1 latency (ms; GQA/TextVQA) | 450 | 994 | 1539 | — |

Source: `docs/STATUS.md`, “Looping (01), full image (k = 1)”; detailed phase source `docs/01_looping/README.md`. Caveats: 32 items per dataset (one item ≈3.1 points); best R is selected and scored on the same items, so optimistic. R=3 thinking comparison at current configuration is unavailable; existing `nb04` uses res512.

The phase README reports Set-B grid coverage of 32 datasets and 480 rows per dataset. This establishes saved coverage, not a reviewed analysis for every dataset. Source: `docs/01_looping/README.md` and `docs/session_state.md`.

## Phase 02 — Pruning

### Set-B pruning at R=1 (DivPrune)

| Mean accuracy over 30 datasets (%) | k=1 | k=0.5 | k=0.25 |
|---|---:|---:|---:|
| Accuracy | 51.2 | 45.1 | 39.1 |

### Set-B method comparison at R=1

| Method | k=0.25 | k=0.5 | Mean |
|---|---:|---:|---:|
| none (full image, k=1) | — | — | 51.2 |
| **lowres** | **43.4** | **49.9** | **46.6** |
| divprune | 39.1 | 45.1 | 42.1 |
| rediprune | 38.4 | 45.7 | 42.0 |
| random | 36.8 | 44.2 | 40.5 |
| uniform | 36.9 | 43.6 | 40.2 |
| visionzip | 36.4 | 43.3 | 39.8 |
| crisp_lite | 36.2 | 43.1 | 39.7 |
| text_mean | 33.8 | 40.1 | 37.0 |

Source: `docs/STATUS.md`, “Pruning at R = 1” and “Pruning method choice (02/02)”; also `docs/02_pruning/README.md`. Stage 1 comprised 14,336 rows. Caveat: 32 items per dataset; no CIs. On an older GQA/TextVQA S5 run (n=100, R=3), VisionZip was selected; Set B does not confirm that choice.

### Set-B pruning × loops: lowres and DivPrune

Mean accuracy over 30 rule-graded datasets (%); GFLOPs/item in parentheses.

| Input | R=1 | R=2 | R=3 | R=4 | R=5 |
|---|---:|---:|---:|---:|---:|
| full image (k=1) | 51.2 (2320) | 56.2 (3255) | 60.1 (4195) | 59.3 (5135) | 60.4 (6074) |
| lowres k=0.5 | 49.9 (1669) | 52.9 (2402) | 55.8 (3136) | 56.3 (3873) | 56.1 (4614) |
| lowres k=0.25 | 43.4 (1360) | 46.2 (1992) | 47.9 (2628) | 48.0 (3263) | 48.4 (3900) |
| divprune k=0.5 | 45.1 (1923) | 46.8 (2654) | 48.6 (3387) | 48.2 (4122) | 47.9 (4863) |
| divprune k=0.25 | 39.1 (1725) | 41.8 (2355) | 43.3 (2987) | 43.3 (3621) | 42.0 (4256) |

Source: `docs/STATUS.md`, “Pruning x loops (02/03)”; phase source `docs/02_pruning/README.md`. Stage 2 comprised 8,192 rows. Caveats: 32 items per dataset; means over 30 rule-graded datasets; no CIs. Loops help, mostly by R=3. At matched compute lowres can match or beat full image only at tight budgets; around 4.2 TFLOPs full-image R=3 (60.1%) beats every pruned cell (best 56.3%). DivPrune+loops is dominated by lowres+loops in this comparison.

**Compute discrepancy:** the looping table reports full-image R=1 as **2332 GFLOPs**; the pruning×loops table reports **2320 GFLOPs**. Both source values are retained; do not silently reconcile them.

## Phase 03 — Controller

- Layer-17 hidden state predicts current correctness on GQA/TextVQA (AUROC 0.76 and 0.78); prediction of whether more looping fixes a wrong answer is weak (within-task AUROC 0.54, 95% CI 0.41–0.68; eval n=349). Source: `docs/03_training_adaptor/README.md` and `docs/03_training_adaptor/hypothesis_checks.md`. Caveat: small task samples and limited transfer evidence.
- Interim stop-gate comparison: 0 clear wins, 8 unclear comparisons, 9 clear losses against simple rules, using the review's 95% CI criterion. Source: `docs/03_training_adaptor/README.md`; detailed basis: `docs/03_training_adaptor/gate_signal_review.md`. Not evidence of a learned-gate win.
- Best interim probe-threshold variant was −1.7 points versus best fixed R per task (95% CI −4.8 to 1.4). Source: `docs/03_training_adaptor/gpt_brief_nov28.md` and `docs/03_training_adaptor/README.md`. Exploratory: threshold selected after seeing the results.
- Grounding capture (95 items: ScreenSpot 32, V* 32, AndroidControl 31): grounding rules achieved 44–47% at 3.6–3.7 passes, versus fixed R=3 at 51.6% and 3 passes. Source: `docs/03_training_adaptor/grounding.md` and phase README. Exploratory, small sample; gold boxes are unavailable at inference.
- Stage B capture is built and CPU-tested but not run on GPU; phase 03 notebooks have not been audited/run. Source: `docs/03_training_adaptor/README.md`.

## Phase 04 — Post-training encoder

No verified S8/S9 training, S10 evaluation, QAFE, or PT-3 performance result is reported. PT-1 code/config readiness is not a training result. Source: `docs/04_post_training_encoder/README.md` and `docs/04_post_training_encoder/adaptor_readiness.md`. GPU smoke, memory, and speed remain unmeasured. Set C's intended role and student compressor are undecided.
