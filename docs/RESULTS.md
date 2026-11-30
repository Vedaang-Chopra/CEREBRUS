# Headline results

Updated Nov 29, 2026. These are reported results, not a claim that every analysis was independently re-audited. Set-B summaries average 30 rule-graded datasets, typically 32 development items per dataset; no confidence intervals are reported. Detailed tables and protocols live in the phase [DETAILS](00_datasets/DETAILS.md) files.

## Phase 00 — Datasets
Set A contains 2 items per dataset. Set B contains up to 32 development items per dataset across 32 datasets. Set C is a draft inventory of 2,176 rows derived from dev IDs; it is unapproved and may leak evaluation items. Verifier checks are reported complete; judge-graded VisionThink/BabyVision rows are excluded from headline grades. ChartQA cleaning changed the reported score from 31% to 78–84%; training uses `correct_clean`. See [dataset details](00_datasets/DETAILS.md).

## Phase 01 — Looping
At full image (k=1), reported accuracy is 51.2%, 60.1%, and 60.4% at R=1, 3, and 5; selected best-R accuracy is 62.4%. Mean cost is 2,332, 4,193, and 6,059 GFLOPs/item at R=1, 3, and 5; batch-1 latency is 450, 994, and 1,539 ms. Coverage reports 32 datasets and 480 rows per dataset; this is saved coverage, not a full reviewed analysis. Small per-dataset samples make best-R optimistic. Current-configuration thinking comparison is missing. See [looping details](01_looping/DETAILS.md).

## Phase 02 — Pruning
At R=1, lowres leads the method comparison: mean 46.6% across k=.25/.5, versus 42.1% for DivPrune; stage 1 contains 14,336 rows. Stage 2 contains 8,192 rows. The pruning × loop comparison reports full-image R=3 at 60.1% and lowres's best cell at 56.3%; DivPrune + loops is dominated by lowres + loops in this comparison. No CIs; samples are small. Older GQA/TextVQA results selected VisionZip and are not confirmed by Set B. See [pruning details](02_pruning/DETAILS.md) for method and per-cell tables.

**Compute discrepancy:** full-image R=1 is reported as **2,332 GFLOPs** in the looping results and **2,320 GFLOPs** in the pruning × loops results. Both source values are retained; do not reconcile silently.

## Phase 03 — Controller
Layer-17 state AUROC for current correctness is 0.76/0.78 on GQA/TextVQA; predicting whether more loops fix an error is weak (AUROC 0.54, 95% CI 0.41–0.68, n=349). Interim stop-gate comparison: 0 clear wins, 8 unclear, 9 clear losses. The best interim probe-threshold variant was −1.7 points versus best fixed R per task (95% CI −4.8 to 1.4; threshold selected after seeing results). Grounding capture (95 items: ScreenSpot 32, V* 32, AndroidControl 31) reports 44–47% at 3.6–3.7 passes versus fixed R=3 at 51.6%. These are exploratory/interim findings, not a learned-gate win. Stage B capture is CPU-tested but not GPU-run. See [controller details](03_training_adaptor/DETAILS.md).

## Phase 04 — Post-training encoder
No verified S8/S9 training, S10 evaluation, QAFE, or PT-3 performance result is reported. PT-1 code/config readiness is not a training result; GPU smoke, memory, and speed remain unmeasured. See [post-training details](04_post_training_encoder/DETAILS.md).
