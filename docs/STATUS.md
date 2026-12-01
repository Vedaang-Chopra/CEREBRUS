# Project status — Nov 30, 2026

Build priorities and stage criteria: [DEC3_MVP](DEC3_MVP.md). Full-project guide: [IMPLEMENTATION](IMPLEMENTATION.md). Results report: [RESULTS](RESULTS.md).

| Phase | State | Guide |
|---|---|---|
| 00 Datasets | 11 core datasets grown to 128 dev items (DocVQA 80); capability catalogue; Set B128. Set C draft still awaits decision. | [Phase 00](00_datasets/README.md) |
| 01 Looping | Loop depth R1-R5 on B128 + Set B, reruns for noise: done Nov 30. Current-config thinking comparison missing. | [Phase 01](01_looping/README.md) |
| 02 Pruning | 8 methods at k = .25/.5/.75 (R1) and lowres/DivPrune k x R (R1-R5) on Set B: done Nov 30; batch-1 latency pass done (k = .75 cells missing). | [Phase 02](02_pruning/README.md) |
| 03 Controller | Adaptive-looping analysis (fixed R, stability, confidence, saved controllers, oracle) done Nov 30, exploratory; headroom_gate path fixed. | [Phase 03](03_training_adaptor/README.md) |
| 04 Post-training encoder | Training-free evidence (evidence_v2), QAFE D1 and QAFE ablations (R, share, crop scale, 50% budget) done Nov 30; PT-1 / trained QAFE: Vedaang's workstream, no result yet. | [Phase 04](04_post_training_encoder/README.md) |

## Current focus
Writing the Dec 3 paper from `docs/RESULTS.md`; post-training in parallel (Vedaang, GPUs 4-7).

## Decisions needed
1. Reading of the Oct 1 preregistration margin (2 points absolute vs 2% relative; point estimate vs CI bound) before a verdict is written.
2. Set C role (draft IDs derive from dev; leakage risk) and the adaptor compressor (config DivPrune; Set B favors lowres).

## Open issues
- `04_loop_results` noise columns incomplete (row filter excludes `exp_noise`); the 23-dataset noise-corrected oracle is in `final_nov30/noise_corrected_oracle.csv`. RESULTS section 7 ChartQA uses `relaxed` (7b regraded). Figures are drafts (compression Pareto mixes R; latency panel line order).
- Tiny-model CPU tests fail on Inara where `causal_conv1d` needs CUDA (environment, not code); `test_pool.py` old fixture errors.
- Thinking comparison at current config missing; API reference "used by" columns may be stale.

## Compute
Inara: training-free runs on GPUs 0-3 (two model copies); post-training on 4-7. Run outputs under `execution_results/`; Nov 30 tables pulled to `execution_results/inara_pull/nov30/`.
