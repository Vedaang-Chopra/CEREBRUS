# Project status — Nov 29, 2026

Build priorities and stage criteria: [DEC3_MVP](DEC3_MVP.md). Full-project guide: [IMPLEMENTATION](IMPLEMENTATION.md). Headline measurements and caveats: [RESULTS](RESULTS.md).

| Phase | State | Guide |
|---|---|---|
| 00 Datasets | Sets A/B reported built; Set C draft awaits decision. | [Phase 00](00_datasets/README.md) |
| 01 Looping | Set-B grid reported; current-config thinking comparison missing. | [Phase 01](01_looping/README.md) |
| 02 Pruning | Set-B comparison reported; lowres ranks first. | [Phase 02](02_pruning/README.md) |
| 03 Controller | Interim evidence only; notebooks not audited/run. | [Phase 03](03_training_adaptor/README.md) |
| 04 Post-training encoder | No verified S8/S9 GPU result. | [Phase 04](04_post_training_encoder/README.md) |

## Current focus
QAFE: global low-resolution plus question-relevant high-resolution local tokens, fixed R=3, compared at matched token budgets. This condition has no implementation or result yet. The training-free D1 foveation proposal is in [Phase 04 details](04_post_training_encoder/DETAILS.md#qafe-low-level-build-spec-agent-ready).

## Decisions needed
1. Decide whether draft Set C is only an inventory or training data; its 2,176 requested rows derive from dev IDs and may leak evaluation data.
2. Decide whether the training compressor should remain DivPrune or change to lowres; Set-B favors lowres.
3. Approve the next post-training run sequence in [Phase 04 details](04_post_training_encoder/DETAILS.md).

## Open issues
- `headroom_gate.py` reads `mvp/grid_b8_padded` rather than `result_path`.
- Thinking comparison uses old res512 data; current-config P/T batch is missing.
- API reference “used by” columns may be stale.
- Phase 03/04 notebooks are not audited/run; `test_pool.py` has five errors from an old fixture.

## Compute
Inara is the main host; PACE-ICE is secondary. Follow approval requirements for GPU/Slurm work. Run outputs belong under `execution_results/`.