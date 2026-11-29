# Project status — Nov 29, 2026 (docs updated afternoon; run facts from ~08:30 EST)

Dec 3 paper build: `docs/DEC3_MVP.md`. Full-project reference: `docs/IMPLEMENTATION.md`. Results and caveats: `docs/RESULTS.md`.

| Phase | State | One-line result | Guide |
|---|---|---|---|
| 00 Datasets | Done (notebooks passed) | Sets A/B built; Set C draft awaits decision. | [Phase 00](00_datasets/README.md) |
| 01 Looping | Done with caveat | Set-B full-image results: accuracy 51.2% at R=1, 60.1% at R=3; current-config thinking run missing. | [Phase 01](01_looping/README.md) |
| 02 Pruning | Done (Set-B comparison) | Lowres leads method comparison; full-image loops win above about 3 TFLOPs. | [Phase 02](02_pruning/README.md) |
| 03 Controller | Not audited/run; earlier results interim | Existing tests show no demonstrated learned-gate win; Stage B capture not GPU-run. | [Phase 03](03_training_adaptor/README.md) |
| 04 Post-training encoder | Not started | PT-1 readiness only; no S8/S9 GPU results. | [Phase 04](04_post_training_encoder/README.md) |

## Current focus (Vedaang, Nov 29 afternoon)
QAFE first: global low-resolution image tokens + question-relevant high-resolution local tokens → frozen decoder, R = 3 fixed, compared with full-resolution and low-resolution baselines at matched token budgets. Baselines exist at R = 3 (set B: full 60.1, lowres k=0.5 55.8, lowres k=0.25 47.9; `docs/RESULTS.md`). The global + local condition has no code and no results yet. Proposed first step: the training-free D1 foveation test (`docs/04_post_training_encoder/qafe_build_spec.md` S1.2): thumbnail + gold-box crop, thumbnail + question-relevance crop, thumbnail + random crop, at k = 0.25 and 0.5. Awaiting Vedaang's go.

## Next decisions for Vedaang
1. Set C: decide whether it is only a proposed inventory or training data. Current 2,176 draft rows come from dev IDs and risk evaluation leakage; the current trainer accepts `lora_train` items.
2. Adaptor compressor: choose DivPrune or lowres. Set-B favors lowres, but the current training config uses DivPrune.
3. After decisions and approvals, proceed in order: teacher-cache sample, full cache, LoRA checks, one-step and 100-step smoke, then dev evaluation probe. See `docs/04_post_training_encoder/adaptor_readiness.md`.

## Open issues
- `headroom_gate.py` reads `mvp/grid_b8_padded` instead of `result_path`.
- `02_thinking` uses old res512 `nb04` data; current-config P/T batch is not run.
- `02_thinking` Step-3 has about 30 lines of notebook logic; `API_REFERENCE.md` “used by” columns are stale.
- Phase 03 and 04 notebooks are not audited against requests or run.
- `test_pool.py` has 5 errors from an old fixture.

## Compute
Inara is the main host: 8×A40, repo `/coc/scratch/vchopra/cerberus_v2`, branch `main` at `6dbe797`. All 8 GPUs were free at 08:20 EST per the Nov 29 handoff. PACE-ICE is secondary. Follow approvals for GPU/Slurm work. Notebook outputs and logs go under `execution_results/`.

Set-B tables and detailed caveats are in `docs/RESULTS.md`.