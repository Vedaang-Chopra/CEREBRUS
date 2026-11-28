# Status — where we are and what is next

Updated by main-discussion. Last update: **Fri Nov 27, 2026, 22:30 EST**.
**How to build:** `docs/DEC3_MVP.md` (stages S0–S17) until Dec 3; the controller (S11–S14) now follows
`docs/notes/controller_roadmap.md` step by step. Decisions: `docs/decisions.md`. Tasks + verifiers:
`docs/notes/task_catalog.md`.

**Scope for Dec 3:** S0–S7 + S11–S14 on the frozen model (the controller: Ouro-style "stop looping" + AdaptVision-style
"ask for more image"). Post-training (S8–S10) after Dec 3.

## Compute (Nov 27)
- Inara is down (power cut); **PACE-ICE** runs everything: project `~/scratch/projects/cerebrus`, extra datasets
  `~/scratch/projects/cerebrus_extra`, env `~/scratch/envs/adaloop`, all HF caches in `~/scratch`. Scratch ~285/300 GB.
- Access: Vedaang opens a control socket (password + Duo); agents use it. Login node: `pace` (login-ice).
- Running/queued: batch job **7392663** (H200, 8 h): multi-turn rest → Cauldron (17 sets) → grid noise re-run →
  full 08b grid → upfront features. Interactive H200 7360966 (~02:10), 2×H100 7360986 (~05:40).
- GPU helper: `scripts/pace/gpu_request.sh status | plan <profile> | submit <profile>` (submit = Vedaang's yes).

## Stages

| Stage | State |
|---|---|
| S0–S3b | done (model load, loop control, thinking off, positions, pass state bit-exact) |
| S4–S5 | done: **DivPrune** frozen (nb07 on PACE: mean 65.3 / 62.1 / 61.6 / 51.4 at k = 100 / 75 / 50 / 25%) |
| S6 | FLOPs model done; KV cache MB table done |
| S7 | **main grid done** (1,280 items × 15 cells, hash 9a2efe447ebd); noise re-run in 7392663; 08b complex sets: 32-item probe done, full grid in 7392663 |
| S8–S10 | after Dec 3 (data design in `notes/post_training_data.md`; Cauldron items need the S8 hash check) |
| S11–S14 | v1 trained, does **not** beat best_fixed (57.3 vs 58.5 at 0.5 × cost); redesign by `controller_roadmap.md` phases 1–6 |
| S15–S17 | not started |

## Controller roadmap progress
| Phase | State |
|---|---|
| 1 task catalog + verifiers | 32 tasks with data + verifier; ChartQA `correct_clean`; spot-check done |
| 2 loops at 100% tokens | 32-item probes for most tasks; rest overnight |
| 3 DivPrune 10/25/50/75/100 × R | 25/50/100 only; 10/75 not built |
| 4 inspection | one needs-loop item per task + 32 summary items; notebooks `03_training_adaptor/02_loop_inspection` (one sample) and `03_loop_signals` (batch) |
| 4b grounding / 4c key patches | capture script ready, not run; 4c proposed |
| 5 loop gate | waits for 1–4 |
| 6 vision tokens vs loops | waits |

## Results so far (headline numbers; details in decisions.md)
- Loops help pointing, reasoning, counting, multi-image and agent tasks (R1 → R3: ScreenSpot +34, MMStar +19, CLEVR
  +15, MathVista +12, MuirBench +9, AndroidControl +12); not yes/no, charts, documents. Gains stop at R = 3.
- Image fraction matters most for documents, charts, pointing.
- On GQA/TextVQA 86% of items need no decision; 6% need looping.
- Layer-17 h_last predicts "correct now" (AUROC 0.76–0.82) far better than confidence scalars.
- "Stop when the answer repeats" = R = 3 accuracy with 22% fewer passes.

## Open decisions (Vedaang)
- Freeze ~13 tasks for the paper (list in `controller_roadmap.md` → Open items).
- Add the "best fixed R per task" baseline.
- Approve the next GPU job: `scripts/pace/loop_capture.sbatch` (grounding + never/always items, ~25–50 min H200),
  plus Phase 4c (key-patch maps + cut test) if wanted.
- nb01 startup cell fix (ROOT undefined); PACE cleanup of old flat notebooks; git push.
- `configs/prereg.yaml` sentence before the test split is touched.

## Notebooks
`notebooks/01_basic_load/`, `02_pruning_effects/`, `03_training_adaptor/`, `04_post_training_encoder/`
(see `notebooks/README.md`). New GPU work is a script that saves data; notebooks only read saved data and run on the Mac.
