# Controller roadmap, step by step (Nov 27, 2026; Vedaang's plan)
> Status (Nov 29, 2026): current design reference, rewritten Nov 29 | live status is in `README.md`.

One problem at a time. Set-B ranks low-resolution input first among tested pruning methods; earlier DivPrune plans below are historical design context, not the current method choice. All reported controller runs use frozen TML-d24-varloop, thinking off unless a phase says otherwise.

## Phase 1: task catalog + verifiers
- One table: dataset | task type | single-turn / multi-turn / multi-image / agentic | answer type | verifier | HF id,
  licence, size | eval-image overlap check | status.
- Every task needs a rule verifier (exact, number with cleaning, mc letter, yes/no, ANLS, OCR contains, point-in-box,
  action match). LLM judge only for free-form, kept out of training until the judge passes validation on hand labels.
- Spot-check per dataset: 10 "wrong" answers next to gold before its labels are used (the ChartQA format bug).
- Categories wanted: plain QA, documents/OCR, charts/tables, math/reasoning, puzzles, spatial, pointing/GUI,
  multi-image, **multi-turn conversation**, **agentic multi-step (tau-bench / SWE-bench style, for VLMs)**.
- Agentic tasks run offline: recorded episodes, gold history teacher-forced, each step graded. Live environments
  (OSWorld, VisualWebArena, AndroidWorld) are out of scope before Dec 3.

## Phase 2: baselines at 100% tokens, loops R = 1..5
- Per task: accuracy at R = 1..5; for multi-turn and agentic also per turn / step and per conversation; tokens and KV
  cache per conversation.
- Screening at 32 items per task; then 128 items on the tasks that show a loop effect.

## Phase 3: DivPrune at k = 10, 25, 50, 75% × R = 1..5
- Adds k = 10% and 75% cells to the existing 25/50/100 (separate config, main grid hash unchanged).
- Output: per task, accuracy over the (k, R) grid.

## Phase 4: inside the loop, one sample per task (notebook 01_looping/03_loop_one_example)
- Layer-17 last-token hidden state per pass, differences between passes, logit-lens answer + KL per pass,
  attention on the image per pass (overlay), which image patches still change.
- Embedding distribution across the 5 passes (notebook 01_looping/06_loop_signals, all items, per task).

## Phase 4b: grounding hypothesis (Vedaang, Nov 27)
"If after pass p the shared block attends to the right image region, strongly enough, the final answer is right."
Per item: gold region G (answer box), visual patches V. Per pass p, layer 17 (also 10, 14), per head and head-mean,
at the last prompt token and at the answer tokens:
- AIR_p = sum_{i in G} a_{p,i} / sum_{i in V} a_{p,i}  (share of image attention in the region)
- lift_p = AIR_p / (|G| / |V|)  (1 = chance; how strongly it focuses there)
- align_p = cos(h_p, mean_{i in G} z_{p,i}) - cos(h_p, mean_{i in V\G} z_{p,i})  (last-token state vs region patch states)
- concentration: entropy over patches; stability: JS(a_p, a_{p-1})
- labels: y_p = correct after the LM head at pass p; fix_p = wrong at p, right at a later pass
Tests: AUROC of AIR / lift / align for y_p; does AIR rise across passes on needs-loop items; a threshold rule.
At inference G is unknown, so G is privileged information: train the gate to predict AIR / lift from h_p as an
auxiliary target, and stop on predicted grounding + stability. Gold regions: ScreenSpot, V*, AndroidControl now;
Visual-CoT (key-region boxes for TextVQA, DocVQA, GQA, VSR, ... train images), GQA scene graphs, TextOCR later.
Attention sinks are removed before AIR is computed.

## Phase 4c: key-patch ground truth (Vedaang, Nov 27; proposed, not approved to run)
Goal: for every question, the patches the model needs. One dataset serves the gate (grounding label) and, after
Dec 3, question-aware pruning / encoder training (which tokens to send to the decoder).
1. Self-teacher map: for items Inkling answers right at k = 100% (R = 2 or 3), save the layer-17 (and 10/14)
   attention over patches, sinks removed. Maps from wrong answers are kept but not used as ground truth.
2. Cut test (the proof): keep only the top 25% of patches by the map and re-ask. Right answer kept = key patches
   confirmed. Compare with DivPrune at the same k: map-guided > DivPrune is the question-aware pruning upper bound.
3. Check against gold boxes (ScreenSpot, V*, AndroidControl; later Visual-CoT, CC BY-NC per its card): does the map
   fall in the box (pointing game / IoU)?
4. Only if self-maps fail: an external teacher (Qwen-VL 32B on one H200, 72B on two GPUs), maps moved to Inkling's
   patch grid through pixel coordinates.
Risk: circularity (map and test from the same model and pass): build maps at R = 3, test the gate at other passes,
validate on independent gold boxes.

## Phase 5: the loop gate (the Ouro half)
- A small gate after each pass of the shared block decides stop / loop, like an MoE router decides experts.
- Train on the Phase-2 data at 100% tokens; inputs: the hidden state + "answer still changing".
- Compare with fixed R = 1/2/3 and the "stop when the answer stops changing" rule, at equal cost.

## Phase 6: vision tokens vs loops (the AdaptVision half)
- Per task, from the Phase-3 grid: does fewer tokens + more loops recover accuracy
  (e.g. 50% at R=3 vs 25% at R=4/5)? Map pruning vs loop trade-off across tasks.
- Only then design and train the "ask for more image" action (upfront choice and/or LOOK; zoom loop task).

## Then
- Prereg sentence, freeze, test set once, paper.

## Historical status snapshot (Nov 27, 22:30)
| Phase | State | Where |
|---|---|---|
| 1 catalog + verifiers | 32 tasks have data + verifier; ChartQA cleaned grader; spot-check done (11 safe; visionthink, BabyVision not) | `task_catalog.md`, `grader_spotcheck.md` |
| 2 loops at 100% | 32-item probes done for 08b, variety, MuirBench, AndroidControl, V*; Cauldron + multi-turn rest in job 7392663 | `execution_results/mvp/probe_extra_b8_padded.csv` |
| 3 k × R | k = 25/50/100 done for probes; k = 10/75 cells not built | — |
| 4 inspection | one needs-loop item per task (11) + 32-item summary captured; viewer + batch notebooks done | `notebooks/01_looping/03, 06` |
| 4b grounding | capture script ready (`scripts/pace/loop_capture.sbatch`, 160 gold-box items + never/always items), not run | — |
| 4c key patches | proposed | — |
| 5 gate | waits for 1–4; v1 lesson: must be able to stay at k = 100%, read h_last, weight loop-sensitive tasks | — |
| 6 vision vs loops | waits | — |

Results so far (n = 32 per task, ±9 pts, thinking off): loops help pointing (ScreenSpot 19 → 53 at R1 → R3),
reasoning (MMStar +19, CLEVR +15, MathVista +12), multi-image (MuirBench +9) and agents (AndroidControl step 15 → 27;
R = 1 copies earlier actions 75% of the time); not yes/no, charts, documents. Gains stop at R = 3. Image fraction
matters most for documents, charts and pointing. h_last predicts correctness (AUROC 0.76–0.82).

## Historical validation track (Vedaang, Nov 28)
| Hypothesis | Small test | Where |
|---|---|---|
| H1 loop gain is real, not noise | reshuffled re-run of the 32-item sets (k = 100, R = 1..5) | GPU, validation-1 |
| H2 h_last knows when to stop on every task | per-task probe + "answer repeats" rule on saved features | CPU |
| H3 grounding = stop signal | attention-in-box per pass, 32 items each of ScreenSpot, V*, AndroidControl | GPU, validation-1 |
| H4 key patches beat DivPrune | top-25% map-guided vs DivPrune 25%, 32 items × 3 tasks | GPU, validation-1 (if the selector is quick) |
| H5 fewer tokens + more loops ≈ more tokens | k × R grids per task | CPU |
| H6 the gate transfers across tasks | leave-one-task-out probe | CPU |

## Open items
- Vedaang: freeze ~13 tasks (proposed: ScreenSpot, MMStar, CLEVR, MathVista, RealWorldQA, MuirBench, multi-turn
  GQA, AndroidControl, V*, DocVQA, ChartQA, GQA, TextVQA, POPE + 2–3 Cauldron sets after their table); add the
  "best fixed R per task" baseline; approve the Phase 4b/4c GPU job; prereg sentence; git push.
- Scale screening sets to 128 items on the frozen tasks; noise re-run before any headroom claim.
- Action-match grader for AndroidControl (type / scroll); stricter judge validated on hand labels.
- Cauldron: S8 hash re-filter remains pending, as noted in the post-training data proposal.
- Thinking-on loops: out of scope before Dec 3 (claims are for short answers, thinking off).
