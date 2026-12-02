# Phase 03: Training adaptor - technical details

Contents: controller roadmap; frozen-state signal review; stop/loop gate; H3 grounding; H2/H5/H6 checks; Stage B capture; Nov 28 brief.

## Controller roadmap, step by step (Nov 27, 2026; Vedaang's plan)
> Status (Nov 29, 2026): current design reference, rewritten Nov 29 | live status is in `README.md`.

One problem at a time. Set-B ranks low-resolution input first among tested pruning methods; earlier DivPrune plans below are historical design context, not the current method choice. All reported controller runs use frozen TML-d24-varloop, thinking off unless a phase says otherwise.

### Phase 1: task catalog + verifiers
- One table: dataset | task type | single-turn / multi-turn / multi-image / agentic | answer type | verifier | HF id,
  licence, size | eval-image overlap check | status.
- Every task needs a rule verifier (exact, number with cleaning, mc letter, yes/no, ANLS, OCR contains, point-in-box,
  action match). LLM judge only for free-form, kept out of training until the judge passes validation on hand labels.
- Spot-check per dataset: 10 "wrong" answers next to gold before its labels are used (the ChartQA format bug).
- Categories wanted: plain QA, documents/OCR, charts/tables, math/reasoning, puzzles, spatial, pointing/GUI,
  multi-image, **multi-turn conversation**, **agentic multi-step (tau-bench / SWE-bench style, for VLMs)**.
- Agentic tasks run offline: recorded episodes, gold history teacher-forced, each step graded. Live environments
  (OSWorld, VisualWebArena, AndroidWorld) are out of scope before Dec 3.

### Phase 2: baselines at 100% tokens, loops R = 1..5
- Per task: accuracy at R = 1..5; for multi-turn and agentic also per turn / step and per conversation; tokens and KV
  cache per conversation.
- Screening at 32 items per task; then 128 items on the tasks that show a loop effect.

### Phase 3: DivPrune at k = 10, 25, 50, 75% × R = 1..5
- Adds k = 10% and 75% cells to the existing 25/50/100 (separate config, main grid hash unchanged).
- Output: per task, accuracy over the (k, R) grid.

### Phase 4: inside the loop, one sample per task (notebook 01_looping/03_loop_one_example)
- Layer-17 last-token hidden state per pass, differences between passes, logit-lens answer + KL per pass,
  attention on the image per pass (overlay), which image patches still change.
- Embedding distribution across the 5 passes (notebook 01_looping/06_loop_signals, all items, per task).

### Phase 4b: grounding hypothesis (Vedaang, Nov 27)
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

### Phase 4c: key-patch ground truth (Vedaang, Nov 27; proposed, not approved to run)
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

### Phase 5: the loop gate (the Ouro half)
- A small gate after each pass of the shared block decides stop / loop, like an MoE router decides experts.
- Train on the Phase-2 data at 100% tokens; inputs: the hidden state + "answer still changing".
- Compare with fixed R = 1/2/3 and the "stop when the answer stops changing" rule, at equal cost.

### Phase 6: vision tokens vs loops (the AdaptVision half)
- Per task, from the Phase-3 grid: does fewer tokens + more loops recover accuracy
  (e.g. 50% at R=3 vs 25% at R=4/5)? Map pruning vs loop trade-off across tasks.
- Only then design and train the "ask for more image" action (upfront choice and/or LOOK; zoom loop task).

### Then
- Prereg sentence, freeze, test set once, paper.

### Historical status snapshot (Nov 27, 22:30)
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

### Historical validation track (Vedaang, Nov 28)
| Hypothesis | Small test | Where |
|---|---|---|
| H1 loop gain is real, not noise | reshuffled re-run of the 32-item sets (k = 100, R = 1..5) | GPU, validation-1 |
| H2 h_last knows when to stop on every task | per-task probe + "answer repeats" rule on saved features | CPU |
| H3 grounding = stop signal | attention-in-box per pass, 32 items each of ScreenSpot, V*, AndroidControl | GPU, validation-1 |
| H4 key patches beat DivPrune | top-25% map-guided vs DivPrune 25%, 32 items × 3 tasks | GPU, validation-1 (if the selector is quick) |
| H5 fewer tokens + more loops ≈ more tokens | k × R grids per task | CPU |
| H6 the gate transfers across tasks | leave-one-task-out probe | CPU |

### Open items
- Vedaang: freeze ~13 tasks (proposed: ScreenSpot, MMStar, CLEVR, MathVista, RealWorldQA, MuirBench, multi-turn
  GQA, AndroidControl, V*, DocVQA, ChartQA, GQA, TextVQA, POPE + 2–3 Cauldron sets after their table); add the
  "best fixed R per task" baseline; approve the Phase 4b/4c GPU job; prereg sentence; git push.
- Scale screening sets to 128 items on the frozen tasks; noise re-run before any headroom claim.
- Action-match grader for AndroidControl (type / scroll); stricter judge validated on hand labels.
- Cauldron: S8 hash re-filter remains pending, as noted in the post-training data proposal.
- Thinking-on loops: out of scope before Dec 3 (claims are for short answers, thinking off).
## Can the frozen loop tell when to stop? Review of all results and a plan (Nov 28, 2026)
> Status (Nov 29, 2026): current evidence review, rewritten Nov 29 | reported interim results remain evidence; proposed work is not approved execution. See `README.md` and `docs/RESULTS.md`.

Written by the supervisor session for Vedaang. It collects controller results and adaptive-depth literature notes.
The proposed experiments below are plans, not claims of completed work. See the phase README for current status.

Contents: 1 terms · 2 results so far · 3 what they mean · 4 papers · 5 what has and has not been tested · 6 plan ·
7 open decisions · 8 sources.

---

### 1. Terms used below

| Term | Meaning |
|---|---|
| pass p, R | The shared core block (layers 6-17) runs R times. Pass p is the p-th run. "R=3" = three passes, then the coda answers. |
| k | Fraction of visual tokens kept (k=1 is the full image; k=0.25 keeps 25%, by DivPrune unless said). |
| h / `h_last` | Hidden state after a pass, at layer 17 (last core layer), last prompt token. |
| coda readout | Running the final layers to get answer logits. Reading the answer after an early pass costs about 0.105 of `cost_ref`; one core pass costs about 0.22. |
| "right now?" | Target: is the answer at pass p correct. |
| "later fix?" | Target: among items **wrong** at pass p, does some later pass get it right. This is what a stop/loop gate needs. |
| AUROC | Chance that a random positive item scores above a random negative one. 0.5 = no signal, 1.0 = perfect. |
| within-task AUROC | AUROC computed inside each task, then averaged. Removes the "it just knows the task" shortcut. |
| task-name-only | A baseline that knows only which task an item belongs to. If a probe ties it, the probe learned task identity. |
| oracle | For each item, the cheapest R that is correct. Upper bound for any gate. |
| fixed R / per-task R | Always use R passes; or the best R for each task, chosen on training items. |
| answer-repeats rule | Stop when the answer at pass p equals the answer at pass p-1 (always at least 2 passes). |
| matched cost | Compare two policies at the same average compute per item. |

---

### 2. Results so far (all numbers checked against the files in section 8)

#### 2.1 Where loops help (Phase 2, k=1, 32 items per task, about ±9 points)

- Loops help pointing (ScreenSpot 19 → 53 from R1 to R3), reasoning (MMStar +19, CLEVR +15, MathVista +12),
  multi-image (MuirBench +9) and agents (AndroidControl step accuracy 15 → 27; at R=1 it copies earlier actions 75% of the time).
- They do not help yes/no (POPE), charts, or documents.
- Gains stop at R=3.

#### 2.2 Are these gains real? (v1a / H1 re-run, Nov 28, job 7360966)

Same items, run a second time. Gain = accuracy at R3 minus R1.

| task | R1 | R3 | gain | gain on re-run | items net | max flips between runs |
|---|---|---|---|---|---|---|
| ScreenSpot | 18.8 | 53.1 | 34.4 | 34.4 | 11 | 1 |
| MMStar | 53.1 | 71.9 | 18.8 | 15.6 | 6 | 3 |
| CLEVR | 65.6 | 81.2 | 15.6 | 18.8 | 5 | 2 |
| MathVista | 43.8 | 56.2 | 12.5 | 6.2 | 4 | 1 |
| RealWorldQA | 56.2 | 65.6 | 9.4 | 6.2 | 3 | 2 |
| GQA | 50.0 | 59.4 | 9.4 | 9.4 | 3 | 1 |
| MuirBench | 71.9 | 81.2 | 9.4 | 9.4 | 3 | 0 (batch 1, determinism check only) |
| POPE (control) | 75.0 | 71.9 | -3.1 | -6.2 | -1 | 1 |

**Reading:** solid for ScreenSpot, MMStar and CLEVR. The rest move by about 3 of 32 items, the same size as run-to-run
flips. POPE is the negative control: loops do not help it.

#### 2.3 Does the hidden state know when to stop? (H2, `hypothesis_checks.md`)

Linear probe on `h_last` after pass 1, fit on half of each task's items, scored on the other half.

| task | eval n | "right now?" AUROC [95%] | "later fix?" positives / wrong items | "later fix?" AUROC [95%] |
|---|---|---|---|---|
| GQA | 320 | **0.76** [0.70, 0.81] | 63 / 295 | 0.64 [0.50, 0.76] |
| TextVQA | 320 | **0.78** [0.72, 0.82] | 53 / 192 | 0.60 [0.49, 0.72] |
| ScreenSpot | 16 | 0.44 [0.00, 1.00] | 16 / 26 | 0.53 [0.19, 0.86] |
| MMStar | 16 | 0.42 [0.11, 0.73] | 8 / 15 | 0.13 [0.00, 0.53] |
| CLEVR | 16 | 0.74 [0.42, 1.00] | 8 / 11 | 0.40 [0.00, 0.80] |
| MathVista | 16 | 0.75 [0.50, 1.00] | 5 / 18 | 0.88 [0.58, 1.00] |
| 13 extra tasks, within-task | 208 / 105 | 0.64 [0.55, 0.74] | — | 0.45 [0.34, 0.65] |
| all tasks, within-task | 848 / 349 | 0.70 [0.62, 0.78] | — | 0.54 [0.41, 0.68] |

- On the 13 extra tasks the pooled "right now?" AUROC (0.74) equals task-name-only (0.74): pooled, the probe mostly
  knows which task it is on.
- H6 (transfer across tasks): "right now?" transfers (leave-one-task-out median 0.71); "later fix?" only on GQA (0.69)
  and TextVQA (0.61).
- H5 (fewer tokens + more loops replace more tokens): **not supported**. The smaller-k cell stays about 10 points behind;
  extra loops add about 0 (-0.8 to -1.1).
- On GQA/TextVQA 86% of items need no decision (right at every R, or wrong at every R).

**Reading:** the state knows if the answer is right now. It does not show whether more loops will fix it. On the tasks
where loops matter, the test used 16 fit + 16 eval items, so it is **untested, not negative**.

#### 2.4 Learned stop gate vs simple rules (gate steps 1-3, `stop_gate.md`, interim, without t1)

Gate minus rule, accuracy points at the rule's mean cost, k=1, 95% CI. Negative = the gate loses.

| report set | gate | vs fixed R2 | vs fixed R3 | vs best fixed R per task | vs answer repeats | vs oracle |
|---|---|---|---|---|---|---|
| 13 tasks (441) | MLP h32 | -3.1 [-6.9, 0.6] | -5.6 [-9.3, -2.2] | -3.9 [-7.2, -0.8] | -3.8 [-6.5, -1.5] | -15.4 |
| 13 tasks | post-hoc, probe threshold (best) | +1.7 [-1.3, 4.8] | -3.7 [-6.3, -1.4] | -1.7 [-4.8, 1.4] | -2.9 [-5.9, -0.2] | -14.4 |
| GQA + TextVQA (256) | MLP h32 | -1.1 [-3.4, 1.2] | -1.6 [-3.7, 0.3] | -1.6 [-3.5, 0.1] | -0.4 [-2.4, 1.6] | -7.3 |

- "post-hoc" = chosen after seeing these results, so it is the optimistic case. It still loses to fixed R3 and to
  answer-repeats with intervals that exclude 0.
- Making the readout free does not change the verdict.
- The LOOK signal ("more image would help") has AUROC 0.56-0.62.
- The oracle is about 14 points above: there is headroom, but nothing we can observe predicts it.

#### 2.5 Grounding as a stop signal (v1b / H3, `grounding.md`, commit 6ff9637, not pushed)

95 items (ScreenSpot 32, V* 32, AndroidControl 31), k=1, R=1..5, batch 1. AIR = share of image attention inside the
gold box; lift = AIR / box share of patches.

- Within-task AUROC of AIR for "right at pass p", p=1..5: 0.74, 0.67, 0.63, 0.60, 0.64. Box size alone: 0.58, 0.63,
  0.60, 0.53, 0.54. AIR clearly beats box size only at pass 1.
- Attention is on the box: median lift 4.2-5.4x chance. But at pass 3 (lift > 1): high & right 44, high & wrong 40,
  low & right 5, low & wrong 6. Looking at the right place does not mean answering right.
- Stop rules, pooled: fixed R=3 51.6% at 3 passes; answer-repeats 48.4% at 3.63; grounding thresholds 44-47% at 3.6-3.7.
- **Reading:** not a stop signal. The gold box is also unknown at inference. Untested: a learned gate with grounding
  input and per-head maps.
- Label caution: ScreenSpot batch-1 capture vs batch-8 rows differ in 82/160 answers; 10/160 grades flip (5 up, 5 down).

#### 2.6 Which patches matter (v1c / H4, key patches, job 7360966)

Keep the 25% of patches the model attends to most on the full image, vs DivPrune 25%. R=3, items correct at full.

| task | n | full | key patches 25% | DivPrune 25% | only key right | only DivPrune right |
|---|---|---|---|---|---|---|
| DocVQA | 30 | 100.0 | 100.0 | 63.3 | 11 | 0 |
| TextVQA | 32 | 97.5 | 94.4 | 58.1 | 13 | 0 |
| ScreenSpot | 17 | 94.1 | 29.4 | 5.9 | 5 | 1 |

- **The largest effect in the project so far:** choosing the right 25% keeps documents and text at full accuracy, where
  DivPrune loses 35-40 points.
- Caveats: the map needs the full-image pass (an upper bound, not a method); same model and R (circular risk); no CIs.
- ScreenSpot collapses under any pruning (94 → 29). Possibly how coordinates map to the kept patches; check before
  reading it as an attention result.
- "full" is below 100 on ScreenSpot/TextVQA although items were picked as correct at full: they were picked from
  batch-8 rows and re-run at batch 1, which fits the batch effect below.

#### 2.7 Measurement issues found along the way

- **Batch size changes grades.** Batch 1 vs batch 8 flips about 6% of ScreenSpot grades; `decisions.md:161` records
  35/40 equal answers. This is as large as most loop gains. Reported numbers must use one regime (batch 1).
- **AndroidControl ids.** `pd.read_json` turns `9342_0` into the integer 93420 (Python `int()` accepts underscores).
  Checked: all 169 ids stay unique, and the duplicate check would have raised, so **H2/H5/H6 are not affected**. Fix
  anyway: `read_json(..., dtype={"item_id": str})` in `scripts/hypothesis_checks.py:40`.
- n=32 per task gives about ±9 points. Claims per task need 128+ items.

#### 2.8 Jobs not yet run

n1 (grid noise), c1 (Cauldron), 7392663 (8 h batch), t1a/t1b (gate training data). t1 waits on the batch job.
Job monitoring stays with main-discussion.

---

### 3. What the results mean, in plain words

1. **Loop benefit depends on the task and stops at R=3.** Real on pointing and visual reasoning, absent on yes/no,
   charts and documents.
2. **The state knows whether the current answer is right, not whether looping will fix it.** "Right now" is about 0.77;
   "later fix" is about 0.54. A stop gate needs the second.
3. **Simple rules capture what we can currently reach.** Fixed R=3 and answer-repeats beat every learned gate.
4. **Grounding is not the missing signal.** The model looks at the right region about as often when it is wrong as when
   it is right.
5. **Which tokens are kept matters far more than how many loops run** for documents and text (H4). This points at
   "look again" (choose tokens), not "loop again".
6. **Open question:** on ScreenSpot, MMStar and CLEVR the "later fix" test used 16 items. We have not yet asked the
   question with enough data, nor with inputs other than layer 17. That is what the plan below is for.

Two framings stay open: (a) a learned gate beats per-task rules; (b) benefit depends on task and simple rules capture
most of it. Everything so far supports (b). (a) gets one decisive test (section 6).

---

### 4. Four papers and what they offer a frozen backbone

#### 4.1 Ouro: "Scaling Latent Reasoning via Looped Language Models" (arXiv 2510.25741)

- Gate: λ_t = σ(Linear(h_t)), h_t = final-layer state at step t, **per token**. Exit distribution
  p(t) = λ_t · Π_{j<t}(1 − λ_j), remaining mass on the last step. Inference: stop at the first step where the
  cumulative exit probability ≥ q (Q-exit).
- Stage I: gate trained jointly with the LM (entropy-regularised).
- **Stage II (the part we can copy):** the LM is **frozen**; only the gate trains. Label from realised loss
  improvement: I_t = max(0, L_{t−1} − L_t) on a detached per-token loss; soft target w_t = σ(50 · (I_t − 0.005));
  binary cross-entropy between predicted continue (1 − λ_t) and w_t, averaged over steps t ≥ 2.
- Result (MMLU, §5.4.1): the Stage II gate is best at every budget; about 2-3 points over the Stage I gate (66% vs 64%
  at 2.5 average steps). A hidden-state difference rule (‖h_t − h_{t−1}‖ < ε) comes within 1-2 points.
- Their loop gains are large (about 40% → 60% from 1 to 2 steps); ours are task-dependent and small on many tasks.
- **For us:** replace the per-token LM loss with the gold answer's NLL after each pass. The label is continuous and
  defined on every item, so it uses the data far better than a binary "grade flipped" label.

#### 4.2 "Adaptive Depth in Looped Transformers: Diagnosing Learned Halting Gates and Trajectory Readouts"
(Popescu, Sáez de Ocáriz Borde, Liò; arXiv 2607.20519, Jul 2026)

- Gate e_t = σ(g(h_t)), linear or 2-layer MLP; trained jointly with an expected-loss + KL-to-prior objective. Also a
  "fixed prior" variant: no gate, backbone trained on Σ_t π_t ℓ_t; exits chosen afterwards by readouts.
- Baselines: fixed depth; confidence readouts (entropy, top-1, logit margin); convergence readouts (predictive KL, logit
  change, hidden displacement); learned linear and MLP gates. Thresholds set on one seed, reported on another.
- Findings (sections after 5.2 are from a summary of the page, not read verbatim; check before citing):
  - Learned gates tangle exit choice with how the trajectory is trained.
  - Confidence readouts (entropy, margin) often match or beat learned gates; hidden displacement is weaker
    (rank correlation 0.35-0.69) and costs time.
  - **Fitting new gates on a frozen jointly trained trajectory gave no gain**; on a fixed-prior trajectory it did. They
    conclude the limit is the trajectory, not gate capacity. Larger MLP gates narrow the gap but do not close it.
  - A marginal-utility objective exited later without a better trade-off.
  - On released Ouro checkpoints, post-hoc readouts beat the pretrained gate on accuracy in 5 of 12 pairs.
  - No upfront depth predictor; calibration not studied.
- **For us:** the strongest prior that our result may stay negative: our backbone is frozen and its trajectory was not
  trained for readable exits. The plan is built so a negative is conclusive, not vague.

#### 4.3 "Rethinking Calibration for Early-Exit Neural Networks" (Kubaty, Szatkowski, Choczyński, Nalisnick, Wójcik; ICML 2026, PMLR 306)

- Claim: calibrating each exit's confidence ("is this exit right?") is the wrong target, because it ignores later exits.
- **Target (Early-Exit Failure Prediction, EEFP):** stop at exit m = (exit m is correct) **or** (no later exit is
  correct). Metric: AUROC of the stop score against this label.
- Method, post-hoc on a **frozen** network: a small MLP over the top-5 class confidences of exit m; the "history"
  variant also gets the top-5 confidences of the earlier exits. Exit when its output > τ.
- Tested on CNNs/ViTs (CIFAR-100, TinyImageNet, ImageNet); better cost-accuracy than temperature calibration.
- **For us:** gives the right stop label and a cheap feature set we already save (top-20 log-probs per pass). Caution:
  their AUROC is high partly because most "stop" positives are "right now" items. We must also report the wrong-now
  subset, which is the hard part.

#### 4.4 "Two-Scale Latent Dynamics for Recurrent-Depth Transformers" (Pappone, Crisostomi, Rodolà; arXiv 2509.23314)

- Within a loop, step sizes ‖Δ_k‖ shrink within about 5-10 steps; consecutive steps stay partly aligned
  (cosine 0.5-0.65).
- **Exit rule, no training:** acceleration a_k = ‖Δ_k − Δ_{k−1}‖ < τ for two consecutive steps (normalised variant
  divides by ‖Δ_k‖ + ‖Δ_{k−1}‖). Baselines: step norm ‖Δ_k‖ < τ and KL between consecutive outputs.
- Evidence: one custom GPT-2-size model trained from scratch on FineWeb, per-token perplexity and latency, results only
  in a figure; no downstream tasks; threshold tuning data not stated.
- **For us:** cheap to compute from saved states, but it needs at least 3 passes and fires at pass 4 or later, while
  our gains stop at R=3. Baseline only.

#### 4.5 Summary for our setting

| Idea | Paper | Works on a frozen model? | Data we have | Expected value |
|---|---|---|---|---|
| Loss-improvement label | Ouro | yes (Stage II) | first-token gold log-prob in t1; full answer NLL needs a capture | high: denser label |
| Stop = right now or never fixed | Kubaty | yes | t1 rows | high: right target |
| Top-k history features | Kubaty | yes | t1 `top_logp` per pass | medium |
| Confidence readouts | Popescu | yes | t1 | baseline that must be beaten |
| Acceleration two-hit | Two-Scale | yes | t1 `h_last` per pass | low (fires too late) |
| Frozen trajectory may be the limit | Popescu | — | — | sets the prior |

---

### 5. What has and has not been tested

| Aspect | Tested | Result | Not tested |
|---|---|---|---|
| Signal location | layer 17 `h_last`, linear probe, passes 1-2 | right now ok; later fix ~0.54 | layers 6-16; per-head outputs; loop tasks at n > 16 |
| Readout scalars | top1, entropy, KL to previous pass, Δh norm, visual-attention mass | pooled 0.57-0.65, about task-name level | top-k history over passes; acceleration |
| Gate models | MLP h32; post-hoc probe threshold; answer repeats; fixed R; oracle | no gate beats R3 or answer repeats | utility (cost-sensitive) target; gold-NLL target; upfront depth predictor |
| Grounding | AIR / lift / align, layers 10/14/17 head mean, sink removal | weak; not a stop rule | per-head maps; attention change across passes |
| Interpretation | — | — | everything (CLEVR scene probes) |
| Confounds | within-task AUROC, task-name baseline, leave-one-task-out, batch label check | pooled ≈ task identity; 6% batch flips | train in one batch regime, test in the other |

**The gap:** every "loop again?" test on the tasks where loops help had 16 fit + 16 eval items.

---

### 6. Plan (for review; nothing launched)

Three questions, one per aspect:
1. **Grounding:** did the model find the evidence?
2. **Interpretation:** did it read and represent the evidence correctly?
3. **Reasoning:** would more passes improve the answer?

Tasks: ScreenSpot, MMStar, CLEVR (loops help), POPE (negative control). k=1 only. Reuse t1 wherever possible.

#### Stage A: CPU only, on t1 when it lands (no new GPU)

**Data.** t1 (`configs/gate_train.yaml`): up to 128 items per source on `ctrl_train`, k=1, R=1..5, images kept away
from dev/eval images; plus the 32 dev items per task. Single-image sources ran batched (batch-8 regime).

**Features t1 already saves per pass** (`adaloop/core/controller/features.py:pass_features`): `h_last` (layer 17),
top-20 log-probs and ids of the first answer token, tail mass, entropy, top1, KL to the previous pass, Δh norm,
visual-attention mass, FLOP counts.

**Derivable on CPU:** acceleration (from h at p-2, p-1, p); top-k history over passes; the gold answer's first-token
log-prob for MMStar/POPE letters and short CLEVR answers (marked censored if the gold token is not in the top 20).

**Targets, per pass p:**
- T1 right now: correct at p.
- T2 later fix: among items wrong at p, is any pass q > p correct.
- T3 stop label (Kubaty): correct at p, or no later pass correct.
- T4 continuation value (cost-sensitive): V_p = max over q ≥ p of [correct_q − λ·(q−p)·cost_pass] − correct_p, for a
  sweep of λ. Continue if the predicted V_p is above a threshold.
- T5 Ouro-style (first token only): I_p = gold-token log-prob at p+1 minus at p; soft label σ(50·(I_p − 0.005)).

**Models:** single-scalar threshold; acceleration two-hit; answer repeats; linear probe; MLP h32; **upfront depth
predictor** (pass-1 state + task one-hot → picks R once).

**Primary model, fixed now:** linear probe on [h_p at layer 17, h_p − h_{p−1}, readout scalars], trained on T4.
Everything else is an ablation.

**Expected label counts** (from 32-item rates; t1 + dev, 160 items): ScreenSpot about 64 fixable / 40 not, MMStar about
32 / 28, CLEVR about 32 / 12, POPE about 4 fixable.

#### Stage B: one GPU capture (needs Vedaang's yes; about 1-2 h on one H200, one sbatch)

Same 4 tasks × 160 items, **batch 1**, answers regenerated at R=1..5 so labels and features come from the same run (the
t1 batch-8 rows then give a second regime for the robustness check). Adds per pass p:
1. last-token states at layers 6-17;
2. per-head outputs at layer 17 (input of `o_proj`, split by head);
3. per-head attention mass on the image and how its entropy changes from pass to pass (inference-time grounding
   features, no gold box);
4. the gold answer's **full** teacher-forced NLL after each pass (covers ScreenSpot coordinates).

Only new code: item 4 needs a multi-token gold-answer score after an early pass (the early readout exists for the first
token only). Storage is small (about 0.5 MB per item for 12 layers × 5 passes).

#### Stage C: CLEVR interpretation probe (only if Stage B shows any signal)

- Our CLEVR copy (`kevinnejad/clevr_val`) has `image`, `question`, `answer`, `filename`, `question_type`, but **no scene
  graphs**.
- Free first cut: split T1/T2 by `question_type` (count, exist, compare, query).
- Full probes need the official CLEVR v1.0 val scenes JSON, joined on `filename` (a download to PACE scratch; size
  unchecked). Probe: is the queried object's attribute (colour, shape, count) linearly readable from h at layer L,
  pass p?
- Question: when the answer is wrong but the fact is readable, do more loops fix it more often than when the fact is not
  readable? A probe trained on annotations can run at inference without labels, so it is a legal gate input.

#### Rules for every experiment

- **No leakage.** At pass p a gate sees only passes ≤ p. Allowed: h, Δh, acceleration, readout scalars of pass p, KL to
  the R=p−1 run. Never as input: gold NLL, gold box, scene annotations, the R=p+1 answer.
- **Readout cost.** Gates that use log-probs pay 0.105 of `cost_ref` per decision; state-only gates pay nothing
  extra. One core pass is about 0.22.
- **Batch regime.** Train and test in the same regime; report the cross-regime result (batch 1 ↔ batch 8); the n1
  noise re-run gives the noise floor.
- **Task identity.** Baselines get the task one-hot; report within-task AUROC; residualise features on per-task means;
  leave-one-task-out.
- **Held-out images.** 5-fold cross-fitting grouped by image (by episode where relevant), on t1 + dev. Test split
  stays sealed.

#### Evaluation

Each gate traces accuracy vs cost by sweeping its threshold (or λ). Compared at matched mean cost against: per-task
fixed R (chosen on fit folds), fixed R3, answer repeats, upfront depth predictor, oracle. Paired bootstrap clustered by
image.

#### Success criteria (fixed before any run)

- **S1 signal.** Pooled within-task AUROC for T2 over ScreenSpot, MMStar and CLEVR: 95% CI lower bound > 0.60, and
  ≥ 0.05 above the task one-hot + scalars baseline with the CI excluding 0. Per task is secondary: with about 30 items
  per class the CI is about ±0.14, so one task clears 0.60 only if its true AUROC is about 0.75 or more; pooled, about
  0.68.
- **S2 value.** The primary gate beats both per-task fixed R and answer repeats at matched cost on the 3 tasks pooled
  (CI lower bound > 0), and loses at most 1 point on POPE.
- **S3 location.** Layers 6-16 or per-head features add ≥ 0.05 AUROC over layer 17 (CI excludes 0). Otherwise layer 17
  holds whatever signal exists.
- **S4 label.** The gold-NLL-trained gate (T5 / Stage B NLL) beats the binary-label gate at matched cost.
- **Stop rule for the study.** If S1 fails for every input set after Stage B, we write "no readable later-fix signal in
  the frozen trajectory at this sample size" (with the detectable AUROC stated) and drop framing (a). Popescu et al.
  explain why that can happen.

#### Ablations (exploratory; only the primary model counts toward S2)

- Inputs: layer 17 → layers 6-17 → per-head → trajectory (Δh, acceleration) → scalars only → task one-hot only.
- Targets: T2, T3, T4, T5.
- Model: threshold, linear, MLP.
- Readout charged vs free.
- Batch 1 vs batch 8.

---

### 7. Open decisions for Vedaang

1. Start Stage A when t1 lands? (CPU only; execution agent via a Sonnet subagent.)
2. Approve Stage B in principle (about 1-2 H200 hours, one sbatch)? It needs the multi-token gold-NLL readout built
   first; the job script comes back for a second yes before submission.
3. Accept S1 pooled within-task over 3 tasks as the main bar? (Alternative: 256 items per task, about twice the
   capture.)
4. Framing: draft around (b) now, with (a) decided by S1/S2?
5. H4 follow-up (separate from this plan): a non-circular version where pass 1 on a cheap view chooses the patches for
   pass 2 (the "look again" action), plus the ScreenSpot coordinate check.

---

### 8. Sources

| What | File |
|---|---|
| Phase 2 loop results, status | `docs/03_training_adaptor/controller_roadmap.md` |
| H2 / H5 / H6 | `docs/03_training_adaptor/hypothesis_checks.md`, `scripts/hypothesis_checks.py`, `configs/hypothesis_checks.yaml` |
| Stop gate steps 1-3 | `docs/03_training_adaptor/stop_gate.md` |
| Grounding (H3) | `docs/03_training_adaptor/grounding.md`, `execution_results/mvp/validation1_analysis/` |
| v1a, v1b, v1c logs | `execution_results/pace_pull/cerebrus_extra/logs/v1{a_noise,b_grounding,c_keypatch}_7360966.log` |
| t1 contents | `configs/gate_train.yaml`, `adaloop/orchestration/gate_train.py`, `adaloop/orchestration/features.py`, `adaloop/core/controller/features.py` |
| Batch effect | `docs/decisions.md:161`, `docs/03_training_adaptor/grounding.md` (labels section) |
| Papers | arXiv 2510.25741 (§3.2-3.4, §5.4.1); arXiv 2607.20519; PMLR 306 kubaty26a (§4); arXiv 2509.23314 (§3-4) |
## Stop / loop gate on the saved grids (Nov 28, interim)
> Status (Nov 29, 2026): current interim evidence, rewritten Nov 29 | this comparison does not establish a learned-gate win. See `README.md` and `docs/RESULTS.md`.

Interim CPU results on development items only; the test split remains sealed. The phase README records current status.

Run: `HF_HUB_OFFLINE=1 python scripts/stop_gate.py` (config `configs/stop_gate.yaml`), tables in
`execution_results/mvp/stop_gate/`, notebook `notebooks/03_training_adaptor/01_stop_or_loop.ipynb`
(low k and LOOK labels: `03_low_k_and_grounding.ipynb`).

### Setup
- After pass p = 1..4: STOP or LOOP. Inputs: `h_last(p)` and kl_prev, entropy, top1_prob, top-2 margin, answer-changed.
  Target: expected `correct - lambda * cost / cost_ref` on the trajectory tree (`objectives.py`), `cost_ref` = the
  item's k = 1, R = 3 run. Training and val reward give every task the same weight.
- Data with `h_last`: `grid_b8_padded` (GQA, TextVQA) and the 13 `extra_b8_padded` sets. Not `multiimage_b1`,
  `agentic_*`, multi-turn.
- GQA / TextVQA: train `ctrl_train`, val its held-out images, report dev (128 + 128). Extra sets have 32 dev items only:
  split by image about 12 / 4 / 16. VisionThink and BabyVision (judge-graded) are never trained on; reported apart.
  ChartQA uses `relaxed_clean`. Several sets do not save the item's image: items with the same vision grid size are
  kept in one part (cannot leak, makes the ChartQA split 6 / 0 / 26).
- Cost: gates and repeat rules pay the early readout (about 0.105 of `cost_ref` per decision; a core pass is about
  0.22). Fixed R and the oracle pay none.

### Results at k = 1 (gate minus rule at the rule's mean cost, accuracy points, 95% CI)
| report set | gate | fixed R2 | fixed R3 | best fixed R per task | answer repeats | oracle |
|---|---|---|---|---|---|---|
| 13 tasks (441) | first, MLP h32 | -3.1 [-6.9, 0.6] | -5.6 [-9.3, -2.2] | -3.9 [-7.2, -0.8] | -3.8 [-6.5, -1.5] | -15.4 |
| 13 tasks | post-hoc, no h_last | -3.5 [-6.4, -0.7] | -5.3 [-8.0, -2.8] | -3.8 [-6.7, -1.1] | -3.1 [-5.4, -0.9] | -15.4 |
| 13 tasks | post-hoc, probe threshold | 1.7 [-1.3, 4.8] | -3.7 [-6.3, -1.4] | -1.7 [-4.8, 1.4] | -2.9 [-5.9, -0.2] | -14.4 |
| GQA + TextVQA (256) | first | -1.1 [-3.4, 1.2] | -1.6 [-3.7, 0.3] | -1.6 [-3.5, 0.1] | -0.4 [-2.4, 1.6] | -7.3 |
| GQA + TextVQA | post-hoc, no h_last | -1.4 [-3.6, 0.8] | -1.6 [-3.6, 0.4] | -1.4 [-2.8, -0.1] | -0.4 [-2.0, 1.3] | -7.9 |
| GQA + TextVQA | post-hoc, probe threshold | -0.8 [-2.8, 1.2] | -1.6 [-4.0, 0.8] | not reached | -0.3 [-2.6, 1.9] | -7.6 |

"Answer repeats" = same parsed answer as the previous pass (its decode cost included). "Post-hoc" gates were added
after the first result was seen and were not tuned.

- No gate beats the simple rules. Trained on GQA + TextVQA alone, the first gate is within 1.1 points of every rule
  but the oracle, all intervals including 0.
- The first gate overfits `h_last`: at lambda 0.1 it is 7.5 points above the fixed mix on train and 3 to 8 below it on
  val and report.
- Making the readout free does not change the verdict.
- The probe-threshold gate is +2.9 over the fixed mix at lambda 0.1 on the 13 tasks, but -2.3 and -3.9 at lambda 0 and
  0.05, and -0.7 on GQA + TextVQA at 0.1. Not counted as a win.
- Collapse: for lambda >= 0.2 the first gate stops at pass 1 for nearly every item (3 of 3 seeds at 0.4 and above).

### Low k (first gate only)
Neither the k = 1 gate applied as it is nor a gate trained at k = 0.5 / 0.25 beats fixed R3 or best fixed R per task.
The one interval above 0: the k = 1 gate at k = 0.25 against answer-repeats, +2.8 [0.6, 5.3] on the 13 tasks (+0.1 on
GQA + TextVQA). The per-k gate stops somewhat later than at k = 1 (cheaper passes); the transferred gate does not. The oracle's mean
stop pass (about 1.2) and the best fixed R do not move later at low k.

### LOOK labels
Precedence: already_right (right at k, R = 1), then both, loop_only, vision_limited, neither (see
`adaloop/core/controller/look_labels.py`). Shares in %, GQA / TextVQA mean, then the mean of the 11 other trained tasks:

| k | set | already right | both | loop only | vision limited | neither |
|---|---|---|---|---|---|---|
| 0.25 | GQA, TextVQA | 50.2 | 9.7 | 1.2 | 13.2 | 25.8 |
| 0.25 | 11 others | 38.4 | 10.2 | 2.6 | 25.6 | 23.3 |
| 0.5 | GQA, TextVQA | 59.3 | 7.6 | 0.8 | 5.5 | 26.9 |
| 0.5 | 11 others | 48.6 | 12.5 | 2.3 | 13.6 | 23.0 |

Linear probe on `h_last(p)` at low k, vision_limited against loop_fixable: pooled AUROC 0.59 to 0.60 at k = 0.25 (259 /
184 items; task class rate alone 0.56) and 0.56 to 0.62 at k = 0.5 (118 / 159; 0.51). GQA 0.36 to 0.61, TextVQA 0.51 to
0.59. Close to chance.

### Limits
- Probe sets: about 16 report items per task; per-task intervals are very wide.
- "Right for some R" counts lucky flips, so the LOOK labels are optimistic about what a remedy can do.
- Items on the same image are resampled as independent in the bootstrap.
- `gate_train_t1` loading is tested on a fake folder only; no real file of it exists yet. Once a set has `ctrl_train`
  items, its dev items all become report items, so the numbers above will change.

### Step 4: linear adaptors A and B (Dec 2, 2026)
Summary and table: `docs/RESULTS.md` §8b. Run: `HF_HOME=<learning_env>/Deep-Learning/model_training/.hf HF_HUB_OFFLINE=1
python scripts/stop_gate.py --steps 4` (CPU, minutes; the cost model needs the HF config cache). Commit 74b0606.
- Data check (Dec 2): `gate_train_t1` was never run (absent on Inara). GQA/TextVQA train/val = `ctrl_train`/`ctrl_val`
  (397/115, 410/102); the 13 extra tasks' train/val items are a by-image split of dev (`extra_split`), so the
  `all_tasks` train set is dev-derived and is reported only as a secondary result.
- Heads: standardized `h_last` (train mean/std), `nn.Linear(d, 1)`, AdamW lr 1e-3 wd 0.01, full batch, 300 epochs, epoch
  with lowest weighted val BCE kept, task-weighted. A trains on passes 1–5; B on passes 1–4 (pass 5 is a forced exit),
  one head per λ in `controller.yaml` lambdas. One shared threshold per λ on val (2% quantiles + "never stop").
- Head quality, mean over seeds and λ (AUROC / ECE): A main_only train 0.88 / 0.14, val 0.80 / 0.12, report 0.78 / 0.10;
  B main_only train 0.97, val 0.65, report 0.65 / ECE 0.41; B all_tasks val 0.53, report 0.53.
- all_tasks train set (vs main_only): A on GQA+TextVQA −2.4 [−4.8, −0.1] vs fixed R3, B −2.2 [−4.5, 0.1]; no better.
- Tables: `step4_{curves,matched,fit,stops,quality,train_log,thresholds}.csv` under `execution_results/mvp/stop_gate/`.
- Limits: ~1k training items from two tasks; 32 items per extra task; same-image items resampled as independent.

## Variable-depth SFT (Dec 2, 2026)
Summary and tables: `docs/RESULTS.md` §8c. Commits f8765d0 (trainer), 7a4370e (data builders).
- Commands (Inara, `HF_HOME=<learning_env>/Deep-Learning/model_training/.hf HF_HUB_OFFLINE=1`):
  `python scripts/depth_sft.py check --gpus 2,3`, `overfit --variant uniform|progressive`,
  `train --variant V --stage pilot --gpus 0,1`, `eval --model base|uniform|progressive --rerun 0|1`. Config
  `configs/depth_sft.yaml` (extends `train_lora.yaml`; LoRA r16 α32 on q/k/v/o of layers 6–17, 48 modules).
- Design: with `nll_{r−1}` detached, each loss term depends on one forward only, so R = 1..5 are five teacher-forced
  forwards, each with its own backward (one graph alive). Same gradients as deep supervision in one R=5 forward; no
  coda surgery; ~2.4× the compute of a single forward with per-pass readouts.
- Checks (pair 2,3, A40): training-path NLL = eval-path NLL at R = 1..5 (|diff| 0, 2 items). Grad norm at the last core
  layer's output per pass 0.00096, 0.00095, 0.0011, 0.0019, 0.0036 (all > 0); LoRA grads > 0 in layers 6–17.
  One sample (5 depths): 9.9 s, 26.4 GB peak.
- Overfit (16 items, 60 steps × 4, lr 5e-4): mean NLL per depth 0.95/0.74/0.75/0.77/0.75 → < 1e-4 for both. PASS.
- Pilot: both variants 96 steps × 8, ~2.1 h each in parallel on pairs (0,1), (2,3). Train NLL (mean of last 12 steps)
  uniform 0.54/0.51/0.49/0.52/0.52, progressive 0.61/0.54/0.52/0.54/0.53.
- Quick step-25 probe (16 dev items, pair 4,5): uniform fixed its answer after pass 1 on 94% of items (base 62%,
  progressive 81%); superseded by the full eval.
- Eval: 256 dev items × R 1..5 × {base, uniform, progressive} × 2 runs = 7,680 rows, ~19 min per 1,280 rows. Batch-1
  greedy reruns agree 100%, so the noise term is 0 in this setup (the 3.4% flip rate of §3 came from batched runs).
- Target confound: `gold_answer_ids` uses `answers[0]`; for TextVQA (10 annotators) it differs from the majority answer
  on 20% of dev items. Fix before the next run: majority answer for multi-annotator benchmarks.
- Data builders (064b): GSM8K, ARC-Challenge, TriviaQA, MATH-short, AndroidControl smoke-built (5 items each, leakage
  checks vs dev / ctrl_train questions and eval images; 1 AndroidControl episode dropped). xLAM is gated: needs the
  dataset terms accepted on the HF account. Text-only items not yet run through the model.
## H3: is attention in the right region a stop signal? (Nov 28, 2026)
> Status (Nov 29, 2026): current evidence note, rewritten Nov 29 | CPU analysis of saved captures; small-sample limits apply. See `README.md`.

If at pass p layer 17 looks at the gold box, is the answer right, and can that stop the loop? CPU only, on saved
captures. No test rows. The samples are small (about 32 items per task).

Rerun: `python scripts/grounding_analysis.py` (settings `configs/grounding_analysis.yaml`, needs an env with the
varloop `transformers`; about 3-4 minutes). Viewer: Part B of `notebooks/03_training_adaptor/03_low_k_and_grounding.ipynb`.
All CSV names below are in `execution_results/mvp/validation1_analysis/`.

### Verdicts

- **"Grounded at pass p, so right at pass p": weak, mostly cannot tell.** AIR ranks right above wrong a little
  (within-task AUROC 0.60-0.74), but the box size alone gets 0.53-0.63. AIR beats box size clearly only at pass 1. lift
  (AIR divided by the box's share) is not distinguishable from chance at any pass on the within-task mean.
- **"Grounding rises more on items a later pass fixes": cannot tell.** The one clear pooled gap comes from 3 V* items.
- **"A grounding threshold is a good stop rule": not supported for this simple rule.** At equal mean passes it was
  never clearly better than a mix of fixed R, and was clearly worse in several pooled settings.
- None of this is a usable gate: the gold box is unknown at inference.

### Data

`execution_results/pace_pull/cerebrus_extra/mvp/validation1/h3_grounding` (H200, batch 1, k = 100%, R = 1..5).
ScreenSpot 32 (dev), V* 32, AndroidControl 32 click steps from 28 episodes after one exclusion (V* and AndroidControl
have no project split). Excluded: `androidcontrol 12998_0`, whose box is the whole image, so 95 items are used.
AndroidControl ids are `<episode>_<step>` (checked against `episode_id` and `step` in its rows); bootstraps resample and
the stop rule holds out whole episodes.

Pass p is a **separate run at R = p**. At the last prompt token this should be the same computation as pass p of a
longer run (the loop inspection measured 0 difference at the last shared layer, `pass_rel_diff`; attention itself was
not compared). The answers are not a single trajectory: each R generates its own tokens.

### Labels: the "= rows k/5" lines in the log

- The line compares parsed answer **strings** of the capture with the saved rows of the same item at each R
  (`adaloop/orchestration/loop_tasks.py:112`). It does not compare grades.
- The capture runs batch 1 (`loop_inspect.capture_item` -> `cells.generate_cell`, `batched=len(inputs) > 1`). The
  ScreenSpot / DocVQA / ChartQA rows were made at batch 8 (`batch_size` column). Same config hash, GPU type and prompt
  length. `docs/decisions.md:161` already records 35/40 answers equal between batch 8 and batch 1.
- Evidence that batch 1 reproduces itself: V* and AndroidControl (rows also batch 1) match **160/160 token for token**
  each; ScreenSpot items 169 and 30 give the same answers in `h3_tasks` and `h3_grounding` (two different hook paths);
  the 7 ScreenSpot items shared with `h4_keypatch` (full tokens, R = 3, batch 1) match 7/7 (checked by hand, not in a
  CSV). The git commits of rows and capture differ, so batch size is the most likely cause, not a proven one.
- ScreenSpot grounding (`label_summary.csv`): **82/160** answers differ from the batch-8 rows; grades flip **5 up, 5
  down** (accuracy 41.3% both). V*: 0/160. AndroidControl: 0/160.
- `h3_tasks` (`task_labels.csv`): 8/110 answers differ (ScreenSpot 4, DocVQA 3, ChartQA 1), **0 grade flips** among the
  items that could be graded.

So the capture's labels belong to the same run as its maps and can be used. A ScreenSpot label near the box edge is not
stable: another batch regime changes about 6% of grades. Keeping only stable grades does not change the reading
(within-task AIR AUROC 0.77 / 0.65 at passes 1 / 3; `auroc.csv`, `labels = stable_only`).

### Definitions

- G = patches the box touches. AIR = attention in G / attention on the image. lift = AIR / (share of patches in G).
  align = cos(h, mean state in G) - cos(h, mean state outside). Layer 17, head mean, last prompt token unless said.
- **Sink rule:** a patch position is a sink for an item if, in at least 50% of the maps of *other* items with the same
  patch grid (all passes, other episodes), it holds more than 5x the uniform share. It uses neither the item's own map
  nor a gold box. With fewer than 4 such items nothing is removed (ScreenSpot: rule applied to 21/32, V* 24/32).
- Sinks removed (`sink_summary.csv`, layer 17, prompt): mean 0.4 patches on ScreenSpot, 2.2 on V* (mostly corners), 0 on
  AndroidControl; no gold patch lost. Removing them changes little (pooled median lift at pass 3: 4.4 kept, 4.6
  removed; `distribution.csv`). Other thresholds move the within-task lift AUROC by about 0.01 (`sensitivity.csv`).
  align does not use the sink rule.

### AIR and lift per pass (`distribution.csv`, medians, sinks removed)

| task (n) | AIR p1 / p2 / p3 / p4 / p5 | lift p1 / p2 / p3 / p4 / p5 |
|---|---|---|
| ScreenSpot (32) | .27 / .21 / .20 / .19 / .22 | 8.8 / 5.5 / 5.3 / 4.6 / 5.1 |
| V* (32) | .07 / .07 / .05 / .06 / .05 | 8.4 / 7.9 / 5.0 / 5.4 / 5.9 |
| AndroidControl (31) | .10 / .12 / .12 / .12 / .11 | 2.7 / 3.1 / 3.5 / 3.0 / 2.8 |
| pooled (95) | .13 / .12 / .11 / .11 / .10 | 5.3 [4.0, 7.7] / 5.4 [4.1, 6.4] / 4.6 [3.3, 6.5] / 4.2 [3.0, 6.0] / 4.7 [3.3, 6.0] |

The model does look at the region far more than chance (lift well above 1) from pass 1. Layers 14 and 10 are weaker
(pooled median lift 1.0-3.2).

### AUROC for "right at pass p" (`auroc.csv`, layer 17, prompt, sinks removed; [95%])

| task | metric | p1 | p2 | p3 | p4 | p5 |
|---|---|---|---|---|---|---|
| right / n, ScreenSpot | | 7/32 | 10/32 | 18/32 | 14/32 | 17/32 |
| right / n, V* | | 19/32 | 22/32 | 22/32 | 20/32 | 20/32 |
| right / n, AndroidControl | | 1/31 | 6/31 | 9/31 | 12/31 | 9/31 |
| ScreenSpot | AIR | .75 [.54, .94] | .60 [.36, .83] | .62 [.40, .82] | .62 [.41, .80] | .67 [.47, .85] |
| ScreenSpot | lift | .51 [.28, .75] | .45 [.24, .69] | .49 [.29, .70] | .61 [.39, .81] | .53 [.32, .74] |
| ScreenSpot | align | .87 [.69, 1.00] | .56 [.34, .78] | .75 [.56, .91] | .59 [.38, .79] | .72 [.53, .89] |
| V* | AIR | .73 [.52, .91] | .70 [.45, .91] | .58 [.33, .82] | .66 [.42, .87] | .63 [.40, .85] |
| V* | lift | .71 [.51, .89] | .67 [.42, .90] | .61 [.37, .85] | .71 [.48, .92] | .71 [.48, .91] |
| V* | align | .63 [.42, .83] | .68 [.48, .85] | .74 [.54, .91] | .60 [.37, .81] | .57 [.35, .79] |
| AndroidControl | AIR | undefined | .72 [.45, .94] | .69 [.47, .88] | .52 [.28, .74] | .60 [.36, .82] |
| AndroidControl | lift | undefined | .51 [.23, .78] | .55 [.30, .77] | .43 [.22, .63] | .53 [.29, .75] |
| AndroidControl | align | undefined | .65 [.29, .96] | .64 [.38, .87] | .53 [.29, .77] | .48 [.21, .75] |
| **within-task mean** | AIR | .74 [.60, .87] | .67 [.53, .80] | .63 [.50, .76] | .60 [.48, .73] | .64 [.51, .76] |
| **within-task mean** | lift | .61 [.46, .76] | .54 [.41, .69] | .55 [.41, .68] | .58 [.46, .70] | .59 [.46, .71] |
| **within-task mean** | align | .75 [.62, .87] | .63 [.47, .77] | .71 [.59, .83] | .57 [.45, .70] | .59 [.46, .72] |
| box size alone, within-task | | .58 | .63 | .60 | .53 | .54 |

- "undefined": fewer than 3 right or wrong. The within-task mean at pass 1 is ScreenSpot and V* only (n = 64).
- Do not read the pooled (tasks mixed) rows: box size alone has pooled AUROC 0.37 at pass 1, so mixing tasks changes the
  sign of the size effect.
- **Box size is a confound in both directions.** AIR grows with the box and a bigger box is easier to hit; lift falls
  with the box (rank correlation about -0.2 to -0.7). Neither is a size-free test. Against box size alone, within-task:
  AIR is better by .16 [.01, .30] and align by .17 [.04, .30] at pass 1; at passes 2-5 all three gaps include 0
  (`minus_size*` columns).
- **Secondary slices** (within-task): the answer-token steps give about the same AIR AUROC (layer 17: .66-.73; layer
  14: .67-.77; layer 10: .66-.75). At the prompt token, AIR at layers 14 and 10 is .54-.73. 11 of 75 within-task slices beat
  box size with an interval above 0 and none is clearly worse; the slices are strongly correlated and not corrected for
  multiple looks. For V*, the first answer token is predicted by the prompt step, so both positions are the same there.

### Needs-loop items (`change.csv`; change from pass 1 to pass 3 per item)

needs-loop = wrong at some pass and right at a later one, from the capture's own grades.

| task | lift: needs-loop (n) | lift: others (n) | needs-loop minus others |
|---|---|---|---|
| ScreenSpot | -3.1 [-5.0, -1.2] (17) | -5.0 [-8.9, -1.5] (15) | +2.0 [-2.0, +6.3] |
| V* | +9.3 [0.0, +23.8] (3) | -7.2 [-11.6, -3.1] (29) | +16.5 [+5.8, +31.9] |
| AndroidControl | +2.4 [+1.0, +3.8] (15) | +1.5 [0.0, +3.3] (16) | +0.9 [-1.5, +3.2] |
| pooled | +0.4 [-1.1, +1.9] (35) | -4.3 [-6.9, -2.1] (60) | +4.7 [+1.8, +7.6] |

- Grounding does not generally rise with passes: on ScreenSpot it falls for both groups, while accuracy rises.
- The pooled gaps (also within-task, +6.5 [+1.5, +11.8]) lean on the V* gap, which rests on 3 items. In the two tasks
  with 15 or more needs-loop items the gap includes 0. Pooled "others minus needs-loop" also mixes tasks.
- AIR reads the same way. align rises by about 0.007 in both groups, with no difference. Pass 1 to 5 is in the CSV.

### Stop rule (`stop_rule.csv`)

Stop at the first pass where the metric reaches a threshold, else at pass 5. The threshold is set on the **other** items
of the task (other episodes) so that their mean passes match a target; labels are not used. `gain` = accuracy minus the
mix of the two neighbouring fixed R with the same mean passes. Pooled joins the per-task results (n = 95).

| rule | mean passes | accuracy | gain [95%] |
|---|---|---|---|
| fixed R = 1 / 2 / 3 / 4 / 5 | 1 / 2 / 3 / 4 / 5 | 28.4 / 40.0 / 51.6 / 48.4 / 48.4 | - |
| answer repeats | 3.63 | 48.4 | -2.9 [-6.8, +1.1] |
| lift, target 2 | 2.06 | 33.7 | -6.9 [-14.3, +0.1] |
| lift, target 3 | 3.01 | 37.9 | -13.6 [-21.9, -6.3] |
| lift, target = repeat's | 3.64 | 44.2 | -7.1 [-13.2, -1.6] |
| AIR, target = repeat's | 3.69 | 47.4 | -3.4 [-8.6, +1.4] |
| align, target = repeat's | 3.66 | 46.3 | -5.2 [-11.0, +0.3] |

- At the repeat rule's cost, grounding minus repeat is: lift -4.2 [-9.5, 0.0], AIR -0.5 [-5.0, +3.7], align -2.3
  [-7.5, +2.9] points. Pooled, no grounding rule beats the repeat rule. The one per-task exception is AndroidControl AIR
  (+8.0 [+1.2, +16.6] over repeat), and that rule is still 5.6 points under the fixed-R mix.
- One reason: pointing items are often well grounded at pass 1 and still wrong, and a later pass fixes them.
- The repeat rule costs 3.6 passes here because point answers rarely repeat exactly.
- n allows only large effects to show: per-task intervals are about +-15 points. The gain interval treats the mix weight
  as fixed.

### Counter examples (`negatives.csv`, lift, pooled n = 95)

| pass | high means | high & right | high & wrong | low & right | low & wrong |
|---|---|---|---|---|---|
| 1 | lift > 1 | 26 | 55 | 1 | 13 |
| 3 | lift > 1 | 44 | 40 | 5 | 6 |
| 5 | lift > 1 | 43 | 44 | 3 | 5 |
| 1 | above task median | 16 | 31 | 11 | 37 |
| 3 | above task median | 25 | 22 | 24 | 24 |
| 5 | above task median | 26 | 21 | 20 | 28 |

lift > 1 holds for most items, so it cannot separate them. Above the task median, about half are right at passes 3-5
whether grounding is high or low.

### Open

- A size-matched test (compare items with similar box size, or gold regions of fixed size) and more items.
- Not done: per-head maps (a few heads may ground much better than the mean), entropy and pass-to-pass stability from the
  roadmap, a learned gate on predicted grounding.
- Sinks here come from other items of the same grid. The roadmap's other option (unrelated questions on the same image,
  `core/tokens/keypatch.py`) needs a GPU run.
- No multiplicity correction anywhere.
## Hypothesis checks H2, H5, H6 on saved data (Nov 28, 2026)
> Status (Nov 29, 2026): current evidence note, rewritten Nov 29 | small CPU checks on saved data; “loop again?” remains inconclusive. See `README.md`.

Small CPU checks on saved dev / ctrl_train rows and features. No model runs, no test-split rows, no controller training.
Rerun: `python scripts/hypothesis_checks.py` (settings `configs/hypothesis_checks.yaml`); full tables in
`execution_results/tables/hypotheses/`.

### Verdicts

- **H2, the state knows when to stop on every task: cannot tell.** "Right now?" is readable on GQA (n=320 eval, AUROC 0.76), TextVQA (320, 0.78) and, weakly, OCRBench (16). ChartQA passes only under the strict grader (0.92), not under `chartqa_clean` (0.80 [0.57, 1.00], split range reaches 0.39). The other tasks are open. Pooled within-task AUROC 0.70 [0.62, 0.78], so the direction holds in aggregate. "Will a later pass fix it?", the actual stop question, is **cannot tell** per task and pooled (within-task 0.54 [0.41, 0.68], eval n=349). GQA leans positive there (50-split mean 0.77, leave-one-task-out 0.69 on n=295), but its single half-split interval touches 0.5.
- **Answer-repeat rule (no state needed): direction supported as a saver, not as an accuracy gain over R=3** (a loss of up to 3.6 points is not ruled out). Pooled (n=1929): +7.3 [+4.7, +10.0] points vs R=1, -1.7 [-3.6, +0.1] vs R=3, at 2.54 mean passes.
- **H5, fewer tokens + more loops replace more tokens: not supported.** Pooled (n=1728, 17 tasks) the small cell stays about 10 points behind in all three pairs, and the extra loops add about 0 (-0.8 to -1.1, intervals include 0). Only BabyVision and POPE (k=.5), and MMMU-Pro, RealWorldQA and POPE (k=.25), match the larger cell at all, with n=32 each.
- **H6, a gate transfers across tasks: direction supported for "right now?", cannot tell for "loop again?".** Leave-one-task-out AUROC at pass 1: clear on GQA and TextVQA (0.75, n=640 each) and 6 of 13 extra sets (n=32 each), open on the rest, median 0.71. For "later pass fixes it" only GQA (0.69) and TextVQA (0.61) are clear. ChartQA under the clean grader is open (0.43 [0.09, 0.84]).

### What data has `h_last`

| source | items | `h_last` | used for |
|---|---|---|---|
| grid_b8_padded: GQA, TextVQA (ctrl_train + dev) | 640 each | saved, k .25/.5/1 x R 1..5 | H2, H5, H6 |
| extra_b8_padded: 13 sets (dev) | 32 each | saved, same cells | H2, H5, H6 |
| multiimage_b1: MuirBench (batch 1) | 32 | **not saved** | stop rule, H5 |
| agentic_vstar (mode `direct` only, k=1) | 32 | **not saved** | stop rule |
| agentic_androidcontrol (k=1; resampled by episode in its own row) | 169 steps, 32 episodes | **not saved** | stop rule |

MuirBench and V* come from upstream files with "test" in the name; they have no project split.

### How to read

- Probe: the existing linear probe (`adaloop/core/signals/probe.py`, same scaling and L2), k=1, state after pass 1 (pass 2 is in the CSV). On the GQA ctrl_train to dev split it reproduces `run_probe` exactly (0.710, n=128).
- H2 fits on a seeded half of each task's items and scores the other half. Intervals are bootstraps over the eval items only (they ignore fit noise), so 50 further half splits are shown too.
- `supp` needs: interval above 0.5, at least 16 eval items and 3 per class, and (H2) the 2.5th percentile over splits above 0.5. `not` needs the whole interval below 0.6. Else `?`.
- About 16 tasks are tested at once without a multiplicity correction: one lucky `supp` among the n=32 sets would not be surprising.
- "right now" counts a TextVQA soft score above 0.5 as right. H5 accuracy uses the stored score.
- Unreliable scores: **visionthink** (judge-graded) and **babyvision** (part judge-graded; also very low accuracy). **chartqa** is shown strict and as `chartqa_clean` (`relaxed_clean`, `adaloop/core/eval/regrade.py`); the clean row moves accuracy from about 31% to 84%, so read the clean one. Pools use strict ChartQA only.

### H2: probe per task (pass 1)

| task | eval n (right/wrong) | h_last AUROC [95%] | 50 splits mean [2.5, 97.5] | scalars | verdict | later fix: pos/n | later fix AUROC | verdict |
|---|---|---|---|---|---|---|---|---|
| gqa | 320 (171/149) | 0.76 [0.70, 0.81] | 0.76 [0.72, 0.79] | 0.79 | supp | 63/295 | 0.64 [0.50, 0.76] | ? |
| textvqa | 320 (221/99) | 0.78 [0.72, 0.82] | 0.77 [0.75, 0.80] | 0.67 | supp | 53/192 | 0.60 [0.49, 0.72] | ? |
| babyvision (part judge) | 16 (3/13) | 0.46 [0.07, 1.00] | 0.45 [0.13, 0.80] | 0.51 | ? | 4/28 | 0.83 [0.58, 1.00] | ? |
| chartqa | 16 (7/9) | 0.92 [0.73, 1.00] | 0.81 [0.65, 0.99] | 0.49 | supp | 2/22 | one class | ? |
| clevr | 16 (11/5) | 0.74 [0.42, 1.00] | 0.65 [0.46, 0.88] | 0.74 | ? | 8/11 | 0.40 [0.00, 0.80] | ? |
| docvqa | 16 (14/2) | 0.50 [0.20, 0.80] | 0.60 [0.22, 1.00] | 0.64 | ? | 3/4 | one class | ? |
| mathvision | 16 (4/12) | 0.67 [0.29, 1.00] | 0.66 [0.39, 0.85] | 0.62 | ? | 4/24 | 0.46 [0.18, 0.73] | ? |
| mathvista | 16 (4/12) | 0.75 [0.50, 1.00] | 0.56 [0.29, 0.81] | 0.27 | ? | 5/18 | 0.88 [0.58, 1.00] | ? |
| mmmu_pro | 16 (6/10) | 0.62 [0.33, 0.91] | 0.54 [0.35, 0.83] | 0.55 | ? | 7/19 | 0.33 [0.00, 1.00] | ? |
| mmstar | 16 (10/6) | 0.42 [0.11, 0.73] | 0.57 [0.39, 0.75] | 0.48 | ? | 8/15 | 0.13 [0.00, 0.53] | ? |
| ocrbench | 16 (10/6) | 0.88 [0.67, 1.00] | 0.82 [0.62, 0.99] | 0.70 | supp | 3/11 | 0.60 [0.20, 1.00] | ? |
| pope | 16 (12/4) | 0.85 [0.62, 1.00] | 0.66 [0.47, 0.86] | 0.50 | ? | 1/8 | one class | ? |
| realworldqa | 16 (7/9) | 0.70 [0.38, 0.97] | 0.61 [0.35, 0.79] | 0.51 | ? | 3/14 | 0.67 [0.25, 1.00] | ? |
| screenspot | 16 (3/13) | 0.44 [0.00, 1.00] | 0.43 [0.16, 0.72] | 0.59 | ? | 16/26 | 0.53 [0.19, 0.86] | ? |
| visionthink (judge) | 16 (14/2) | 0.50 [0.07, 0.93] | 0.70 [0.42, 0.93] | 0.46 | ? | 2/5 | 1.00 [1.00, 1.00] | ? |
| chartqa_clean | 16 (15/1) | 0.80 [0.57, 1.00] | 0.65 [0.39, 0.87] | 0.53 | ? | 1/5 | one class | ? |

### H2: pooled

The 13-set pooled AUROC (0.74 at pass 1) is matched by knowing only the task name (0.74), so pooled verdicts use the within-task AUROC.
On GQA the five confidence scalars do as well as `h_last`; on TextVQA and the pools `h_last` is better.

| pool | target | pass | eval n | pooled AUROC | task-name-only AUROC | within-task AUROC [95%] | scalars pooled | verdict |
|---|---|---|---|---|---|---|---|---|
| all | now | 1 | 848 | 0.78 | 0.65 | 0.70 [0.62, 0.78] | 0.65 | supp |
| 13_extra | now | 1 | 208 | 0.74 | 0.74 | 0.64 [0.55, 0.74] | 0.53 | supp |
| all | now | 2 | 848 | 0.78 | 0.63 | 0.76 [0.68, 0.83] | 0.69 | supp |
| 13_extra | now | 2 | 208 | 0.77 | 0.76 | 0.71 [0.61, 0.79] | 0.66 | supp |
| all | fixed_later | 1 | 349 | 0.67 | 0.58 | 0.54 [0.41, 0.68] | 0.57 | ? |
| 13_extra | fixed_later | 1 | 105 | 0.65 | 0.65 | 0.45 [0.34, 0.65] | 0.59 | ? |
| all | fixed_later | 2 | 321 | 0.69 | 0.56 | 0.55 [0.37, 0.70] | 0.65 | ? |
| 13_extra | fixed_later | 2 | 95 | 0.74 | 0.73 | 0.53 [0.32, 0.71] | 0.58 | ? |

### H2: stop when the answer repeats (k=1)

The rule always runs at least 2 passes. An unparsed answer (32 TextVQA rows) never counts as a repeat.
The POOLED row weights tasks equally.

| task | n | rule acc | mean passes | R=1 | R=2 | R=3 | rule - R1 [95%] | rule - R3 [95%] |
|---|---|---|---|---|---|---|---|---|
| gqa | 640 | 56.7 | 2.25 | 53.9 | 56.6 | 57.7 | +2.8 [+0.8, +5.0] | -0.9 [-2.5, +0.6] |
| textvqa | 640 | 72.8 | 2.42 | 70.0 | 72.8 | 72.3 | +2.8 [+0.8, +4.8] | +0.5 [-0.8, +1.9] |
| babyvision (part judge) | 32 | 21.9 | 3.31 | 12.5 | 21.9 | 18.8 | +9.4 [-3.1, +21.9] | +3.1 [+0.0, +9.4] |
| chartqa | 32 | 31.2 | 2.38 | 31.2 | 34.4 | 31.2 | +0.0 [+0.0, +0.0] | +0.0 [-9.4, +9.4] |
| clevr | 32 | 78.1 | 2.19 | 65.6 | 78.1 | 81.2 | +12.5 [+0.0, +28.1] | -3.1 [-18.8, +9.4] |
| docvqa | 32 | 93.8 | 2.28 | 87.5 | 93.8 | 93.8 | +6.2 [-6.2, +18.8] | +0.0 [+0.0, +0.0] |
| mathvision | 32 | 25.0 | 2.59 | 25.0 | 21.9 | 28.1 | +0.0 [-12.5, +12.5] | -3.1 [-12.5, +6.2] |
| mathvista | 32 | 53.1 | 2.50 | 43.8 | 53.1 | 56.2 | +9.4 [-3.1, +25.0] | -3.1 [-9.4, +0.0] |
| mmmu_pro | 32 | 43.8 | 2.62 | 40.6 | 40.6 | 50.0 | +3.1 [-12.5, +18.8] | -6.2 [-18.8, +6.2] |
| mmstar | 32 | 65.6 | 2.22 | 53.1 | 65.6 | 71.9 | +12.5 [-0.1, +28.1] | -6.2 [-15.6, +0.0] |
| ocrbench | 32 | 75.0 | 2.50 | 65.6 | 71.9 | 75.0 | +9.4 [+0.0, +18.8] | +0.0 [+0.0, +0.0] |
| pope | 32 | 75.0 | 2.06 | 75.0 | 75.0 | 71.9 | +0.0 [-9.4, +9.4] | +3.1 [+0.0, +9.4] |
| realworldqa | 32 | 62.5 | 2.34 | 56.2 | 62.5 | 65.6 | +6.2 [-6.2, +18.8] | -3.1 [-9.4, +0.0] |
| screenspot | 32 | 46.9 | 4.44 | 18.8 | 34.4 | 53.1 | +28.1 [+12.5, +43.8] | -6.2 [-21.9, +9.4] |
| visionthink (judge) | 32 | 84.4 | 2.09 | 84.4 | 84.4 | 87.5 | +0.0 [-9.4, +9.4] | -3.1 [-9.4, +0.0] |
| chartqa_clean | 32 | 84.4 | 2.38 | 84.4 | 84.4 | 78.1 | +0.0 [-9.4, +9.4] | +6.2 [+0.0, +15.6] |
| muirbench | 32 | 81.2 | 2.16 | 71.9 | 81.2 | 81.2 | +9.4 [+0.0, +18.8] | +0.0 [-9.4, +9.4] |
| vstar | 32 | 68.8 | 2.16 | 59.4 | 68.8 | 68.8 | +9.4 [+0.0, +18.8] | +0.0 [+0.0, +0.0] |
| androidcontrol | 169 | 24.9 | 3.25 | 14.8 | 24.3 | 27.2 | +10.1 [+4.8, +15.0] | -2.4 [-6.8, +1.6] |
| POOLED | 1929 | - | 2.54 | - | - | - | +7.3 [+4.7, +10.0] | -1.7 [-3.6, +0.1] |

### H5: cells and paired pairs

Differences are percentage points with a 95% paired bootstrap interval, then items won / lost by the small-token cell.
Support needs a clear gap at equal R, a clear loop gain at the small k, and a small cell not clearly behind.

| pooled pair | n | gap from fewer tokens at equal R | what the extra loops add at small k | small+loops - big | FLOPs ratio | KV ratio |
|---|---|---|---|---|---|---|
| k.5 R4 vs k1 R3 | 1728 | -9.2 [-12.5, -5.9] | -1.1 [-2.6, +0.3] | -10.4 [-13.7, -7.1] | 0.95 | 0.95 |
| k.5 R5 vs k1 R3 | 1728 | -9.2 [-12.5, -5.9] | -0.8 [-2.9, +1.3] | -10.0 [-13.5, -6.7] | 1.12 | 1.14 |
| k.25 R5 vs k.5 R3 | 1728 | -9.0 [-12.4, -5.6] | -0.8 [-2.7, +1.2] | -9.8 [-13.1, -6.4] | 1.22 | 1.25 |

Mean cost per cell (extra loops raise both FLOPs and KV size, so at R=5 the small-k cell is no longer cheaper):

| cell | mean acc over 17 tasks | GFLOPs | KV MB |
|---|---|---|---|
| k=1 R=3 | 62.2 | 4030 | 76.0 |
| k=0.5 R=3 | 53.0 | 3149 | 57.2 |
| k=0.5 R=4 | 51.8 | 3813 | 71.5 |
| k=0.5 R=5 | 52.2 | 4482 | 86.0 |
| k=0.25 R=3 | 44.0 | 2715 | 47.8 |
| k=0.25 R=5 | 43.2 | 3825 | 71.7 |

Per task:

| task | acc: k1R3 / k.5R3 / R4 / R5 / k.25R3 / R5 | k.5 R4 - k1 R3 (win/loss) | k.5 R5 - k1 R3 | k.25 R5 - k.5 R3 |
|---|---|---|---|---|
| gqa | 57.7 / 55.0 / 54.4 / 54.2 / 50.9 / 50.6 | -3.3 [-5, -1] 13/34 not | -3.4 [-5, -2] 11/33 not | -4.4 [-7, -2] 27/55 not |
| textvqa | 71.8 / 67.4 / 68.9 / 67.9 / 55.4 / 55.9 | -3.0 [-5, -1] 33/49 not | -3.9 [-6, -2] 29/52 not | -11.4 [-14, -8] 28/112 not |
| babyvision (part judge) | 18.8 / 21.9 / 21.9 / 18.8 / 21.9 / 15.6 | +3.1 [-12, +19] 4/3 ? | +0.0 [-19, +19] 5/5 ? | -6.2 [-19, +3] 1/3 ? |
| chartqa | 31.2 / 25.0 / 25.0 / 25.0 / 15.6 / 18.8 | -6.2 [-16, +0] 0/2 ? | -6.2 [-16, +0] 0/2 ? | -6.2 [-19, +6] 1/3 ? |
| clevr | 81.2 / 71.9 / 68.8 / 71.9 / 56.2 / 62.5 | -12.5 [-28, +0] 1/5 ? | -9.4 [-19, +0] 0/3 ? | -9.4 [-28, +9] 3/6 ? |
| docvqa | 93.8 / 81.2 / 78.1 / 84.4 / 65.6 / 56.2 | -15.6 [-31, +0] 1/6 ? | -9.4 [-22, +3] 1/4 ? | -25.0 [-44, -9] 1/9 not |
| mathvision | 28.1 / 25.0 / 21.9 / 21.9 / 25.0 / 18.8 | -6.2 [-22, +6] 2/4 ? | -6.2 [-22, +6] 2/4 ? | -6.2 [-22, +9] 2/4 ? |
| mathvista | 56.2 / 50.0 / 43.8 / 46.9 / 37.5 / 46.9 | -12.5 [-28, +0] 1/5 ? | -9.4 [-25, +6] 2/5 ? | -3.1 [-16, +9] 2/3 ? |
| mmmu_pro | 50.0 / 37.5 / 40.6 / 40.6 / 40.6 / 37.5 | -9.4 [-25, +6] 2/5 ? | -9.4 [-28, +9] 3/6 ? | +0.0 [-12, +12] 2/2 ? |
| mmstar | 71.9 / 59.4 / 59.4 / 59.4 / 43.8 / 43.8 | -12.5 [-28, +0] 1/5 ? | -12.5 [-28, +3] 2/6 ? | -15.6 [-34, +3] 2/7 ? |
| ocrbench | 75.0 / 56.2 / 59.4 / 53.1 / 37.5 / 34.4 | -15.6 [-31, -3] 1/6 not | -21.9 [-38, -9] 0/7 not | -21.9 [-41, -3] 2/9 not |
| pope | 71.9 / 71.9 / 71.9 / 71.9 / 75.0 / 75.0 | +0.0 [+0, +0] 0/0 ? | +0.0 [+0, +0] 0/0 ? | +3.1 [-6, +16] 2/1 ? |
| realworldqa | 65.6 / 56.2 / 53.1 / 50.0 / 56.2 / 56.2 | -12.5 [-28, +0] 1/5 ? | -15.6 [-28, -3] 0/5 not | +0.0 [-12, +12] 2/2 ? |
| screenspot | 53.1 / 18.8 / 15.6 / 18.8 / 3.1 / 3.1 | -37.5 [-53, -22] 0/12 not | -34.4 [-50, -19] 0/11 not | -15.6 [-31, +0] 1/6 ? |
| visionthink (judge) | 87.5 / 71.9 / 71.9 / 71.9 / 53.1 / 53.1 | -15.6 [-28, -3] 0/5 not | -15.6 [-28, -3] 0/5 not | -18.8 [-34, -6] 0/6 not |
| chartqa_clean | 78.1 / 62.5 / 62.5 / 65.6 / 40.6 / 46.9 | -15.6 [-31, +0] 1/6 ? | -12.5 [-28, +3] 1/5 ? | -15.6 [-34, +3] 2/7 ? |
| muirbench | 81.2 / 78.1 / 75.0 / 78.1 / 65.6 / 62.5 | -6.2 [-22, +9] 2/4 ? | -3.1 [-16, +9] 2/3 ? | -15.6 [-31, +0] 1/6 ? |
| POOLED | - | -10.4 [-14, -7] 62/150 not | -10.0 [-13, -7] 57/151 not | -9.8 [-13, -6] 77/234 not |

### H6: leave one task out (pass 1)

Fit on all other tasks (GQA and TextVQA dominate the training items), AUROC on every item of the held-out task.
This tests ranking only. A single stop threshold carried to a new task was **not** tested.

| held-out task | n (right) | h_last AUROC [95%] | scalars | verdict | later fix: pos/n | later fix AUROC [95%] | verdict |
|---|---|---|---|---|---|---|---|
| gqa | 640 (345) | 0.75 [0.71, 0.79] | 0.49 | supp | 63/295 | 0.69 [0.61, 0.77] | supp |
| textvqa | 640 (448) | 0.75 [0.70, 0.78] | 0.65 | supp | 53/192 | 0.61 [0.52, 0.70] | supp |
| babyvision (part judge) | 32 (4) | 0.58 [0.35, 0.80] | 0.23 | ? | 4/28 | 0.62 [0.37, 0.89] | ? |
| chartqa | 32 (10) | 0.52 [0.30, 0.74] | 0.48 | ? | 2/22 | 0.70 [0.30, 1.00] | ? |
| clevr | 32 (21) | 0.54 [0.32, 0.74] | 0.53 | ? | 8/11 | 0.33 [0.00, 0.78] | ? |
| docvqa | 32 (28) | 0.48 [0.13, 0.79] | 0.68 | ? | 3/4 | 1.00 [1.00, 1.00] | ? |
| mathvision | 32 (8) | 0.62 [0.36, 0.87] | 0.42 | ? | 4/24 | 0.65 [0.36, 0.90] | ? |
| mathvista | 32 (14) | 0.83 [0.66, 0.96] | 0.44 | supp | 5/18 | 0.51 [0.18, 0.81] | ? |
| mmmu_pro | 32 (13) | 0.65 [0.44, 0.83] | 0.45 | ? | 7/19 | 0.46 [0.18, 0.76] | ? |
| mmstar | 32 (17) | 0.71 [0.52, 0.89] | 0.74 | supp | 8/15 | 0.57 [0.22, 0.89] | ? |
| ocrbench | 32 (21) | 0.72 [0.53, 0.88] | 0.76 | supp | 3/11 | 0.62 [0.29, 1.00] | ? |
| pope | 32 (24) | 0.82 [0.65, 0.95] | 0.33 | supp | 1/8 | 0.57 [0.17, 1.00] | ? |
| realworldqa | 32 (18) | 0.82 [0.66, 0.95] | 0.54 | supp | 3/14 | 0.97 [0.85, 1.00] | ? |
| screenspot | 32 (6) | 0.44 [0.23, 0.64] | 0.60 | ? | 16/26 | 0.58 [0.34, 0.79] | ? |
| visionthink (judge) | 32 (27) | 0.85 [0.67, 1.00] | 0.64 | supp | 2/5 | 0.33 [0.00, 1.00] | ? |
| chartqa_clean | 32 (27) | 0.43 [0.09, 0.84] | 0.61 | ? | 1/5 | 1.00 [1.00, 1.00] | ? |

### Not covered

- No probe for multi-image or agentic tasks until their `h_last` is saved.
- Probe on `h_p` only (no pass differences), linear only.
- H5 uses one selector (DivPrune) and no look-again action.
## Stage B capture: A40 dataset for "can the state tell when another loop helps?"
> Status (Nov 29, 2026): current design note, rewritten Nov 29 | CPU-tested; no GPU capture result reported. See `README.md`.

Plan: `gate_signal_review.md` §6. Script `scripts/stage_b_capture.py`, settings `configs/stage_b.yaml`, logic
`adaloop/orchestration/stage_b.py`. Built and tested on CPU only. No GPU capture result is reported.

### What is captured

Tasks ScreenSpot, MMStar, CLEVR, POPE (control). Per task: up to 128 `ctrl_train` items chosen by the t1 code and
`configs/gate_train.yaml` (`single_image_items`), plus the first 32 `dev` items of the manifest. k = 1, batch 1,
R = 1..5. A test row, or an image in both splits, is refused.

One file per item, `execution_results/stage_b/<task>/items/<split>_<item_id>.pt` (read with `api.load_stage_b_item`).
Item level: `task`, `item_id`, `split`, `image_id`, `question`, `answers`, `grader`, `choices`, `n_input`, `n_vis`,
`grid_hw`, `gold_targets`, `gold_target_ids`, `gpu_type`, `git_hash`, `config_hash`, `settings_hash`, `server`.
`passes[p]`, p = 1..5:

| Key | Shape | Meaning |
|---|---|---|
| `pred`, `correct`, `raw_output`, `token_ids` | | answer and grade of the run at R = p |
| `features` | dict | `pass_features` (`h_last`, top-32 first-token log-probs and ids, `tail_mass`, `entropy`, `top1_prob`, `kl_prev`, `delta_norm`, `vis_attn_mass`) and the FLOP counts |
| `states` | (12, 2304) fp16 | last-prompt-token output of layers 6-17 |
| `head_out` | (24, 128) fp16 | layer 17, last token: input of `o_proj` split by head |
| `head_img_mass` | (24,) | per head, summed attention of the last prompt token on the image patches |
| `head_img_entropy` | (24,) | per head, `-sum q ln q` (nats) with `q = a / mass` over the image patches only; NaN if mass is 0 |
| `gold_first_logp` | float or None | log-prob of the gold answer's first token, from the logits that produced the answer (softcap applied) |
| `gold_logp` | list of (n,) | per gold target, log-prob of each target token, teacher forced; `<\|end_message\|>` last |
| `gold_nll` | float or None | `-sum(gold_logp)`, the smallest over the targets (includes the end token) |

`head_out` is taken before `o_proj`'s own sigmoid gate and output linear.

#### Gold target strings

Target = `" " + gold` then `<|end_message|>`. The prompt ends in `ANSWER:` and every saved Phase 2 reply of these four
tasks starts with a space (160/160 rows per task). If a reply is exactly the gold string but its token ids differ from
the target's, the item fails, so a tokenization mistake cannot pass silently.

| Task | Grader | Target |
|---|---|---|
| MMStar | mc | the option letter (`answers[0]`) |
| CLEVR | exact | the gold word or number, as written |
| POPE | yesno | `yes` / `no` |
| ScreenSpot | point | **none** |

Several gold answers: each is scored; `gold_nll` is the smallest, `gold_first_logp` the largest. (These four tasks have
one each.)

**ScreenSpot has no target.** Its gold is a box (fractions x1, y1, x2, y2) and any point inside is correct. The prompt
asks for `(x, y)` in integers 0-1000, but the model sometimes writes fractions (`(0.299, 0.056)`). A box-centre string
would be an invented target whose NLL mostly measures format and distance from the centre. So `gold_first_logp`,
`gold_logp` and `gold_nll` are empty there. Open decision for the owner.

### Caveats

- **Batch 1 against batch 8.** Batch size changes outputs: about 6% of ScreenSpot grades flip (`grounding.md`,
  labels). The grid and t1 single-image rows are batch 8. Labels and features here come from this run only.
- **Pass p is a separate run at R = p**, as in the grid and t1. The layer-17 state of pass p was measured bit-identical
  to pass p of an R = 5 run on real weights (`decisions.md`, S3b). Layers 6-16 were compared on a tiny CPU model only;
  attention and answers were not compared on real weights.
- **Gold NLL is a second forward** at R = p, without a KV cache, over prompt + gold tokens. On the tiny model it equals
  the cached generation to 1e-4; on BF16 weights expect small differences between `gold_first_logp` and
  `gold_logp[0][0]`. Check them in the sample (command below).
- **Two logit scales.** `features` are exactly what `pass_features` saves in the grid and t1, and those come from the
  `lm_head` output **before** the model's softcap (`30 * tanh(x / 30)`): `record_first_logits` hooks `lm_head`. So
  `top_logp`, `entropy`, `top1_prob`, `tail_mass` and `kl_prev` are sharper than the model's real distribution (the
  ranking of tokens is the same). `gold_first_logp` and `gold_logp` apply the softcap. Do not compare a `gold_*` value
  with `features["top_logp"]`. The review's T5 from t1's top log-probs is on the unsoftcapped scale.
- **Numeric answers** start with a bare space token (`" 2"` is two tokens). For CLEVR counting items the first-token
  features (`top_logp`, `entropy`, `kl_prev`, `gold_first_logp`) describe the space, not the digit. t1's first-token
  log-prob has the same limit. Use `gold_logp` / `gold_nll`.
- Leakage: `gold_*` and `correct` are labels, never gate inputs.

### Commands (Inara, from the repo root)

Commit first, then from the Mac: `./scripts/sync_inara.sh`. On Inara:

```bash
cd /coc/scratch/vchopra/cerberus_v2
export HF_HOME=...   # the cache the learning_env server uses
export ADALOOP_SERVER=inara PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=/coc/scratch/vchopra/learning_env/learning_env/bin/python
nvidia-smi --query-gpu=index,name,memory.free --format=csv

# 1. sample: 2 ctrl_train + 2 dev items per task (16 items, about 6 MB) -> execution_results/stage_b_sample
$PY -u scripts/stage_b_capture.py --limit 2

# 2. full, two shells; each process claims one free pair of GPUs 0-3
$PY -u scripts/stage_b_capture.py --tasks screenspot,pope 2>&1 | tee -a execution_results/logs/stage_b_a.log
$PY -u scripts/stage_b_capture.py --tasks mmstar,clevr    2>&1 | tee -a execution_results/logs/stage_b_b.log
```

(`mkdir -p execution_results/logs` first.) A rerun of the same command resumes. A different `--limit`, item list,
config or GPU type in an existing folder is refused.

Check the sample before the full run:

```bash
$PY - <<'EOF'
from pathlib import Path
from adaloop import api
for path in sorted(Path("execution_results/stage_b_sample").glob("*/items/*.pt")):
    item = api.load_stage_b_item(path)
    p = item["passes"][3]
    forced = max(v[0].item() for v in p["gold_logp"]) if p["gold_logp"] else None
    print(item["task"], item["split"], item["answers"][:1], p["pred"], p["correct"], p["gold_first_logp"], forced,
          p["gold_nll"], round(p["head_img_mass"].mean().item(), 4), round(p["features"]["vis_attn_mass"], 4))
EOF
```

Expect: `gold_first_logp` close to `forced`; the two mass columns equal; NLL low where the answer is right.
Once t1 has landed, the `ctrl_train` ids in `stage_b/<task>/items.json` should equal `chosen` in
`mvp/gate_train_t1/<task>/items.json`.

### GPU placement on Inara

- `claim_gpu_group` (`utils/gpus.py`): takes a pair of `gpu_groups` ([0,1] or [2,3] from `mvp.yaml`) and holds a file
  lock in `execution_results/gpu_locks`, so two Stage B processes cannot take the same pair. Processes that do not use
  that lock folder (a notebook) are only seen through free memory.
- `min_free_gib: 38` (`mvp.yaml`): both GPUs of the pair need 38 GiB free at start. Checked once.
- `gpu_memory_fraction` is not set on Inara (only the PACE overlay sets it). Do not export `ADALOOP_SERVER=pace` there:
  it changes `gpu_groups` to `[[0]]`. The script prints both values at start.

### Disk and time

| | Value | Basis |
|---|---|---|
| per item | 0.35 MB | measured: `torch.save` of a record with the real shapes (hidden 2304, 24 heads x 128, 12 layers) filled with random values; tensors alone are 0.33 MB |
| full set | at most 640 items, 0.22 GB | computed |
| time per item | about 8-10 s | generation measured on A40, the rest **extrapolated** |
| two processes (2 x 320 items) | about 25-30 min of capture each | extrapolated |
| one process (640 items) | about 1.5-2 h | extrapolated |

Add model load and first-run data work to the wall time.

Basis. Measured on Inara A40, batch 1, 768 px, k = 1, 32 GQA / TextVQA items per cell
(`execution_results/inara_pull/full_baseline/grid_timing/grid_timing.csv`): latency at R = 1..5 = 0.45, 0.72, 0.99, 1.27,
1.54 s, so 5.0 s for the five generations; their prefill parts sum to 2.5 s. Extrapolated: the five teacher-forced
forwards cost about the prefill again (2.5 s); hooks and saving under 0.5 s; ScreenSpot writes 7-11 tokens instead of
about 2 (more decode, about 9-10 s) and has no NLL forwards. Those benchmarks' prompts (about 350-420 tokens) are close
to these tasks' (median 217-592 tokens in the Phase 2 rows). First run only: the ScreenSpot and POPE files download and
every image is hashed; if `execution_results/mvp/eval_image_hashes.json` is missing, all GQA and TextVQA images are
hashed too (10-15 min in the t1 job's estimate). The script prints seconds per item: read it off the sample.
## Brief: stop/loop controller on a frozen looped VLM (Nov 28, 2026)
> Status (Nov 29, 2026): history | Nov 28 exploratory snapshot; current phase status and evidence index: `README.md` and `docs/RESULTS.md`.

Setup: a frozen vision-language model whose shared block (layers 6-17) runs R = 1..5 times (passes). A small
controller should decide after each pass: stop or loop. Baseline: the released default, 100% image tokens, R = 3.
All numbers: 100% image tokens, thinking off, development items (test set sealed). Small samples: 32 items is about
+-9 points or worse.

### 1. Per-task fixed-R baselines and the simple heuristic

"Answer repeats" = stop at the first pass p >= 2 whose parsed answer equals pass p-1, else R = 5.
"Oracle" = right at any R.

| task | n | R1 | R2 | R3 | R4 | R5 | best fixed R* | answer repeats (mean passes) | oracle |
|---|---|---|---|---|---|---|---|---|---|
| gqa | 640 | 53.9 | 56.6 | 57.7 | 58.3 | 57.7 | R4: 58.3 | 56.7 (2.25) | 63.7 |
| textvqa | 640 | 69.2 | 72.0 | 71.8 | 73.1 | 71.9 | R4: 73.1 | 72.4 (2.42) | 77.3 |
| babyvision (part judge) | 32 | 12.5 | 21.9 | 18.8 | - | - | R2 (of R1-3): 21.9 | 21.9 (3.31) | 25.0 |
| cauldron_finqa | 32 | 15.6 | 15.6 | 28.1 | 31.2 | 28.1 | R4: 31.2 | 28.1 (3.62) | 37.5 |
| cauldron_geomverse | 32 | 9.4 | 6.2 | 9.4 | 9.4 | 9.4 | R1: 9.4 | 9.4 (3.47) | 9.4 |
| cauldron_iconqa | 32 | 71.9 | 71.9 | 84.4 | 90.6 | 90.6 | R4: 90.6 | 71.9 (2.19) | 100.0 |
| cauldron_intergps | 32 | 34.4 | 34.4 | 40.6 | 40.6 | 43.8 | R5: 43.8 | 40.6 (2.47) | 56.2 |
| cauldron_raven | 32 | 46.9 | 56.2 | 56.2 | 53.1 | 53.1 | R2: 56.2 | 56.2 (2.25) | 65.6 |
| cauldron_tabmwp | 32 | 40.6 | 43.8 | 50.0 | 53.1 | 59.4 | R5: 59.4 | 46.9 (2.78) | 59.4 |
| cauldron_tat_qa | 16 | incomplete |
| chartqa | 32 | 31.2 | 34.4 | 31.2 | 31.2 | 31.2 | R2: 34.4 | 31.2 (2.38) | 37.5 |
| clevr | 32 | 65.6 | 78.1 | 81.2 | 78.1 | 78.1 | R3: 81.2 | 78.1 (2.19) | 90.6 |
| docvqa | 32 | 87.5 | 93.8 | 93.8 | 90.6 | 90.6 | R2: 93.8 | 93.8 (2.28) | 96.9 |
| mathvision | 32 | 25.0 | 21.9 | 28.1 | 25.0 | 28.1 | R3: 28.1 | 25.0 (2.59) | 37.5 |
| mathvista | 32 | 43.8 | 53.1 | 56.2 | 56.2 | 53.1 | R3: 56.2 | 53.1 (2.50) | 59.4 |
| mmmu_pro | 32 | 40.6 | 40.6 | 50.0 | 43.8 | 43.8 | R3: 50.0 | 43.8 (2.62) | 62.5 |
| mmstar | 32 | 53.1 | 65.6 | 71.9 | 68.8 | 71.9 | R3: 71.9 | 65.6 (2.22) | 78.1 |
| ocrbench | 32 | 65.6 | 71.9 | 75.0 | 75.0 | 75.0 | R3: 75.0 | 75.0 (2.50) | 75.0 |
| pope | 32 | 75.0 | 75.0 | 71.9 | 71.9 | 71.9 | R1: 75.0 | 75.0 (2.06) | 78.1 |
| realworldqa | 32 | 56.2 | 62.5 | 65.6 | 56.2 | 56.2 | R3: 65.6 | 62.5 (2.34) | 65.6 |
| screenspot | 32 | 18.8 | 34.4 | 53.1 | 46.9 | 53.1 | R3: 53.1 | 46.9 (4.44) | 68.8 |
| muirbench | 32 | 71.9 | 81.2 | 81.2 | 78.1 | 84.4 | R5: 84.4 | 81.2 (2.16) | 84.4 |
| vstar | 32 | 59.4 | 68.8 | 68.8 | 62.5 | 62.5 | R2: 68.8 | 68.8 (2.16) | 68.8 |
| androidcontrol (steps) | 169 | 14.8 | 24.3 | 27.2 | - | - | R3 (of R1-3): 27.2 | 24.9 (3.25) | 39.1 |

Reading notes:
- *Best fixed R is picked on the same items it is scored on, so it is optimistic. A real baseline picks R per task on
  training items.
- Compare at equal cost: answer-repeats uses about 2.5 passes on most tasks (4.4 on ScreenSpot).
- Cauldron sets, MuirBench, V* rows are computed today from saved rows; all rows use the same method; TextVQA differs from the saved
  stop-rule table by under 1 point (accuracy here = mean score). cauldron_tat_qa is incomplete in the local copy.
- ChartQA here uses the strict grader (about 31%); a cleaned grader gives about 84% (R1) / 78% (R3).
- Pooled over 1,929 items (earlier saved check, without the Cauldron sets): answer-repeats is +7.3 [4.7, 10.0] points
  vs R = 1 and -1.7 [-3.6, 0.1] vs R = 3, at 2.54 mean passes.
- Re-run check on 32 items: loop gain holds for ScreenSpot (+34, +34), MMStar (+19, +16), CLEVR (+16, +19); weaker for
  MathVista (+13, +6), RealWorldQA (+9, +6).
- Cost, GQA+TextVQA (1,280 items): FLOPs (G) R1 2410, R2 3294, R3 4187, R5 5987; KV cache (MB) 37, 55, 73, 110.
  Generation latency by R is not properly measured.
- Learned gate so far (interim): does not beat answer-repeats or fixed R3. Best variant (probe score + threshold,
  added after first results) vs best fixed R per task: -1.7 [-4.8, 1.4].

### 2. T1 plan (gate training data; queued, not run yet)

| Task | Target items | Source of items | Run mode | Passes | Split label |
|---|---|---|---|---|---|
| MMStar | up to 128 | first rule-graded ctrl_train items of the committed manifest | batch 8 | R1..R5 | ctrl_train |
| CLEVR | up to 128 | same | batch 8 | R1..R5 | ctrl_train |
| MathVista | up to 128 | same | batch 8 | R1..R5 | ctrl_train |
| RealWorldQA | up to 128 | same | batch 8 | R1..R5 | ctrl_train |
| DocVQA | up to 128 | same | batch 8 | R1..R5 | ctrl_train |
| ScreenSpot | up to 128 | further questions, images not in or near dev | batch 8 | R1..R5 | ctrl_train |
| POPE (control) | up to 128 | further questions, images not in or near dev | batch 8 | R1..R5 | ctrl_train |
| MuirBench | 128 | further questions, no probe image | batch 1 | R1..R5 | ctrl_train |
| AndroidControl | 128 steps | further episodes (80 loaded) | batch 1 | R1..R5 | ctrl_train |

- Image fraction: 100% only. Judge-graded answers are excluded from training.
- GQA and TextVQA are not in T1: they already have 512 ctrl_train items each in the main grid.
- Splits: ctrl_train is image-disjoint from dev. Training/validation come from ctrl_train; dev is the report set; once
  a task has ctrl_train items, all its 32 dev items become report items. Test stays sealed.
- Logged per item and R: prediction, score, token counts, FLOPs, KV cache, run metadata.
- Logged per pass: layer-17 last-token hidden state (2304), top first-token log-probs and ids, tail mass, entropy,
  top-1 probability, KL to previous pass, size of the hidden-state change, image attention mass.
- NOT logged by T1: hidden states of layers 6-16, per-head outputs.
- Items that finish in an earlier 8-hour batch job are reused, not re-run.

### 3. Existing hidden-state delta results

Short answer: deltas across ALL of layers 6-17 were never logged. What exists:

| Data | Layers | Coverage |
|---|---|---|
| Main grid features | 17 only: state per pass + change size per pass | 1,280 GQA/TextVQA items x 3 image fractions x R1..5 |
| Extra-dataset features | 17 only | about 32 items per dataset |
| Loop inspection captures | 17 only (state per pass, per-patch change) | 11 tasks one item each + summary items |
| Grounding captures | states at layers 10, 14, 17 per pass | ScreenSpot, V*, AndroidControl (96 + 22 items) |

Median size of the layer-17 change between passes (saved `delta_norm`; GQA+TextVQA, 100% tokens; computed today):

| group | items | 1->2 | 2->3 | 3->4 | 4->5 |
|---|---|---|---|---|---|
| right at R=1 | 793 | 0.367 | 0.405 | 0.177 | 0.124 |
| fixed by more loops | 116 | 0.373 | 0.410 | 0.186 | 0.130 |
| never right | 371 | 0.389 | 0.412 | 0.182 | 0.125 |

The three groups look almost the same: the change size drops after pass 3 whether or not looping helps. These are
medians only, not a classifier test.

Related saved tests:
- Scalar readouts including the change size: "will a later pass fix it?" AUROC 0.57-0.65 pooled, about what knowing
  only the task name gives.
- Linear probe on the layer-17 state: "right now?" 0.76-0.82 on GQA/TextVQA; "later pass fixes it?" about 0.54
  within-task [0.41, 0.68].
- Grounding (attention in the gold box): weak signal (0.60-0.74); stop rules on it (44-47%) lose to fixed R3 (52%).
- Not tested: layers 6-16, per-head outputs, trajectory features (acceleration), a cost-sensitive utility target.

### 4. Decision: push a utility gate, or pivot?

A written plan (not yet run) already proposes:
- Stage A (CPU, on T1): a linear probe on [state, state change, readout scalars] trained on a cost-sensitive
  continuation value (utility target), against simpler targets and rules.
- Stage B (one GPU run, 1-2 h): add layers 6-17 states, per-head outputs and attention features on 4 tasks x 160 items.
- Fixed success bar: pooled within-task AUROC for "later fix" with CI lower bound > 0.60 and >= 0.05 above a
  task-name + scalars baseline, and the gate beating both per-task fixed R and answer-repeats at equal cost. If the
  signal test fails for every input set after Stage B: report "no readable later-fix signal" and drop the
  "learned gate beats rules" framing.

Question for you: given the above, is the utility gate worth it, or should we pivot to "loop benefit is task-dependent
and simple rules capture most of it"?

## Nov 30 training-free runs

These controller analyses are exploratory, use dev only, and compare frozen-model policies on GQA and TextVQA. Accuracy,
confidence intervals, costs and AUROCs below are percentages or raw AUROC values as labeled in source CSVs. Policy accuracy
and confidence-bound columns are already percentages; difference columns are percentage points.

### Matched-compute headline policies (k=1)

| Policy | Accuracy (%) | Mean GFLOPs | Mean passes | Difference vs matched fixed, pp [95% CI] |
|---|---:|---:|---:|---:|
| Fixed R4 (best fixed) | 66.1 | 5098.9 | 4.00 | reference |
| Oracle stop | 69.6 | 2529.1 | 1.14 | +7.8 [4.9,10.8] |
| Repeat answer string | 64.1 | 3630.4 | 2.36 | −0.4 [−1.6,1.0] |
| Entropy threshold | 61.3 | 2519.8 | 1.13 | −0.6 [−1.2,−0.1] |
| Top-1 probability threshold | 60.9 | 2511.2 | 1.11 | −0.9 [−2.0,−0.2] |
| KL-to-previous threshold | 62.9 | 3382.2 | 2.09 | −1.3 [−2.6,−0.3] |

Source: `execution_results/inara_pull/nov30/tables/T3_controller_policies.csv`. All listed conditions are exploratory.
Oracle stop is privileged because it uses outcome knowledge. At k=.5, the corresponding policy rows and costs are in the
same CSV; oracle accuracy is 66.9% at 1.18 mean passes, versus fixed R3 at 61.6% and 3.00 passes.

### Per-task policy table (k=1)

| Policy | GQA accuracy (%) | TextVQA accuracy (%) | GQA mean GFLOPs | TextVQA mean GFLOPs |
|---|---:|---:|---:|---:|
| Fixed R3 | 60.2 | 70.4 | 3519.6 | 4869.0 |
| Fixed R4 | 60.2 | 72.0 | 4295.1 | 5902.8 |
| Oracle | 64.1 | 75.2 | 2102.2 | 2956.0 |
| Repeat string | 57.8 | 70.5 | 2951.0 | 4309.9 |
| Entropy threshold | 54.7 | 67.8 | 2086.2 | 2953.4 |
| Top-1 probability threshold | 54.7 | 67.0 | 2088.2 | 2934.1 |
| KL threshold | 55.5 | 70.4 | 2840.5 | 3923.9 |

Source: `T3_controller_per_task.csv`; n=128 per task and policy. The file also contains k=.5 rows.

### Signal table

| k | Signal | Target | Task | AUROC (95% CI) | Positive / negative items |
|---:|---|---|---|---|---:|
| 1.0 | h_last | Correct now, pass 1 | GQA | 0.63 [0.53,0.72] | 70 / 58 |
| 1.0 | h_last | Correct now, pass 1 | TextVQA | 0.79 [0.69,0.87] | 92 / 36 |
| 1.0 | h_last | Later fix, pass 1 | GQA | 0.78 [0.66,0.89] | 12 / 46 |
| 1.0 | h_last | Later fix, pass 1 | TextVQA | unavailable | 9 / 27 |
| 1.0 | top-1 probability | Correct now, pass 1 | GQA | 0.74 [0.66,0.82] | 70 / 58 |
| 1.0 | top-1 probability | Correct now, pass 1 | TextVQA | 0.63 [0.51,0.75] | 92 / 36 |
| .5 | h_last | Correct now, pass 1 | GQA | 0.66 [0.56,0.75] | 67 / 61 |
| .5 | h_last | Correct now, pass 1 | TextVQA | 0.77 [0.68,0.85] | 82 / 46 |

Source: `T8_controller_signals.csv`. Scalar entropy and KL signals are weak in these rows. Later-fix positive counts are
small, so some AUROCs and intervals are unavailable. Full signal rows by pass, task and feature remain in that CSV.

Why the simple rules fail: answer stability and confidence do not reliably identify items that a further pass will fix.
The hidden state is more informative about current correctness, but later-fix labels are sparse and the analysis remains
exploratory. The controller is not established as a learned-gate win.

## Upfront compute router (Dec 2, 2026)

Results: `docs/RESULTS.md` §8e. A pre-inference router picks one (k, R) grid cell per item from cheap features, with
the frozen VLM. It reuses the controller's reward and matched-cost machinery.

- **Pipeline:** `scripts/router.py features` builds the feature blocks and caches them in
  `execution_results/router/features.npz`. `scripts/router.py run` trains every method and writes `router_rows.parquet`
  (policy_eval columns), `compare.csv`, `lambda_table.csv`, `arch.json` and `transfer.csv`. Both run on CPU, with
  `CUDA_VISIBLE_DEVICES=""`.
- **Features** (`adaloop/core/controller/router_features.py`):
  - `task` (one-hot);
  - `meta` (log question tokens and chars, n_vis_full, n_txt, image width/height/aspect, GQA question type);
  - `question`: mean of the checkpoint's `model.llm.embed.weight` rows for the question tokens. The tokenizer call is
    the same as in `question_embeddings`, and only that tensor is read, on CPU.
  - `upfront` (vision tower) is used only when `<grid>/upfront/` is complete. Capture it with `scripts/mvp.py upfront`
    on a free GPU pair.
- **Training** (`adaloop/orchestration/router.py`):
  - Model: `RouterMLP` (hidden 0 = linear) with `chooser_loss`, i.e. expected reward plus an entropy bonus.
  - Inputs are standardized with train statistics only.
  - Early stopping uses the val greedy reward.
  - The width is chosen on the mean val reward over all λ.
  - Splits: train = ctrl_train minus the image-disjoint ctrl_val (`fit_split`); report = dev.
- **Rules and bounds:**
  - `task_rule` / `type_rule` = the best train cell per benchmark (or per GQA type with at least 20 train items) at
    each λ.
  - `best_fixed` / `best_fixed_cell` / `oracle` come from `cell_policies.py`.
- **Comparison** (`router_compare`): the per-seed λ curve is read at each cap with `at_matched_cost`. Scores are
  averaged over seeds and compared with best_fixed at the same cap using `macro_bootstrap_ci` (10,000 resamples).
- **λ grid:** 13 values. Below 0.1 they are fine, because the mean cost drops from 1.0 to 0.5 × cost_ref there. The
  first run used 8 values; its mid-cap numbers were linear interpolations and were replaced.
- **Known gaps:**
  - No k = 0.75 cell.
  - No vision-tower features yet.
  - Transfer is impossible on the current extra grids, which hold dev rows only.
  - Dev was inspected before, so all numbers are exploratory.

## Depth SFT v2, 2k mixture and learned exit gate (Dec 2, 2026)
Results: RESULTS §8d (depth SFT v2 + standard control) and §8f (layer-17 exit gate). Specs (git-ignored):
`.hermes/plans/065a`–`065d`, `067_halting_gate.md`.

### 2k training mixture (`execution_results/depth_sft_data/mix2k/`)
Builder `scripts/build_depth_sft_mix.py`, config `configs/depth_sft_mix.yaml`, seed fixed; splits disjoint by image
(image sources), episode (AndroidControl) or question (text). No test split read; leakage asserted against held dev/test
manifests. 2,000 `sft_train` / 176 `sft_val` (16 per source) / 160 `sft_dev` (32 per text/agentic source).

| Group | Source (train) |
|---|---|
| visual reasoning | gqa 250, clevr 150 |
| OCR / documents | textvqa 250, docvqa 125, chartqa 125 |
| math | gsm8k 175, math_short 125, mathvista 150 |
| text reasoning | arc_challenge 175, triviaqa 175 |
| agentic | androidcontrol 300 |

- Drops: 170 TextVQA items whose best target scores < 1; 1 MathVista item with no target. xLAM left out (gated on HF).
- AndroidControl full pool lowered to 600 (1,000 failed: 771/1,032 episodes usable).
- Per-item prompts (batch 065c): AndroidControl uses `configs/prompts_agentic_androidcontrol.yaml` (action space) plus
  "Actions so far:" with earlier gold actions; text sources use an image-free system prompt. Before this fix the model
  answered "Open" at every depth. After it, R1 predicts `open_app("WinZip")` (correct, NLL 0.02); R2–R5 switch to
  `click(500,500)`. GSM8K text-only check: R1 2 → R3 10 → R5 14, gold 18.

### Depth SFT v2 runs (stopped)
- Pilot v2: uniform, progressive (GPUs 0–3) stopped at step ~72/96; standard finished 96 steps (final validation cut).
- mix2k: standard (eff 16, lr 1e-5, 3 epochs, 375 steps) stopped at step ~40; uniform/progressive never started.
- Peak memory 26.4–27.3 GB per A40 pair; ~79 s/step (eff 8, 5 depths), ~16 s/step standard.

### Learned exit gate checks
- First leakage check compared state values (prompt-only vs prompt + answer) and failed (max abs diff 1.25–4.0).
  Diagnosis: same-length *different* appended tokens also change the T−1 state by 2.5–11% (repeat run: 0), first at
  layer 2 attention (rel 9e-4, below bf16 resolution); masks and short convolutions in `modeling_inkling2_loop.py` are
  causal. The gradient of the T−1 state w.r.t. appended-token embeddings is exactly 0 at R1 and R5, so the shift is
  bf16 kernel numerics, not leakage. The check is now this gradient test (`gate_leakage_check`).
- Diagnostic scripts (not in git): Inara `execution_results/halt_sft/{leak_diag,leak_layer,leak_grad,leak_fp32}.py`.
  fp32 on 4 GPUs ran out of memory (the loader fills GPU 0 first).
