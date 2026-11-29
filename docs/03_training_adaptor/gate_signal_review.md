# Can the frozen loop tell when to stop? Review of all results and a plan (Nov 28, 2026)
> Status (Nov 29, 2026): current | evidence review; phase notebooks not audited or run. See `README.md`.

Written by the supervisor session for Vedaang. It collects every controller result so far, checks each number against
its source file, reads four papers on adaptive depth, and proposes a small plan with success criteria fixed before any
run. **Nothing in the plan has been built or launched.** Status: plan for review.

Contents: 1 terms · 2 results so far · 3 what they mean · 4 papers · 5 what has and has not been tested · 6 plan ·
7 open decisions · 8 sources.

---

## 1. Terms used below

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

## 2. Results so far (all numbers checked against the files in section 8)

### 2.1 Where loops help (Phase 2, k=1, 32 items per task, about ±9 points)

- Loops help pointing (ScreenSpot 19 → 53 from R1 to R3), reasoning (MMStar +19, CLEVR +15, MathVista +12),
  multi-image (MuirBench +9) and agents (AndroidControl step accuracy 15 → 27; at R=1 it copies earlier actions 75% of the time).
- They do not help yes/no (POPE), charts, or documents.
- Gains stop at R=3.

### 2.2 Are these gains real? (v1a / H1 re-run, Nov 28, job 7360966)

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

### 2.3 Does the hidden state know when to stop? (H2, `hypothesis_checks.md`)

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

### 2.4 Learned stop gate vs simple rules (gate steps 1-3, `stop_gate.md`, interim, without t1)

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

### 2.5 Grounding as a stop signal (v1b / H3, `grounding.md`, commit 6ff9637, not pushed)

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

### 2.6 Which patches matter (v1c / H4, key patches, job 7360966)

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

### 2.7 Measurement issues found along the way

- **Batch size changes grades.** Batch 1 vs batch 8 flips about 6% of ScreenSpot grades; `decisions.md:161` records
  35/40 equal answers. This is as large as most loop gains. Reported numbers must use one regime (batch 1).
- **AndroidControl ids.** `pd.read_json` turns `9342_0` into the integer 93420 (Python `int()` accepts underscores).
  Checked: all 169 ids stay unique, and the duplicate check would have raised, so **H2/H5/H6 are not affected**. Fix
  anyway: `read_json(..., dtype={"item_id": str})` in `scripts/hypothesis_checks.py:40`.
- n=32 per task gives about ±9 points. Claims per task need 128+ items.

### 2.8 Jobs not yet run

n1 (grid noise), c1 (Cauldron), 7392663 (8 h batch), t1a/t1b (gate training data). t1 waits on the batch job.
Job monitoring stays with main-discussion.

---

## 3. What the results mean, in plain words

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

## 4. Four papers and what they offer a frozen backbone

### 4.1 Ouro: "Scaling Latent Reasoning via Looped Language Models" (arXiv 2510.25741)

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

### 4.2 "Adaptive Depth in Looped Transformers: Diagnosing Learned Halting Gates and Trajectory Readouts"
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

### 4.3 "Rethinking Calibration for Early-Exit Neural Networks" (Kubaty, Szatkowski, Choczyński, Nalisnick, Wójcik; ICML 2026, PMLR 306)

- Claim: calibrating each exit's confidence ("is this exit right?") is the wrong target, because it ignores later exits.
- **Target (Early-Exit Failure Prediction, EEFP):** stop at exit m = (exit m is correct) **or** (no later exit is
  correct). Metric: AUROC of the stop score against this label.
- Method, post-hoc on a **frozen** network: a small MLP over the top-5 class confidences of exit m; the "history"
  variant also gets the top-5 confidences of the earlier exits. Exit when its output > τ.
- Tested on CNNs/ViTs (CIFAR-100, TinyImageNet, ImageNet); better cost-accuracy than temperature calibration.
- **For us:** gives the right stop label and a cheap feature set we already save (top-20 log-probs per pass). Caution:
  their AUROC is high partly because most "stop" positives are "right now" items. We must also report the wrong-now
  subset, which is the hard part.

### 4.4 "Two-Scale Latent Dynamics for Recurrent-Depth Transformers" (Pappone, Crisostomi, Rodolà; arXiv 2509.23314)

- Within a loop, step sizes ‖Δ_k‖ shrink within about 5-10 steps; consecutive steps stay partly aligned
  (cosine 0.5-0.65).
- **Exit rule, no training:** acceleration a_k = ‖Δ_k − Δ_{k−1}‖ < τ for two consecutive steps (normalised variant
  divides by ‖Δ_k‖ + ‖Δ_{k−1}‖). Baselines: step norm ‖Δ_k‖ < τ and KL between consecutive outputs.
- Evidence: one custom GPT-2-size model trained from scratch on FineWeb, per-token perplexity and latency, results only
  in a figure; no downstream tasks; threshold tuning data not stated.
- **For us:** cheap to compute from saved states, but it needs at least 3 passes and fires at pass 4 or later, while
  our gains stop at R=3. Baseline only.

### 4.5 Summary for our setting

| Idea | Paper | Works on a frozen model? | Data we have | Expected value |
|---|---|---|---|---|
| Loss-improvement label | Ouro | yes (Stage II) | first-token gold log-prob in t1; full answer NLL needs a capture | high: denser label |
| Stop = right now or never fixed | Kubaty | yes | t1 rows | high: right target |
| Top-k history features | Kubaty | yes | t1 `top_logp` per pass | medium |
| Confidence readouts | Popescu | yes | t1 | baseline that must be beaten |
| Acceleration two-hit | Two-Scale | yes | t1 `h_last` per pass | low (fires too late) |
| Frozen trajectory may be the limit | Popescu | — | — | sets the prior |

---

## 5. What has and has not been tested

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

## 6. Plan (for review; nothing launched)

Three questions, one per aspect:
1. **Grounding:** did the model find the evidence?
2. **Interpretation:** did it read and represent the evidence correctly?
3. **Reasoning:** would more passes improve the answer?

Tasks: ScreenSpot, MMStar, CLEVR (loops help), POPE (negative control). k=1 only. Reuse t1 wherever possible.

### Stage A: CPU only, on t1 when it lands (no new GPU)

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

### Stage B: one GPU capture (needs Vedaang's yes; about 1-2 h on one H200, one sbatch)

Same 4 tasks × 160 items, **batch 1**, answers regenerated at R=1..5 so labels and features come from the same run (the
t1 batch-8 rows then give a second regime for the robustness check). Adds per pass p:
1. last-token states at layers 6-17;
2. per-head outputs at layer 17 (input of `o_proj`, split by head);
3. per-head attention mass on the image and how its entropy changes from pass to pass (inference-time grounding
   features, no gold box);
4. the gold answer's **full** teacher-forced NLL after each pass (covers ScreenSpot coordinates).

Only new code: item 4 needs a multi-token gold-answer score after an early pass (the early readout exists for the first
token only). Storage is small (about 0.5 MB per item for 12 layers × 5 passes).

### Stage C: CLEVR interpretation probe (only if Stage B shows any signal)

- Our CLEVR copy (`kevinnejad/clevr_val`) has `image`, `question`, `answer`, `filename`, `question_type`, but **no scene
  graphs**.
- Free first cut: split T1/T2 by `question_type` (count, exist, compare, query).
- Full probes need the official CLEVR v1.0 val scenes JSON, joined on `filename` (a download to PACE scratch; size
  unchecked). Probe: is the queried object's attribute (colour, shape, count) linearly readable from h at layer L,
  pass p?
- Question: when the answer is wrong but the fact is readable, do more loops fix it more often than when the fact is not
  readable? A probe trained on annotations can run at inference without labels, so it is a legal gate input.

### Rules for every experiment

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

### Evaluation

Each gate traces accuracy vs cost by sweeping its threshold (or λ). Compared at matched mean cost against: per-task
fixed R (chosen on fit folds), fixed R3, answer repeats, upfront depth predictor, oracle. Paired bootstrap clustered by
image.

### Success criteria (fixed before any run)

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

### Ablations (exploratory; only the primary model counts toward S2)

- Inputs: layer 17 → layers 6-17 → per-head → trajectory (Δh, acceleration) → scalars only → task one-hot only.
- Targets: T2, T3, T4, T5.
- Model: threshold, linear, MLP.
- Readout charged vs free.
- Batch 1 vs batch 8.

---

## 7. Open decisions for Vedaang

1. Start Stage A when t1 lands? (CPU only; execution agent via a Sonnet subagent.)
2. Approve Stage B in principle (about 1-2 H200 hours, one sbatch)? It needs the multi-token gold-NLL readout built
   first; the job script comes back for a second yes before submission.
3. Accept S1 pooled within-task over 3 tasks as the main bar? (Alternative: 256 items per task, about twice the
   capture.)
4. Framing: draft around (b) now, with (a) decided by S1/S2?
5. H4 follow-up (separate from this plan): a non-circular version where pass 1 on a cheap view chooses the patches for
   pass 2 (the "look again" action), plus the ScreenSpot coordinate check.

---

## 8. Sources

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
