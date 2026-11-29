# Brief: stop/loop controller on a frozen looped VLM (Nov 28, 2026)
> Status (Nov 29, 2026): history | Nov 28 exploratory snapshot; current phase status and evidence index: `README.md` and `docs/RESULTS.md`.

Setup: a frozen vision-language model whose shared block (layers 6-17) runs R = 1..5 times (passes). A small
controller should decide after each pass: stop or loop. Baseline: the released default, 100% image tokens, R = 3.
All numbers: 100% image tokens, thinking off, development items (test set sealed). Small samples: 32 items is about
+-9 points or worse.

## 1. Per-task fixed-R baselines and the simple heuristic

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

## 2. T1 plan (gate training data; queued, not run yet)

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

## 3. Existing hidden-state delta results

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

## 4. Decision: push a utility gate, or pivot?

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
