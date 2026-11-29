# Stop / loop gate on the saved grids (Nov 28, interim)
> Status (Nov 29, 2026): current interim evidence, rewritten Nov 29 | this comparison does not establish a learned-gate win. See `README.md` and `docs/RESULTS.md`.

Interim CPU results on development items only; the test split remains sealed. The phase README records current status.

Run: `HF_HUB_OFFLINE=1 python scripts/stop_gate.py` (config `configs/stop_gate.yaml`), tables in
`execution_results/mvp/stop_gate/`, notebook `notebooks/03_training_adaptor/01_stop_or_loop.ipynb`
(low k and LOOK labels: `03_low_k_and_grounding.ipynb`).

## Setup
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

## Results at k = 1 (gate minus rule at the rule's mean cost, accuracy points, 95% CI)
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

## Low k (first gate only)
Neither the k = 1 gate applied as it is nor a gate trained at k = 0.5 / 0.25 beats fixed R3 or best fixed R per task.
The one interval above 0: the k = 1 gate at k = 0.25 against answer-repeats, +2.8 [0.6, 5.3] on the 13 tasks (+0.1 on
GQA + TextVQA). The per-k gate stops somewhat later than at k = 1 (cheaper passes); the transferred gate does not. The oracle's mean
stop pass (about 1.2) and the best fixed R do not move later at low k.

## LOOK labels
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

## Limits
- Probe sets: about 16 report items per task; per-task intervals are very wide.
- "Right for some R" counts lucky flips, so the LOOK labels are optimistic about what a remedy can do.
- Items on the same image are resampled as independent in the bootstrap.
- `gate_train_t1` loading is tested on a fake folder only; no real file of it exists yet. Once a set has `ctrl_train`
  items, its dev items all become report items, so the numbers above will change.
