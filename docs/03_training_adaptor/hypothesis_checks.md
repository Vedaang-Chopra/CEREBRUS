# Hypothesis checks H2, H5, H6 on saved data (Nov 28, 2026)
> Status (Nov 29, 2026): current evidence note, rewritten Nov 29 | small CPU checks on saved data; “loop again?” remains inconclusive. See `README.md`.

Small CPU checks on saved dev / ctrl_train rows and features. No model runs, no test-split rows, no controller training.
Rerun: `python scripts/hypothesis_checks.py` (settings `configs/hypothesis_checks.yaml`); full tables in
`execution_results/tables/hypotheses/`.

## Verdicts

- **H2, the state knows when to stop on every task: cannot tell.** "Right now?" is readable on GQA (n=320 eval, AUROC 0.76), TextVQA (320, 0.78) and, weakly, OCRBench (16). ChartQA passes only under the strict grader (0.92), not under `chartqa_clean` (0.80 [0.57, 1.00], split range reaches 0.39). The other tasks are open. Pooled within-task AUROC 0.70 [0.62, 0.78], so the direction holds in aggregate. "Will a later pass fix it?", the actual stop question, is **cannot tell** per task and pooled (within-task 0.54 [0.41, 0.68], eval n=349). GQA leans positive there (50-split mean 0.77, leave-one-task-out 0.69 on n=295), but its single half-split interval touches 0.5.
- **Answer-repeat rule (no state needed): direction supported as a saver, not as an accuracy gain over R=3** (a loss of up to 3.6 points is not ruled out). Pooled (n=1929): +7.3 [+4.7, +10.0] points vs R=1, -1.7 [-3.6, +0.1] vs R=3, at 2.54 mean passes.
- **H5, fewer tokens + more loops replace more tokens: not supported.** Pooled (n=1728, 17 tasks) the small cell stays about 10 points behind in all three pairs, and the extra loops add about 0 (-0.8 to -1.1, intervals include 0). Only BabyVision and POPE (k=.5), and MMMU-Pro, RealWorldQA and POPE (k=.25), match the larger cell at all, with n=32 each.
- **H6, a gate transfers across tasks: direction supported for "right now?", cannot tell for "loop again?".** Leave-one-task-out AUROC at pass 1: clear on GQA and TextVQA (0.75, n=640 each) and 6 of 13 extra sets (n=32 each), open on the rest, median 0.71. For "later pass fixes it" only GQA (0.69) and TextVQA (0.61) are clear. ChartQA under the clean grader is open (0.43 [0.09, 0.84]).

## What data has `h_last`

| source | items | `h_last` | used for |
|---|---|---|---|
| grid_b8_padded: GQA, TextVQA (ctrl_train + dev) | 640 each | saved, k .25/.5/1 x R 1..5 | H2, H5, H6 |
| extra_b8_padded: 13 sets (dev) | 32 each | saved, same cells | H2, H5, H6 |
| multiimage_b1: MuirBench (batch 1) | 32 | **not saved** | stop rule, H5 |
| agentic_vstar (mode `direct` only, k=1) | 32 | **not saved** | stop rule |
| agentic_androidcontrol (k=1; resampled by episode in its own row) | 169 steps, 32 episodes | **not saved** | stop rule |

MuirBench and V* come from upstream files with "test" in the name; they have no project split.

## How to read

- Probe: the existing linear probe (`adaloop/core/signals/probe.py`, same scaling and L2), k=1, state after pass 1 (pass 2 is in the CSV). On the GQA ctrl_train to dev split it reproduces `run_probe` exactly (0.710, n=128).
- H2 fits on a seeded half of each task's items and scores the other half. Intervals are bootstraps over the eval items only (they ignore fit noise), so 50 further half splits are shown too.
- `supp` needs: interval above 0.5, at least 16 eval items and 3 per class, and (H2) the 2.5th percentile over splits above 0.5. `not` needs the whole interval below 0.6. Else `?`.
- About 16 tasks are tested at once without a multiplicity correction: one lucky `supp` among the n=32 sets would not be surprising.
- "right now" counts a TextVQA soft score above 0.5 as right. H5 accuracy uses the stored score.
- Unreliable scores: **visionthink** (judge-graded) and **babyvision** (part judge-graded; also very low accuracy). **chartqa** is shown strict and as `chartqa_clean` (`relaxed_clean`, `adaloop/core/eval/regrade.py`); the clean row moves accuracy from about 31% to 84%, so read the clean one. Pools use strict ChartQA only.

## H2: probe per task (pass 1)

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

## H2: pooled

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

## H2: stop when the answer repeats (k=1)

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

## H5: cells and paired pairs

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

## H6: leave one task out (pass 1)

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

## Not covered

- No probe for multi-image or agentic tasks until their `h_last` is saved.
- Probe on `h_p` only (no pass differences), linear only.
- H5 uses one selector (DivPrune) and no look-again action.
