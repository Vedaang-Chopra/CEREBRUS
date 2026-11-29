# H3: is attention in the right region a stop signal? (Nov 28, 2026)
> Status (Nov 29, 2026): current evidence note, rewritten Nov 29 | CPU analysis of saved captures; small-sample limits apply. See `README.md`.

If at pass p layer 17 looks at the gold box, is the answer right, and can that stop the loop? CPU only, on saved
captures. No test rows. The samples are small (about 32 items per task).

Rerun: `python scripts/grounding_analysis.py` (settings `configs/grounding_analysis.yaml`, needs an env with the
varloop `transformers`; about 3-4 minutes). Viewer: Part B of `notebooks/03_training_adaptor/03_low_k_and_grounding.ipynb`.
All CSV names below are in `execution_results/mvp/validation1_analysis/`.

## Verdicts

- **"Grounded at pass p, so right at pass p": weak, mostly cannot tell.** AIR ranks right above wrong a little
  (within-task AUROC 0.60-0.74), but the box size alone gets 0.53-0.63. AIR beats box size clearly only at pass 1. lift
  (AIR divided by the box's share) is not distinguishable from chance at any pass on the within-task mean.
- **"Grounding rises more on items a later pass fixes": cannot tell.** The one clear pooled gap comes from 3 V* items.
- **"A grounding threshold is a good stop rule": not supported for this simple rule.** At equal mean passes it was
  never clearly better than a mix of fixed R, and was clearly worse in several pooled settings.
- None of this is a usable gate: the gold box is unknown at inference.

## Data

`execution_results/pace_pull/cerebrus_extra/mvp/validation1/h3_grounding` (H200, batch 1, k = 100%, R = 1..5).
ScreenSpot 32 (dev), V* 32, AndroidControl 32 click steps from 28 episodes after one exclusion (V* and AndroidControl
have no project split). Excluded: `androidcontrol 12998_0`, whose box is the whole image, so 95 items are used.
AndroidControl ids are `<episode>_<step>` (checked against `episode_id` and `step` in its rows); bootstraps resample and
the stop rule holds out whole episodes.

Pass p is a **separate run at R = p**. At the last prompt token this should be the same computation as pass p of a
longer run (the loop inspection measured 0 difference at the last shared layer, `pass_rel_diff`; attention itself was
not compared). The answers are not a single trajectory: each R generates its own tokens.

## Labels: the "= rows k/5" lines in the log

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

## Definitions

- G = patches the box touches. AIR = attention in G / attention on the image. lift = AIR / (share of patches in G).
  align = cos(h, mean state in G) - cos(h, mean state outside). Layer 17, head mean, last prompt token unless said.
- **Sink rule:** a patch position is a sink for an item if, in at least 50% of the maps of *other* items with the same
  patch grid (all passes, other episodes), it holds more than 5x the uniform share. It uses neither the item's own map
  nor a gold box. With fewer than 4 such items nothing is removed (ScreenSpot: rule applied to 21/32, V* 24/32).
- Sinks removed (`sink_summary.csv`, layer 17, prompt): mean 0.4 patches on ScreenSpot, 2.2 on V* (mostly corners), 0 on
  AndroidControl; no gold patch lost. Removing them changes little (pooled median lift at pass 3: 4.4 kept, 4.6
  removed; `distribution.csv`). Other thresholds move the within-task lift AUROC by about 0.01 (`sensitivity.csv`).
  align does not use the sink rule.

## AIR and lift per pass (`distribution.csv`, medians, sinks removed)

| task (n) | AIR p1 / p2 / p3 / p4 / p5 | lift p1 / p2 / p3 / p4 / p5 |
|---|---|---|
| ScreenSpot (32) | .27 / .21 / .20 / .19 / .22 | 8.8 / 5.5 / 5.3 / 4.6 / 5.1 |
| V* (32) | .07 / .07 / .05 / .06 / .05 | 8.4 / 7.9 / 5.0 / 5.4 / 5.9 |
| AndroidControl (31) | .10 / .12 / .12 / .12 / .11 | 2.7 / 3.1 / 3.5 / 3.0 / 2.8 |
| pooled (95) | .13 / .12 / .11 / .11 / .10 | 5.3 [4.0, 7.7] / 5.4 [4.1, 6.4] / 4.6 [3.3, 6.5] / 4.2 [3.0, 6.0] / 4.7 [3.3, 6.0] |

The model does look at the region far more than chance (lift well above 1) from pass 1. Layers 14 and 10 are weaker
(pooled median lift 1.0-3.2).

## AUROC for "right at pass p" (`auroc.csv`, layer 17, prompt, sinks removed; [95%])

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

## Needs-loop items (`change.csv`; change from pass 1 to pass 3 per item)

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

## Stop rule (`stop_rule.csv`)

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

## Counter examples (`negatives.csv`, lift, pooled n = 95)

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

## Open

- A size-matched test (compare items with similar box size, or gold regions of fixed size) and more items.
- Not done: per-head maps (a few heads may ground much better than the mean), entropy and pass-to-pass stability from the
  roadmap, a learned gate on predicted grounding.
- Sinks here come from other items of the same grid. The roadmap's other option (unrelated questions on the same image,
  `core/tokens/keypatch.py`) needs a GPU run.
- No multiplicity correction anywhere.
