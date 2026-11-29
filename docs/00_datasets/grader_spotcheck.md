> Status (rewritten Nov 29, 2026): current evidence record | This spot-check documents the ChartQA cleaning change and grader limitations. Images were unavailable, so the sample did not validate gold labels. See `evaluation.md` for the active scoring policy.

# Grader spot-check and ChartQA cleaning evidence (2026-11-27)

Rows: `execution_results/mvp/extra_b8_padded/<set>/grid_partial.parquet` (32 dev items per set) and `multiimage_b1` (MuirBench).
Sample: wrong answers at k=1, R=3, the first 10 by item id (all if fewer), read by hand.

**Limit of this check:** the images were not available. "Wrong" means the answer differs in substance from the gold. Gold
labels were not checked against the image (only a few geometry / physics items could be solved from the text).

## ChartQA: standard vs format-cleaned

`correct` (grader `relaxed`) is unchanged. `correct_clean` (grader `relaxed_clean`) adds a cleaning step before the same
5% rule: unit and scale words, currency signs, `%`, comma or space thousands separators, brackets of a list gold.
Regenerate: `python scripts/mvp.py regrade --dir execution_results/mvp/extra_b8_padded/chartqa` -> `grid_regraded.parquet`.

Accuracy, 32 items, standard -> cleaned:

| R | k=0.25 | k=0.5 | k=1 |
|---|---|---|---|
| 1 | .125 -> .375 | .250 -> .688 | .313 -> .844 |
| 2 | .156 -> .406 | .250 -> .625 | .344 -> .844 |
| 3 | .156 -> .406 | .250 -> .625 | .313 -> .781 |
| 4 | .156 -> .438 | .250 -> .625 | .313 -> .781 |
| 5 | .188 -> .469 | .250 -> .656 | .313 -> .750 |

At k=1 the standard score is flat in R (.31 to .34); the cleaned one falls from .84 to .75 (32 items, not tested for noise).

Limits of `relaxed_clean`:
- Numbers are never rescaled. A scale word on one side only is ignored (the gold is in the chart's unit), so a wrong scale
  word cannot be seen: `16 166 billion VND` and `16 166 million VND` are both accepted for gold `16166` (item 1781).
- The 5% rule applies after cleaning: `100%` is accepted for gold `101`, `1,150 million` for `1115.7`.
- A list in another order stays wrong (`Cape Verde, United Kingdom`), as does `just the right amount` for
  `Just the right number`.

## Per set (k=1, R=3)

| Set (grader) | wrong / 32 | read | wrong | format | unclear | Labels |
|---|---|---|---|---|---|---|
| chartqa (relaxed) | 22 | 10 | 3 | 7 | 0 | `correct` not safe; use `correct_clean` |
| docvqa (anls) | 2 | 2 | 1 | 0 | 1 | safe |
| mmstar (mc) | 9 | 9 | 7 | 0 | 2 | safe, some gold noise |
| clevr (exact) | 6 | 6 | 6 | 0 | 0 | safe |
| mathvista (exact_num, mc) | 14 | 10 | 9 | 0 | 1 | safe |
| realworldqa (mc) | 11 | 10 | 9 | 0 | 1 | safe |
| visionthink (judge) | 4 | 4 | 3 | 0 | 1 | **not safe** |
| mathvision (mc, exact_num) | 23 | 10 | 9 | 0 | 1 | safe |
| mmmu_pro (mc) | 16 | 10 | 7 | 0 | 3 | safe except 2 items |
| pope (yesno) | 9 | 9 | 9 | 0 | 0 | safe |
| ocrbench (ocr, ocr_math) | 8 | 8 | 8 | 0 | 0 | safe, lenient |
| screenspot (point) | 15 | 10 | 10 | 0 | 0 | safe as strict hit / miss |
| babyvision (judge, mc) | 26 | 10 | 10 | 0 | 0 | **not safe** (judge rows) |
| muirbench (mc) | 6 | 6 | 6 | 0 | 0 | safe |

"Safe" = no grader or format defect found that would change labels often. It is a small sample, not a validation.

## Examples and notes

**chartqa.** Format: `61.2%` / `61.2` (1143), `0.5%` / `0.5` (1303), `3.6 billion` / `3.6` (1398), `16 166 million VND` /
`16166` (1781), `100%` / `101` (1235). Wrong: `118` / `109`, `47 151` / `233851`, `667 million U.S. dollars` / `1115.7`.
Over all 22 wrong at this cell, cleaning accepts 15.

**docvqa.** 50266 unclear: `U.S. POSTAGE 4c U.S. POSTAGE` contains two of the gold answers but repeats text. 56467 wrong:
`Shan Munro (613)992-8304` / `Dr. Ian Munro`.

**mmstar.** Unclear: 151 asks "mountainous or coastal" and the gold is a third option (`basin`); 938 "wearing a hat?" gold
"Can't be determined", pred "No". The others are a different option than the gold.

**clevr.** All counts, yes/no, size or colour differ from the gold (`5` / `6`). No format issue.

**mathvista.** Unclear: 240, age gap estimated from a photo (`10` / `1`). Wrong, checked from the text: 528 (gold 55 deg),
246 (`1.4` / `13`). Risk in 247: the gold `6.36` is in 10^3 s, which the question does not say; a correct `6355 s` would be
rejected (this prediction, `8.00 x 10^3 s`, is wrong anyway).

**realworldqa.** Unclear: 106, "pedestrians within 10 meters" (`1` / `0`). Others wrong, e.g. `Both` / `Right` (729).

**visionthink (judge-graded; the judge is unvalidated).** 1052 unclear: gold is the letter `A`, pred `husband`, and the
question and options are inside the image. Judge errors seen among accepted rows: 203 accepts `8/10` (option D) for gold `C`
(= `6/10`). 1401 accepts `guidebook` and `travel guide` for the genre `Travel` (debatable).

**mathvision.** 1211 unclear: the question refers to `<image2>`; it was not checked that the item's single image holds it.
183 checked by geometry: the gold (120 deg) is right.

**mmmu_pro.** Two items have letters as option texts, so letter and text collide: `test_Accounting_99`
(options `B`, `A`, ...; pred `B`) and `test_Materials_150` (options `b, d, a, c, e`; gold `A` = text `b`; pred `b`, read as
letter B). Exclude or hand-grade both. Agriculture_13 unclear (the gold itself is debatable).

**pope.** Every miss is a plain yes/no flip. Gold comes from object annotations and was not checked against the images.

**ocrbench.** Real misreads: `280` / `2800`, `BiPetrol...` / `BHPETROL...`, formula with `76N` for `7.6N`. 673 also hit the
answer cap (thinking text leaked into the raw output). The official containment rule is lenient on the accept side
(`mediumy` passes for `medium`, `Fear range` for `Fear`) and strict on LaTeX spelling.

**screenspot.** All misses are coordinates outside the box (no format miss). Near = within 5% of image width and height.

| item | pred | outside by (x, y) | class |
|---|---|---|---|
| 105 | (221, 889) | .000, .000 (0.02% in x) | near |
| 164 | (443, 93) | 0, .029 | near |
| 169 | (0.512, 0.681) | 0, .023 | near |
| 199 | 0.875, 0.588 | .055, .308 | far |
| 227 | (584, 102) | 0, .036 | near |
| 249 | (910, 831) | 0, .066 | far |
| 329 | (516, 313) | 0, .052 | far |
| 350 | (0.905, 0.356) | .135, .007 | far |
| 351 | (0.704, 0.331) | .006, .026 | near |
| 37 | (648, 31) | 0, .004 | near |

All 15 misses at this cell: 10 near, 5 far (far: 199, 249, 329, 350, 399). **Worth checking:** misses lie mostly *above*
the box (at R=3: 10 of 15 at k=1, 22 of 25 at k=0.5, 27 of 31 at k=0.25). This could be model behaviour under pruning or a
vertical offset in the coordinate frame (resize / padding); not investigated.

**babyvision (judge rows unvalidated).** The 10 read differ from the gold (counts, orderings, option letters). Judge error
among accepted rows: 5013_45 accepts both `3, 2` and `4, 2` for `Third Row Second Column`. Accuracy at this cell is 6/32,
so the set carries little signal at this size.

**muirbench.** All six are another option letter than the gold.

## Not done
No other grader was changed. Accepted answers were read only for the judge rows and ocrbench, so false accepts elsewhere
are not covered.
