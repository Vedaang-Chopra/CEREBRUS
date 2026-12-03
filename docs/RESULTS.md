# Results for the Dec 3 paper

Updated Nov 30, 2026. Accuracy values are percentages. For CSVs with accuracy fractions, values are multiplied by 100; CSVs already in percent remain unchanged. Detailed per-dataset tables are linked below.
All Nov 30 experiments in this report are exploratory; none is confirmatory because the protocol is not frozen.

## 0. Authoritative headline tables (Dec 2 rebuild from per-item rows)

One command rebuilds every number in this section from one saved file (CPU, ~10 s):
`PYTHONPATH=. python scripts/paper_tables.py` → `execution_results/tables/final_dec02/`
(rows: `execution_results/paper_rows/paper_rows_dec02.parquet`, 88,970 per-item rows, built on Inara with
`adaloop.analysis.paper_rows.load_paper_rows(configs/paper_analysis.yaml)`; code `adaloop/analysis/setb_tables.py`;
comparisons listed in `configs/paper_analysis.yaml` `headline:`). Where this section differs from later sections, this
section wins.

- **Item set:** every cell uses the same 928 Set-B items (29 rule-graded datasets × 32 dev items). Macro = mean of
  per-dataset accuracy. CIs: 95% paired bootstrap, items resampled within each dataset, 10,000 draws, seed 0.
- **Changes vs the Nov 30 `macro_setB_cells.csv`** (built ad hoc, no script): accuracy moves ≤ 0.3 points in 4 cells
  (DivPrune .25 R1 39.4 → 39.1, .25 R5 42.7 → 43.0; lowres .5 R3 57.6 → 57.7; lowres .25 R5 49.6 → 49.7).
  **Vision GFLOPs for post-encoder selectors at k = .25/.5 were wrong (458.0):** `set_compare` rows saved no
  `flops_vit`, so the value came from 2 latency items per dataset. A post-encoder selector encodes the full image:
  the correct value is 479.1, the same as the full image. Lowres .25 vision is 105.2 (was 105.7).

Accuracy (%) / total GFLOPs per item, `macro_setB_cells.csv`:

| Method | k | vision GFLOPs | R1 | R2 | R3 | R4 | R5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full image | 1 | 479.1 | 54.0 / 2338 | 58.2 / 3285 | **62.3 / 4241** | 61.5 / 5186 | 62.1 / 6136 |
| lowres | .75 | 345.0 | 51.6 / 2000 | 57.3 / 2844 | 58.6 / 3690 | 59.1 / 4535 | 60.1 / 5387 |
| lowres | .5 | 212.7 | 51.6 / 1689 | 54.5 / 2435 | 57.7 / 3182 | 58.2 / 3930 | 57.9 / 4683 |
| lowres | .25 | 105.2 | 44.8 / 1389 | 46.8 / 2028 | 48.2 / 2682 | 48.9 / 3323 | 49.7 / 3981 |
| DivPrune | .75 | 479.1 | 51.5 / 2139 | 53.9 / 2983 | 56.1 / 3832 | 56.6 / 4678 | 56.6 / 5530 |
| DivPrune | .5 | 479.1 | 46.1 / 1942 | 48.0 / 2687 | 49.9 / 3434 | 49.4 / 4178 | 49.2 / 4931 |
| DivPrune | .25 | 479.1 | 39.1 / 1751 | 42.0 / 2388 | 43.6 / 3032 | 43.7 / 3679 | 43.0 / 4350 |

R1 only, k = .25 / .5 / .75 (vision 479.1 for all): random 37.4 / 45.2 / 51.2; ReDiPrune 39.2 / 46.5 / 50.1;
uniform 37.8 / 44.0 / 48.3; VisionZip 37.4 / 44.6 / 48.0; CRISP-Lite 36.7 / 43.2 / 48.2; text_mean 34.1 / 40.7 / 46.6.

Paired differences (points, macro, 95% CI), `paired_differences.csv`:

| Comparison | Diff [95% CI] | Reading |
|---|---:|---|
| full R3 − full R1 | +8.3 [5.8, 10.9] | loops help |
| full R2 − full R1 | +4.2 [2.0, 6.5] | |
| full R4 − full R3 | −0.9 [−2.3, 0.5] | no gain after R3 |
| full R5 − full R3 | −0.2 [−1.7, 1.3] | no gain after R3 |
| lowres .75 R5 − lowres .75 R1 | +8.5 [6.0, 10.9] | loops help compressed input |
| DivPrune .75 R5 − DivPrune .75 R1 | +5.1 [2.6, 7.6] | |
| DivPrune .75 R3 − full R3 | −6.2 [−8.4, −4.0] | |
| lowres − DivPrune, R1, k = .25 / .5 / .75 | +5.7 [3.1, 8.3] / +5.6 [3.3, 7.9] / +0.1 [−2.1, 2.3] | lowres wins at low k, ties at .75 |
| lowres .75 R1 − random .75 R1 | +0.4 [−1.9, 2.6] | tie |
| text_mean / ReDiPrune / CRISP-Lite − random, k = .25 R1 | −3.3 [−5.8, −0.8] / +1.8 [−0.7, 4.3] / −0.7 [−3.1, 1.8] | question-scored selection ≤ random |
| lowres .75 R3 − full R2 (similar total GFLOPs: 3690 vs 3285) | +0.4 [−2.0, 2.8] | tie |

**Preregistration verdict (Oct 1 rule, `prereg_verdict.csv`): NOT MET under every reading.** Baseline full image R3,
62.3%, vision 479.1 GFLOPs. Every cell with lower vision FLOPs misses: lowres .75 at R3 / R4 / R5 is −3.7 [−5.9, −1.5] /
−3.3 [−5.5, −1.1] / −2.2 [−4.6, 0.0]; lowres .5 at R3–R5 is −4.1 to −4.6. Each fails the 2-point absolute point estimate,
the 2% relative point estimate (−1.25 points) and the CI-bound reading (lower bound ≥ −2). The verdict does not depend
on which reading is chosen. The closest cell (lowres .75 R5) also costs 27% more total FLOPs than the baseline.

Run-to-run variation (stand-in for seeds; greedy decoding has no sampling seed; the variation comes from batch
composition). Full image, 726 items on 23 datasets with a reshuffled-batch rerun, `rerun_spread.csv`:

| R | run 0 macro | run 1 macro | SD | answers that change | correctness that changes |
|---|---:|---:|---:|---:|---:|
| 1 | 55.3 | 55.3 | 0.00 | 8.8% | 2.2% |
| 2 | 57.6 | 58.6 | 0.67 | 8.1% | 2.3% |
| 3 | 61.5 | 61.1 | 0.29 | 11.2% | 2.3% |
| 4 | 61.2 | 62.5 | 0.96 | 11.0% | 3.0% |
| 5 | 62.0 | 62.0 | 0.00 | 11.6% | 3.0% |

The R3/R4/R5 differences (≤ 0.9 points) are inside this run-to-run spread (up to 1.4 points between runs at R4).
The earlier "3.4% of predictions flip (0.9% correctness)" is GQA + TextVQA only (`grid_main`); on the other datasets
answer changes are ~11%.

Batch-1 latency (`latency_b1.csv`, 2 items per dataset per cell, A40 pair; median seconds): full image R1–R5 0.36 /
0.57 / 0.78 / 1.00 / 1.20; lowres .25 R1 / R3 0.34 / 0.75; lowres .5 R1 / R3 0.35 / 0.76; DivPrune .25 R1 / R3 0.35 /
0.76. No k = .75 cells. Means are skewed by single stalls (max 124 s at full R3; 49 s for random and VisionZip .25),
so report medians. **Latency follows R, not k:** a 78% vision-FLOPs cut (lowres .25) saves ~4% latency at R3.

Backbone training mix (model card + Inkling 2 Mini technical article, local copies in
`docs/reference/literature/model_cards/`): mid-training sampled R = 1..5 in a 1:2:6:2:1 ratio and post-training used
R = 3 only; the developers warn of unpredictable behaviour at other pass counts and also report flat gains past three
passes. Our saturation after R3 and the failure of early-exit policies are consistent with this; we cannot separate an
intrinsic limit from lower training exposure.

Hardware and compute (`gpu_hours.csv`, method in `gpu_hours_notes.md`): the GQA/TextVQA grid (`grid_main`) and the
other-dataset grids (`grid_extra`) ran on PACE-ICE H200 (one model copy per GPU); everything else on Inara A40 pairs.
Grid cells therefore mix rows from two hosts. Reported experiments: ≈ 113.4 GPU-hours (A40 + H200; about 49 GPU-h estimated
from file times). Per-capability effects: `capability_gains.csv` (paper Fig. 10; appendix Table 8). Qualitative examples:
`qualitative_examples.csv` (`scripts/qualitative_examples.py`; question text from `item_text.parquet`, built from
Inara `execution_results/sets/B.jsonl`).

## 1. Setup

| Item | Protocol |
|---|---|
| Model | Frozen `thinkingmachines/TML-d24-varloop-research` (TML-d24-varloop) |
| Precision / resolution | BF16; full image 768 px |
| Hardware | Inara, 4× A40; two model copies, one per GPU pair ([0,1], [2,3]) |
| Decoding / seed | Greedy; seed 42 |
| Split | Dev only; sealed GQA and TextVQA test splits untouched |
| Item counts | Set B: 32 items × 32 datasets; 29 rule-graded datasets in macro means. Core loop-depth set: 128 items per dataset, except DocVQA n=80. CSV table n can vary; see each table metadata. |
| Graders | Rule graders; ChartQA headline grading uses `relaxed_clean`. New run rows graded `relaxed` are regraded for analysis. |
| Excluded datasets | Judge-graded VisionThink, BabyVision, Screen2Words excluded from macro means. |
| Confidence intervals | 95% paired item bootstrap where supplied by the source table. |
| Noise | Reshuffled-batch reruns estimate batch-composition effects; greedy decoding is deterministic per batch. Spread in §0. |

## 2. Preregistration and research evolution

- The Oct 1 course rule: match baseline accuracy within a 2% margin while reducing visual FLOPs.
- Mapping: baseline is full image (k=1) at R=3. The proposed absolute-point and CI-bound reading is not yet fixed.
- Closest reported configurations (Set-B macro): lowres k=.75 R5, 60.1% vs 62.3%, visual FLOPs −28%, total FLOPs +27%; lowres k=.75 R3, 58.6%, visual FLOPs −28%, total FLOPs −13%. DivPrune k=.75 R3 is 56.1% with no visual-FLOPs saving. Source: `execution_results/inara_pull/nov30/tables/final_nov30/macro_setB_cells.csv` and verified facts in `.hermes/msg/results_facts_nov30.md`.
- **Verdict: not met under every reading** (2 points absolute, 2% relative, or CI lower bound ≥ −2). See §0 and `execution_results/tables/final_dec02/prereg_verdict.csv`.

Research evolution (per `docs/decisions.md`, 2026-11-30):
- Matryoshka depth became recurrent decoder loop depth because the model exposes a frozen R control without retraining.
- A conventional VLM became TML-d24-varloop for the same compute and training-cost reason.
- Question-conditioned patch selection evolved into adaptive visual compression and QAFE after Set B found question-scored pruning did not beat lowres.
- Visual-only compute became joint visual and reasoning compute because looping changed accuracy.

## 3. Experiment 1 — Loop depth (exploratory)

What this shows:
- Core B128 paired gains from R1 to R3 are largest on pointing, general reasoning and math; gains taper after R3.
- Set-B earlier macro results rise through R3, then are nearly flat through R5.
- Batch composition changes some predictions; oracle R is an upper bound, not an implementable policy.

| Set-B macro, 29 rule-graded datasets | R1 | R2 | R3 | R4 | R5 | Total GFLOPs/item |
|---|---:|---:|---:|---:|---:|---|
| Accuracy (%) | 54.0 | 58.2 | 62.3 | 61.5 | 62.1 | — |
| Cost | — | — | — | — | — | 2338 / 3285 / 4241 / 5186 / 6136 at R1–R5 |
| Vision GFLOPs | — | — | — | — | — | 479 at each R |

Core per-dataset gain table (accuracy percentage-point difference; paired 95% CI): `loop_gains.csv`. Core macro: n=128 per dataset except DocVQA n=80. ScreenSpot +18.0 [9.4, 26.6]; MMStar +11.7 [4.7, 18.8]; MathVista +10.9 [3.1, 19.5]; CLEVR +9.4 [1.6, 17.2]; VSR +7.0 [0.8, 14.1]; GQA +5.5 [0.0, 10.9]; OCRBench +3.1 [−1.6, 7.8]; TextVQA +2.1 [−2.3, 6.9]; AI2D +1.6 [−3.1, 6.2]; DocVQA +1.2 [−3.8, 7.5]; ChartQA 0.0 [−5.5, 5.5]; POPE −0.8 [−3.9, 2.3].

Transitions: wrong→right / right→wrong are 101/53 at R1→R2, 78/38 at R2→R3, 28/31 at R3→R4, and 23/17 at R4→R5, summed across 12 core datasets (1,488 item pairs), `loop_transitions.csv`.

Noise: on GQA + TextVQA, same-item reshuffled batches flip 3.4% of k=1 predictions (0.9% correct flips); DivPrune flips 5–7%. Across 23 datasets the rate is ~11% of answers and 2.2–3.0% of correctness (§0; superseded scope). In `loop_rerun_noise.csv`, per-cell GQA/TextVQA rates vary by method, k and R. Best fixed vs question-oracle R: `loop_best_r.csv`; the oracle is 3–30 points above on hard sets. Noise-corrected oracle (23 datasets with a rerun at every R, 32 items each; best fixed R chosen in-sample): per-question oracle R gains +4.1 pts on average, of which +1.1 is reachable by noise alone (better of two equal runs at the best fixed R); corrected headroom +3.0 pts. Largest corrected gains: InterGPS, MathVision, MMMU-Pro +12.5; IconQA, MapQA +6.2; 0 on 12 of 23 datasets. Source: `final_nov30/noise_corrected_oracle.csv` (computed from raw rows; the notebook's `loop_best_r.csv` noise columns are incomplete because its row filter excludes the noise source).

Caveats: R1–R5 macro values are the Nov 30 recomputation in `execution_results/inara_pull/nov30/tables/final_nov30/macro_setB_cells.csv`, not the earlier summary. The CSV accuracy fractions were converted to percent; values in `T2_loop_depth.csv` and `loop_gains.csv` are fractions. Full per-dataset results: [looping DETAILS](01_looping/DETAILS.md#nov-30-training-free-runs).

## 4. Experiment 2 — Compression

| Setup | Conditions |
|---|---|
| Evaluation | Set B; k=.25, .5, .75; R=1 unless a row specifies otherwise; rule-graded macro excludes judge datasets. |
| Compared methods | lowres, DivPrune, ReDiPrune, CRISP-Lite, uniform, random, VisionZip, text_mean; full image reference. |
| Cost | Report vision FLOPs and total GFLOPs separately. Post-ViT pruning does not reduce vision-encoder FLOPs; lowres does. |

What this shows:
- On Set-B R1 macro, lowres is the only method here that reduces vision-encoder compute; pruning methods leave vision cost essentially at full-image levels.
- Lowres k=.75 improves from 51.6% at R1 to 60.1% at R5, still below full-image R3 (62.3%).
- DivPrune k=.75 R1–R5 progresses 51.5, 53.9, 56.1, 56.6, 56.6%; this replaces the provisional, incorrect 60.7% values.

| Method | k=.25 accuracy / vision / total GFLOPs | k=.5 accuracy / vision / total GFLOPs | k=.75 accuracy / vision / total GFLOPs |
|---|---:|---:|---:|
| lowres | 44.9 / 105.7 / 1381.4 | 51.6 / 213.0 / 1688.7 | 51.6 / 345.0 / 2000.4 |
| DivPrune | 39.4 / 479.1 / 1743.6 | 46.1 / 479.1 / 1941.9 | 51.5 / 479.1 / 2138.8 |
| ReDiPrune | 39.2 / 458.0 / 1744.6 | 46.5 / 458.0 / 1943.1 | 50.1 / 479.1 / 2147.8 |
| CRISP-Lite | 36.7 / 458.0 / 1742.5 | 43.2 / 458.0 / 1941.6 | 48.2 / 479.1 / 2148.6 |
| Uniform | 37.8 / 458.0 / 1745.2 | 44.0 / 458.0 / 1943.5 | 48.3 / 479.1 / 2161.1 |
| Random | 37.4 / 458.0 / 1746.8 | 45.2 / 458.0 / 1941.2 | 51.2 / 479.1 / 2143.7 |
| VisionZip | 37.4 / 458.0 / 1752.2 | 44.6 / 458.0 / 1941.4 | 48.0 / 479.1 / 2148.2 |
| text_mean | 34.1 / 458.0 / 1742.6 | 40.7 / 458.0 / 1941.9 | 46.6 / 479.1 / 2154.7 |
| Full (k=1) | 54.0 / 479.1 / 2338.2 at R1 | — | — |

Table source: `execution_results/inara_pull/nov30/tables/final_nov30/macro_setB_cells.csv` (29 rule-graded datasets; accuracy is percent, costs are GFLOPs/item). **Superseded by §0:** the 458.0 vision GFLOPs at k = .25/.5 are a missing-column artifact; the correct value is 479.1. Here and in source tables with compact k labels, .2/.5/.8 correspond to k=.25/.5/.75. Full method-by-k source table is in [pruning DETAILS](02_pruning/DETAILS.md#nov-30-training-free-runs).

## 5. Experiment 3 — Joint k × R

| Setup | Conditions |
|---|---|
| Evaluation | Set-B macro; lowres and DivPrune across k and R=1–5; full-image R3 reference. |
| Analyses | Equal-compute and recovery comparisons use `kr_equal_compute.csv` and `kr_recovery.csv`. |
| Cost | Vision and total GFLOPs are distinct; post-ViT pruning changes decoder cost, not vision-encoder cost. |

What this shows:
- More reasoning loops recover part of the compression loss, but the low-k cells do not reach full-image R3 accuracy.
- Lowres k=.75 reaches 60.1% at R5; DivPrune k=.75 plateaus at 56.6% from R4 to R5.
- Total cost rises with R; vision cost is constant across R for each compressed input size.

Accuracy (%) / total GFLOPs per item, Nov 30 Set-B macro:

| Method | k | R1 | R2 | R3 | R4 | R5 |
|---|---:|---:|---:|---:|---:|---:|
| lowres | .25 | 44.9 / 1381.4 | 46.8 / 2027.6 | 48.2 / 2681.8 | 48.9 / 3323.3 | 49.6 / 3973.4 |
| lowres | .5 | 51.6 / 1688.7 | 54.5 / 2434.5 | 57.6 / 3179.9 | 58.2 / 3929.7 | 57.9 / 4683.0 |
| lowres | .75 | 51.6 / 2000.4 | 57.3 / 2844.4 | 58.6 / 3690.4 | 59.1 / 4535.5 | 60.1 / 5386.8 |
| DivPrune | .25 | 39.4 / 1743.6 | 42.0 / 2388.2 | 43.6 / 3031.5 | 43.7 / 3678.9 | 42.7 / 4325.7 |
| DivPrune | .5 | 46.1 / 1941.9 | 48.0 / 2686.7 | 49.9 / 3430.6 | 49.4 / 4178.3 | 49.2 / 4930.8 |
| DivPrune | .75 | 51.5 / 2138.8 | 53.9 / 2983.2 | 56.1 / 3831.6 | 56.6 / 4678.0 | 56.6 / 5530.0 |

Grid source: `execution_results/inara_pull/nov30/tables/final_nov30/macro_setB_cells.csv`. Equal-compute pairs and their paired comparisons: `execution_results/inara_pull/nov30/tables/kr_equal_compute.csv`. Recovery/headroom values: `execution_results/inara_pull/nov30/tables/kr_recovery.csv` and `execution_results/inara_pull/nov30/tables/kr_headroom.csv`. Full per-dataset grid: [pruning DETAILS](02_pruning/DETAILS.md#nov-30-training-free-runs).

## 6. Experiment 4 — Question-relevant evidence

| Setup | Conditions |
|---|---|
| Evaluation | R=3, k=.25, Set B, 32 items each for TextVQA, DocVQA, ScreenSpot and GQA. |
| Conditions | Full, lowres, DivPrune, random, text_mean, CRISP-Lite, ReDiPrune, keymap, gold_box. Keymap and gold_box are oracle/privileged; keymap requires a full-image pass and three probe passes, charged. |
| Measures | Accuracy over all items and the full-correct subset; recall and cost. |

What this shows:
- The right 25% of tokens is enough: the oracle keymap (model's own full-image attention, sinks removed) keeps DocVQA at 93.8% (full 90.6%) and TextVQA at 69.7% (full 72.8%), far above DivPrune (62.5%, 49.4%) at the same token count. It needs a full-image pass, so it is an upper bound, not a deployable method.
- Deployable question-conditioned selectors (text_mean, CRISP-Lite, ReDiPrune) do not find that evidence: they are at or below random/DivPrune and below lowres.
- ScreenSpot evidence recall is higher for DivPrune and keymap than random/text_mean, while lowres/full retain all evidence by construction.
- Oracle gold-box is reported only for ScreenSpot; keymap uses a full-image pass plus three probes, and all of that cost is charged.

Accuracy (%) over all items (n=32 per dataset), from `execution_results/inara_pull/nov30/tables/final_nov30/evidence_v2_accuracy.csv`:

| Dataset | Full | lowres | DivPrune | text_mean | CRISP-Lite | ReDiPrune | random | keymap (oracle) | gold_box (oracle) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DocVQA | 90.6 | 81.2 | 62.5 | 46.9 | 50.0 | 62.5 | 40.6 | 93.8 | — |
| TextVQA | 72.8 | 51.9 | 49.4 | 19.7 | 21.9 | 43.1 | 31.2 | 69.7 | — |
| GQA | 59.4 | 50.0 | 53.1 | 40.6 | 43.8 | 40.6 | 46.9 | 53.1 | — |
| ScreenSpot | 56.2 | 21.9 | 0.0 | 9.4 | 6.2 | 3.1 | 3.1 | 15.6 | 12.5 |

Full-correct-subset accuracy table: `execution_results/inara_pull/nov30/tables/final_nov30/evidence_v2_accuracy_full_correct.csv`. Recall table: `execution_results/inara_pull/nov30/tables/final_nov30/evidence_v2_recall.csv`. FLOPs by condition: `execution_results/inara_pull/nov30/tables/final_nov30/evidence_v2_cost.csv`. CSV accuracy values were converted from fractions to percent. Fixed bug: v1 used sinks from the same question's attention map; v2 uses sinks from three unrelated questions. The v1 rows were backed up before the rerun; v2 is the only reported evidence result. Full tables: [post-training encoder DETAILS](04_post_training_encoder/DETAILS.md#nov-30-training-free-runs).

## 7. Experiment 5 — QAFE D1

| Setup | Conditions |
|---|---|
| Evaluation | R=3; token budgets 15% and 25% of full; global share .5; Set B, 32 items per dataset across TextVQA, DocVQA, ChartQA, GQA and ScreenSpot. |
| Conditions | Global thumbnail plus local crop; crop sizes use whole-token units for exact budget. Compare global_relevant, global_attn, global_attn_full and local_only; paired common-item view required. |
| Protocol | Exclude rows outside max(token tolerance, fractional tolerance × target tokens) from matched-budget tables. ChartQA uses relaxed grading in these rows; paired comparisons remain usable, absolute scores are low. No gold-box global_oracle on these datasets. |

What this shows:
- In paired common-item comparisons, no deployable QAFE condition beats lowres overall; losses are significant for several text-heavy cases.
- The only positive significant paired result is oracle `global_attn_full` at ChartQA 25%: +12.5 pp [3.1, 25.0].
- ChartQA uses the `relaxed` grader here, so paired differences are meaningful but absolute scores are low.

Note: section 7 tables were computed before the QAFE ChartQA regrade (ChartQA rows here use `relaxed`); section 7b uses `relaxed_clean`. Paired differences on the other datasets are unaffected.

Paired common-item accuracy (%), mean visible tokens (`mean_n_vis`), n; source `execution_results/inara_pull/nov30/tables/final_nov30/qafe_paired_common.csv` (fractional accuracy converted to percent):

| Dataset | Budget | Condition | Accuracy (%) | Mean n_vis | n |
|---|---:|---|---:|---:|---:|
| ChartQA | 15% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 15.6 / 15.6 / 9.4 / 12.5 / 9.4 / 18.8 | 39.8 / 41.5 / 41.5 / 41.5 / 41.5 / 41.5 | 32 each |
| ChartQA | 25% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 21.9 / 12.5 / 18.8 / 18.8 / 21.9 / 34.4 | 69.6 / 69.2 / 69.2 / 69.2 / 69.2 / 69.2 | 32 each |
| DocVQA | 15% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 62.5 / 56.2 / 40.6 / 50.0 / 37.5 / 68.8 | 40.9 / 39.6 / 39.4 / 39.4 / 39.4 / 39.4 | 32 each |
| DocVQA | 25% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 81.2 / 62.5 / 56.2 / 59.4 / 62.5 / 75.0 | 68.5 / 65.9 / 65.9 / 65.9 / 65.9 / 65.9 | 32 each |
| GQA | 15% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 56.2 / 40.6 / 56.2 / 53.1 / 50.0 / 62.5 | 27.3 / 27.1 / 27.2 / 27.2 / 27.2 / 27.2 | 32 each |
| GQA | 25% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 50.0 / 53.1 / 56.2 / 56.2 / 59.4 / 59.4 | 47.6 / 46.1 / 46.1 / 46.1 / 46.1 / 46.1 | 32 each |
| ScreenSpot | 15% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 12.5 / 3.1 / 6.2 / 6.2 / 12.5 / 9.4 | 36.6 / 36.8 / 36.7 / 36.7 / 36.7 / 36.7 | 32 each |
| ScreenSpot | 25% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 21.9 / 0.0 / 12.5 / 9.4 / 6.2 / 18.8 | 61.9 / 61.2 / 61.2 / 61.2 / 61.2 / 61.2 | 32 each |
| TextVQA | 15% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 43.4 / 38.4 / 21.9 / 25.0 / 27.8 / 29.1 | 44.4 / 42.8 / 42.6 / 42.6 / 42.6 / 42.6 | 32 each |
| TextVQA | 25% | lowres / DivPrune / random / relevant / global_attn / global_attn_full | 51.9 / 49.4 / 37.5 / 37.5 / 55.9 / 46.6 | 74.3 / 71.4 / 71.4 / 71.4 / 71.4 / 71.4 | 32 each |

Paired common-item difference for `global_relevant − lowres`, percentage points [95% paired CI], from `execution_results/inara_pull/nov30/tables/final_nov30/qafe_paired_common_differences.csv`:

| Dataset | 15% budget | 25% budget |
|---|---:|---:|
| ChartQA | −3.1 [−18.8, 12.5] | −3.1 [−18.8, 9.4] |
| DocVQA | −12.5 [−31.2, 9.4] | −21.9 [−37.5, −9.4] |
| GQA | −3.1 [−15.6, 9.4] | +6.2 [−12.5, 25.0] |
| ScreenSpot | −6.2 [−15.6, 0.0] | −12.5 [−28.1, 0.0] |
| TextVQA | −18.4 [−36.4, −3.0] | −14.4 [−29.4, 0.0] |

Other QAFE condition contrasts are in `qafe_paired_common_differences.csv`; secondary comparisons: `qafe_paired_differences.csv`. Token matching exclusions: `qafe_unmatched.csv`; token costs: `qafe_cost.csv`. Bug fixed: crop search windows previously covered the whole thumbnail, forcing center crops; all four crop conditions were rerun, with original rows backed up in `qafe_d1_v1_centercrop_20261130`. There is no deployable QAFE win over lowres; oracle full-attention crop helps only ChartQA 25%. Full per-dataset tables: [post-training encoder DETAILS](04_post_training_encoder/DETAILS.md#nov-30-training-free-runs).

### 7b. QAFE ablations (one factor at a time; Nov 30 evening)

Mean accuracy (%) over 5 datasets (TextVQA, DocVQA, ChartQA, GQA, ScreenSpot; 32 Set-B items each; ChartQA regraded
with `relaxed_clean`). Main setting: budget 15%/25%, global share 0.5, crop scale 1.0, R=3. Source:
`execution_results/inara_pull/nov30/tables/final_nov30/qafe_ablations_macro.csv`. Exploratory.

What this shows:
- Lowres stays best at every budget, share, crop scale and R tested; no QAFE variant reaches it.
- The global thumbnail carries most of the value: thumbnail alone ≈ thumbnail + random crop; local crop alone is 15-20%.
  Giving more of the budget to the thumbnail (share 0.75) moves QAFE toward lowres.
- Loops do not help QAFE (R1/R3/R5 roughly flat), unlike full-image inputs (Exp 1).
- The decoder-attention crop (`global_attn`) beats the noun-relevance crop (`global_relevant`); the oracle full-image
  attention crop is best among crop conditions but still below lowres except on ChartQA.

| Factor (budget 25% unless noted) | lowres | DivPrune | global_only | global_random | global_relevant | global_attn | global_attn_full (oracle) | local_only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R=1 | 51.8 | 37.6 | 33.1 | 34.1 | 35.0 | 45.8 | 47.4 | 15.6 |
| R=3 (main) | 52.9 | 42.4 | 38.8 | 39.4 | 39.4 | 45.6 | 51.2 | 17.5 |
| R=5 | 50.4 | 41.4 | 38.1 | 39.4 | 36.2 | 46.4 | 47.4 | 15.6 |
| share 0.25 (R=3) | 52.9 | 42.4 | 23.8 | 32.0 | 30.3 | 37.8 | 47.9 | 20.9 |
| share 0.75 (R=3) | 52.9 | 42.4 | 49.2 | 47.4 | 46.8 | 50.5 | 50.9 | 16.9 |
| crop scale 0.75 (R=3) | 52.9 | 42.4 | 38.8 | 39.3 | 37.5 | 43.9 | 48.1 | 16.9 |
| crop scale 1.5 (R=3) | 52.9 | 42.4 | 38.8 | 42.4 | 41.3 | 48.4 | 51.8 | 19.4 |
| budget 15% (R=3) | 43.1 | 35.2 | 25.6 | 28.1 | 30.0 | 28.1 | 43.9 | 15.6 |
| budget 50% (R=3) | 66.8 | 53.1 | 50.6 | 50.9 | 56.0 | 61.6 | 63.0 | 20.0 |

Caveats: lowres and DivPrune do not depend on share or crop scale (same rows repeated); global_only and local_only use
part of the budget by design (`budget_role: partial`); means over all rows, not the paired common-item view of section 7.

## 8. Experiment 6 — Adaptive looping/controller (exploratory)

What this shows:
- At k=1, the best fixed policy in the new GQA+TextVQA grid is R4; oracle stop has higher accuracy at fewer mean passes.
- Repeat-answer and confidence-threshold policies do not show a reliable win over matched fixed compute.
- Hidden state predicts current correctness better than scalar signals, but evidence for predicting later fixes remains limited.

| k | Policy | Accuracy (%) | Mean GFLOPs | Mean passes | Difference vs matched fixed (95% CI, pp) |
|---:|---|---:|---:|---:|---:|
| 1.0 | fixed R4 | 66.1 | 5098.9 | 4.00 | — |
| 1.0 | oracle stop | 69.6 | 2529.1 | 1.14 | +7.8 [4.9, 10.8] |
| 1.0 | repeat string | 64.1 | 3630.4 | 2.36 | −0.4 [−1.6, 1.0] |
| 1.0 | entropy threshold | 61.3 | 2519.8 | 1.13 | −0.6 [−1.2, −0.1] |
| 1.0 | top-1 probability threshold | 60.9 | 2511.2 | 1.11 | −0.9 [−2.0, −0.2] |
| 1.0 | KL threshold | 62.9 | 3382.2 | 2.09 | −1.3 [−2.6, −0.3] |
| .5 | fixed R3 | 61.6 | 3136.8 | 3.00 | — |
| .5 | oracle stop | 66.9 | 1993.1 | 1.18 | +9.9 [6.7, 13.1] |

Source: `T3_controller_policies.csv`; it labels these selections exploratory. Why simple policies fail: signals are weak for later fixes, confidence thresholds are not reliable stop criteria, and oracle stop is privileged by access to outcomes. Signal AUROC and per-task tables: `T8_controller_signals.csv`, `T3_controller_per_task.csv`; full tables in [controller DETAILS](03_training_adaptor/DETAILS.md#nov-30-training-free-runs).

### 8b. Linear adaptors on h_last (Dec 2, exploratory, CPU on saved grids)
One `nn.Linear(d, 1)` on the layer-17 last-prompt-token state after each pass, frozen model, k=1. **A** predicts "the
answer at this pass is correct" (BCE). **B** predicts "stopping now is at least as good as any later pass" under
`correct − λ·cost` (BCE; an item wrong at every pass is labelled stop at pass 1). Trained on GQA+TextVQA `ctrl_train`
(807 items), λ curve and one threshold per λ chosen on `ctrl_val` (217), reported on dev (256 main items; 13 other tasks,
~200 items, never trained on). 3 seeds. Gate minus rule at the rule's FLOPs, accuracy points, 95% bootstrap CI:

| Report set | Adaptor | vs fixed R2 | vs fixed R3 | vs answer repeats | vs oracle | Head AUROC (dev) |
|---|---|---|---|---|---|---|
| GQA+TextVQA | A correctness | −2.3 [−5.0, 0.4] | −1.6 [−3.9, 0.6] | −0.3 [−3.0, 2.2] | −8.5 | 0.78 (correct now) |
| GQA+TextVQA | B cost-aware stop | +0.0 [−2.3, 2.4] | +0.5 [−1.5, 2.4] | +1.7 [−0.5, 4.0] | −7.5 | 0.65 (stop label) |
| 13 unseen tasks | A correctness | −5.1 [−9.5, −0.8] | −6.9 [−10.3, −3.9] | n/a | −17.1 | — |
| 13 unseen tasks | B cost-aware stop | −3.9 [−7.4, −0.4] | −5.8 [−9.1, −2.6] | n/a | −16.2 | — |

- B at λ=0 on GQA+TextVQA: 66.2% at 3.6 mean passes (cost 1.13 × R3) vs fixed R4 66.1% at 4 passes (1.22 × R3). It is
  the first learned gate whose point estimate is not below fixed R3 here, but every interval includes 0: no win.
- A ranks correctness well (AUROC 0.78), but "correct now" is not "stop now": at matched FLOPs it loses on every set.
- B overfits: train AUROC 0.97 vs val 0.65 (main_only). Adding the 13 extra tasks to training (dev-derived items) lowers
  B's val AUROC to 0.53 and does not help on any report set.
- Neither adaptor transfers: on unseen tasks both lose 4–7 points to fixed R2/R3, intervals exclude 0.
- At λ ≥ 0.4 both heads always stop at pass 1; their curves never reach the cost of R4/R5.
- Stop errors (GQA+TextVQA, λ=0.1): A premature stops 7.8%, unneeded loops 13.2%; B 6.5% and 16.0%. Fixed R3:
  1.6% and 97.3% ("unneeded loop" = an earlier pass was at least as good, including all-wrong items).

Verdict: hidden-state readiness is predictable (A), but a linear stop rule on it does not beat fixed depth at matched
FLOPs, and it does not generalize to unseen tasks. Same conclusion as §8 and the Nov 28 gate. Tables:
`execution_results/mvp/stop_gate/step4_*.csv` (Mac copy `execution_results/inara_pull/dec02/stop_gate/`); code
`adaloop/core/controller/linear_adaptor.py`, `scripts/stop_gate.py --steps 4`; notebook
`notebooks/03_training_adaptor/01_stop_or_loop.ipynb` Step-12.

### 8c. Variable-depth SFT pilot (Dec 2, exploratory, first post-training run)
LoRA r16 on q/k/v/o of the shared core layers 6–17; everything else frozen. Gold-answer CE at R = 1..5 (one
teacher-forced forward per R, gradients through every executed pass). **uniform**: `Σ_r nll_r / 5`. **progressive**:
`Σ_r (r/15)·nll_r + 0.5·¼·Σ_r relu(nll_r − nll_{r−1}.detach())`. Same 256 `lora_train` items (128 GQA + 128 TextVQA),
order, seed, init and budget (96 steps × 8 samples, ~3 epochs, lr 1e-4, A40 pair, 26–27 GB, ~78 s/step). Eval: 256 dev
items (128 + 128), R = 1..5, batch 1 greedy, 2 runs (identical: batch-1 decoding is deterministic, so the noise term is
0 here).

| Model | R1 | R2 | R3 | R4 | R5 | R1→R5 gain |
|---|---|---|---|---|---|---|
| base | 61.9 | 62.3 | 63.7 | 65.3 | 63.5 | +1.6 |
| uniform | 57.5 | 59.8 | 61.7 | 61.6 | 60.5 | +3.0 |
| progressive | 57.2 | 59.8 | 61.0 | 62.1 | 62.1 | +4.9 |

Macro accuracy (%) over GQA and TextVQA. Paired difference vs base, macro: −1.4 to −4.6 points at every R for both
variants; every macro 95% CI includes 0 (e.g. progressive R1 −4.6 [−9.7, 0.5], R5 −1.4 [−5.7, 2.7]).
Per task: GQA is flat (progressive R5 +2.3 [−3.1, 7.8]); TextVQA loses 3–8.5 points (progressive R1 −8.5
[−16.4, −0.9], the only interval that excludes 0).

- **Loops are more useful after progressive SFT, but only because shallow loops got worse.** R1 drops 4.6 points, so
  the larger R1→R5 gain (+4.9 vs +1.6) is degradation at early depth, not better deep reasoning. No depth beats base.
- Transitions (macro counts, 256 items): progressive wrong→right R1→R2 17 vs base 10; right→wrong R4→R5 2 vs base 5.
  Progressive removes the base model's R4→R5 drop (R5 = R4); uniform does not.
- Oracle-R headroom (noise-corrected, macro): base 3.3, uniform 4.2, progressive 3.8 points. No change that matters.
- FLOPs: identical per R (LoRA cost is negligible), so the accuracy-vs-FLOPs curves are the table above.
- **Confound found:** the training target is the first gold string. For TextVQA that is one annotator's answer, which
  differs from the majority answer in 26 of 128 dev items (20%; e.g. "harvers" vs "croft"). TextVQA, where all the
  loss is, was trained on partly wrong targets. Also ~3 epochs on 256 items (train NLL 1.15 → 0.55) risks
  memorization. Some lost answers are real OCR errors ("Reebok" → "adidas", "LET" → "toilet").

Verdict: in this pilot, neither variant improves accuracy at any depth. Progressive gives the depth curve the intended
shape (monotone, no late drop), but by lowering R1. Before a larger run: fix the gold target (majority answer for
multi-annotator sets), and evaluate on held-out tasks too. Tables: `execution_results/depth_sft/tables/` (Mac copy
`execution_results/inara_pull/dec02/depth_sft/`); code `adaloop/core/train/depth_sft.py`,
`adaloop/orchestration/depth_sft.py`, `scripts/depth_sft.py`; notebook `notebooks/03_training_adaptor/04_depth_sft.ipynb`.

### 8d. Depth SFT v2: grader-matched targets and a standard-SFT control (Dec 2, exploratory, stopped early)
Fixes to v1 (§8c, kept as is): the target is the gold string with the highest eval-grader score (`best_target`; TextVQA
→ majority answer; items whose best target scores < 1 are dropped, 170 TextVQA items in the mixture). 20 training
examples inspected (prompt, answer tokens, labels, loss mask: only the n answer positions + `<|end_message|>`); 5 of 10
TextVQA targets changed. Grad accumulation verified (relative diff 1.5e-7). Text-only inference verified (GSM8K, no
image tokens). Per-step logs (train NLL per R, lr, grad norm, memory, throughput, training FLOPs), validation at step 0 /
every 32 steps, checkpoints kept.

Three variants, same 256 `lora_train` items, order, seed, init, 96 steps × 8, lr 1e-4: **uniform**, **progressive**
(as §8c) and **standard** = SFT at the default depth R3 only (the "more data, no depth" control; ~5× fewer training
FLOPs: 16 s vs 78 s per step). Validation: 64 val items (32 GQA + 32 TextVQA, images disjoint from train), greedy.

| Val acc (%) | step | R1 | R2 | R3 | R4 | R5 | mean |
|---|---|---|---|---|---|---|---|
| base | 0 | 58.4 | 68.3 | 70.3 | 68.8 | 66.1 | 66.4 |
| standard (R3 only) | 32 | 66.9 | 66.1 | 67.2 | 71.9 | 72.3 | 68.9 |
| uniform | 32 | 65.3 | 71.7 | 70.8 | 72.3 | 68.8 | 69.8 |
| progressive | 32 | 63.7 | 64.4 | 68.8 | 70.8 | 71.9 | 67.9 |
| standard | 64 | 63.7 | 68.3 | 66.7 | 65.2 | 66.7 | 66.1 |
| uniform | 64 | 63.7 | 67.2 | 72.3 | 70.3 | 69.8 | 68.7 |
| progressive | 64 | 59.1 | 62.2 | 68.3 | 66.7 | 66.7 | 64.6 |

- The target fix works: val NLL falls 1.3 → 0.77–0.85 at every R (v1 got worse).
- **Standard SFT ≈ depth SFT.** Uniform − standard = +0.9 points mean at step 32, inside the ~±6-point noise of 64
  items. R3-only training also lifts R1, R4, R5: the gain is data/format exposure, not depth adaptation.
- All variants peak at step 32, then accuracy drops while val NLL keeps falling (format overfitting).
- Runs stopped at step ~72/96 (Vedaang, Dec 2) to switch to the learned exit gate (§8f); dev/held-out checkpoint evals
  and the 2k mixture runs (§ DETAILS) were not done. Exploratory; 64 val items only.

Outputs: Inara `execution_results/depth_sft/{pilot_v2_uniform,pilot_v2_progressive,pilot_v2_standard,mix2k_standard}/`
(`history.jsonl`, `val_history.jsonl`, `ckpt/`, `best/`), inspection `pilot_v2/inspect/`, `mix2k/inspect/`, checks
`checks/`; code as §8c plus `adaloop/core/eval/targets.py`, `adaloop/data/sft_mix.py`; config `configs/depth_sft.yaml`
(`pilot_v2`, `mix2k`, `variants.standard`), `configs/depth_sft_mix.yaml`.

### 8e. Upfront compute router (Dec 2, exploratory, CPU on the saved grid)

Question: can a small trained router pick the visual budget k and loop count R per item **before** decoding, and beat
the best fixed budget at matched FLOPs? Frozen VLM, no new captures.

- **Data:** main grid `grid_b8_padded` (15 cells: k ∈ {0.25, 0.5, 1.0} × R 1–5), GQA + TextVQA. Train = ctrl_train
  (1,024 items) minus an image-disjoint ctrl_val (20% of train images; λ-free choices: epoch, architecture). Report =
  dev (256 items). Dev was inspected in earlier work, so these numbers are exploratory. k = 0.75 is not in the grid.
- **Objective:** reward = correct − λ · FLOPs / cost_ref (cost_ref = k 1, R 3), the controller's expected-reward loss,
  λ ∈ {0 … 3.2} (13 values), 3 seeds; MLP width {0, 64, 256} chosen on val.
- **Features (CPU, ~0 FLOPs):** task one-hot; meta (question length, n_vis_full, n_txt, image size, GQA question type);
  question = mean decoder input embedding of the question tokens (read from the checkpoint on CPU). The vision-tower
  `upfront_15way` features were not captured (GPUs busy), so that baseline is not run.
- **Methods:** best fixed (hull mix of two cells chosen on train), task rule (best cell per benchmark on train), type
  rule (per GQA question type), routers (full / no question / task only / no task), oracle (per-item best cell,
  reads labels).

Accuracy (%) on dev, macro over GQA and TextVQA, at matched mean FLOPs; diff vs best fixed with 95% bootstrap CI
(items resampled within benchmark):

| Cap (× cost_ref) | Best fixed | Router full | Router no question | Router no task | Task rule | Type rule | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 58.5 | 57.6 (−1.0 [−3.1, 1.2]) | 59.2 (+0.7 [−0.8, 2.1]) | 57.4 (−1.1 [−3.4, 1.2]) | 59.1 (+0.5 [−0.7, 1.8]) | 58.5 (−0.1) | 75.7 |
| 0.65 | 62.4 | 61.4 (−1.0 [−3.6, 1.7]) | 62.3 (−0.1 [−2.1, 1.8]) | 59.7 (**−2.7 [−5.3, −0.1]**) | 61.4 (−1.0 [−3.6, 1.6]) | 62.6 (+0.1 [−2.3, 2.5]) | 75.7 |
| 0.80 | 64.2 | 62.1 (−2.1 [−4.6, 0.3]) | 64.0 (−0.2 [−2.5, 2.0]) | 61.8 (**−2.4 [−4.4, −0.4]**) | 64.3 (+0.1 [−0.1, 0.4]) | 64.4 (+0.2 [−1.7, 2.1]) | 75.7 |
| 1.00 | 65.3 | — (curve ends below) | — | — | 65.7 (+0.4 [−0.6, 1.5]) | 65.4 (+0.1) | 75.7 |

- **No method beats best fixed.** Every CI includes 0, except two that are significantly **worse** (router without the
  task one-hot at 0.65 and 0.80).
- **The question embedding hurts.** Router full ≤ router without the question at every cap (−1 to −2 points): with
  ~800 training items the 2,304-d embedding overfits. The best router (no question) does what the task rule does.
- **The task explains what the router learns.** The task rule matches the routers; the useful choice is per
  benchmark (TextVQA keeps more tokens, GQA fewer), which best fixed already gets mostly right by mixing two cells.
- **The oracle gap is large (10–18 points), but it is not reachable from upfront features.** The oracle reads the
  labels and picks the lucky cell per item; part of it is per-item noise across cells, not predictable difficulty.
- **Transfer to new tasks was not tested:** the extra-task grids hold dev rows only (no ctrl_train), so a router
  trained there cannot be fit or tuned without using dev.

Verdict: an upfront router on cheap features gives no gain over the best fixed budget on GQA + TextVQA. A gain would
need features that predict per-item difficulty (e.g. the vision-tower `upfront_15way` features, or pass-1 signals as
the controller uses). Outputs: `execution_results/router/` (Mac copy `execution_results/inara_pull/dec02/router/`):
`compare.csv`, `lambda_table.csv`, `arch.json`, `router_rows.parquet`; code `adaloop/orchestration/router.py`,
`adaloop/core/controller/router_features.py`, `scripts/router.py`, config `configs/router.yaml`; notebook
`notebooks/03_training_adaptor/05_compute_router.ipynb`.

### 8f. Learned early-exit gate at layer 17 (Dec 2–3; negative result)
Design (Vedaang, Dec 2): the Inkling looping model (`TML-d24-varloop-research`, R_max 5) plus one sigmoid gate after
layer 17 (last core layer), MoE-router / early-exit style. After pass r the gate gives p_r = P(exit now); pass 5 always
exits; one decision per question. LoRA (r16, q/k/v/o, layers 6–17) and gate train together:

`loss = Σ_r (q_r + α/5)·CE_r` (LoRA) and `gate = Σ_r q_r·(CE_r + λ·FLOPs_r/FLOPs_5) + β·KL(q ‖ uniform)`,
`q_r = p_r·Π_{j<r}(1 − p_j)`. α = 0.1 (auxiliary uniform-depth SFT, against gradient starvation of deep passes),
λ = 0.1, β = 0.01, gate lr 1e-3, LoRA lr 1e-4.

- **Gate input:** layer-17 state at the last *prompt* token from a prompt-only forward (training and inference). Gate
  init w = 0, per-pass biases → uniform exit prior (q = 0.2 each).
- **Inference:** threshold τ tuned on `sft_val` only; compared with τ = 0.5, probabilistic halting, fixed R1–R5, oracle.
  FLOPs are for a simulated early exit (cost of the chosen r + gate); latency is not measured.
- **Checks (GPU, PASS):** causality: gradient of the gate's input state w.r.t. appended answer-token embeddings is
  exactly 0 at R1 and R5 (prompt-token gradient 24–52). A value comparison cannot test this: bf16 kernels shift the
  state 3–11% when *any* tokens are appended, even same-length different ones. Gradient flow: gate 5.5, LoRA 41.
  KV depth: early-exit generation = fixed-R tokens, exactly r core passes on every decode step (both test items at R5).
- **Sanity run** (22 mixture items, 2 per source, 60 steps × 4; val = those 22 + 176 `sft_val`): step-0 validation:

| Policy (step 0, 198 items) | Acc % | Simulated cost (vs R5) |
|---|---|---|
| fixed R1 / R2 / R3 / R4 / R5 | 56.1 / 62.6 / 63.1 / 62.1 / 64.1 | — / — / — / — / 1.00 |
| untrained gate, τ = 0.3 (val-tuned) | 63.1 | 0.67 |
| untrained gate, probabilistic | 61.6 | 0.67 |
| oracle (cheapest correct depth) | 68.1 | 0.58 |

  Headroom from choosing depth is +4.0 points over R5 at most; the main possible gain is compute (oracle 0.58 of R5).
  After one update the exit mass moved toward R5 (q = 0.10/0.12/0.14/0.20/0.44). Run continues; results to follow.
- **Status Dec 2, 18:46 EST: sanity run only, step 26 of 60; no mix2k run, no λ sweep. Not a result.** Step-20
  validation (`sanity_lam0.1/val_rows/step_0020_policies.csv`): fixed R1–R5 57.7 / 60.8 / 62.8 / 62.2 / 63.7%;
  val-tuned gate τ = 0.1: 61.8% at 0.54 × R5 cost (between fixed R2 at 0.50 and R3 at 0.67: on the fixed-depth
  line, not above it); τ ≥ 0.3 exits at R5 for almost every item (cost 0.98–1.00). Oracle 69.3% at 0.57.
- **Caveats that block any claim:** the validation set contains the 22 training items (val = 22 train + 176
  `sft_val`); τ is tuned on the same validation set it is scored on; one seed; 22 training items at ~4.7 epochs.
  For the paper: report as design + checks + "not completed", or omit.
- **Final (Dec 3; held-out 176 `sft_val` items only, `scripts/halt_gate_summary.py` → `execution_results/tables/halt_gate/`;
  raw rows pulled from Inara `execution_results/halt_sft/`, no checkpoints):**
  - Run 1 (sanity, λ = 0.1, best step 40): AUROC p_1 vs "R1 correct" 0.622 [0.538, 0.703] (step 0: 0.500); within-task
    0.631. Fixed R1–R5 56.8 / 60.2 / 64.2 / 63.6 / 64.8% at cost 0.33–1.00; gate τ = 0.2 / 0.3 / 0.5: 60.8% @ 0.64,
    64.2% @ 0.73, 64.2% @ 0.89; oracle 69.3% @ 0.57. τ and checkpoint chosen on the same items (optimistic for the gate).
    Validation NLL doubled by step 60 (overfit on 22 items).
  - Run 2 (mix2k, ~2,000 items, 125 steps, λ = 0.3): gate collapsed to exit at R1 (mean p_1 = 1.000 from step 40).
    R1→R3 NLL gain at step 125 is 0.086 < λ·Δcost = 0.3 × 0.336 = 0.10 (break-even λ ≈ 0.26). Its LoRA raised fixed
    R1 / R3 / R5 from 56.2 / 64.2 / 65.3% to 58.5 / 68.2 / 70.5% (no standard-SFT control); oracle 75.0% @ 0.54.
  - KV-depth check: 16/16 items with tokens equal to fixed depth and exactly r core passes per decode step (both runs).
  - Compute: run 1 3.19 h, run 2 8.66 h on 2× A40 (from file times); checks not counted.
  - Paper claim (§5.4): a weak but real per-question exit signal; no better accuracy–FLOPs trade-off than fixed depth.

Code: `adaloop/core/controller/halting.py`, `adaloop/orchestration/halt_sft.py`, `adaloop/analysis/halting.py`,
`scripts/halt_sft.py`, `configs/halt_sft.yaml`, tests `tests/adaloop/test_halting.py`; notebook
`notebooks/03_training_adaptor/06_halting_gate.ipynb`. Outputs: Inara `execution_results/halt_sft/{checks,sanity_lam0.1}/`.

## 9. Limitations and known gaps

- Results use dev only; the test protocol is not frozen and sealed test data were not touched.
- Set B is 32 items × 32 datasets; judge-graded VisionThink, BabyVision and Screen2Words are excluded from macro means. Core-loop sizes vary; DocVQA has 80 items.
- ChartQA uses `relaxed_clean` for headline analysis, while some saved run rows use `relaxed`; analysis regrades them.
- Batch composition causes prediction flips (3.4% at k=1). Noise-corrected oracle covers 23 datasets (ScreenSpot, CLEVR, MathVista, MMStar, POPE, RealWorldQA reruns are in the older `h1_noise` folder, not included).
- Batch-1 latency exists for k = .25/.5 and full image only (no k = .75 cells; 2 items per dataset per cell); report medians (§0). Current-config thinking-mode comparison was not run.
- Cauldron VSR/AI2D `s8_check` remains pending because the post-training store is not on Inara.
- Full-image R1 compute is not reconciled across older documents (2,332 vs 2,320 GFLOPs); retain source-specific figures.

## 10. Figure and table index

All CSVs below are under `execution_results/inara_pull/nov30/tables/`; metadata accompanies the tables where present. Figure files are under `execution_results/inara_pull/nov30/figures/`.

| Section | File | Experiment / config / split / n |
|---|---|---|
| 3 | `T2_loop_depth.csv` | Loop depth; `configs/paper_analysis.yaml`; dev; meta n=1745 |
| 3 | `loop_gains.csv` | Paired R1→R3 gains; `configs/paper_analysis.yaml`; dev; 12 core datasets, 128 items except DocVQA 80 |
| 3 | `loop_transitions.csv` | Loop transitions; same config and dev source; item-pair totals in facts file |
| 3 | `loop_rerun_noise.csv` | Reshuffled-batch noise; same config; dev; per-dataset n in CSV |
| 3 | `loop_best_r.csv` | Best fixed/oracle R; same config; dev; per-dataset n in CSV |
| 8 | `T3_controller_policies.csv` | Controller policies; exploratory; GQA+TextVQA grids at k=1 and .5; n=256 per policy aggregate |
| 8 | `T8_controller_signals.csv` | Signal AUROC; exploratory; GQA/TextVQA; n_pos/n_neg in CSV |
| 8 | `T3_controller_per_task.csv` | Controller policies per task; exploratory; GQA/TextVQA, n=128 per task |
| 3 | `F15_loops_by_task.png`, `F15_loops_by_task.pdf` | Loop-depth accuracy by task |
| 3 | `loop_transitions.png`, `loop_transitions.pdf` | Loop transitions |
| 8 | `F10_controller_policies.png`, `F10_controller_policies.pdf` | Controller policy comparison |
| 8 | `F10_controller_signals.png`, `F10_controller_signals.pdf` | Controller signal analysis |

## 11. Earlier results (Nov 25-29, kept as recorded)

These are the headline results recorded before the Nov 30 runs (Set B at 32 items, older analysis code). Where the Nov 30 sections above report the same quantity, the Nov 30 value is current.

### Phase 00 — Datasets
Set A contains 2 items per dataset. Set B contains up to 32 development items per dataset across 32 datasets. Set C is a draft inventory of 2,176 rows derived from dev IDs; it is unapproved and may leak evaluation items. Verifier checks are reported complete; judge-graded VisionThink/BabyVision rows are excluded from headline grades. ChartQA cleaning changed the reported score from 31% to 78–84%; training uses `correct_clean`. See [dataset details](00_datasets/DETAILS.md).

### Phase 01 — Looping
At full image (k=1), reported accuracy is 51.2%, 60.1%, and 60.4% at R=1, 3, and 5; selected best-R accuracy is 62.4%. Mean cost is 2,332, 4,193, and 6,059 GFLOPs/item at R=1, 3, and 5; batch-1 latency is 450, 994, and 1,539 ms. Coverage reports 32 datasets and 480 rows per dataset; this is saved coverage, not a full reviewed analysis. Small per-dataset samples make best-R optimistic. Current-configuration thinking comparison is missing. See [looping details](01_looping/DETAILS.md).

### Phase 02 — Pruning
At R=1, lowres leads the method comparison: mean 46.6% across k=.25/.5, versus 42.1% for DivPrune; stage 1 contains 14,336 rows. Stage 2 contains 8,192 rows. The pruning × loop comparison reports full-image R=3 at 60.1% and lowres's best cell at 56.3%; DivPrune + loops is dominated by lowres + loops in this comparison. No CIs; samples are small. Older GQA/TextVQA results selected VisionZip and are not confirmed by Set B. See [pruning details](02_pruning/DETAILS.md) for method and per-cell tables.

**Compute discrepancy:** full-image R=1 is reported as **2,332 GFLOPs** in the looping results and **2,320 GFLOPs** in the pruning × loops results. Both source values are retained; do not reconcile silently.

### Phase 03 — Controller
Layer-17 state AUROC for current correctness is 0.76/0.78 on GQA/TextVQA; predicting whether more loops fix an error is weak (AUROC 0.54, 95% CI 0.41–0.68, n=349). Interim stop-gate comparison: 0 clear wins, 8 unclear, 9 clear losses. The best interim probe-threshold variant was −1.7 points versus best fixed R per task (95% CI −4.8 to 1.4; threshold selected after seeing results). Grounding capture (95 items: ScreenSpot 32, V* 32, AndroidControl 31) reports 44–47% at 3.6–3.7 passes versus fixed R=3 at 51.6%. These are exploratory/interim findings, not a learned-gate win. Stage B capture is CPU-tested but not GPU-run. See [controller details](03_training_adaptor/DETAILS.md).

### Phase 04 — Post-training encoder
No verified S8/S9 training, S10 evaluation, QAFE, or PT-3 performance result is reported. PT-1 code/config readiness is not a training result; GPU smoke, memory, and speed remain unmeasured. See [post-training details](04_post_training_encoder/DETAILS.md).
