# Figure captions

All figures are drawn by `make_figures.py` directly from the saved tables listed under each entry (paths relative to the repo root). Macro accuracy means the mean over datasets of per-dataset accuracy. Accuracy values in the Set B tables are in percent; others are converted from fractions by the script.

## fig_overview.pdf
Caption: **Thinking more helps and resizing beats pruning, but no setting we tried meets the compute goal, and no policy beats a fixed setting.** Each row compares two settings on the same questions: accuracy difference in points with a 95% CI (right of 0: the first setting is better). Orange: more passes (3 vs 1, 5 vs 3). Blue: looking less (resize vs DivPrune at 25% tokens; question-text selection vs random). Purple: the best lower-vision-cost setting (resize 75%, 5 passes) against the full image at 3 passes (red dashed line: the preregistered -2 margin). Green: linear stop head B vs 3 passes (same tasks and 13 new tasks) and router vs best fixed at half cost; the hollow marker is the oracle stop, which reads the answer key and is not a usable method.
Source: `execution_results/tables/final_dec02/paired_differences.csv`, `prereg_verdict.csv`, `execution_results/inara_pull/dec02/stop_gate/step4_matched.csv` (adaptor_B_stop, fixed_3, main_only; pooled_main and pooled_probe), `inara_pull/dec02/router/compare.csv` (router_no_question, cap 0.5), `inara_pull/nov30/tables/T3_controller_policies.csv` (oracle, k=1).

## fig_capability.pdf
Caption: **Loops help most where the model must find or combine things, and resizing costs most on small text.** Rows: capability groups (datasets per group in brackets). Columns, in points: more passes (3 vs 1, full image), resize vs prune (25% of tokens, 1 pass), and cost of resizing (75% of the tokens vs full image, 3 passes). Blue: first setting better; red: worse. Bold: the 95% CI excludes 0. One-dataset groups have 32 questions, so their intervals are wide.
Source: `execution_results/tables/final_dec02/capability_gains.csv`.

## fig_loops.pdf
Caption: **Thinking longer helps up to three passes, then stops helping.** (a) Macro accuracy (line) with 95% CI (band) against passes R for the full image (29 datasets, 928 questions); top axis: total TFLOPs per question. (b) Answers that change at each extra pass on the 12 core datasets (wrong to right in blue, right to wrong in grey); after three passes the two balance. (c) Gain from 1 to 3 passes per core dataset with 95% CI; blue: CI above 0, grey: CI includes 0.
Sources: `execution_results/tables/final_dec02/macro_setB_cells.csv`, `execution_results/inara_pull/nov30/tables/loop_transitions.csv`, `execution_results/inara_pull/nov30/tables/loop_gains.csv`

## fig_pareto.pdf
Caption: **Extra passes do not buy back lost pixels: no setting with less vision compute reaches the baseline.** (a) Accuracy against total compute for every setting of the full image, lowres and DivPrune. Colour: method; marker: token share k; each line joins R=1 to 5; dashed: best trade-off curve; star: baseline (full image, 3 passes). (b) Accuracy against vision-encoder GFLOPs at 3 passes (filled) and 5 passes (hollow), with 95% CI. Shaded band: within 2 points of the baseline (at least 60.3%). DivPrune and the full image share one vision cost, so their points are shifted sideways by at most 24 GFLOPs for visibility.
Sources: `execution_results/tables/final_dec02/macro_setB_cells.csv`

## fig_heatmap.pdf
Caption: **Passes help at every token share, resizing leads at every share, and latency follows passes, not tokens.** (a, b) Macro accuracy (%, rounded) by token share k and passes R for lowres and DivPrune on one colour scale; the full-image row (k=1) is the same in both. (c) Median batch-1 latency (bars: quartiles; the R=5 upper bar is cut off) for the full image (blue line) and, at R=1 and 3, lowres (orange) and DivPrune (green) keeping 25% (filled) or 50% (hollow) of the tokens. Medians are used because single stalls inflate means. Latency at k=0.75 was not measured.
Sources: `execution_results/tables/final_dec02/macro_setB_cells.csv`, `execution_results/tables/final_dec02/latency_b1.csv`

## fig_compression.pdf
Caption: **Resizing the image beats every token-pruning method at 25% and 50%, and only resizing also cuts vision compute.** Macro accuracy at one pass for eight ways to keep 25%, 50% or 75% of the visual tokens (darker bar: more tokens kept; error bars: 95% CI; 29 datasets, 928 questions). Dashed: full image. Vision compute is 479 GFLOPs for every method except lowres (105, 213 and 345 GFLOPs).
Sources: `execution_results/tables/final_dec02/macro_setB_cells.csv`


## fig_evidence_qafe.pdf
Caption: **A good 25% subset of tokens exists, but nothing deployable finds it; a sharp crop does not beat a thumbnail.** (a) Accuracy with 25% of the tokens at 3 passes, four datasets, 32 questions each, 95% CI. Keymap (hatched) picks tokens with the model's own full-image attention, so it is an oracle. (b) QAFE: a low-resolution thumbnail plus a crop (25% budget, R=3, thumbnail share 0.5, 160 questions); pink: thumbnail plus crop; hatched: oracle crop. (c) Accuracy against the thumbnail's share of the budget for thumbnail plus attention crop and thumbnail only; dashed: lowres.
Sources: `execution_results/inara_pull/nov30/tables/final_nov30/evidence_v2_accuracy.csv`, `execution_results/inara_pull/nov30/tables/final_nov30/qafe_ablations_macro.csv`

## fig_policies.pdf
Caption: **Stop rules, stop heads and the router do not beat a fixed setting at the same compute; only an oracle that reads the answer key does.** Accuracy against compute (1 = fixed R=3) on 256 GQA+TextVQA development questions. (a) Fixed depths R=1..5 (black line), stop rules (repeat string, entropy, top-1 probability, KL to previous pass; grey) and linear stop heads A and B (orange, green; 3 seeds). The open star is the oracle stop. (b) Upfront routers (with and without the question; orange, green), a one-line per-task rule (grey) and the best fixed setting (black; router accuracy minus the paired difference). Dotted line: oracle.
Sources: `execution_results/inara_pull/dec02/stop_gate/step4_curves.csv`, `execution_results/inara_pull/nov30/tables/T3_controller_policies.csv`, `execution_results/inara_pull/dec02/router/compare.csv`

## fig_depth_sft.pdf
Caption: **Depth fine-tuning is no better than ordinary fine-tuning.** LoRA, one seed. (a) Validation accuracy (64 questions) against passes after 32 steps: frozen model (black), standard fine-tuning at R=3 only (grey), depth-aware uniform (orange) and progressive (green). (b) First pilot (256 dev questions, before the training targets were fixed): both depth-aware runs fall below the frozen model.
Sources: `execution_results/inara_pull/dec02/depth_sft_v2/pilot_v2_standard/val_history.jsonl`, `.../pilot_v2_uniform/val_history.jsonl`, `.../pilot_v2_progressive/val_history.jsonl`, `execution_results/inara_pull/dec02/depth_sft/tables/accuracy.csv`
