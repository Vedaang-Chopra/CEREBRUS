# Figure captions

All figures are drawn by `make_figures.py` directly from the saved tables listed under each entry (paths relative to the repo root). Macro accuracy means the mean over datasets of per-dataset accuracy. Accuracy values in the Set B tables are in percent; others are converted from fractions by the script.

## fig_overview.pdf
Caption: Results at a glance. Each row is a paired comparison on the same questions (accuracy points, 95% CI): 3 vs 1 pass, 5 vs 3 passes, resize vs DivPrune at 25% tokens, question-text selection vs random, the best lower-vision-cost setting vs the baseline (red line: preregistered −2 margin), linear stop head B vs 3 passes (same tasks and new tasks), router vs best fixed at half cost, oracle stop (hollow, reads labels).
Source: `execution_results/tables/final_dec02/paired_differences.csv`, `prereg_verdict.csv`, `execution_results/inara_pull/dec02/stop_gate/step4_matched.csv` (adaptor_B_stop, fixed_3, main_only; pooled_main and pooled_probe), `inara_pull/dec02/router/compare.csv` (router_no_question, cap 0.5), `inara_pull/nov30/tables/T3_controller_policies.csv` (oracle, k=1).

## fig_capability.pdf
Caption: The three main effects by capability group (points; datasets per group in brackets): more loops (R3 vs R1, full image), resize vs DivPrune (25% tokens, R1), and the cost of resizing (lowres 75% R3 vs full R3). Bold: 95% CI excludes 0.
Source: `execution_results/tables/final_dec02/capability_gains.csv`.

## fig_loops.pdf
Caption: (a) Full-image macro accuracy (29 datasets, 928 items) against the number of passes R through the shared core, with the 95% CI band; the top axis gives total TFLOPs per item. Accuracy rises from R=1 to R=3 and then flattens. (b) Answer changes between consecutive passes, summed over the 12 core datasets (128 items each, DocVQA 80; 1,488 item pairs): wrong-to-right changes outnumber right-to-wrong changes at 1-2 and 2-3, and the two are about equal after R=3. (c) Paired per-dataset gain of R=3 over R=1 with 95% CI (12 core datasets, 128 items each, DocVQA 80; many CIs include 0); blue marks CIs above 0.
Sources: `execution_results/tables/final_dec02/macro_setB_cells.csv`, `execution_results/inara_pull/nov30/tables/loop_transitions.csv`, `execution_results/inara_pull/nov30/tables/loop_gains.csv`

## fig_pareto.pdf
Caption: (a) Macro accuracy against total GFLOPs per item for every k x R cell of the full image, lowres (resize before the vision encoder) and DivPrune (prune tokens after the encoder). Colour is the method, marker is k, and lines join R=1 to R=5 at fixed k. The dashed black line is the upper-left Pareto frontier over all plotted cells; the star is the baseline (full image, R=3). (b) Accuracy against vision-encoder GFLOPs at R=3 (filled) and R=5 (hollow), with 95% CI bars; the shaded band is the preregistered "within 2 points of baseline" region (>= 60.3%). DivPrune and the full image have the same vision cost, so their points are shifted left or right by at most 24 GFLOPs for visibility; only lowres moves along the vision-cost axis.
Sources: `execution_results/tables/final_dec02/macro_setB_cells.csv`

## fig_heatmap.pdf
Caption: Macro accuracy (%) for lowres (a) and DivPrune (b) by fraction of visual tokens kept k and passes R, on one shared colour scale. The k=1.0 row is the full image and is identical in both panels. Extra passes help at every k, and lowres is ahead of DivPrune at every k < 1 and R.
Sources: `execution_results/tables/final_dec02/macro_setB_cells.csv`

## fig_compression.pdf
Caption: Macro accuracy at R=1 for eight ways to keep 25%, 50% or 75% of the visual tokens, sorted by mean accuracy, with 95% CI error bars (29 datasets, 928 items). Resizing the image (lowres) is the strongest at 25% and 50% and no method reaches the full image at R=1 (dashed line). The training-free pruners differ by a few points at 75% with overlapping CIs.
Sources: `execution_results/tables/final_dec02/macro_setB_cells.csv`

## fig_latency.pdf
Caption: Batch-1 median latency per example against passes R for the full image (whiskers are the inter-quartile range), plus lowres and DivPrune at k=0.25 (filled) and k=0.5 (hollow) for R=1 and R=3, offset horizontally for readability. Latency grows roughly linearly with R, and token reduction changes it only slightly. Medians are used because single stalls inflate means (the full image R=3 mean is dominated by one 124 s outlier). Latency at k=0.75 was not measured.
Sources: `execution_results/tables/final_dec02/latency_b1.csv`

## fig_evidence_qafe.pdf
Caption: (a) Evidence experiment at a 25% token budget (32 items per dataset, 95% CI bars): full image, lowres, DivPrune, text-mean pooling and Keymap, a privileged oracle that selects tokens using the model's own full-image attention (hatched). The small n gives wide intervals. (b) Question-aware encoder (QAFE) at the main setting (25% budget, R=3, global share 0.5, crop scale 1.0, 160 items): global thumbnail plus a local crop chosen at random, by noun relevance or by decoder attention; the crop chosen by full-image attention (hatched) is an oracle. No QAFE variant beats lowres. (c) Global-share ablation (0.25, 0.5, 0.75) for the global-plus-attention-crop model, the global-only model and lowres (dashed).
Sources: `execution_results/inara_pull/nov30/tables/final_nov30/evidence_v2_accuracy.csv`, `execution_results/inara_pull/nov30/tables/final_nov30/qafe_ablations_macro.csv`

## fig_policies.pdf
Caption: (a) GQA+TextVQA at k=1 on the dev set (256 items, one seed for fixed and heuristic policies; 3 seeds for the adaptors), accuracy against mean compute relative to fixed R=3. Fixed R=1 to R=5 form the black line; heuristic stop rules (repeat string, entropy, top-1 probability, KL to previous pass) and the linear stop adaptors A and B (lambda sweep, trained on the main set only) are compared with it. The open star is the oracle stop, which reads the labels and is not achievable. (b) Upfront router (dev, GQA+TextVQA): accuracy against FLOPs cap, with the best fixed policy (hull mix chosen on train) derived as router accuracy minus the paired difference; the dotted line is the label-reading oracle. No router or learned policy beats the best fixed policy beyond noise.
Sources: `execution_results/inara_pull/dec02/stop_gate/step4_curves.csv`, `execution_results/inara_pull/nov30/tables/T3_controller_policies.csv`, `execution_results/inara_pull/dec02/router/compare.csv`

## fig_depth_sft.pdf
Caption: (a) Validation accuracy against R after 32 SFT steps for the base model (step 0), the standard control (SFT at R=3 only), and depth SFT with uniform or progressive depth sampling (64 validation items, one seed). Depth SFT is not clearly better than the standard control. (b) Dev accuracy (256 items, one seed) against R for the base model and the v1 depth-SFT pilots; the v1 pilots are below base at most R, with paired CIs that include 0.
Sources: `execution_results/inara_pull/dec02/depth_sft_v2/pilot_v2_standard/val_history.jsonl`, `.../pilot_v2_uniform/val_history.jsonl`, `.../pilot_v2_progressive/val_history.jsonl`, `execution_results/inara_pull/dec02/depth_sft/tables/accuracy.csv`
