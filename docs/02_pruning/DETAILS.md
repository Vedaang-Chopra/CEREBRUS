# Phase 02: Pruning - technical details

Contents: visual-token compression baselines, implementation, feature extraction, comparison protocol, and batched evaluation.

> Status: technical record; current results and decision state are in `README.md` and `docs/STATUS.md`.

## Visual-token compression baselines (S4 / S5)

> **Superseded decision (Nov 27, 2026):** DivPrune was selected from the earlier S5 GQA/TextVQA comparison. The broader Set-B comparison on Nov 29 ranked lowres first; this note retains the earlier pick as history, not the current winner.

**Final set for the Dec 3 POC (Vedaang, Nov 25 evening):** controls `random`, `uniform`, `text_mean`, `lowres`; methods
`crisp_lite` (reimplemented, no official code), `rediprune`, `divprune`, `visionzip` (official code). Optional
`cdpruner_style`. ToMe and TRIM later. They form a 2×2: question relevance only (crisp_lite), relevance + diversity
(rediprune), diversity only (divprune), visual saliency without the question (visionzip). Build brief:
`archive/2026-11/docs/04_prompts/s4_s7_build.md`. The table below is the full research record.

Decided Nov 25, 2026 (Vedaang). Goal: strong training-free baselines for QAFE, built from the **official code** of each
method. No method is replaced by a simplified version without saying so: a method whose scorer had to change is named
`<method>-style` in code, tables and the paper. Methods without official code stay in the literature review only.

## Our vision tower (what the methods plug into)
`Inkling2VisionModel` (transformers `models/inkling2/modeling_inkling2.py` @ `2f1bc5e321b9`): 23 pre-norm ViT layers,
hidden 1024, 16 heads, patch 20, one CLS per image, learned 32×32 absolute positions + axial 2D RoPE, eager/sdpa/flash.
No final norm. Then `Inkling2VisionMerger`: groups of **4 adjacent patches (2×2)** → Linear 4096→4096, GELU, → 2304 =
one decoder token. **No aligned text encoder** (no CLIP text tower, no `visual_projection`).

Consequences:
- Selecting whole 2×2 units before the merger = selecting projected tokens after it. Pre- vs post-projector changes
  only the features a method **scores** on, not what the decoder sees.
- Only in-ViT methods (ToMe) save vision-tower FLOPs. All others save decoder FLOPs only.
- Methods that need a CLIP text tower cannot run as published: their relevance term is replaced (→ `-style`).

## Methods

| Method | Official code @ commit | License | Reused verbatim | Glue we write | Runs as |
|---|---|---|---|---|---|
| random, uniform, text_mean | ours | — | — | — | controls |
| **CDPruner** | Theia-4869/CDPruner @ `9541616c40fc` | Apache-2.0 | DPP kernel `L = diag(r) S diag(r)` + greedy MAP (`llava/model/llava_arch.py` `encode_images` l.141-187) | relevance `r` = cosine to mean question input embedding, min-max normalized (upstream uses the CLIP text tower); also `r = 1` (DPP diversity only) | **CDPruner-style**, post-projector |
| **ReDiPrune** | UA-CVML/ReDiPrune @ `ba04aa4427f7` | Apache-2.0 | `_select_text_cond` (l.38-127) and `extract_question_embedding` (~l.293) of `LLaVA-NeXT/llavavid/model/llava_arch.py` (its query-dimension matching does not run: equal widths) | k instead of env vars; features = projected tokens (2304-d), the width of the question embedding. **Deviation:** upstream scores before the projector; our pre-merger features are 1024-d and the 2304-d query cannot be matched to them without pooling | **ReDiPrune** (post-projector); note: upstream is LLaVA-NeXT-Video only |
| **TRIM** | FreedomIntelligence/TRIM @ `f2032236583b` | Apache-2.0 | selection + one mean token of the unselected (`clip_encoder.py` `token_reduction` l.67-134) | scorer = question input embeddings vs projected tokens (not CLIP-aligned); k fixed (no IQR) | **TRIM-style**; faithful TRIM **blocked** (needs CLIP text tower). Outputs keep + 1 tokens |
| **ToMe** | facebookresearch/ToMe @ `af95e4b1befa` | CC BY-NC 4.0 | `tome/merge.py` (`bipartite_soft_matching`, `merge_wavg`, `merge_source`), `parse_r` | our ViT layer/attention forward with size-weighted proportional attention, per-image loop, merged positions; **merges 2×2 units, not patches**, so the merger gets the input it was trained on and the final count is exact | **ToMe (unit-level)**; per-patch ToMe at exact 25/50% is not possible with a 2×2 merger |
| DivPrune | vbdi/divprune @ `799e2d950aa0` | CC BY-NC 4.0 | max-min diversity selection | none (post-projector) | optional, cheap; ReDiPrune builds on it |
| CRISP / crisp_lite | none found | — | — | — | **excluded**, literature only |
| HQAP | none found | — | — | — | **excluded**, literature only |

Not added for Dec 3 (official code, but they prune inside the decoder or need ViT attention): FastV, SparseVLM, DART,
VisionZip, PruMerge. Candidates for the full paper.
CC BY-NC code (ToMe, DivPrune): fine for the course paper; check before any public release.

## Code layout
- Upstream repos cloned read-only to `old_code/third_party/<name>/` (git-ignored), at the commits above.
- Reused code copied to `adaloop/core/tokens/methods/<name>.py` with a provenance header
  (`# Ported from <repo>:<path> @ <commit>, <license>`), the copied part unchanged, glue below it.
- One interface for every method: `compress(vlm, inputs, question, k, cfg) -> (mm_encoder_outputs, info)`;
  `info` = kept token count, compression time, extra FLOPs. Selected by `cfg["compressor"]`; `none` = bypass (k = 100%).
- Loop-state extraction (`record_pass_states`, per-pass features) is unchanged: it reads decoder states after
  compression.

## Original S5 protocol (Nov 25 plan)
Frozen model, dev split, GQA + TextVQA, R = 3, answer format from S2, k ∈ {25, 50, 100}%.
Per method × k: accuracy, FLOPs (ViT + decoder + compression overhead), latency, compression time, actual visual
token count. 20 items per benchmark first (check), then the full dev split (100 per benchmark).
The original planned winner rule was best accuracy at k = 25% and 50% within noise, ties broken by cost. The later Set-B evaluation below supersedes this initial small-benchmark selection as the broader method comparison; compressor choice for post-training remains undecided.

## As built (S4a)
Interface: `compress(vlm, inputs, item, k, cfg) -> (model inputs for generation, info)` in
`adaloop/orchestration/compress.py`. Kept count `K = max(1, int(N * k))` for every method except `lowres`.
At `K = N` nothing is scored: the same packed path runs with every token. Parameters: `compression:` in `configs/mvp.yaml`.
Upstream clones: `old_code/third_party/{rediprune,divprune,visionzip}`; each ported file's header lists the changes.

| Method | What runs here (deviations from the paper) |
|---|---|
| random, uniform, text_mean | random: seed = split seed + crc32(item id). text_mean: mean embedding of the question without the instruction suffix |
| lowres | long side (step 4 px, at most `res_px`) whose `ceil(w/40) * ceil(h/40)` is closest to k × full count; the count is not exact |
| crisp_lite | **not full CRISP.** spaCy nouns (NOUN, PROPN) → mean subword input embeddings → best cosine per projected token; top 75% of K, then 25% farthest-point fill. No per-noun quota (Eqs. 3-4), no feature-diversity stage (Eq. 5). No noun: rank by CLS attention (as the paper) |
| rediprune | upstream `_select_text_cond` byte-identical, α = 0.5, τ = 0. **Scored after the projector** (deviation, approved by Vedaang): features = projected tokens (2304-d), query = upstream `extract_question_embedding` (2304-d), so upstream's dimension pooling does not run. Before the projector our features are 1024-d and the query could not be matched without pooling. Upstream scores before the projector |
| divprune | upstream max-min on the projected tokens (cosine distance). An index picked twice (only possible with identical tokens) raises |
| visionzip | upstream Qwen2.5-VL merge on the projected tokens. Score = CLS attention of the last ViT layer (our tower has a CLS token; upstream's Qwen path has none and sums over all queries), 2×2 mean; keys = rotary keys, 2×2 and head mean. Contextual = `int(0.05 * N)` tokens, dominant = the rest of K (upstream at 50%: 45% + 5%) |
| cls_iqr | **TRIM IQR rule on CLS attention, not TRIM** (S5b). Rule ported from FreedomIntelligence/TRIM `llava/model/multimodal_encoder/clip_encoder.py` @ `f2032236583b` l.93-107 (Apache-2.0): keep score > Q3 + m·IQR (upstream m = 1.5). Score = the CLS attention used for visionzip (upstream: softmax of negated patch-text similarity); no further softmax. Count = number of outliers (upstream's `int(ratio * N)` can lose one to rounding), at least 1. **No mean token of the unselected** (our decoder never saw one). No budget: `k` = 1.0 in, kept / full recorded per item; knob `compression.cls_iqr.m` (set per cell by the sweep, not in `mvp.yaml`) |

CDPruner-style (optional) is not built.

`cls_iqr` FLOPs: the same CLS attention row as visionzip (the quartiles are not counted).

FLOPs of the step (`core/cost/compression.py`): cosine scores, greedy loops, the question self-attention (rediprune), the
CLS attention row and merge (visionzip). Not counted: softmax/argmax/sort, the spaCy tagger. Wall time `compression_s`
includes all of them.

Checked on a tiny random model (CPU): k = 100% gives identical last logits and ids for every method (R = 1, 3); exact
kept counts at 25/50%; the CLS attention equals the layer's eager attention weights; VisionZip changes only the
contextual target tokens. Real-weight comparisons were later run on Set B; the Nov 29 handoff reports stage 1 (8 methods × k 0.25/0.5, R=1, 14,336 rows) and stage 2 (lowres and DivPrune across R=1..5, 8,192 rows). See `docs/02_pruning/README.md` for results and caveats.

## Features (S4b)
`orchestration/features.py::run_item_cells`; one record per (k, p), from the R = p run, in `features/<variant>/<config_hash>/<item_id>.pt`:
`h_last` (fp16, last core layer, last prompt position), `delta_norm` = ‖h_p − h_{p−1}‖ / ‖h_{p−1}‖, `vis_attn_mass`
(last core layer 17, heads mean, attention of the last prompt position on the kept visual tokens), `entropy`,
`top1_prob`, `kl_prev` = KL(p_p ‖ p_{p−1}) from first answer-token logits (R = p vs R = p − 1 runs), `flops_readout`,
`flops_state`, `n_tokens`, `n_vis`. NaN where there is no earlier pass.
The grid generates every R on its own, so all features of pass p come from that R = p run (nb05: its states equal pass p
of an R = 5 run bit for bit).

## Comparison as built (S5)
`orchestration/compare.py`, nb07 step 6. Cells: `none` at k = 1 once, then each method at k ∈ {0.25, 0.5}, R = 3.
FLOPs per row (`row_flops`): vision tower on the grid it ran on (full for post-ViT methods, smaller for `lowres`) +
prompt forward + decode at the packed length + the compression step. Latency = `vit_s` + `compression_s` + `generate_s`;
with 2 copies it includes contention between them.
Winner rule: per item, mean correctness over both k; best method by that mean over both benchmarks; methods whose paired
95% bootstrap interval against the best contains 0 are tied; lowest mean FLOPs among the tied wins. Controls are
eligible. With few items everything ties, so only the full-dev run can freeze `compressor`.

## Batched evaluation (S5, S7)
`orchestration/cells.py`. Items are taken `eval_batch_size` at a time; the vision tower runs once per item
(`encode_vision`) and every method and k reuses it (`none` and `lowres` run it inside `generate`, as before); one batch
holds one (method, k, R), left padded, with the kept token count free to differ per item. `eval_batch_size` and
`n_copies` are not hashed: finished rows are reused whatever wrote them. Row meaning: `vit_s` is the item's one vision
run, `flops_vit` is counted per row as before. VisionZip's CLS attention is now computed after the vision pass, so it
is in `compression_s` (earlier rows had it in `vit_s`; the sum is unchanged). Batched rows have no time to first token
or per-item latency, so timing comes from a separate pass: `latency_items` items per benchmark, batch 1, one copy,
medians per cell (`latency_table`). S5: nb07 runs it into `<compare folder>_latency/`; its `latency_s`, `compression_s`,
`t_vit_ms`, `t_prefill_ms`, `t_decode_ms` fill the table and F06. Grid: `01_looping/execution/05_cost_timing.py --grid-time` times the same way
(features on) into `grid_timing/grid_timing.csv`; `grid.parquet`'s `t_prefill_ms` / `t_decode_ms` stay empty for batched
rows. `t_prefill_ms` includes the vision tower for `none` and `lowres` only. Batched features differ from batch 1 in floating-point bits.
Checks: nb07 step 6 (same generated ids), nb08 (same outputs, features within tolerance).

## Nov 30 training-free runs

These Set-B dev results are exploratory. Accuracy is percentage, rounded to one decimal place; FLOPs are GFLOPs per item.
The run's compact k labels .2/.5/.8 map to retained-token fractions .25/.5/.75. Each cell below is accuracy / vision FLOPs /
total FLOPs at R=1. Source for every cell: `execution_results/inara_pull/nov30/tables/final_nov30/macro_setB_cells.csv`
(29 rule-graded datasets; n_ds is recorded per row).

| Method | k=.25 | k=.5 | k=.75 |
|---|---:|---:|---:|
| lowres | 44.9 / 105.7 / 1381.4 | 51.6 / 213.0 / 1688.7 | 51.6 / 345.0 / 2000.4 |
| DivPrune | 39.4 / 479.1 / 1743.6 | 46.1 / 479.1 / 1941.9 | 51.5 / 479.1 / 2138.8 |
| ReDiPrune | 39.2 / 458.0 / 1744.6 | 46.5 / 458.0 / 1943.1 | 50.1 / 479.1 / 2147.8 |
| CRISP-Lite | 36.7 / 458.0 / 1742.5 | 43.2 / 458.0 / 1941.6 | 48.2 / 479.1 / 2148.6 |
| Uniform | 37.8 / 458.0 / 1745.2 | 44.0 / 458.0 / 1943.5 | 48.3 / 479.1 / 2161.1 |
| Random | 37.4 / 458.0 / 1746.8 | 45.2 / 458.0 / 1941.2 | 51.2 / 479.1 / 2143.7 |
| VisionZip | 37.4 / 458.0 / 1752.2 | 44.6 / 458.0 / 1941.4 | 48.0 / 479.1 / 2148.2 |
| text_mean | 34.1 / 458.0 / 1742.6 | 40.7 / 458.0 / 1941.9 | 46.6 / 479.1 / 2154.7 |

### Joint k × R macro grid

Each cell is accuracy (%) / total GFLOPs per item. Source for every cell:
`execution_results/inara_pull/nov30/tables/final_nov30/macro_setB_cells.csv`.

| Method | k | R1 | R2 | R3 | R4 | R5 |
|---|---:|---:|---:|---:|---:|---:|
| lowres | .25 | 44.9 / 1381.4 | 46.8 / 2027.6 | 48.2 / 2681.8 | 48.9 / 3323.3 | 49.6 / 3973.4 |
| lowres | .5 | 51.6 / 1688.7 | 54.5 / 2434.5 | 57.6 / 3179.9 | 58.2 / 3929.7 | 57.9 / 4683.0 |
| lowres | .75 | 51.6 / 2000.4 | 57.3 / 2844.4 | 58.6 / 3690.4 | 59.1 / 4535.5 | 60.1 / 5386.8 |
| DivPrune | .25 | 39.4 / 1743.6 | 42.0 / 2388.2 | 43.6 / 3031.5 | 43.7 / 3678.9 | 42.7 / 4325.7 |
| DivPrune | .5 | 46.1 / 1941.9 | 48.0 / 2686.7 | 49.9 / 3430.6 | 49.4 / 4178.3 | 49.2 / 4930.8 |
| DivPrune | .75 | 51.5 / 2138.8 | 53.9 / 2983.2 | 56.1 / 3831.6 | 56.6 / 4678.0 | 56.6 / 5530.0 |

DivPrune k=.75 accuracy is 51.5/53.9/56.1/56.6/56.6 for R1–R5; the earlier 60.7 figure was provisional and wrong.
The complete per-dataset grid (all 448 rows, including n) is retained in `execution_results/inara_pull/nov30/tables/T7_kr_grid.csv`.
Equal-compute table: `execution_results/inara_pull/nov30/tables/kr_equal_compute.csv`; recovery table:
`execution_results/inara_pull/nov30/tables/kr_recovery.csv`; additional headroom and best-R tables:
`kr_headroom.csv` and `kr_best_r_by_k.csv` in the same tables directory. Interpret vision and total FLOPs separately:
only lowres reduces vision-encoder compute; post-ViT pruning leaves vision cost unchanged and reduces decoder inputs.
