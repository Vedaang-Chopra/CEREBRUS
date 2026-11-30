# Phase 01: Looping - technical details

Contents: model abstractions design; Inkling2Loop positions, prompts, pass semantics, and teacher-cache interface.

> Status: design record; current results and stage state are in `README.md` and `docs/STATUS.md`.

## Model abstractions: design (short)

Approved by Vedaang, 2026-11-25. Part of stage S0 in `docs/DEC3_MVP.md`; this note records the design, not a live status checklist.

## Intent
Move loading, inference, loop control and pruning out of notebooks into importable code, so notebooks and grid runs share one path. The original notebook locations named in the approved design have since changed; current notebooks are listed in `notebooks/README.md`.

## Goals / non-goals
- Goals: reusable typed functions; no hidden globals; same behaviour as the notebooks.
- Non-goals: thinking-off prompting (S2), original positions (S3), attention selector,
  heatmap plots, scorers, datasets, FLOPs.
- Anti-goal: a class that collects every model operation.

## Constraints
- Layout from `docs/DEC3_MVP.md` §3; notebooks import only `adaloop.api`.
- Config values in `configs/mvp.yaml`. Code runs only on the GPU host.

## Approaches
- **A (picked): small dataclass + plain functions.** One handle, no globals, each step runs alone.
- B: class with methods. Neat calls, grows into a god class with hooks, pruning, LoRA.
- C: bare functions taking model and processor. Simplest, noisy signatures.

## Design
```
adaloop/api.py             re-exports only
adaloop/core/model/
  load.py        load_model(cfg) -> LoadedVLM(model, processor)
  loops.py       set_loops(vlm, R), count_layer_calls(vlm, inputs)
  prompting.py   prepare_inputs(vlm, question, image=None)
  inference.py   generate(vlm, inputs, max_new_tokens), last_logits(vlm, inputs)
adaloop/core/tokens/
  prune.py       extract_visual_tokens(vlm, inputs), prune_inputs(...)
  selectors.py   random, uniform, text_mean
utils/images.py            load_image(url_or_path, max_side)
configs/mvp.yaml           model_id, memory limits, res_px, max_new_tokens
```
`inference.py` is an addition to the spec's file list.

## Fixes made while porting
- Loader takes no `R` (load-time override is ignored); only `set_loops` sets it.
- Drop the unused `DEVICE_MAP`; placement is `device_map` + memory limits from config.
- `verify_loops` and `test_loop_execution` become `count_layer_calls`.
- Pruning keeps the current packed positions.

## Verification (GPU host)
Layer calls match R; k=100% pruning gives identical logits; logits differ between R=1 and R=3.

## Left to the builder
Exact types, config loading, logging detail.
> Status: technical reference; current run status is in `README.md` and `docs/STATUS.md`.

## Inkling2Loop modeling code: positions and loop passes (stages S3, S3b)

Source read: `huggingface/transformers` @ `2f1bc5e321b9a736200a590d6e7743ccdeb60772` (the `pyproject.toml` pin),
`src/transformers/models/inkling2_loop/modeling_inkling2_loop.py` (the checkpoint's `model_type` is `inkling2_loop`,
not `inkling2`). `main` @ `b62646bbda836d467060b7e3d64028202079b77d` differs only by refactoring in these parts.
Config: `thinkingmachines/TML-d24-varloop-research` @ `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d`.

## Modules and layout
- `Inkling2LoopForConditionalGeneration.model` (`Inkling2LoopModel`) `.language_model` (`Inkling2LoopTextModel`) `.layers`,
  so the path is `vlm.model.model.language_model.layers[i]`.
- 24 layers: prelude 0-5, core 6-17 (`loop_layer_index_start` / `_end`), coda 18-23. Layers 5, 11, 17, 23 use full
  attention, the rest sliding attention (window 1024). A decoder layer returns one tensor.

## Positions
| Structure | Built from | Where |
|---|---|---|
| Relative position bias (all layers) | token **index**: cache length and offset | `get_relative_distance`, `Inkling2LoopRelativePositionBias` |
| Causal and sliding masks | index; `position_ids` only to detect packed sequences when there is **no** attention mask and **no** cache | `create_causal_mask`, `masking_utils._preprocess_mask_arguments` |
| Short convolutions on keys, values, MLP/attention outputs (kernel 4) | neighbouring **index** | `Inkling2LoopShortConvolution`, `Inkling2LoopDynamicShortConvolution` |
| Log-scaling of queries and relative states (full layers only) | `position_ids`; factor `1 + 0.1 * log(max((pos + 1) / 8192, 1))` | `Inkling2LoopLogScale` |

- `forward` (text model, multimodal model, conditional generation) accepts `position_ids`; if None, the text model
  counts them from the cache length. There is no relative-distance argument. The masks, including the conv padding
  mask, can be replaced by passing `attention_mask` as a dict keyed by mask type.
- The multimodal wrapper computes no positions (no 2D or multimodal position scheme); it passes `position_ids` through.
  `forward` also accepts `mm_encoder_outputs`, which pruning uses.
- `generate` creates `position_ids` from the attention mask if none are given, and extends given ones by +1 from the last.

**Conclusion (S3): original positions are not supported; pruning stays packed.** Passing the original `position_ids`
for kept tokens changes nothing below position 8192, because token distances, masks and convolutions never read them.
So `keep_positions` was not added: it would label a packed run as positioned. Supporting it would mean patching
`get_relative_distance` and building custom sliding masks, and convolutions would still treat kept tokens as neighbours unless the
dropped positions stayed in the sequence. That is a change to the model, not built.

Consequence: packing shortens the distance between kept visual tokens, and from the question back to them.

## Prompt and thinking (chat template of the checkpoint)
- Order: the system prompt, then the template's own system message `Thinking effort level: <x>`, then the user image
  and question messages. No generation prompt is added; `add_generation_prompt` is not read.
- `reasoning_effort`: none/minimal/low/medium/high/xhigh/max or a number in [0, 0.99]; it only changes `<x>`.
- A thinking reply is a `<|content_thinking|>` message ended by `<|end_message|>`, then a `<|content_text|>` message,
  then `<|content_model_end_sampling|>` (the `eos_token_id` of `generation_config.json`).
- Thinking budget (`core/model/budget.py`): phase 2 does not reuse the KV cache; it runs the vision tower and the
  prompt forward again over prompt + thinking + appended ids (`n_reprefill_tokens`).
- Thinking tokens are decode cost: FLOPs take all generated tokens. Thinking length may change with R, so rows log it.

## Loop passes (S3b)
- `Inkling2LoopTextModel.forward`: prelude once; first core pass without messages; each later pass restarts from the
  prelude output and gets messages from the previous pass (`message_input`, queries indexed by **layer**, not pass).
  Coda and `final_input` once, after the last pass.
- Nothing inside a core pass reads the total R or uses the pass index in a computation. The pass index only selects
  cache slots (`cache_offset`; R - 1 copies of the core cache layers). The only difference between passes is
  "first pass (no messages)" vs later passes. So pass p of an R = 5 run should equal the end of an R = p run.
- The coda needs the block states, cache, masks and distances of the pass, so there is no simple correct readout at
  pass p of a longer run. Notebook 05 compares the R = p answer with the R = 5 answer instead.
- The checkpoint config has `loop_config.is_varloop: true`; the transformers code never reads it. Not checked against
  a reference implementation.

## Checks on a tiny random model (CPU, same commit, torch 2.15)
Not the real weights. Layer calls = 6 + 12R + 6 for R = 1..5; k = 100% pruning bit-exact; original `position_ids`
at k = 50% give identical logits and identical generated ids; shifting them by 100000 changes logits; without an
attention mask and cache, gapped `position_ids` change logits (packed-sequence masking); pass-p states of an R = 5 run
equal (`torch.equal`) the final states of R = p runs.

## Teacher-cache interface (S8 design)
`orchestration/teacher_cache.py`. Teacher inputs: `item_inputs` with `answer_prefill` = `no_think_prefill`, all other
settings from `mvp.yaml` (including `reasoning_effort`, so the system text matches evaluation), `max_new_tokens` 32. The
vision tower runs once per item (`mm_encoder_outputs`, packed with every token); batches carry one R. Log-probs are the
log-softmax of the generation's own logits (batched, KV cache); nb09 compares them with a teacher-forced full forward.
Layout: `execution_results/teacher/<hash>/R<r>/shard<i>of<n>_copy<j>_part<k>.pt` + `index_shard<i>of<n>_copy<j>.jsonl`.
`n_answer_tokens` = number of answer ids, end token included. The hash covers model, res_px, prompts, answer format,
prefill, reasoning effort, `code_version`, `top_n` and `max_new_tokens`: bumping `code_version` starts a new cache.

## Nov 30 training-free runs

Loop-depth B128 uses frozen TML-d24-varloop, BF16, greedy decoding, seed 42, dev split, full image (k=1), 768 px.
Accuracy and confidence-bound values below are percentages converted from fractions in `T2_loop_depth.csv`. Each cell
shows accuracy [95% CI]; n is per dataset, shown in parentheses. The CSV also contains non-core Set-B datasets; this
table lists the 12 core datasets from the verified facts file.

| Dataset (n) | R1 | R2 | R3 | R4 | R5 |
|---|---:|---:|---:|---:|---:|
| ScreenSpot (128) | 28.9 [21.1,36.7] | 39.8 [31.3,48.4] | 46.9 [38.3,55.5] | 48.4 [39.8,57.0] | 49.2 [40.6,57.8] |
| MMStar (128) | 60.2 [51.6,68.8] | 63.3 [55.5,71.1] | 71.9 [64.1,79.7] | 68.8 [60.9,76.6] | 71.9 [64.1,79.7] |
| MathVista (128) | 47.7 [39.1,56.3] | 52.3 [43.8,60.9] | 58.6 [50.0,67.2] | 57.0 [48.4,65.6] | 57.0 [48.4,65.6] |
| CLEVR (128) | 75.0 [67.2,82.0] | 82.0 [75.0,88.3] | 84.4 [77.3,90.6] | 84.4 [77.3,90.6] | 83.6 [76.6,89.8] |
| VSR (128) | 68.8 [60.2,76.6] | 71.1 [62.5,78.9] | 75.8 [68.0,82.8] | 75.0 [67.2,82.0] | 77.3 [70.3,84.4] |
| GQA (128) | 54.7 [46.1,63.3] | 57.8 [49.2,66.4] | 60.2 [51.6,68.8] | 60.2 [51.6,68.8] | 57.8 [49.2,66.4] |
| OCRBench (128) | 66.4 [58.6,74.2] | 67.2 [58.6,75.0] | 69.5 [61.7,77.3] | 71.1 [63.3,78.9] | 71.1 [63.3,78.9] |
| TextVQA (128) | 68.3 [60.5,75.8] | 70.4 [62.8,77.7] | 70.4 [62.8,77.7] | 72.0 [64.5,79.1] | 73.0 [65.5,80.1] |
| AI2D / Cauldron AI2D (128) | 92.2 [87.5,96.1] | 93.0 [88.3,96.9] | 93.8 [89.1,97.7] | 93.0 [88.3,96.9] | 93.0 [88.3,96.9] |
| DocVQA (80) | 88.8 [81.3,95.0] | 90.0 [82.5,96.3] | 90.0 [83.8,96.3] | 90.0 [82.5,96.3] | 90.0 [82.5,96.3] |
| ChartQA (128) | 79.7 [72.7,86.7] | 82.0 [75.0,88.3] | 79.7 [72.7,86.7] | 78.9 [71.9,85.9] | 79.7 [72.7,86.7] |
| POPE (128) | 85.2 [78.9,91.4] | 85.2 [78.9,90.6] | 84.4 [78.1,90.6] | 84.4 [78.1,90.6] | 84.4 [78.1,90.6] |

Source for every cell: `execution_results/inara_pull/nov30/tables/T2_loop_depth.csv`; metadata: `T2_loop_depth.meta.json`
(experiment loop_depth, config `configs/paper_analysis.yaml`, split dev, n=1745 total source rows).
