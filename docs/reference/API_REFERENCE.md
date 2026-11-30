# API reference: `adaloop.api` snapshot

> Status (rewritten Nov 29, 2026): historical reference snapshot | Generated from code at commit `45ca42c` (Nov 28). The export list and “Used in” notebook columns are not guaranteed complete or current. Verify exports in `adaloop/api.py` and signatures at their definitions before use.

Generated from the code at commit `45ca42c` (Nov 28, 2026) by parsing `adaloop/api.py` and each source file (signature + first docstring line). The snapshot listed 418 names. Twelve Stage B names were added by hand (Nov 28, uncommitted); five names were added and the "Used in" column refreshed after the execution-folder split; three Set-A loop API names were added for `03_loop_set_a`. These counts describe that snapshot only. Notebooks and scripts should import only `from adaloop import api`; verify current names in code rather than assuming this table is exhaustive.

Overview, notebooks, scripts and configs: `docs/reference/CODEBASE_MAP.md`. Set-A loop settings for `03_loop_set_a` (loop counts, full-image keep fraction, output path) are in `configs/set_loops.yaml`. Kinds: `def` function, `class`, `const` constant. "Used in" reflects the generated snapshot and may be stale; absence does not prove a name is unused.

## Contents

- 1. Setup, config, GPUs, files (11)
- 2. Data contracts (4)
- 3. Model: load, prompt, generate, loops, hooks (25)
- 4. Datasets and splits (15)
- 5. Answers, scoring, statistics, judge (18)
- 6. Visual tokens, compression, key patches (33)
- 7. Evaluation runs, grids, extra tasks (67)
- 8. Cost (FLOPs) and timing (23)
- 9. Loop inspection, signals, grounding (48)
- 10. Controller, stop gate, baselines (86)
- 11. Post-training (S8-S10) (44)
- 12. Plots, figures, tables (32)

## 1. Setup, config, GPUs, files

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `setup_notebook` | `(config, overrides) -> tuple[Path, dict]` | Prepare a notebook session and return (repo root, loaded config). | `utils/env.py` | archived S1 workflow, 02_thinking, archived S3/S3b workflow, archived baseline workflow, 02_best_method, 06_kr_grid, 03_loop_one_example, 06_loop_signals, 02_stop_loop_look, 01_stop_or_loop, 01_post_training_data, 02_teacher_cache, 03_post_training |
| `select_gpu_group` | `(config, group) -> list[int]` | Restrict this process to one of the config's `gpu_groups`, or all of them; return the physical GPU ids. | `utils/gpus.py` | — |
| `config_hash` | `(cfg) -> str` | Short stable hash of a config dict (key order does not matter; HASH_EXCLUDE keys are dropped). | `utils/hashing.py` | archived S1 workflow, 02_thinking, archived S3/S3b workflow, archived baseline workflow, 02_best_method, 06_kr_grid, 03_loop_one_example, 06_loop_signals, 02_stop_loop_look, 02_teacher_cache, 03_post_training |
| `git_hash` | `(repo) -> str` | Current commit of `repo` (default: this repo), with a `-dirty` suffix if tracked files changed. | `utils/hashing.py` | archived S1 workflow, 02_thinking, archived S3/S3b workflow, archived baseline workflow, 02_best_method, 06_kr_grid, 03_loop_one_example, 06_loop_signals, 02_stop_loop_look, 02_teacher_cache, 03_post_training |
| `load_image` | `(url_or_path, max_side) -> Image.Image` | Load an image from a URL or path as RGB, with the long side at most `max_side`. | `utils/images.py` | 01_load_model, 01_pruning_one_example |
| `resize_long_side` | `(image, max_side) -> Image.Image` | RGB copy with the long side at most `max_side` (never upscales; keeps aspect ratio). | `utils/images.py` | archived S3/S3b workflow |
| `load_config` | `(path) -> dict` | Read a YAML config file into a dict. | `utils/io.py` | 01_load_model, archived baseline workflow, 01_pruning_one_example, 06_kr_grid, 03_loop_one_example, 06_loop_signals, 02_stop_loop_look, 01_stop_or_loop, 01_post_training_data |
| `is_gpu_host` | `() -> bool` | Whether this machine is Inara or a PACE node. | `utils/servers.py` | archived S1 workflow, archived S3/S3b workflow, archived baseline workflow, 02_best_method, 06_kr_grid, 03_loop_one_example, 06_loop_signals, 02_stop_loop_look, 01_post_training_data, 02_teacher_cache, 03_post_training |
| `server_name` | `() -> str` | ADALOOP_SERVER, else the hostname (provenance on result rows). | `utils/servers.py` | — |
| `require_saved` | `(path, made_by) -> Path` | `path` if it exists; else stop with a message naming it and the file or command that makes it. | `utils/paths.py` | archived S1 workflow, archived S3/S3b workflow, archived baseline workflow, 06_kr_grid, 02_stop_loop_look, 01_post_training_data, 02_teacher_cache, 03_post_training |
| `latest_saved` | `(folder, pattern, made_by) -> Path` | The newest file of `folder` matching `pattern` (names that carry a git hash); stops like `require_saved`. | `utils/paths.py` | archived S3/S3b workflow, archived baseline workflow |
| `result_path` | `(name, root, subfolder) -> Path` | First existing read-only saved-result candidate from `configs/results.yaml`; `subfolder` falls back per dataset. | `orchestration/results.py` | 06_kr_grid, 02_best_method, 06_loop_signals, 02_stop_loop_look |

## 2. Data contracts

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `CostParams` | `class` | Active parameters (multiply-adds per token) per part, plus what the attention terms need. | `schemas/cost.py` | — |
| `Item` | `class` | One benchmark question. | `schemas/items.py` | — |
| `GenerationResult` | `class` | Newly generated tokens (on CPU), decoded text, and cost measurements of the call. | `schemas/vlm.py` | 02_thinking |
| `LoadedVLM` | `class` | A loaded model with its processor. | `schemas/vlm.py` | — |

## 3. Model: load, prompt, generate, loops, hooks

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `generate_answers` | `(vlm, inputs_list, cfg, batched) -> list[GenerationResult]` | Generate one result per `prepare_inputs` output under the config's token limits and thinking budget. | `core/model/budget.py` | archived baseline workflow, 02_best_method |
| `record_attention_mass` | `(vlm, visual_mask) -> Iterator[list[float]]` | Yield a list that gets, per core pass, the attention of the last prompt position on the visual tokens. | `core/model/hooks.py` | — |
| `record_first_logits` | `(vlm, batch) -> Iterator[list[torch.Tensor]]` | Yield a list that gets the logits of the first generated token (float32 on CPU), once: (V,), or (B, V). | `core/model/hooks.py` | — |
| `gold_targets` | `(grader, answers, scored_graders) -> list[str]` | The gold answer strings to score; [] when the grader has no single string the model should write. | `core/model/gold_nll.py` | — |
| `target_ids` | `(vlm, answer, lead) -> list[int]` | Token ids of `lead + answer`, then <\|end_message\|>. | `core/model/gold_nll.py` | — |
| `teacher_forced_logp` | `(vlm, inputs, ids) -> torch.Tensor` | Log-prob (n,) of each target id given the prompt and the ids before it, at the current R. | `core/model/gold_nll.py` | — |
| `record_pass_states` | `(vlm, batch) -> Iterator[list[torch.Tensor]]` | Yield a list that gets the last core layer's output at the last prompt position, once per core pass. | `core/model/hooks.py` | archived S3/S3b workflow |
| `generate` | `(vlm, inputs, max_new_tokens, think_budget, stop_ids) -> GenerationResult` | Greedy-decode a single-item batch and measure it; works on full and pruned inputs. | `core/model/inference.py` | 01_load_model, archived S3/S3b workflow, 01_pruning_one_example |
| `generate_batch` | `(vlm, inputs_list, max_new_tokens, think_budget, stop_ids, return_logits) -> list[GenerationResult] \| tuple[list[GenerationResult], list[torch.Tensor]]` | Greedy-decode several single-item inputs as one left-padded batch; one result per item, in order. | `core/model/inference.py` | — |
| `last_logits` | `(vlm, inputs) -> torch.Tensor` | Logits at the last input position, float32 on CPU. | `core/model/inference.py` | archived S3/S3b workflow, 01_pruning_one_example |
| `measure_kv_bytes` | `(vlm, inputs, R) -> tuple[int, int]` | (bytes of cached keys and values, bytes of the convolution states) after the prefill of single-item `inputs`. | `core/model/kv_measure.py` | — |
| `load_model` | `(cfg, force_reload) -> LoadedVLM` | Load the model frozen in eval mode, or reuse the one this process already holds. | `core/model/load.py` | 01_load_model, archived S1 workflow, archived S3/S3b workflow, 01_pruning_one_example |
| `load_models` | `(cfg, n_copies, force_reload) -> list[LoadedVLM]` | `n_copies` independent models; copy j lives entirely on the j-th gpu group. Loaded copies are reused. | `core/model/load.py` | 02_thinking, archived S3/S3b workflow, archived baseline workflow, 02_best_method, 06_kr_grid, 02_teacher_cache, 03_post_training |
| `unload_model` | `() -> None` | Drop every cached copy and free GPU memory. | `core/model/load.py` | — |
| `count_layer_calls` | `(vlm, inputs) -> list[int]` | Run one forward and count how often each decoder layer executes. | `core/model/loops.py` | 01_load_model, archived S3/S3b workflow |
| `expected_layer_calls` | `(vlm) -> list[int]` | Calls each decoder layer should receive in one forward at the current R. | `core/model/loops.py` | 01_load_model, archived S3/S3b workflow, 03_post_training |
| `set_loops` | `(vlm, R) -> None` | Set the number of loop passes for all following forward calls. | `core/model/loops.py` | 01_load_model, archived S3/S3b workflow, archived baseline workflow, 01_pruning_one_example, 02_best_method |
| `prepare_inputs` | `(vlm, question, image, prefill, system, reasoning_effort) -> BatchFeature` | Tokenize one user turn (image first, then question) onto the model device. | `core/model/prompting.py` | 01_load_model, 01_pruning_one_example |
| `count_hooks` | `(vlm) -> int` | Forward hooks and pre-hooks on the model, to check that profiling left none behind. | `core/model/stage_hooks.py` | archived baseline workflow |
| `record_stages` | `(vlm, clock) -> Iterator[StageTrace]` | Hook the model's modules for the calls made inside the block; yield the `StageTrace` that fills up. | `core/model/stage_hooks.py` | — |
| `compare_copies` | `(vlms, items, cfg, R, batch_size) -> list[dict]` | One row per item: the answer from copy 0 alone against the answer with all copies in threads. | `orchestration/copies.py` | 02_thinking |
| `time_copies` | `(vlms, items, cfg, R, batch_sizes) -> list[dict]` | Wall-clock seconds per item with 1 copy and with all of `vlms`, at each batch size. | `orchestration/copies.py` | — |
| `item_inputs` | `(vlm, item, cfg) -> Mapping` | Model inputs for one item (system prompt, resized image, question, effort, prefill); every run uses this. | `orchestration/inputs.py` | 02_thinking, archived S3/S3b workflow, archived baseline workflow, 02_best_method |
| `item_prompt` | `(item, cfg) -> str` | The question text sent to the model (capitalized for TextVQA) plus the `question_suffix` prompt. | `orchestration/inputs.py` | — |
| `check_pass_state` | `(vlm, items, cfg) -> list[dict]` | Compare one R = MAX_LOOPS run per item with a fresh run at every R = p; one row per (item, p). | `orchestration/pass_state.py` | archived S3/S3b workflow |

## 4. Datasets and splits

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `load_androidcontrol` | `(cfg, eval_hashes, dedupe, n) -> list[list[Item]]` | `n` (default `agentic.n_items`) seeded episodes, each a list of its steps as Items in step order. | `data/agentic.py` | — |
| `load_vstar` | `(cfg, eval_hashes, dedupe, n) -> list[Item]` | `n` (default `agentic.n_items`) seeded V* questions. | `data/agentic.py` | — |
| `build_extra_splits` | `(cfg, name, eval_hashes, dedupe, root) -> dict` | Create the manifest of one probe dataset if missing (else check its sizes); return it. | `data/extra.py` | — |
| `load_extra` | `(cfg, name, split, limit, root) -> list[Item]` | The first `limit` questions of `split` of one probe dataset (manifest order) as Items. | `data/extra.py` | — |
| `build_extra_train_splits` | `(cfg, name, eval_hashes, dedupe, root, post_hashes) -> dict \| None` | Create the manifest of one dataset if missing (else check its sizes); return it. | `data/extra_train.py` | — |
| `load_extra_train` | `(cfg, name, limit, root) -> list[Item]` | The questions of one dataset as Items, `ctrl_train` then `dev` in manifest order (`limit`: the first N). | `data/extra_train.py` | — |
| `build_gqa_splits` | `(cfg, root, grow) -> dict` | Create the image-disjoint GQA manifest if missing; return the manifest. | `data/gqa.py` | archived S1 workflow |
| `load_gqa` | `(cfg, split, limit, root, shard, lazy) -> list[Item]` | Load the first `limit` questions of `split` (manifest order) as Items, images decoded as RGB. | `data/gqa.py` | archived S1 workflow, 02_thinking, archived S3/S3b workflow, archived baseline workflow, 02_best_method, 06_kr_grid, 03_post_training |
| `load_multiimage` | `(cfg, eval_hashes, dedupe) -> list[Item]` | `multiimage.n_items` questions: eligible rows in a seeded order, skipping those with an image near an eval image. | `data/multiimage.py` | — |
| `build_multiturn` | `(cfg, root) -> dict` | Create the multi-turn manifest if missing; return it. | `data/multiturn.py` | — |
| `load_multiturn` | `(cfg, root, limit) -> list[list[Item]]` | The first `limit` conversations: per image its questions as Items, in turn order. | `data/multiturn.py` | — |
| `load_manifest` | `(path) -> dict` | Read a manifest and check its stored hash. | `data/splits.py` | archived S1 workflow |
| `make_splits` | `(question_ids, image_ids, sizes, image_fracs, seed) -> dict[str, list[str]]` | Assign whole images to splits by fraction, then sample `sizes[split]` questions per split. | `data/splits.py` | — |
| `build_textvqa_splits` | `(cfg, root, grow) -> dict` | Create the image-disjoint TextVQA manifest if missing; return the manifest. | `data/textvqa.py` | archived S1 workflow |
| `load_textvqa` | `(cfg, split, limit, root, shard, lazy) -> list[Item]` | Load the first `limit` questions of `split` (manifest order) as Items, images decoded as RGB. | `data/textvqa.py` | archived S1 workflow, 02_thinking, archived baseline workflow, 02_best_method, 06_kr_grid, 03_post_training |

## 5. Answers, scoring, statistics, judge

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `holm_adjust` | `(p_values) -> list[float]` | Holm step-down adjusted p-values, in the input order. A NaN (claim not tested) counts as p = 1 in the family | `core/eval/bootstrap.py` | — |
| `paired_bootstrap_ci` | `(a, b, n_boot, seed) -> tuple[float, float, float]` | (mean of a - b, 2.5th, 97.5th percentile of its bootstrap means). a and b are per item, same order. | `core/eval/bootstrap.py` | — |
| `paired_bootstrap_p` | `(a, b, n_boot, seed) -> float` | Two-sided bootstrap p-value of mean(a - b) = 0, over the same resamples as `paired_bootstrap_ci`. | `core/eval/bootstrap.py` | — |
| `grade` | `(grader, pred, answers, choices) -> float \| None` | 1.0 / 0.0 of one prediction under `grader` (exact, exact_num, clean_num, relaxed, relaxed_clean, anls, mc, yesno, | `core/eval/extra_scorers.py` | — |
| `extract_answer` | `(raw_output, hit_limit, prefilled, answer_format) -> str \| None` | Return the final answer text, or None when none can be read. | `core/eval/extract.py` | archived S1 workflow, 02_thinking |
| `pareto_front` | `(costs, accuracies) -> list[bool]` | Per point, True when no other point is at most as costly and at least as accurate, and better in one of the two. | `core/eval/pareto.py` | 02_best_method |
| `add_correct_clean` | `(table) -> pd.DataFrame` | A copy with `correct_clean`: `relaxed_clean` for rows graded `relaxed`, the stored `correct` for all others. | `core/eval/regrade.py` | — |
| `score` | `(benchmark, prediction, answers) -> float` | Score one prediction with the primary scorer of `benchmark`. | `core/eval/scorers.py` | 02_best_method |
| `score_gqa` | `(prediction, answers) -> float` | 1.0 if the prediction, stripped, without final periods and lower-cased, equals the (single) reference. | `core/eval/scorers.py` | archived S1 workflow |
| `score_gqa_lmms` | `(prediction, answers) -> float` | 1.0 if prediction and the (single) reference match, ignoring case and ASCII punctuation, else 0.0. | `core/eval/scorers.py` | archived S1 workflow |
| `score_lmms` | `(benchmark, prediction, answers) -> float` | Score one prediction as lmms-eval does. | `core/eval/scorers.py` | — |
| `score_textvqa` | `(prediction, answers) -> float` | VQA accuracy: mean over references of min(1, matches among the other references / 3). | `core/eval/scorers.py` | archived S1 workflow |
| `summarize_rows` | `(rows) -> dict` | Both accuracies, parse/format/length/forced rates, token counts, timings and peak memory over `rows` (one run config). | `core/eval/summary.py` | — |
| `wrong_predictions` | `(results_dir) -> tuple[list[Path], list[dict]]` | Return (files read, rows scoring 0) from the result JSONL files under `results_dir`; both may be empty. | `orchestration/audit.py` | archived S1 workflow |
| `judge_folder` | `(folder, cfg, root, load, loaders) -> int` | Label every ungraded row of the result files in `folder`; return how many predictions were labelled. | `orchestration/judge.py` | — |
| `load_judge` | `(cfg) -> tuple` | (model, tokenizer) of the pinned judge, all on the first visible GPU. | `orchestration/judge.py` | — |
| `merge_judge` | `(folder, cfg) -> dict[str, tuple[int, int]]` | Fill `correct` of the judge rows in the merged tables (`grid*.parquet`) of `folder`. | `orchestration/judge.py` | — |
| `validate_judge` | `(cfg, root, load, loaders) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]` | Judge a balanced sample of rows that already have exact-match grades. | `orchestration/judge.py` | — |

## 6. Visual tokens, compression, key patches

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `extract_visual_tokens` | `(vlm, inputs) -> tuple[torch.Tensor, ModelOutput]` | Return (projected visual tokens (N, d), the full vision output). | `core/tokens/prune.py` | archived S3/S3b workflow, 01_pruning_one_example |
| `prune_inputs` | `(vlm, inputs, vision_outputs, indices) -> dict` | Keep only the visual tokens at `indices` (sorted, unique). Kept positions are packed. | `core/tokens/prune.py` | archived S3/S3b workflow, 01_pruning_one_example |
| `n_keep_for` | `(n_tokens, k) -> int` | How many of `n_tokens` a keep fraction `k` leaves; every method uses this count. | `core/tokens/selectors.py` | 02_thinking, 02_best_method |
| `question_embeddings` | `(vlm, question) -> torch.Tensor` | Decoder input embeddings of the question tokens, [n_tokens, d]. | `core/tokens/selectors.py` | archived S3/S3b workflow, 01_pruning_one_example |
| `random_selector` | `(visual_tokens, k, seed, n_keep) -> torch.Tensor` | Keep a seeded random fraction `k` of the tokens, or exactly `n_keep` of them. | `core/tokens/selectors.py` | 01_pruning_one_example |
| `text_mean_selector` | `(visual_tokens, text_embeddings, k) -> tuple[torch.Tensor, torch.Tensor]` | Keep the tokens closest (cosine) to the mean question embedding; also return scores. | `core/tokens/selectors.py` | archived S3/S3b workflow, 01_pruning_one_example |
| `uniform_selector` | `(image_grid_thw, k) -> torch.Tensor` | Keep a spatially spread fraction `k` by farthest-point sampling on the grid. | `core/tokens/selectors.py` | 01_pruning_one_example |
| `comparison_cells` | `(cfg) -> list[tuple[str, float]]` | (method, k): the full model once, then every method at every k below 1. | `orchestration/compare.py` | 02_best_method |
| `comparison_table` | `(rows, latency_rows) -> list[dict]` | One line per (method, k, benchmark), and per (method, k) over both benchmarks (benchmark "all"). | `orchestration/compare.py` | 02_best_method |
| `latency_table` | `(rows, keys) -> list[dict]` | Median times per group of `keys`, from batch-1 rows only (a batched row's time is not a latency). | `orchestration/compare.py` | archived baseline workflow |
| `pick_winner` | `(rows, cfg) -> tuple[str, list[dict]]` | Suggested compressor and the evidence: one line per method, best first. | `orchestration/compare.py` | 02_best_method |
| `run_comparison` | `(vlms, items, cfg, out_dir, batch_size) -> list[dict]` | Run every cell on every benchmark's items (resumable, one JSONL per cell); return all rows with FLOPs. | `orchestration/compare.py` | 02_best_method |
| `METHODS` | `const` |  | `orchestration/compress.py` | 02_best_method |
| `compress` | `(vlm, inputs, item, k, cfg, vision, n_keep) -> tuple[Mapping, dict]` | Return (model inputs for generation, info) for keep fraction `k` under `cfg["compressor"]`. | `orchestration/compress.py` | 02_best_method |
| `encode_vision` | `(vlm, inputs) -> VisionRun` | Run the vision tower once on one item's `item_inputs`; pass the result to every `compress` call of the item. | `orchestration/compress.py` | 02_best_method |
| `keypatch_item` | `(vlm, item, cfg, settings) -> tuple[list[dict], dict]` | (one row per method, the maps and the kept indices) of one item. | `orchestration/keypatch.py` | — |
| `keypatch_item_list` | `(cfg, settings, root) -> dict[str, list[str]]` | {set: item ids} from the saved first-run rows: dev items correct at k = 1, R, in manifest order (CPU). | `orchestration/keypatch.py` | — |
| `keypatch_items` | `(cfg, settings, root, listed) -> list[Item]` | The listed items from their loaders; a set that fails to load is printed and skipped. | `orchestration/keypatch.py` | — |
| `keypatch_report` | `(out_dir, cfg) -> pd.DataFrame` | Per set: accuracy of the three methods and the items only one of keymap / divprune gets right (CPU). | `orchestration/keypatch.py` | — |
| `run_keypatch` | `(vlm, items, cfg, settings, out_dir) -> list[str]` | Rows into <out_dir>/rows_<hash>.jsonl and maps into <out_dir>/maps; resumable. Returns the failed items. | `orchestration/keypatch.py` | — |
| `pareto_cells` | `(cfg) -> list[dict]` | The cells of `cfg["pareto"]`: name, method, m (cls_iqr only) and the config keys the cell sets. | `orchestration/pareto.py` | 02_best_method |
| `pareto_seconds_per_answer` | `(cfg, timing_dir) -> tuple[float, str]` | (seconds per answer, where it comes from), for a time estimate. | `orchestration/pareto.py` | 02_best_method |
| `pareto_status` | `(items, cfg, out_dir, reuse_dir) -> list[dict]` | `cell_status` of the sweep's cells: what `run_pareto` with the same arguments would find and still has to run. | `orchestration/pareto.py` | 02_best_method |
| `pareto_table` | `(rows, latency_rows, cfg) -> list[dict]` | One line per cell and benchmark (and "all"): cell, method, m, then the `comparison_table` columns. | `orchestration/pareto.py` | 02_best_method |
| `run_pareto` | `(vlms, items, cfg, out_dir, reuse_dir, batch_size) -> list[dict]` | Every cell on every benchmark's items (resumable; `batch_size` > 1 batches generation, accuracy only); return the rows with FLOPs and latency. | `orchestration/pareto.py` | 02_best_method |
| `resolution_cells` | `(cfg) -> list[dict]` | The cells of `cfg["resolution"]`: name, setting (full \| matched \| fixed_k) and the config keys it sets. | `orchestration/resolution.py` | 02_thinking |
| `resolution_gain` | `(rows, cfg, res_px) -> list[dict]` | Matched DivPrune at `res_px` minus full tokens at `match_res_px`, per benchmark and "all". | `orchestration/resolution.py` | 02_thinking |
| `resolution_memory` | `(vlm, item, cfg) -> dict[int, float]` | Answer `item` with every token at the largest res_px; peak allocated GiB per GPU of this copy. | `orchestration/resolution.py` | 02_thinking |
| `resolution_table` | `(rows, latency_rows, cfg) -> list[dict]` | `comparison_table` per cell (lines per benchmark and "all"), with cell, setting and res_px. | `orchestration/resolution.py` | 02_thinking |
| `resolution_token_counts` | `(vlm, items, cfg) -> list[dict]` | Full visual-token count of every item at every res_px (processor only, no model call). | `orchestration/resolution.py` | 02_thinking |
| `run_resolution` | `(vlms, items, cfg, out_dir, reuse_dir) -> list[dict]` | Every cell on every benchmark's items at batch 1 (resumable); return the rows with FLOPs and latency. | `orchestration/resolution.py` | 02_thinking |
| `run_token_scan` | `(vlm, items, cfg, out_dir, clock) -> list[dict]` | Time prefill and decode over `cfg["profile"]["scan"]` (kept counts x R x batch size); return and save rows. | `orchestration/token_scan.py` | archived baseline workflow |
| `token_scan_table` | `(rows) -> list[dict]` | One line per (method, kept, R, batch size): medians over the batches (`n_vis`: mean). | `orchestration/token_scan.py` | archived baseline workflow |

## 7. Evaluation runs, grids, extra tasks

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `agentic_hash` | `(cfg) -> str` | `config_hash` without what only chooses how much is run: k_grid, R_grid and agentic.n_items. | `orchestration/agentic.py` | — |
| `agentic_table` | `(out_dir, cfg) -> pd.DataFrame` | The (k, R) table of a run folder, saved there as agentic_cells.csv. | `orchestration/agentic.py` | — |
| `n_answers` | `(units, cfg) -> int` | Answers a complete run holds. | `orchestration/agentic.py` | — |
| `run_agentic` | `(vlm, units, cfg, out_dir) -> int` | Every call of `units` (episodes or questions) at every cell into <out_dir>/rows_<hash>.jsonl. | `orchestration/agentic.py` | — |
| `android_calls` | `(episode, cfg) -> list[Call]` | One call per step: the goal, the gold actions so far as assistant turns, the current screenshot only. | `orchestration/agentic_calls.py` | — |
| `vstar_calls` | `(item, cfg) -> list[Call]` | `direct` (no zoom offered), `zoom` step 1, and `zoom` step 2 after the gold zoom call with its crop. | `orchestration/agentic_calls.py` | — |
| `batch_regime_table` | `(b1, bn, n_boot, seed) -> pd.DataFrame` | Batch 1 against the grid batch on the same items and cells, per k and benchmark (and `all`). | `orchestration/analysis.py` | — |
| `cell_table` | `(grid, splits, variant) -> pd.DataFrame` | Per benchmark and (k, R), main run only: n, accuracy (%) and mean gflops_total over the items of `splits`. | `orchestration/analysis.py` | 06_kr_grid |
| `headroom_table` | `(grid, cfg, variant) -> pd.DataFrame` | T2: per benchmark and cost cap, best fixed, oracle, noise oracle and headroom (accuracy in %, gaps in points). | `orchestration/analysis.py` | 06_kr_grid |
| `load_grid` | `(path, include_reruns) -> pd.DataFrame` | A saved grid.parquet; main-run rows by default, with optional re-runs for noise analysis. | `orchestration/analysis.py` | 06_kr_grid |
| `noise_rate` | `(grid, variant) -> pd.DataFrame` | Run 0 against run 1 on the same item and cell, per benchmark and for all: how often results move on their own. | `orchestration/analysis.py` | 06_kr_grid |
| `diagnose_batch` | `(vlm, items, cfg, cells, R, max_new_tokens) -> list[dict]` | One row per (method, k, item): batch 1 against two batches of size len(items). | `orchestration/batch_diagnostic.py` | 02_best_method |
| `batchable_items` | `(vlm, pool, cfg, n) -> list[Item]` | Up to `n` items of `pool` that have the most partners of equal length (for the batch checks). | `orchestration/batching.py` | 02_best_method, 06_kr_grid |
| `item_chunks` | `(vlm, items, cfg, batch_size) -> list[list[Item]]` | `items` cut into the generation batches of a run; every item appears once. | `orchestration/batching.py` | 06_kr_grid |
| `check_batched` | `(vlm, items, cfg, cells, R, batch_size) -> list[dict]` | For every (method, k): `items` batched as a run would batch them (`item_chunks`) against each item alone. | `orchestration/cells.py` | 02_best_method |
| `compare_gpu_runs` | `(folder_a, folder_b) -> pd.DataFrame` | One row per (k, R): n items, share (%) with equal `pred`, with equal `correct`, mean and min h_last cosine. | `orchestration/cross_gpu.py` | — |
| `cross_gpu_items` | `(cfg, root) -> list[Item]` | The first `cross_gpu.n_per_benchmark` dev items of each grid benchmark: the same list on every machine. | `orchestration/cross_gpu.py` | — |
| `evaluate_item` | `(vlm, item, cfg, R) -> dict` | Answer one item at loop count R under `cfg["compressor"]` and `cfg["k"]`; return its result row. | `orchestration/evaluate.py` | 02_thinking |
| `read_answer` | `(gen, cfg) -> str \| None` | The graded answer of one generation under the config's prefill and answer format. | `orchestration/evaluate.py` | 02_thinking, 02_best_method |
| `read_results` | `(path) -> list[dict]` | Load the rows of a results JSONL file. | `orchestration/evaluate.py` | archived S1 workflow, 02_thinking, archived baseline workflow |
| `set_ids` | `(settings, n, root) -> dict[str, list[str]]` | First `n` dev ids per manifest, in configured manifest order. | `orchestration/sets.py` | 01_set_a, 02_set_b |
| `set_items` | `(settings, n, root) -> tuple[list[Item], dict[str, list[str]]]` | Load manifest-selected dev items; report requested ids that the dataset loaders did not return. | `orchestration/sets.py` | 01_set_a, 02_set_b |
| `set_rows` | `(items) -> list[dict]` | Convert loaded items to JSON-safe records with answers, grader, choices, and image id; no image bytes. | `orchestration/sets.py` | 01_set_a, 02_set_b |
| `save_set` | `(set_, path) -> Path` | Write a set's rows as JSONL at `path`. | `orchestration/sets.py` | 01_set_a, 02_set_b |
| `read_set` | `(path) -> dict[str, Any]` | Read set JSONL into datasets, rows, and empty missing-id lists for verifier checks. | `orchestration/sets.py` | 02_set_b, 04_verifiers |
| `run_set_loops` | `(vlm, items, cfgs, Rs, k) -> list[dict[str, Any]]` | Evaluate each item at each loop count using its dataset config and configured keep fraction. | `orchestration/set_loops.py` | 03_loop_set_a |
| `loop_score_table` | `(rows) -> pd.DataFrame` | Mean score per dataset and R, with gain, loss, flip, and ungraded counts. | `orchestration/set_loops.py` | 03_loop_set_a |
| `save_set_loop_rows` | `(rows, path) -> Path` | Write set-loop evaluation rows to JSONL at `path`. | `orchestration/set_loops.py` | 03_loop_set_a |
| `load_b_grid` | `(root, n_items) -> pd.DataFrame` | Load all set-B saved-grid rows; `DataFrame.attrs["coverage"]` names missing datasets or cells, and ChartQA carries `correct_clean` when regraded rows exist. | `analysis/b_grid.py` | — |
| `dataset_table` | `(root, n_items) -> pd.DataFrame` | One row per set-B manifest with split sizes, source, grader, judge need, and saved-grid coverage. | `analysis/datasets.py` | 01_datasets |
| `task_accuracy_by_r` | `(grid, settings) -> pd.DataFrame` | Accuracy and paired R=1 bootstrap intervals for each dataset and loop count. | `analysis/loops_by_task.py` | 04_loop_results |
| `loop_transition_table` | `(grid, settings) -> pd.DataFrame` | Count items rescued or broken after R=1 without treating ungraded rows as wrong. | `analysis/loops_by_task.py` | 04_loop_results |


| `loop_examples` | `(grid, settings, n_per_dataset) -> pd.DataFrame` | Predictions and grades at each R for changed saved full-image items per dataset. | `analysis/loops_by_task.py` | 04_loop_results |
| `plot_loops_by_task` | `(summary) -> Figure` | Full-image accuracy against loop depth, one line per dataset. | `analysis/loops_by_task.py` | 04_loop_results |
| `check_set_verifiers` | `(set_a) -> list[dict[str, Any]]` | Per dataset, check rule-verifier gold acceptance and wrong-answer rejection without calling a judge. | `orchestration/sets.py` | 04_verifiers |
| `check_judge_verifiers` | `(set_a, settings, root, opener) -> list[dict[str, Any]]` | Call the configured local OpenAI-style judge on right and wrong strings for set-A rows. | `orchestration/sets.py` | 04_verifiers |
| `save_preview` | `(items, folder, name) -> Path` | Write `<name>.json` (every item without its image) and `<name>.jpg` (the first item's image). | `orchestration/preview.py` | archived S1 workflow |
| `load_preview` | `(folder, name) -> list[dict]` | The rows `save_preview` wrote; the first row also gets `image_path`. | `orchestration/preview.py` | archived S1 workflow |
| `run_evaluation` | `(vlm, items, cfg, R, out_path, resume, batch_size, vlms) -> dict` | Evaluate `items` at loop count R, appending rows to `out_path`; return the summary. | `orchestration/evaluate.py` | archived S1 workflow, 02_thinking, archived baseline workflow |
| `extra_dir` | `(cfg, root, base, tag) -> Path` | <out_dir>/<base>_b<size>[_padded][_<tag>]. | `orchestration/extra_grid.py` | — |
| `saved_extra_grid_complete` | `(cfg, root, dataset, items) -> bool` | Whether pulled `grid_extra` rows cover every requested dev item-cell under the same config hash. | `orchestration/extra_grid.py` | — |
| `saved_grid_complete` | `(cfg, root, items, rerun_rows) -> bool` | Whether pulled `grid_main` base rows cover every requested main and noise re-run cell under the same config hash. | `orchestration/extra_grid.py` | — |
| `extra_rerun_items` | `(items, cfg) -> list[Item]` | `extra_benchmarks.n_rerun` of one dataset's items, a seeded sample. | `orchestration/extra_grid.py` | — |
| `run_folder` | `(vlm, items, only, again, cfg, root, folder, launch, dataset) -> tuple[int, float]` | All grid cells of `only` (batches cut from `items`) and the re-run of `again` into `folder`; resumable. | `orchestration/extra_grid.py` | — |
| `load_features` | `(path) -> dict` | Read a file written by `save_features`. | `orchestration/features.py` | 02_best_method |
| `run_item_cells` | `(vlm, item, cfg) -> tuple[list[dict], dict]` | `run_items_cells` for one item (batch 1): (rows, {(k, p): features}). | `orchestration/features.py` | 02_best_method, 06_kr_grid |
| `run_items_cells` | `(vlm, items, cfg) -> list[tuple[list[dict], dict]]` | Every k in `cfg["k_grid"]` x R in `cfg["R_grid"]` for each item; per item (rows, {(k, p): features}). | `orchestration/features.py` | 06_kr_grid |
| `save_features` | `(features, folder, item_id) -> Path` | Write one item's {(k, p): features} to <folder>/<item_id>.pt. | `orchestration/features.py` | 02_best_method |
| `estimate_full_run` | `(vlm, cfg, root, shard, vlms, n_items) -> dict` | Time `n_items` dev items at every R with the run's batch size and copies; estimate the time `run_full` needs. | `orchestration/full_run.py` | archived baseline workflow |
| `full_run_config` | `(cfg, batch_size) -> dict` | The config a run is hashed and named by: batch size is part of it, placement is not. | `orchestration/full_run.py` | archived baseline workflow |
| `full_result_path` | `(cfg, root, benchmark, split, R, batch_size, shard) -> Path` | JSONL path of one benchmark x split x R (x shard) run; the name ends with the run config hash. | `orchestration/full_run.py` | — |
| `run_full` | `(vlm, cfg, root, shard, vlms) -> None` | Run this shard's items for every benchmark x split x R in the config; resumable. | `orchestration/full_run.py` | — |
| `shard_items` | `(items, shard, n_shards) -> list[Item]` | Every `n_shards`-th item starting at `shard` (0-based). | `orchestration/full_run.py` | — |
| `summarize_full` | `(cfg, root) -> list[dict]` | One row per benchmark x split x R over all shard files of this run config, de-duplicated. | `orchestration/full_run.py` | archived baseline workflow |
| `cell_subset` | `(cfg, ks, Rs) -> dict` | `cfg` restricted to some of its own k and R values. Only for choosing what to run: rows are still named and | `orchestration/grid.py` | — |
| `count_done` | `(out_dir, cfg) -> int` | Rows (item x rerun x cell) of this config already in the result files of `out_dir`. | `orchestration/grid.py` | — |
| `grid_config` | `(cfg) -> dict` | The config of every grid run: `max_new_tokens` is `grid_batch.max_new_tokens`, so the grid's hash covers it. | `orchestration/grid.py` | 06_kr_grid, 03_loop_one_example, 06_loop_signals, 02_stop_loop_look |
| `grid_dir` | `(cfg, root, name) -> Path` | <out_dir>/<name>_b<grid batch size>, plus `_padded` when batches may mix prompt lengths. | `orchestration/grid.py` | 06_kr_grid, 02_stop_loop_look |
| `grid_items` | `(cfg, root) -> list[Item]` | All items of the grid splits and benchmarks, in a fixed order. | `orchestration/grid.py` | 06_kr_grid |
| `grid_remaining` | `(vlm, items, cfg, out_dir, rerun_id, only) -> int` | Answers `run_grid` (one shard, default batch size) would still generate: every cell of every item of a batch | `orchestration/grid.py` | — |
| `merge_grid` | `(out_dir, cfg, name, params) -> pd.DataFrame` | All result files of this config as one table (a repeated cell keeps its last row), written to <out_dir>/name. | `orchestration/grid.py` | — |
| `noise_items` | `(items, cfg) -> list[Item]` | The grid's noise re-run set: `rerun_batches.per_benchmark` items of each benchmark, seeded, in item order. | `orchestration/grid.py` | — |
| `rerun_items` | `(items, n, seed) -> list[Item]` | The `n` items that are run a second time (noise ceiling): a seeded sample, the same on every shard. | `orchestration/grid.py` | — |
| `run_grid` | `(vlms, items, cfg, out_dir, shard, rerun_id, variant, batch_size, only, ks, Rs, rerun_set) -> tuple[int, float]` | Run shard i of n of the batches of `items` over the model copies, one thread each; resumable. | `orchestration/grid.py` | — |
| `multiimage_table` | `(out_dir, cfg) -> pd.DataFrame` | Accuracy, mean kept visual tokens and mean FLOPs per (k, R); saved as multiimage_cells.csv. | `orchestration/multiimage.py` | — |
| `run_multiimage` | `(vlm, items, cfg, out_dir, ks, Rs, rerun_id) -> int` | Every item x k_grid x R_grid into <out_dir>/rows_<hash>.jsonl; return the answers generated by this call. | `orchestration/multiimage.py` | — |
| `multiturn_kv_check` | `(vlm, item, cfg) -> dict` | Measured against analytic KV bytes after one turn-1 prefill, at the largest k and R of the run. | `orchestration/multiturn.py` | — |
| `run_multiturn` | `(vlm, conversations, cfg, root, out_dir, launch) -> int` | Every mode x `multiturn.ks` x `multiturn.Rs` over `conversations`, resumable, recorded in meta.json. | `orchestration/multiturn.py` | — |
| `load_turns` | `(run_dir, cfg) -> pd.DataFrame` | Rows of this config in a multi-turn folder, only conversations with all turns in both modes of a cell. | `orchestration/multiturn_report.py` | 06_kr_grid |
| `multiturn_report` | `(run_dir, cfg) -> tuple[pd.DataFrame, pd.DataFrame]` | (accuracy, cost) tables of a run folder, also saved there as CSV. | `orchestration/multiturn_report.py` | — |
| `first_run_rows` | `(cfg, settings, root, name) -> pd.DataFrame` | The saved rows (rerun_id 0) of one set under the grid's hash, from the first root that has them. | `orchestration/noise_check.py` | — |
| `noise_report` | `(cfg, settings, root, out_dir) -> pd.DataFrame` | Per set: the R1 -> R3 gain of both runs against the items whose score flips between the runs at one cell. | `orchestration/noise_check.py` | — |
| `noise_sets` | `(settings) -> list[str]` | Every set of the check, the grid control and MuirBench included. | `orchestration/noise_check.py` | — |
| `run_noise_check` | `(vlm, cfg, settings, root, out_dir, sets) -> list[str]` | Run every set into <out_dir>/<set>; resumable. Returns the sets that failed or were refused. | `orchestration/noise_check.py` | — |
| `load_pool` | `(cfg, ctrl, root, main) -> tuple[pd.DataFrame \| None, dict]` | (rows of all extra folders, their features); (None, {}) when `pool.folders` is empty. | `orchestration/pool.py` | 02_stop_loop_look |
| `load_pool_upfront` | `(rows) -> tuple[pd.DataFrame, dict] \| None` | (`rows`, their upfront features) for the upfront baselines; None while any folder lacks some. | `orchestration/pool.py` | 02_stop_loop_look |
| `pool_folders` | `(cfg, ctrl, root) -> list[Path]` | The folders of `pool.folders` (paths or globs under mvp.yaml's out_dir), sorted. | `orchestration/pool.py` | — |
| `probe_items` | `(cfg, root) -> list[Item]` | The probe questions of every extra dataset, in a fixed order. | `orchestration/probe.py` | — |
| `probe_report` | `(grid, cfg) -> pd.DataFrame` | One row per dataset from a merged probe table; accuracies and shares in %, gaps in points. | `orchestration/probe.py` | — |
| `probe_rerun_items` | `(items, cfg) -> list[Item]` | `extra_benchmarks.n_rerun` items of each dataset, run a second time. | `orchestration/probe.py` | — |
| `check_run` | `(run_dir, partial) -> bool` | Print what the folder holds and what is wrong; True if it passes (then manifest.sha256 is written). | `orchestration/run_check.py` | 06_kr_grid |
| `record_launch` | `(run_dir, cfg, root, items, again, launch, variant, ks, Rs, card, extra, written) -> Iterator[None]` | Wrap one launch: write README.md and add a launch entry to meta.json; close it when the block ends. | `orchestration/run_meta.py` | — |

## 8. Cost (FLOPs) and timing

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `REF_R` | `const` |  | `core/cost/flops.py` | archived baseline workflow |
| `cost_params` | `(model) -> CostParams` | Count active parameters per part from parameter shapes; works for sharded and meta-device models. | `core/cost/flops.py` | archived baseline workflow |
| `cost_ref` | `(params, n_tokens_full, n_out, image_grid_thw) -> int` | Total FLOPs with all visual tokens (k = 1.0) at R = 3. | `core/cost/flops.py` | archived baseline workflow |
| `flops_decode` | `(params, n_out, ctx, R) -> int` | n_out cached steps after a prompt of ctx tokens; every step runs all R passes and lm_head. | `core/cost/flops.py` | — |
| `flops_features` | `(params, n_tokens, n_vis, n_heads, hidden) -> dict[str, int]` | Extra cost of one pass's controller features on a prompt of n_tokens. | `core/cost/flops.py` | — |
| `flops_partial` | `(params, n_tokens, p) -> int` | Prompt forward stopped after pass p (no coda). | `core/cost/flops.py` | — |
| `flops_prefill` | `(params, n_tokens, R) -> int` | Prompt forward at R passes, without lm_head (counted with the first output token in `flops_decode`). | `core/cost/flops.py` | archived baseline workflow |
| `flops_readout` | `(params, n_tokens) -> int` | Coda over the prompt plus lm_head at one position: the extra cost of reading logits at a pass. | `core/cost/flops.py` | — |
| `flops_total` | `(params, n_tokens, n_out, R, image_grid_thw, n_reprefill) -> dict[str, int]` | Cost of one answer. n_tokens is the prompt length after pruning (text + kept visual tokens). | `core/cost/flops.py` | archived baseline workflow |
| `flops_vit` | `(params, image_grid_thw) -> int` | Vision tower and projector on the full image(s); independent of how many tokens are kept later. | `core/cost/flops.py` | archived baseline workflow |
| `kv_cache_bytes` | `(params, n_tokens, R) -> int` | Bytes of the decoder's cached keys and values after the prefill of one n_tokens prompt at R passes. | `core/cost/flops.py` | — |
| `row_flops` | `(params, row) -> dict[str, int \| float]` | `flops_total` of one result row plus its compression step (`flops_compression`, included in the total). | `core/cost/flops.py` | — |
| `summarize_loop_flops` | `(rows) -> pd.DataFrame` | Mean saved analytic FLOPs per (k, R) from Set-B grid rows. | `analysis/loop_cost.py` | 04_loop_results |
| `load_loop_latency` | `(timing_dir, selector) -> pd.DataFrame` | Load batch-1 timing rows for one selector from `grid_timing.csv`. | `analysis/loop_cost.py` | 04_loop_results |
| `cost_params_from_config` | `(model_id) -> CostParams` | `cost_params` of `model_id` from its config.json only (no weights, no GPU). | `core/cost/meta.py` | archived baseline workflow, 02_stop_loop_look |
| `cost_grid` | `(vlm, item, cfg, n_out) -> list[dict]` | Analytic FLOPs of one item at every k x R of the config under `cfg["compressor"]`; `n_out` held fixed. | `orchestration/cost_timing.py` | archived baseline workflow |
| `estimate_grid_hours` | `(s_per_item, n_items, n_rerun, n_copies) -> float` | Hours for the grid: `n_items` items plus `n_rerun` re-run items, spread over `n_copies` model copies. | `orchestration/cost_timing.py` | archived baseline workflow |
| `time_grid` | `(vlm, items, cfg, batch_size) -> tuple[list[dict], float]` | Run every cell on `items` as the grid does (features on) on one copy; return (rows, seconds per item). | `orchestration/cost_timing.py` | archived baseline workflow |
| `time_prefill` | `(vlm, inputs, R, repeats) -> float` | Median seconds of the prompt forward at R passes, without the vision tower; one warmup call first. | `orchestration/cost_timing.py` | archived baseline workflow |
| `time_throughput` | `(vlm, inputs_list, R, batch_size, cfg) -> dict` | Generate all inputs at `batch_size` as a run of `cfg` does and return wall-clock seconds per item. | `orchestration/cost_timing.py` | archived baseline workflow |
| `profile_cells` | `(cfg) -> list[tuple[str, float]]` | (method, k): the full model, then every method at every k of `cfg["profile"]` (k = 1: the packed path). | `orchestration/profile.py` | archived baseline workflow |
| `profile_item` | `(vlm, item, cfg, method, k, R, clock) -> dict` | One row of stage times (ms) for one item under one compressor and keep fraction. | `orchestration/profile.py` | archived baseline workflow |
| `profile_items` | `(vlm, items, cfg, out_dir, cells) -> list[dict]` | `profile_item` for every item and cell (default `profile_cells`), one resumable JSONL; return the rows. | `orchestration/profile.py` | archived baseline workflow |
| `profile_table` | `(rows) -> list[dict]` | One line per (method, k): median ms per stage, its % of the median wall time, and the comparison with `none`. | `orchestration/profile.py` | archived baseline workflow |
| `trace_item` | `(vlm, item, cfg, method, ks, R, out_dir, top) -> tuple[list[dict], list[dict]]` | Profile compress + generate of one item at each k; return (one summary line per k, `top` kernels per k). | `orchestration/torch_trace.py` | archived baseline workflow |

## 9. Loop inspection, signals, grounding

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `record_loop_layers` | `(vlm, layers, visual) -> Iterator[dict]` | Yield {layer: {"h_last", "h_vis", "attn"}}, each a list with one CPU float32 tensor per pass. Batch 1. | `core/inspect/hooks.py` | — |
| `record_pass_internals` | `(vlm, state_layers, head_layer, visual) -> Iterator[dict]` | Last-token states per layer, per-head o_proj input and image attention, one entry per pass. Batch 1. | `core/inspect/head_hooks.py` | — |
| `head_attention_stats` | `(attn) -> tuple[torch.Tensor, torch.Tensor]` | (mass, entropy over the image patches) per head. | `core/inspect/head_hooks.py` | — |
| `shared_layers` | `(vlm) -> list[int]` | Indices of the looped layers, from the model config; the last one is where the controller would sit. | `core/inspect/hooks.py` | — |
| `image_grids` | `(grid_hw) -> list[list[int]]` | [[h, w], ...]: a single-image capture stores [h, w], a multi-image one a list of them. | `core/inspect/samples.py` | 03_loop_one_example |
| `loop_samples` | `(saved) -> pd.DataFrame` | One row per selectable item of `load_loop_inspect`: name, task, label, pattern (right at R = 1..5), images, | `core/inspect/samples.py` | 03_loop_one_example, 06_loop_signals |
| `missing_plots` | `(capture) -> list[str]` | The plots and tables this capture cannot give, with what it lacks (summary captures are slim). | `core/inspect/samples.py` | 03_loop_one_example |
| `pick_sample` | `(saved, task, name) -> tuple[str, dict, list[Image.Image] \| None]` | (name, capture, images) of one item: by `name` (`task` is then not used), else the first of `task`, else the | `core/inspect/samples.py` | 03_loop_one_example |
| `split_by_image` | `(maps, grid_hw) -> list[torch.Tensor]` | `maps` (n, n_vis) cut into one (n, h, w) block per image; the visual tokens lie image after image. | `core/inspect/samples.py` | 03_loop_one_example |
| `answers_table` | `(captures) -> pd.DataFrame` | One row per (item, R): the answer now, the saved grid answer at k = 1 (None without one) and whether equal. | `core/inspect/tables.py` | 06_loop_signals |
| `item_answers` | `(capture) -> pd.DataFrame` | Per R of one item: the answer now, the saved grid answer, whether equal, and whether the grid row was right. | `core/inspect/tables.py` | 03_loop_one_example |
| `loop_task_table` | `(saved) -> pd.DataFrame` | `summary_table` of the per-task items and of the summary set; `group` is the task, or "summary set (n)". | `core/inspect/tables.py` | 06_loop_signals |
| `pass_cosines` | `(h_last) -> torch.Tensor` | (R, R) cosine similarity between the last-token states `h_last` (R, D) of the passes. | `core/inspect/tables.py` | 03_loop_one_example |
| `readout_table` | `(capture) -> pd.DataFrame` | Per pass: the top tokens with their probabilities, entropy, KL to the previous and to the last pass. | `core/inspect/tables.py` | 03_loop_one_example |
| `summary_table` | `(captures) -> pd.DataFrame` | One row per (item, pass): attention mass and entropy on the image, readout numbers, mean patch change. | `core/inspect/tables.py` | 06_loop_signals |
| `vector_table` | `(capture, layer) -> pd.DataFrame` | Per pass: norm of the last-token state, norm of its change, change over \|\|h_{p-1}\|\|. | `core/inspect/tables.py` | 03_loop_one_example |
| `PATTERNS` | `const` |  | `core/signals/patterns.py` | 06_loop_signals |
| `loop_pattern_labels` | `(correct) -> pd.Series` | Letter A..E per item from the (N, P) bool table. | `core/signals/patterns.py` | 06_loop_signals |
| `pattern_table` | `(labels) -> pd.DataFrame` | % of the items per pattern, one column per benchmark plus `all`, and the item count `n`. | `core/signals/patterns.py` | 06_loop_signals |
| `stop_rule_table` | `(correct, pred) -> pd.DataFrame` | Accuracy (%) and mean passes: the stable-answer rule, each fixed R and the oracle (any R right). | `core/signals/patterns.py` | 06_loop_signals |
| `probe_table` | `(data, sig) -> pd.DataFrame \| None` | Rows (task, pass): item counts of both splits and one eval AUROC column per input. | `core/signals/probe.py` | 06_loop_signals |
| `difference_summary` | `(data, diff, top) -> pd.DataFrame` | Per pass: size of the difference vector, its cosine with the R=1 one and the `top` dimensions. | `core/signals/states.py` | 06_loop_signals |
| `pass_feature_table` | `(data) -> pd.DataFrame` | One row per item and pass: scalars, cosine to the R=1 and last-R states, right / wrong and pattern. | `core/signals/states.py` | 06_loop_signals |
| `pca_points` | `(data) -> tuple[np.ndarray, np.ndarray]` | ((N, P, 2) coordinates, (2,) explained variance %) of one PCA over all items x passes. | `core/signals/states.py` | 06_loop_signals |
| `right_wrong_difference` | `(data) -> np.ndarray` | (P, d) mean state of the right items minus mean state of the wrong items, at each pass. | `core/signals/states.py` | 06_loop_signals |
| `state_dim_change` | `(data) -> pd.DataFrame` | Per hidden dimension the mean \|h_R - h_{R-1}\| over items, one column per step; sorted by the mean. | `core/signals/states.py` | 06_loop_signals |
| `trajectory_items` | `(labels, n, seed) -> np.ndarray` | Row positions of about `n` seeded items, taking the patterns in turn so each one is shown. | `core/signals/states.py` | 06_loop_signals |
| `umap_points` | `(data, seed) -> np.ndarray` | (N, P, 2) UMAP coordinates; needs the optional `umap-learn` package. | `core/signals/states.py` | 06_loop_signals |
| `load_grounding_tables` | `(settings, root) -> dict[str, pd.DataFrame]` | The saved CSV tables of `run_grounding_analysis`. | `orchestration/grounding_analysis.py` | 01_stop_or_loop |
| `run_grounding_analysis` | `(settings, root) -> dict[str, pd.DataFrame]` | Compute every table from the saved captures and write them as CSV into `out`. | `orchestration/grounding_analysis.py` | — |
| `load_grounding_cases` | `(settings, grid_cfg, root, limit) -> list[GroundingCase]` | The cases of every task of `settings` (`limit`: at most that many each); a task that fails is skipped. | `orchestration/grounding_cases.py` | — |
| `capture_grounding` | `(vlm, case, settings) -> dict` | One item at every R = 1..5, with the box mapped onto the patch grid of the model input. | `orchestration/loop_grounding.py` | — |
| `run_loop_grounding` | `(vlm, cases, settings, out_dir) -> list[str]` | Capture every case into `out_dir`/items; return the failed names. | `orchestration/loop_grounding.py` | — |
| `check_stage_b_items` | `(task, items) -> None` | Refuse a test row, another task's item, or an image in both splits. | `orchestration/stage_b.py` | — |
| `stage_b_items` | `(cfg, settings, root, task, limit) -> list[Item]` | The task's ctrl_train items (as t1 chooses them) and first dev items. | `orchestration/stage_b.py` | — |
| `capture_stage_b_item` | `(vlm, item, cfg, settings, k) -> dict` | One item at every R, batch 1: labels, features, internals, gold NLL. | `orchestration/stage_b.py` | — |
| `run_stage_b` | `(vlm, items, cfg, settings, root, limit) -> list[str]` | Capture {task: items} into <out>[_sample]/<task>; resumable. Returns what failed. | `orchestration/stage_b.py` | — |
| `load_stage_b_item` | `(path) -> dict` | Read one saved item. | `orchestration/stage_b.py` | — |
| `capture_item` | `(vlm, item, record, cfg, settings, layers) -> dict` | `capture_passes` of one benchmark item under the grid's inputs at keep fraction `k`, with its metadata. | `orchestration/loop_inspect.py` | — |
| `capture_passes` | `(vlm, inputs, cfg, layers, top_k) -> dict` | One item's passes from its (compressed) model inputs: a run at every R = 1..5, batch 1. | `orchestration/loop_inspect.py` | — |
| `load_loop_inspect` | `(out_dir) -> dict` | {"meta", "items": {name: capture}, "images": {name: path}, "summary": [captures]} of a saved run (no GPU). | `orchestration/loop_inspect.py` | 03_loop_one_example, 06_loop_signals |
| `load_record_items` | `(records, cfg, root) -> list[Item]` | The dataset items of `records`, in their order (images decoded only when read). | `orchestration/loop_inspect.py` | — |
| `loop_items` | `(settings, cfg, root, grid) -> dict` | {"inspect": [records], "summary": [records]} from a grid parquet, an item list (.json), or `items_file`. | `orchestration/loop_inspect.py` | — |
| `run_loop_inspect` | `(vlm, records, cfg, settings, root, out_dir, all_layers) -> Path` | Capture the inspection items (one .pt and .jpg each) and the summary items (summary.pt) into `out_dir`. | `orchestration/loop_inspect.py` | — |
| `sample_images` | `(capture, cfg) -> tuple[list, bool]` | (images, found) of a summary capture, resized like the model's input: from the local dataset cache only; | `orchestration/loop_inspect.py` | 03_loop_one_example |
| `load_loop_signals` | `(cfg, sig, root, folder, benchmarks) -> LoopData` | The main-run items of `folder` (default `sig["folder"]`, under mvp.yaml's out_dir) at k = `sig["k"]`. | `orchestration/loop_signals.py` | 06_loop_signals |
| `run_loop_summary` | `(vlm, records, cfg, settings, root, out_dir) -> int` | Add the summary captures of `records` that summary.pt does not hold yet; return how many were added. | `orchestration/loop_tasks.py` | — |
| `run_loop_tasks` | `(vlm, records, cfg, settings, root, out_dir, all_layers) -> list[str]` | Capture every task record into `out_dir`/items; return the failed task names. | `orchestration/loop_tasks.py` | — |

## 10. Controller, stop gate, baselines

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `hull_mix` | `(select_values, report_costs, target) -> np.ndarray \| None` | Weights over the cells (sum 1) of the best fixed-setting mix at mean cost `target`; None outside the cost range. | `core/controller/baselines.py` | — |
| `upper_hull` | `(accuracy, costs) -> list[int]` | Cells on the rising part of the upper concave hull of (cost, accuracy), cheapest first. | `core/controller/baselines.py` | — |
| `Chooser` | `class` | MLP on [projected mean visual token, projected mean question embedding] -> one logit per (k, R) choice. | `core/controller/chooser.py` | — |
| `chooser_loss` | `(logits, rewards, entropy_bonus, item_weight) -> torch.Tensor` | The controller's expected-reward objective for a one-step choice: -(sum_a pi(a) r(a) + alpha H), item mean. | `core/controller/chooser.py` | — |
| `interpolation_weights` | `(costs, target) -> np.ndarray \| None` | Weights over the curve points (sum 1) whose weighted mean cost is `target`; None if the curve does not reach it. | `core/controller/curves.py` | — |
| `path_stats` | `(rows, R_max, share) -> dict` | Behaviour of one method at one (k0, lambda): `rows` are its policy rows (every seed). | `core/controller/diagnostics.py` | — |
| `pass_features` | `(states, vis_attn_mass, logits, prev_logits) -> dict` | Features of pass p = len(states) from the R = p run. | `core/controller/features.py` | — |
| `top_features` | `(item) -> dict` | `item` {(k, p): saved pass features} with two features read from the saved top log-probs added to every pass. | `core/controller/features.py` | 02_stop_loop_look |
| `carve_val` | `(rows, images, source, name, image_frac, seed) -> pd.Series` | The `split` of every row, with the rows of `image_frac` of the images of `source` renamed to `name`. | `core/controller/fit_split.py` | — |
| `heuristic_actions` | `(data, eps, eta, zeta, tau1) -> np.ndarray` | (N, B, R) action at every node. | `core/controller/heuristic.py` | — |
| `fit_normalizer` | `(data, features, weights) -> dict[str, np.ndarray]` | Mean and std of the node scalars and of h_last, from the TRAINING trees only. | `core/controller/inputs.py` | — |
| `node_scalars` | `(data, features) -> np.ndarray` | (N, B, R, S): the chosen features (NaN kept), no_prev flag, kept_frac, spent_frac, pass one-hot. | `core/controller/inputs.py` | — |
| `policy_inputs` | `(data, features, norm) -> tuple[np.ndarray, np.ndarray]` | Standardized (h (N, U, d), scalars (N, B, R, S)); undefined values become 0 (= the training mean). | `core/controller/inputs.py` | — |
| `tree_data` | `(tree, features, k0, look_k, split) -> TreeData` | Arrays of the trees of `split` (one name or several) at `k0`. `features[benchmark, item_id][k, p]` are the saved pass features | `core/controller/inputs.py` | 02_stop_loop_look |
| `backward_values` | `(r_exit, mask, probs) -> tuple[torch.Tensor, torch.Tensor]` | Exact backward recursion over the tree: (Q (N, B, R, 3), V (N, B, R)). | `core/controller/objectives.py` | — |
| `expected_reward_loss` | `(logits, r_exit, mask, entropy_bonus, node_weight, item_weight) -> torch.Tensor` | (b) loss = -J - alpha * H, with J = mean_items sum_nodes sum_a pi(a \| f_node) Q(node, a) (build spec §5.3). | `core/controller/objectives.py` | — |
| `leaf_rewards` | `(correct, cost, cost_ref, lam) -> torch.Tensor` | (N, B, R) rewards from (N, B, R) correct and cost and (N,) cost_ref. | `core/controller/objectives.py` | — |
| `reach_probabilities` | `(probs, mask) -> torch.Tensor` | (N, B, R): probability of reaching each node from the root (branch 0, pass 1) under `probs` (N, B, R, 3). | `core/controller/objectives.py` | — |
| `supervised_loss` | `(logits, r_exit, mask, item_weight) -> torch.Tensor` | (a) Cross-entropy to the argmax-Q action, summed over nodes, averaged over items. | `core/controller/objectives.py` | — |
| `supervised_targets` | `(r_exit, mask) -> torch.Tensor` | (a) The argmax-Q action of every node under optimal play below it. Ties: EXIT, then LOOP, then LOOK. | `core/controller/objectives.py` | — |
| `Policy` | `class` | MLP [F] -> hidden -> hidden -> 3 with GELU and dropout; h_last is first projected to `proj_dim`. | `core/controller/policy.py` | — |
| `EXTRA_DEV` | `const` |  | `core/controller/pool.py` | — |
| `check_graded` | `(rows, where) -> None` | Refuse rows without a grade: an unjudged answer is not a wrong answer. | `core/controller/pool.py` | — |
| `item_weights` | `(keys, ctrl, main) -> np.ndarray \| None` | (N,) training weights with mean 1, or None for "every item counts the same" (no extra item in `keys`). | `core/controller/pool.py` | — |
| `pooled` | `(ctrl) -> bool` | Whether `ctrl["pool"]` names any extra grid folder. | `core/controller/pool.py` | — |
| `leaf_costs` | `(data, readout, state) -> np.ndarray` | (N, B, R) flops_total of every leaf for a method that pays for readouts and/or state sums. | `core/controller/rows.py` | — |
| `policy_rows` | `(data, exits, method, lam, seed, readout, state) -> pd.DataFrame` | One row per item for the exit nodes `exits` = (branch (N,), pass index (N,)) from `walk`. | `core/controller/rows.py` | 02_stop_loop_look |
| `select_on_dev` | `(rows, cap_fracs, split) -> pd.DataFrame` | Per method and cost cap: the (k0, lam) with the best dev accuracy whose mean FLOPs fit the cap. | `core/controller/rows.py` | — |
| `SYNTHETIC_PARAMS` | `const` |  | `core/controller/synthetic.py` | 02_stop_loop_look |
| `synthetic_grid` | `(n_items, splits, d, seed, benchmarks) -> tuple[pd.DataFrame, dict]` | (grid rows, features[benchmark, item_id][k, p]), FLOPs from SYNTHETIC_PARAMS. `n_items` per benchmark and split. | `core/controller/synthetic.py` | — |
| `synthetic_upfront` | `(features, d, seed) -> dict` | Upfront features per item as `upfront_features` saves them; the item's difficulty is readable (noisily). | `core/controller/synthetic.py` | — |
| `ACTIONS` | `const` |  | `core/controller/tree.py` | — |
| `action_mask` | `(n_branches, R_max) -> np.ndarray` | (B, R, 3) bool: no LOOP or LOOK at pass R_max; LOOK only on branch 0 and only if there are look branches. | `core/controller/tree.py` | — |
| `item_tree` | `(cells, feats, params, k0, look_k, R_max) -> list[dict]` | All leaves of one item. `cells[k, R]`: grid row, `feats[k, p]`: saved features. k0 == look_k: no look. | `core/controller/tree.py` | — |
| `path_name` | `(look_pass, exit_pass) -> str` | "X@r" without a look, "L@p,X@r" with a look after pass p. | `core/controller/tree.py` | — |
| `walk` | `(actions) -> tuple[np.ndarray, np.ndarray]` | Follow (N, B, R) chosen actions from node (0, 0); return the exit node (branch (N,), pass index (N,)). | `core/controller/tree.py` | — |
| `early_exit_rows` | `(grid, features, params, ctrl, weights_dir, extra) -> pd.DataFrame` | The k = 100% branch only, actions EXIT / LOOP: same MLP, features, objective and charges as the controller. | `orchestration/baselines.py` | 02_stop_loop_look |
| `main_only_rows` | `(tree, features, ctrl, weights_dir) -> pd.DataFrame` | Ablation of pooled training: the controller with the same settings on the main benchmarks' items only, so | `orchestration/baselines.py` | 02_stop_loop_look |
| `no_h_rows` | `(tree, features, ctrl, weights_dir) -> pd.DataFrame` | Ablation: the controller without h_last (scalar features only), same seeds, lambdas and charges. | `orchestration/baselines.py` | 02_stop_loop_look |
| `random_rows` | `(tree, controller, seed) -> pd.DataFrame` | The controller's own paths dealt to random items: per (k0, lambda, seed, split, benchmark) a seeded shuffle. | `orchestration/baselines.py` | 02_stop_loop_look |
| `save_baseline_rows` | `(path, parts) -> pd.DataFrame` | Replace every baseline's rows in policy_eval.parquet with `parts` (controller and heuristic rows stay). | `orchestration/baselines.py` | 02_stop_loop_look |
| `tokens_only_rows` | `(grid, upfront, ctrl, extra) -> pd.DataFrame` | Choose k per item at a fixed R from the upfront features. `extra`: as in `chooser_rows`. | `orchestration/baselines.py` | 02_stop_loop_look |
| `upfront_15way_rows` | `(grid, upfront, ctrl, extra) -> pd.DataFrame` | Choose one of all (k, R) cells per item from the upfront features. `extra`: as in `chooser_rows`. | `orchestration/baselines.py` | 02_stop_loop_look |
| `chosen_arch` | `(out_dir) -> dict` | The settings of the variant `run_capacity` chose: merge them into `ctrl` for runs that must match it. | `orchestration/capacity.py` | 02_stop_loop_look |
| `run_capacity` | `(tree, features, ctrl, out_dir, extra) -> tuple[pd.DataFrame, pd.DataFrame, dict]` | (controller rows of the chosen variant, one report row per variant, the chosen variant's settings). | `orchestration/capacity.py` | — |
| `best_fixed_cell_rows` | `(grid, ctrl) -> pd.DataFrame` | `best_fixed_cell` (prereg wording, secondary): per cost cap one cell for every item: chosen on the train split among the cells that fit on the eval items. | `orchestration/cell_policies.py` | 02_stop_loop_look |
| `best_fixed_rows` | `(grid, ctrl) -> pd.DataFrame` | `best_fixed`: per cost cap the mix of two fixed cells on the upper hull, at mean FLOPs = the cap (`hull_mix`). | `orchestration/cell_policies.py` | 02_stop_loop_look |
| `cell_arrays` | `(grid, split, cells) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]` | (keys, scores (N, C), FLOPs (N, C), cost_ref (N,)) of one split; items sorted by (benchmark, item_id). | `orchestration/cell_policies.py` | — |
| `grid_cells` | `(grid) -> list[tuple]` | Every (k, R) of the grid, sorted. | `orchestration/cell_policies.py` | — |
| `oracle_rows` | `(grid, ctrl) -> pd.DataFrame` | Per cost cap the exact per-item oracle over the cells (mean FLOPs <= cap). It reads the labels: a bound only. | `orchestration/cell_policies.py` | 02_stop_loop_look |
| `greedy_exits` | `(policy, data, norm, ctrl) -> tuple[np.ndarray, np.ndarray]` | Exit nodes when the policy takes its most likely allowed action at every node. | `orchestration/controller.py` | 02_stop_loop_look |
| `run_controller` | `(tree, features, ctrl, weights_dir, method, log, extra) -> pd.DataFrame` | policy_eval rows of the learned controller: every k0 x lambda x seed on the `eval` splits. | `orchestration/controller.py` | — |
| `run_heuristic` | `(tree, features, ctrl, extra) -> tuple[pd.DataFrame, pd.DataFrame]` | (policy_eval rows, chosen thresholds) of the heuristic: per k0 and lambda, the thresholds with the best mean | `orchestration/controller.py` | — |
| `train_policy` | `(train, val, lam, seed, ctrl, weights) -> tuple[Policy, dict, dict]` | One controller for one (k0, lam, seed): (policy at its best val epoch, normalizer, info). | `orchestration/controller.py` | 02_stop_loop_look |
| `collapse_table` | `(rows, tree, features, ctrl, method) -> pd.DataFrame` | Per (k0, lambda) on dev: one row for `method` and one for the oracle, columns as in `path_stats`. | `orchestration/diagnostics.py` | 02_stop_loop_look |
| `capture_cells` | `(vlm, inputs, cfg, Rs, first_logits) -> dict` | {R: (generation, pass features)} of one prompt at batch 1; the features are those of `run_items_cells`. | `orchestration/gate_train.py` | — |
| `gate_train_sets` | `(settings) -> list[str]` | Every source, the ones with a single image first. | `orchestration/gate_train.py` | — |
| `run_gate_train` | `(vlm, cfg, settings, root, out_dir, sets) -> list[str]` | Run every source into <out_dir>/<set>; resumable. Returns the sources that failed or were refused. | `orchestration/gate_train.py` | — |
| `single_image_config` | `(cfg, settings, root) -> dict` | The config the single-image gate sources run under; refused if its hash is not the grid's. | `orchestration/gate_train.py` | — |
| `single_image_items` | `(own, name, settings, root) -> tuple[list[Item], str]` | (the gate's training items of one single-image source, how they were chosen). | `orchestration/gate_train.py` | — |
| `by_cap_table` | `(rows, ctrl) -> pd.DataFrame` | Every method at every cost cap (k0 chosen per cap on dev). | `orchestration/headline.py` | — |
| `comparison_vs_controller` | `(items, ctrl) -> pd.DataFrame` | Controller minus every other method at the headline cost: paired bootstrap over items (points). | `orchestration/headline.py` | — |
| `headline_table` | `(rows, ctrl) -> tuple[pd.DataFrame, pd.DataFrame]` | (one row per method at `headline_frac`, per-item scores in % with one column per method that has a number). | `orchestration/headline.py` | — |
| `iso_cost_points` | `(rows, headline, ctrl) -> pd.DataFrame` | F10 data on the report split: every curve point (mean over seeds) and every per-cap point. | `orchestration/headline.py` | — |
| `report_split` | `(ctrl) -> str` | The split the numbers are reported on: the last of `splits.eval`. | `orchestration/headline.py` | 02_stop_loop_look |
| `run_headline` | `(rows, ctrl, out_dir) -> dict[str, pd.DataFrame]` | Build every S14 policy table, write them under <out_dir>/tables and <out_dir>/figures_data, return them. | `orchestration/headline.py` | 02_stop_loop_look |
| `split_label` | `(ctrl, split) -> str` | How a number of `split` must be read. | `orchestration/headline.py` | 02_stop_loop_look |
| `headroom_by_lambda` | `(policy, collapse, cfg, ctrl, root) -> pd.DataFrame` | For every controller point (k0, lambda) on dev, what there was to gain at the cost it spent (points). | `orchestration/headroom_gate.py` | 02_stop_loop_look |
| `headroom_gate` | `(cfg, root, variant, name, file) -> pd.DataFrame` | Per benchmark at `headroom.headline_frac`: headroom = oracle - best_fixed - max(re-run noise, batch noise). | `orchestration/headroom_gate.py` | 02_stop_loop_look |
| `build_item_images` | `(cfg, root, path, splits) -> dict[str, dict[str, str]]` | Write {benchmark: {item_id: image_id}} of the manifest items of `splits` to `path` (needs network). | `orchestration/item_images.py` | — |
| `load_item_images` | `(cfg, ctrl, root) -> dict[str, dict[str, str]]` | The pairing: <grid folder>/item_images.json if the folder has one, else `ctrl_val.item_images`. | `orchestration/item_images.py` | 02_stop_loop_look |
| `extra_dev_table` | `(rows) -> pd.DataFrame` | Secondary table: per method, (k0, lambda) and extra benchmark, accuracy in % and mean FLOPs / mean cost_ref | `orchestration/policies.py` | — |
| `run_policies` | `(cfg, ctrl, root, params) -> pd.DataFrame` | tree.parquet, controller (architecture chosen on ctrl_val, `run_capacity`) and heuristic, | `orchestration/policies.py` | 02_stop_loop_look |
| `load_stop_gate` | `(cfg, gate, root) -> dict[str, pd.DataFrame]` | {table name: DataFrame} of the saved tables under <out_dir>/stop_gate/. | `orchestration/stop_gate.py` | 01_stop_or_loop |
| `run_stop_gate` | `(cfg, ctrl, gate, root, steps) -> Path` | The requested steps (1: gate at k = 1; 2: gate at low k; 3: LOOK labels) -> <out_dir>/stop_gate/. | `orchestration/stop_gate.py` | — |
| `write_synthetic_grid` | `(cfg, ctrl, root) -> dict` | grid.parquet (with re-run rows), pass features, upfront features and Step-2b rows under the synthetic out_dir. | `orchestration/synthetic_run.py` | 02_stop_loop_look |
| `build_tree` | `(grid, features, params, ctrl, k0s) -> pd.DataFrame` | tree.parquet rows: every leaf of every item at every k0 (default `ctrl["k0"]`; k0 = look.k: no look). | `orchestration/tree.py` | 02_stop_loop_look |
| `check_test_allowed` | `(splits) -> None` | The test split stays sealed until the preregistration file exists (DEC3 §1, §9). | `orchestration/tree.py` | — |
| `controller_dir` | `(cfg, ctrl, root) -> Path` | <out_dir of mvp.yaml>/<out_dir of controller.yaml>; `pool.out_dir` instead while extra folders are pooled. | `orchestration/tree.py` | 02_stop_loop_look |
| `controller_settings` | `(cfg, ctrl, grid_padded, grid_file, synthetic) -> tuple[dict, dict]` | (cfg, ctrl) of one controller session: which grid folder and file it reads and where its outputs go. | `orchestration/tree.py` | 02_stop_loop_look |
| `load_controller_inputs` | `(cfg, ctrl, root) -> tuple[pd.DataFrame, dict]` | (grid rows of the variant, main run; features[benchmark, item_id][k, p]) from the grid folder. | `orchestration/tree.py` | 02_stop_loop_look |
| `run_tree` | `(cfg, ctrl, root, params) -> tuple[pd.DataFrame, dict]` | Load, build and write <controller_dir>/tree.parquet; returns (tree, features). | `orchestration/tree.py` | 02_stop_loop_look |
| `load_upfront` | `(grid, folder) -> dict \| None` | features[benchmark, item_id] for every item of `grid`; None (with a printed line) while files are missing. | `orchestration/upfront.py` | 02_stop_loop_look |
| `run_upfront` | `(vlm, items, cfg, folder, every) -> int` | Write <folder>/<benchmark>_<item_id>.pt for every item; files of this config are kept (resumable). | `orchestration/upfront.py` | — |
| `upfront_dir` | `(cfg, root, name) -> Path` | <grid folder>/upfront. | `orchestration/upfront.py` | 02_stop_loop_look |
| `upfront_features` | `(vlm, item, cfg) -> dict` | Mean projected visual token (all tokens, before compression) and mean question input embedding of one item. | `orchestration/upfront.py` | — |

## 11. Post-training (S8-S10)

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `attach_lora` | `(vlm, cfg) -> 'PeftModel'` | Inject a new, untrained adapter (output unchanged) and return its PEFT handle, in eval mode. | `core/train/lora.py` | 03_post_training |
| `expected_target_count` | `(vlm) -> int` | q, k, v and o projection of every core (looped) layer. | `core/train/lora.py` | 03_post_training |
| `load_lora` | `(vlm, adapter_dir) -> 'PeftModel'` | Inject a saved adapter into the model, for inference. | `core/train/lora.py` | 03_post_training |
| `lora_parameters` | `(vlm) -> dict[str, nn.Parameter]` | The trainable parameters; an error if there are none or any of them is not an adapter weight. | `core/train/lora.py` | 03_post_training |
| `lora_target_names` | `(vlm, cfg) -> list[str]` | Names of the modules that cfg["lora"]["target_regex"] matches (full match, as peft does). | `core/train/lora.py` | 03_post_training |
| `remove_lora` | `(peft_model) -> None` | Take the adapter out again (nothing is merged), leaving the base model. | `core/train/lora.py` | 03_post_training |
| `pairing_table` | `(cfg, rules) -> list[dict]` | The teacher depth of every (rule, k, student R) the schedule can draw. | `core/train/schedule.py` | 03_post_training |
| `teacher_depth` | `(rule, R, k) -> int` | Teacher loop count of a student at (R, k). Full-token samples (k = 1) always use the student's R. | `core/train/schedule.py` | 03_post_training |
| `variant_config` | `(cfg, key) -> dict` | The config of variant `key` of cfg["lora_variants"] (A, B). | `core/train/schedule.py` | 03_post_training |
| `variant_name` | `(cfg) -> str` | Name of the variant, from its teacher rule; also its folder name. | `core/train/schedule.py` | — |
| `answer_log_probs` | `(vlm, inputs, answer_ids) -> torch.Tensor` | Teacher-forced log-probs (n, V) of the n answer positions; keeps gradients. | `core/train/teacher.py` | — |
| `split_top` | `(logp, top_n) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]` | (top ids (n, top_n), their log-probs, log of the remaining probability mass (n,)) of `logp` (n, V). | `core/train/teacher.py` | — |
| `load_records` | `(folder, rows) -> list[dict]` | The tensors of these index lines, in order; each part file is read once. | `core/train/teacher_store.py` | — |
| `read_index` | `(folder) -> list[dict]` | Index lines of every record in the cache (unreadable lines and lines without their part are skipped). | `core/train/teacher_store.py` | 02_teacher_cache |
| `all_eval_hashes` | `(bench_cfg, cache) -> list[tuple[int, int]]` | (pHash, dHash) of every image of the GQA and TextVQA eval datasets, whatever its split; cached in `cache`. | `data/post/eval_hashes.py` | — |
| `dhash` | `(image) -> int` | 64-bit difference hash: 9x8 grey, is each pixel brighter than its left neighbour. | `data/post/images.py` | — |
| `near_eval` | `(p, d, eval_hashes, cfg) -> bool` | True if (pHash, dHash) is within either threshold of any eval image. | `data/post/images.py` | 01_post_training_data |
| `phash` | `(image) -> int` | 64-bit perceptual hash: 32x32 grey, 2D DCT-II, low 8x8 block against its median. | `data/post/images.py` | 01_post_training_data |
| `load_post_data` | `(folder, columns, ids) -> pa.Table` | The store as a table. Default columns leave the images out; `ids` keeps only those rows. | `data/post/store.py` | 01_post_training_data |
| `post_store_hashes` | `(folder, if_missing) -> list[tuple[int, int]]` | (pHash, dHash) of every image of the store, from its finished shards. | `data/post/store.py` | — |
| `lora_eval_probe` | `(vlm, peft_model, items, cfg, ks, Rs) -> list[dict]` | Greedy result rows of the same items with the adapter off ("base") and on (the variant's name). | `orchestration/lora_checks.py` | 03_post_training |
| `lora_grad_norms` | `(vlm, item, targets, cfg, R, k) -> list[dict]` | One backward pass at (k, R) as in training; the gradient norm of each LoRA module (A and B together). | `orchestration/lora_checks.py` | 03_post_training |
| `one_step_check` | `(vlm, items, targets, cfg, R, k) -> dict` | One optimizer step on a throwaway adapter; what is trainable and what changed. | `orchestration/lora_checks.py` | 03_post_training |
| `probe_loss` | `(vlm, items, targets, cfg, ks, Rs) -> list[dict]` | Loss of fixed samples (each item at every k and R), comparable before and after training; eval mode. | `orchestration/lora_checks.py` | 03_post_training |
| `student_layer_calls` | `(vlm, item, targets, cfg, R, k) -> list[int]` | Calls of each decoder layer during one student forward (training mode, no backward). | `orchestration/lora_checks.py` | 03_post_training |
| `item_loss` | `(vlm, item, targets, cfg, k, R) -> torch.Tensor` | Loss of the student at (k, R) against the teacher depth that cfg["lora"]["teacher_R"] gives. | `orchestration/lora_data.py` | — |
| `load_targets` | `(items, cfg, root) -> dict[tuple[str, str, int], TeacherTarget]` | The cached records of `items` at every R of `teacher.R_list`; an error if any is missing. | `orchestration/lora_data.py` | 03_post_training |
| `schedule_table` | `(items, targets, cfg, n) -> list[dict]` | The first `n` training samples with the loop count of the record each one is paired with. | `orchestration/lora_data.py` | 03_post_training |
| `student_inputs` | `(vlm, item, cfg, k) -> Mapping` | The teacher's prompt with a fraction `k` of the visual tokens, under cfg["compressor"]. | `orchestration/lora_data.py` | — |
| `build_post_data` | `(cfg, root, out_dir, config_name, rows) -> Path` | Build the whole store (resumable), or smoke-run one source into `<out>/smoke`; return the store folder. | `orchestration/post_data.py` | — |
| `post_data_dir` | `(cfg, root, out_dir) -> Path` | The store folder; a relative path is under `root`. | `orchestration/post_data.py` | 01_post_training_data |
| `post_data_eval_hashes` | `(cfg, root, out_dir) -> list[tuple[int, int]]` | (pHash, dHash) of all eval images, cached next to the store. | `orchestration/post_data.py` | 01_post_training_data |
| `build_teacher_cache` | `(vlms, items, cfg, root, shard) -> dict` | Cache every (item, R) of `items` that is not on disk yet; return {folder, new_records, seconds}. | `orchestration/teacher_cache.py` | 02_teacher_cache |
| `check_teacher_live` | `(vlm, items, cfg, root) -> list[dict]` | Compare every cached record of `items` with a fresh teacher-forced forward on prompt + cached answer ids. | `orchestration/teacher_cache.py` | 02_teacher_cache |
| `teacher_dir` | `(cfg, root) -> Path` | execution_results/teacher/<teacher hash>/. | `orchestration/teacher_cache.py` | 02_teacher_cache |
| `teacher_items` | `(cfg, root, limit, shard, lazy) -> list[Item]` | lora_train items of this shard (only their images are decoded); `limit` per benchmark, None = all. | `orchestration/teacher_cache.py` | 02_teacher_cache, 03_post_training |
| `teacher_records` | `(cfg, root, items) -> tuple[list[dict], list[dict]]` | (index lines, tensors) of the cached records, of `items` only if given; ordered by item and R. | `orchestration/teacher_cache.py` | 02_teacher_cache |
| `teacher_run_config` | `(cfg) -> dict` | The config of a teacher generation: the S2 setup with the no-thinking prefill and the teacher's token limit. | `orchestration/teacher_cache.py` | — |
| `teacher_summary` | `(rows) -> tuple[list[dict], list[dict]]` | (per benchmark x R: n, accuracy, parse and limit rates; per benchmark x R pair: share of equal answers). | `orchestration/teacher_cache.py` | 02_teacher_cache |
| `teacher_total_records` | `(cfg, root) -> int` | Records of the full cache, from the frozen split manifests. | `orchestration/teacher_cache.py` | 02_teacher_cache |
| `lora_run_dir` | `(cfg, root, name) -> Path` | <root>/<train.out_dir>/<variant>/<name>_<hash>/; `name` says what the run is (smoke, full). | `orchestration/train_lora.py` | 03_post_training |
| `lora_run_estimate` | `(history, cfg, eff_batch) -> dict` | Hours of one full variant run from the step times of a run with `eff_batch` samples per step. | `orchestration/train_lora.py` | 03_post_training |
| `require_compressor` | `(cfg) -> None` | Refuse to train before the compressor is frozen (S5): "none" or missing. | `orchestration/train_lora.py` | — |
| `train_lora` | `(vlm, peft_model, items, targets, cfg, out_dir, steps, eff_batch) -> list[dict]` | Train the adapter from `attach_lora` up to `steps` optimizer steps; return one history row per step. | `orchestration/train_lora.py` | 03_post_training |

## 12. Plots, figures, tables

| Name | Signature | What it does | Source | Used in |
|---|---|---|---|---|
| `plot_accuracy_vs_r` | `(summary) -> Figure` | F05 figure. | `core/plots/accuracy_vs_r.py` | archived baseline workflow, 06_kr_grid |
| `METHOD_COLORS` | `const` |  | `core/plots/colors.py` | — |
| `VARIANT_LINESTYLES` | `const` |  | `core/plots/colors.py` | — |
| `plot_pareto` | `(table) -> Figure` | F06 figure: one row of panels per benchmark (and "all"), one column per cost. | `core/plots/compression.py` | 02_best_method |
| `plot_cost_model` | `(flops, ratios, r_ratio, tolerance) -> Figure` | F04 figure; `r_ratio` is (low R, high R), `tolerance` the accepted relative gap (0.25 = 25%). | `core/plots/cost_model.py` | archived baseline workflow |
| `plot_cell_pareto` | `(table) -> Figure` | F08 figure: one panel per benchmark; colour = k, the number beside a point = R, ringed = on the Pareto front. | `core/plots/grid_surface.py` | 06_kr_grid |
| `plot_kr_accuracy` | `(table) -> Figure` | F07 figure: one heatmap per benchmark, each with its own colour scale. | `core/plots/grid_surface.py` | 06_kr_grid |
| `plot_headroom` | `(table, headline_frac) -> Figure` | F09 figure: one panel per benchmark, accuracy against the cost cap (as a fraction of cost_ref). | `core/plots/headroom.py` | 06_kr_grid |
| `plot_attention` | `(capture, images, layer, head) -> Figure` | Attention of the last prompt token on the image patches, per pass (mean over heads, or one `head`). | `core/plots/inspect_overlays.py` | 03_loop_one_example |
| `plot_item_images` | `(capture, images) -> Figure` | The item's image(s) with the question and the gold answers. | `core/plots/inspect_overlays.py` | 03_loop_one_example |
| `plot_patch_change` | `(capture, images, layer, relative) -> Figure` | How much each image-patch state moved from the pass before: passes 2..R, one row per image. | `core/plots/inspect_overlays.py` | 03_loop_one_example |
| `plot_layers` | `(capture) -> Figure` | Layer x pass: relative change of the last-token state, mean patch change, image attention mass. | `core/plots/inspect_states.py` | 03_loop_one_example |
| `plot_pass_geometry` | `(capture, layer) -> Figure` | Norm and change per pass of the last-token state, and the cosine matrix between passes. | `core/plots/inspect_states.py` | 03_loop_one_example |
| `plot_pass_vectors` | `(capture, layer) -> Figure` | Top row: the last-token state of each pass as an image; bottom row: h_p - h_{p-1}. | `core/plots/inspect_states.py` | 03_loop_one_example |
| `plot_readout` | `(capture) -> Figure` | Entropy of the first answer token and its KL to the previous and to the last pass. | `core/plots/inspect_states.py` | 03_loop_one_example |
| `plot_top_tokens` | `(capture) -> Figure` | Logit lens: the top tokens of the first answer token after each pass, with their probabilities. | `core/plots/inspect_states.py` | 03_loop_one_example |
| `plot_inspect_summary` | `(table) -> Figure` | Mean per pass over the summary items, one line per benchmark (`summary_table`). | `core/plots/inspect_summary.py` | 06_loop_signals |
| `plot_task_signals` | `(table) -> Figure` | Image attention mass, patch change and readout KL per pass: a line per task, the summary set in black. | `core/plots/inspect_summary.py` | 06_loop_signals |
| `plot_iso_cost` | `(points, headline_frac, title) -> Figure` | F10 figure from `iso_cost_points` (columns method, cost_frac, accuracy, chosen); `title` names the split. | `core/plots/iso_cost.py` | 02_stop_loop_look |
| `plot_changing_dims` | `(change, top) -> Figure` | Heatmap of mean \|h_R - h_{R-1}\| of the `top` most changing dimensions, and the curve over all of them. | `core/plots/loop_dims.py` | 06_loop_signals |
| `plot_right_wrong_diff` | `(diff) -> Figure` | mean h(right) - mean h(wrong) over the dimensions, one panel per pass; diff: (P, d). | `core/plots/loop_dims.py` | 06_loop_signals |
| `plot_state_values` | `(h, bins) -> Figure` | Histogram of all h values at each pass (log counts); h: (N, P, d). The tails beyond 99.9% are cut off. | `core/plots/loop_dims.py` | 06_loop_signals |
| `plot_pass_distributions` | `(table, by) -> Figure` | Box plots per pass of every feature of `pass_feature_table`, split by `by`: 'pattern' or 'correct'. | `core/plots/loop_passes.py` | 06_loop_signals |
| `plot_pass_embedding` | `(points, table, trajectories, method) -> Figure` | All items x passes in 2-D, coloured by pass, right / wrong and pattern; lines for the `trajectories` rows. | `core/plots/loop_passes.py` | 06_loop_signals |
| `plot_pass_state` | `(table, long_R) -> Figure` | F03 figure; `long_R` is the loop count of the long run. | `core/plots/pass_state.py` | archived S3/S3b workflow |
| `plot_resolution` | `(table) -> Figure` | F09b figure. | `core/plots/resolution.py` | 02_thinking |
| `save_figure` | `(fig, name, final) -> tuple[Path, Path]` | Write `<name>.pdf` and `<name>.png`; return (pdf path, png path). | `core/plots/save.py` | 02_thinking, archived S3/S3b workflow, archived baseline workflow, 02_best_method, 06_kr_grid, 03_loop_one_example, 06_loop_signals, 02_stop_loop_look |
| `save_table` | `(df, name, final, float_format) -> tuple[Path, Path]` | Write `<name>.csv` and `<name>.tex` (no index); floats in the LaTeX use `float_format`. Returns (csv path, tex path). | `core/plots/save.py` | 02_thinking, archived baseline workflow, 02_best_method, 06_kr_grid |
| `plot_stop_gate` | `(curves, group, gates) -> plt.Figure` | One panel for `group`: fixed R, best fixed R per task and the gates `gates` over lambda; repeat rules and the | `core/plots/stop_gate.py` | 01_stop_or_loop |
| `set_paper_style` | `() -> None` | Apply paper rcParams: one-column width, 7-8 pt text, Type 42 (TrueType) fonts in PDF, colour-blind-safe cycle. | `core/plots/style.py` | 02_thinking, archived S3/S3b workflow, archived baseline workflow, 02_best_method, 06_kr_grid, 03_loop_one_example, 02_stop_loop_look |
| `plot_thinking_off` | `(variants, resolution) -> Figure` | F02 figure. | `core/plots/thinking_off.py` | 02_thinking |
| `plot_token_scan` | `(table) -> Figure` | F04b figure. | `core/plots/token_scan.py` | archived baseline workflow |
## Nov 30 additions

The table above is a historical signature snapshot. The following public names are present in the current
`adaloop.api` exports and support the training-free experiment notebooks. Verify signatures in code before use.

| Name | Purpose |
|---|---|
| `capability_table` | Build the dataset capability catalogue from config. |
| `controller_tables` | Analyze saved controller policies, signals, and headroom. |
| `evidence_examples`, `evidence_tables` | Select evidence examples and build saved-row tables. |
| `plot_evidence_accuracy`, `plot_recall_accuracy`, `plot_evidence_overlay` | Plot evidence comparison and visual overlays. |
| `run_latency_pass` | Run resumable batch-1 latency measurements over configured cells. |
| `accuracy_by_r`, `loop_gain_table`, `transition_table`, `best_r_comparison`, `transition_to_best` | Analyze loop depth and transitions. |
| `plot_accuracy_by_capability`, `plot_kr_heatmaps`, `plot_pareto_panels`, `plot_headroom_paper`, `plot_transitions` | Plot loop depth, k × R, compression, headroom, and transition analyses. |
| `load_paper_rows` | Combine saved experiment rows for paper analysis. |

QAFE has a separate public surface: `from qafe import api as qapi`.

| Name | Purpose |
|---|---|
| `d1_items`, `sample_d1`, `run_d1` | Load items and run or sample frozen-model QAFE D1 conditions. |
| `qafe_tables`, `qafe_examples` | Analyze saved QAFE rows and select examples. |
| `plot_cost`, `plot_qualitative` | Plot QAFE costs and qualitative examples. |
