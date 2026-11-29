# notebooks

## Main notebooks and `execution/`

A main notebook holds the hypothesis and the analysis of saved results. Code that runs the model or builds data over many items lives in the stage's `execution/` folder, or in an existing `scripts/` command. A main notebook that is split runs on the CPU with no model and no dataset load; where its data is missing it stops and names the path and what makes it. Saved-run reads use `api.result_path(name, ROOT)` from `configs/results.yaml`; it never changes writer destinations.

| Main notebook | Run first (GPU host unless marked CPU), from the repo root | Saves under `execution_results/` |
|---|---|---|
| `02_pruning_effects/06_kr_grid` | `02_pruning_effects/execution/01_grid_one_sample.ipynb`; `scripts/mvp.py grid --limit 20`, `grid`, `grid-check`, `multiturn --limit 2`, `multiturn` | reads `grid_main` from `results.yaml`; writes remain `mvp/grid_b8[_padded]/`, `grid_sample_*`, `multiturn_*`, `nb08/` |
| `01_looping/03_loop_one_example`, `01_looping/06_loop_signals` | `scripts/loop_capture.py` (and the grid) | `mvp/loop_inspect/` |
| `03_training_adaptor/02_stop_loop_look` | `03_training_adaptor/execution/04_controller_run.py` (CPU) | `mvp/controller/` |
| `03_training_adaptor/01_stop_or_loop` | `scripts/stop_gate.py`, `scripts/grounding_analysis.py` (CPU) | `mvp/stop_gate/`, `mvp/validation1_analysis/` |
| `04_post_training_encoder/01_post_training_data` | `scripts/build_post_data.py` (no GPU) | `post_training_data/` |
| `04_post_training_encoder/02_teacher_cache` | `04_post_training_encoder/execution/02_teacher_sample.py`, then `scripts/mvp.py teacher --shard i/n` | `mvp/nb09/`, `teacher/` |
| `04_post_training_encoder/03_post_training` | after the teacher cache: `04_post_training_encoder/execution/03_lora_checks.py`, `03_lora_smoke.py`, `03_lora_eval_probe.py` | `mvp/nb10/`, `lora/` |

Two things differ from running everything in one notebook:
- **Copies against shards.** The notebooks ran several model copies in threads in one process. `scripts/mvp.py` runs one copy per process, one process per `--shard i/n` (GPU group). Items, batches and file formats are the same. The execution files keep the threaded copies where the notebook had them (the one-sample files for the grid load one copy).
- **Sample first.** `mvp.py grid` and `teacher` do not repeat their sample checks and do not stop on them. Run the sample first (`grid --limit 20` plus Step-6 of `06_kr_grid`, `02_teacher_sample.py`) and look at the result before the full run.

Not yet split (they still load the model themselves): `01_looping/01_load_model`, `02_thinking`, `02_pruning_effects/01_pruning_one_example`, `02_best_method`.

## `00_dataset_prep/` : Dataset preparation

| Notebook | Purpose | `api` functions used |
|---|---|---|
| `01_datasets` | CPU-only inventory: all 32 set-B manifests, split sizes, source repository, graders, and saved-grid coverage; MuirBench, AndroidControl, V* and multi-turn have probe runs only | `setup_notebook`, `load_config`, `dataset_table` |
| `02_verifiers` | CPU-only set-A gold/wrong rule-verifier checks; an optional Mac-only local judge checks judge rows without saving outputs | `setup_notebook`, `load_config`, `load_set_a`, `check_set_verifiers`, `check_judge_verifiers` |

## The notebooks

Stages are from `docs/DEC3_MVP.md`. Notebooks live in four stage folders, `NN_<stage>/NN_<feature>.ipynb`; names below are relative to the section's folder. Notebooks and execution files import only `adaloop.api`, with one exception: the GPU choice from `utils.gpus`, called before `adaloop.api` is imported because it must precede CUDA init (`select_for_notebook`, `select_gpu_group`, and `full_gpu_overrides` in `02_pruning_effects/02`). The copy count and sample size are `n_copies` and `sample_items` in `configs/mvp.yaml`. The `api` columns below list what a main notebook and its execution files call together.

## `01_looping/` : Basic load

| Notebook | DEC3 stage | `api` functions used |
|---|---|---|
| `01_load_model` | S0 (load, loops) | `load_config`, `load_model`, `load_image`, `prepare_inputs`, `set_loops`, `count_layer_calls`, `expected_layer_calls`, `generate` |
| `02_thinking` | S2 (prefill vs thinking budget; step 5 resolution check behind `RUN_RESOLUTION`: full tokens vs DivPrune at 512 / 768 / 1024 px, F09b) | `setup_notebook`, `config_hash`, `git_hash`, `load_models`, `load_gqa`, `item_inputs`, `extract_answer`, `GenerationResult`, `read_answer`, `evaluate_item`, `load_textvqa`, `compare_copies`, `run_evaluation`, `read_results`, `set_paper_style`, `plot_thinking_off`, `save_figure` (F02), `resolution_cells`, `resolution_token_counts`, `resolution_memory`, `run_resolution`, `resolution_table`, `resolution_gain`, `n_keep_for`, `save_table`, `plot_resolution` (F09b) |
| `03_loop_one_example` | **one sample** inside the shared block across passes (`TASK` / `ITEM` at the top; task items of `scripts/loop_capture.py` and the older TextVQA items; label `needs_loop` / `always_right` / `never_right`): image(s) with question and gold, answer per R = 1..5, layer-17 last-token state as an image and its pass differences, norms and cosine matrix, logit-lens top-5 and KL, attention overlay and patch-change map per image (MuirBench: one row per image), other layers if saved. CPU, saved tensors only (`execution_results/mvp/loop_inspect/`) | `setup_notebook`, `grid_config`, `load_config`, `config_hash`, `git_hash`, `is_gpu_host`, `set_paper_style`, `load_loop_inspect`, `loop_samples`, `pick_sample`, `image_grids`, `item_answers`, `vector_table`, `pass_cosines`, `readout_table`, `split_by_image`, `plot_item_images`, `plot_pass_vectors`, `plot_pass_geometry`, `plot_top_tokens`, `plot_readout`, `plot_attention`, `plot_patch_change`, `plot_layers`, `save_figure` |
| `06_loop_signals` | stop-or-loop signals (CPU only, saved `grid_main` pass features at k = 100%: right / wrong patterns over R, per-pass distributions, PCA, single dimensions, linear probes fit on ctrl_train and scored on dev, stop-when-the-answer-repeats rule; `FOLDER` / `BENCHMARKS` pick another saved result or local grid folder); steps 8-10 compare the saved loop captures (`loop_inspect/`): captured answers against the graded rows, per pass attention mass on the image, patch change and readout KL with one line per task plus the 32-item summary set, and that set by benchmark | `setup_notebook`, `load_config`, `config_hash`, `grid_config`, `load_loop_signals`, `loop_pattern_labels`, `pattern_table`, `pass_feature_table`, `plot_pass_distributions`, `pca_points`, `umap_points`, `trajectory_items`, `plot_pass_embedding`, `plot_state_values`, `state_dim_change`, `plot_changing_dims`, `right_wrong_difference`, `difference_summary`, `plot_right_wrong_diff`, `probe_table`, `stop_rule_table`, `save_figure`, `load_loop_inspect`, `loop_samples`, `answers_table`, `loop_task_table`, `plot_task_signals`, `summary_table`, `plot_inspect_summary` |

## `02_pruning_effects/` : Pruning effects

| Notebook | DEC3 stage | `api` functions used |
|---|---|---|
| `01_pruning_one_example` | S0 (visual tokens, selectors, pruning) | `load_config`, `load_model`, `load_image`, `prepare_inputs`, `set_loops`, `generate`, `last_logits`, `extract_visual_tokens`, `prune_inputs`, `random_selector`, `uniform_selector`, `question_embeddings`, `text_mean_selector` |
| `02_best_method` | S4 (compression methods: k = 100% identity, kept counts, one GQA + one TextVQA item per method; S4b features: 1 item, then 5 items x 15 cells saved; S5 comparison behind `RUN_SAMPLE` / `RUN_FULL_DEV`; step 7 S5b Pareto sweep behind `RUN_PARETO`: every method at 10 / 25 / 50 / 75 / 100% plus `cls_iqr` per m, S5 rows of the same hash reused, time estimate before the run, S5 winner re-check, F06) | `setup_notebook`, `config_hash`, `git_hash`, `METHODS`, `load_models`, `set_loops`, `load_gqa`, `load_textvqa`, `compress`, `item_inputs`, `generate_answers`, `read_answer`, `score`, `n_keep_for`, `run_item_cells`, `save_features`, `load_features`, `comparison_cells`, `load_models`, `run_comparison`, `comparison_table`, `pick_winner`, `save_table`, `set_paper_style`, `pareto_cells`, `pareto_status`, `pareto_seconds_per_answer`, `encode_vision`, `run_pareto`, `pareto_table`, `pareto_front`, `plot_pareto`, `save_figure` (F06), `check_batched` |

## `03_training_adaptor/` : Training adaptor (grid, loop signals, controller)

| Notebook | DEC3 stage | `api` functions used |
|---|---|---|
| `06_kr_grid` | S7 on the saved grid (`GRID_PADDED`): completeness, F07, F08, F05, noise, headroom T2 + F09, batch check, sample grid, multi-turn (runs: `scripts/mvp.py`, `execution/01_grid_one_sample.ipynb`) | `setup_notebook`, `config_hash`, `git_hash`, `is_gpu_host`, `grid_config`, `grid_dir`, `require_saved`, `load_grid`, `cell_table`, `set_paper_style`, `plot_kr_accuracy`, `save_figure`, `plot_cell_pareto`, `plot_accuracy_vs_r`, `noise_rate`, `headroom_table`, `save_table`, `plot_headroom`, `load_config`, `load_turns`, `check_run`, `load_models`, `load_gqa`, `load_textvqa`, `run_item_cells`, `batchable_items`, `item_chunks`, `run_items_cells`, `grid_items` |
| `01_stop_or_loop` | stop-or-loop gate at k = 1 and low k, LOOK labels (CPU only, reads the saved tables of `scripts/stop_gate.py` under `execution_results/mvp/stop_gate/`; no training, no model): items and image splits, gate against the simple rules at equal cost with intervals, lambda sweep and action mix, low-k results, vision_limited / loop_fixable shares and probe; Step-7 grounding as a stop signal (reads the CSVs of `scripts/grounding_analysis.py`) | `setup_notebook`, `load_config`, `load_stop_gate`, `plot_stop_gate`, `load_grounding_tables` |
| `02_stop_loop_look` | S11-S14 on saved tables: tree, controller and heuristic, baselines, headline, headroom gate, F10; `SYNTHETIC = True` reads the made-up grid (training: `execution/04_controller_run.py`, CPU) | `setup_notebook`, `load_config`, `config_hash`, `git_hash`, `grid_config`, `is_gpu_host`, `controller_settings`, `SYNTHETIC_PARAMS`, `cost_params_from_config`, `split_label`, `report_split`, `controller_dir`, `grid_dir`, `require_saved`, `load_controller_inputs`, `load_item_images`, `build_tree`, `top_features`, `chosen_arch`, `set_paper_style`, `plot_iso_cost`, `save_figure`, `write_synthetic_grid`, `load_pool`, `run_tree`, `tree_data`, `train_policy`, `greedy_exits`, `policy_rows`, `run_policies`, `collapse_table`, `best_fixed_rows`, `best_fixed_cell_rows`, `oracle_rows`, `early_exit_rows`, `main_only_rows`, `no_h_rows`, `load_upfront`, `upfront_dir`, `load_pool_upfront`, `tokens_only_rows`, `upfront_15way_rows`, `random_rows`, `save_baseline_rows`, `run_headline`, `headroom_gate`, `headroom_by_lambda` |

## `04_post_training_encoder/` : Post-training encoder

| Notebook | DEC3 stage | `api` functions used |
|---|---|---|
| `01_post_training_data` | post-training data (candidate store built by `scripts/build_post_data.py`: build summary, 2 samples per bucket, counts and caps, no eval overlap, train / val image-disjoint; no GPU, no model) | `setup_notebook`, `load_config`, `post_data_dir`, `load_post_data`, `post_data_eval_hashes`, `near_eval`, `phash` |
| `02_teacher_cache` | S8 on the saved cache: one item, cache = live, probabilities, resume, quality and size, full count (runs: `execution/02_teacher_sample.py`, `scripts/mvp.py teacher`) | `setup_notebook`, `config_hash`, `git_hash`, `is_gpu_host`, `teacher_dir`, `require_saved`, `teacher_records`, `teacher_summary`, `read_index`, `teacher_total_records`, `load_models`, `teacher_items`, `build_teacher_cache`, `check_teacher_live` |
| `03_post_training` | S9 on saved checks: pairing, one step, gradients, loop count, loss at k = 1, smoke losses, eval probe (runs: `execution/03_lora_*.py`) | `setup_notebook`, `config_hash`, `git_hash`, `is_gpu_host`, `pairing_table`, `require_saved`, `teacher_depth`, `teacher_items`, `load_targets`, `variant_config`, `load_models`, `one_step_check`, `attach_lora`, `lora_target_names`, `expected_target_count`, `lora_parameters`, `lora_grad_norms`, `student_layer_calls`, `expected_layer_calls`, `schedule_table`, `probe_loss`, `remove_lora`, `load_gqa`, `load_textvqa`, `lora_run_dir`, `load_lora`, `lora_eval_probe`, `train_lora`, `lora_run_estimate` |
