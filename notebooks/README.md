# notebooks

## Main notebooks and `execution/`

A main notebook holds the hypothesis and the analysis of saved results. Code that runs the model or builds data over many items lives in the stage's `execution/` folder, or in an existing `scripts/` command. A main notebook that is split runs on the CPU with no model and no dataset load; where its data is missing it stops and names the path and what makes it. Saved-run reads use `api.result_path(name, ROOT)` from `configs/results.yaml`; it never changes writer destinations.

| Main notebook | Run first (GPU host unless marked CPU), from the repo root | Saves under `execution_results/` |
|---|---|---|
| `02_pruning_effects/04_pruning_results` | `02_pruning_effects/execution/01_grid_one_sample.ipynb`, `02_resolution_check.ipynb`, and `05_multiturn.ipynb`; `01_looping/execution/01_grid_run.ipynb` runs the full grid | reads `grid_main` from `results.yaml`; execution notebooks write `nb04/`, `nb08/`, and `multiturn_*` under `execution_results/` |
| `02_pruning_effects/02_best_method` | `02_pruning_effects/execution/04_pareto_sweep.ipynb` (`scripts/mvp.py pareto --only <benchmark>`); `03_compression_comparison.ipynb` for the method choice | `mvp/nb07/pareto_cli_n128_{gqa,textvqa}.csv`, `mvp/nb07/compare_dev/` |
| `01_looping/01_load_model` | run its one-example cells on the GPU host | no batch output |
| `01_looping/02_thinking` | one example on the GPU host; `01_looping/execution/04_thinking_run.ipynb` for the batch | saved batch rows under `execution_results/` |
| `01_looping/03_loop_one_example`, `01_looping/04_loop_results`, `01_looping/05_loop_signals` | `01_looping/execution/01_grid_run.ipynb`, `02_loop_captures.ipynb`, and `03_cost_timing.ipynb` where needed | `mvp/loop_inspect/`, `grid_main` |
| `03_training_adaptor/02_stop_loop_look` | `03_training_adaptor/execution/04_controller_run.py` (CPU) | `mvp/controller/` |
| `03_training_adaptor/01_stop_or_loop` | `scripts/stop_gate.py`, `scripts/grounding_analysis.py` (CPU) | `mvp/stop_gate/`, `mvp/validation1_analysis/` |
| `04_post_training_encoder/01_post_training_data` | `scripts/build_post_data.py` (no GPU) | `post_training_data/` |
| `04_post_training_encoder/02_teacher_cache` | `04_post_training_encoder/execution/02_teacher_sample.py`, then `scripts/mvp.py teacher --shard i/n` | `mvp/nb09/`, `teacher/` |
| `04_post_training_encoder/03_post_training` | after the teacher cache: `04_post_training_encoder/execution/03_lora_checks.py`, `03_lora_smoke.py`, `03_lora_eval_probe.py` | `mvp/nb10/`, `lora/` |

Two things differ from running everything in one notebook:
- **Copies against shards.** The notebooks ran several model copies in threads in one process. `scripts/mvp.py` runs one copy per process, one process per `--shard i/n` (GPU group). Items, batches and file formats are the same. The execution files keep the threaded copies where the notebook had them (the one-sample files for the grid load one copy).
- **Sample first.** `mvp.py grid` and `teacher` do not repeat their sample checks and do not stop on them. Run the sample first (`grid --limit 20` plus `02_pruning_effects/execution/01_grid_one_sample.ipynb`, `02_teacher_sample.py`) and look at the result before the full run.

Outside `execution/`, only `01_looping/01_load_model`, `01_looping/02_thinking` and `02_pruning_effects/01_pruning_one_example` load a model (one example each, GPU host).

## `00_dataset_prep/` : Dataset preparation

| Notebook | Purpose | `api` functions used |
|---|---|---|
| `01_datasets` | CPU-only inventory: all 32 set-B manifests, split sizes, source repository, graders, and saved-grid coverage; MuirBench, AndroidControl, V* and multi-turn have probe runs only | `setup_notebook`, `load_config`, `dataset_table` |
| `02_verifiers` | CPU-only set-A gold/wrong rule-verifier checks; an optional Mac-only local judge checks judge rows without saving outputs | `setup_notebook`, `load_config`, `load_set_a`, `check_set_verifiers`, `check_judge_verifiers` |

## The notebooks

Stages are from `docs/DEC3_MVP.md`. Notebooks live in four stage folders, `NN_<stage>/NN_<feature>.ipynb`; names below are relative to the section's folder. Notebooks and execution files import only `adaloop.api`, with one exception: the GPU choice from `utils.gpus`, called before `adaloop.api` is imported because it must precede CUDA init (`select_for_notebook`, `select_gpu_group`). The copy count and sample size are `n_copies` and `sample_items` in `configs/mvp.yaml`. The `api` columns below list what a main notebook and its execution files call together.

## `01_looping/` : Basic load

| Notebook | DEC3 stage | `api` functions used |
|---|---|---|
| `01_load_model` | Does the model load, and does changing R change the looped forward pass? GPU. | `setup_notebook`, `load_config`, `load_model`, `load_image`, `prepare_inputs`, `set_loops`, `count_layer_calls`, `expected_layer_calls`, `generate` |
| `02_thinking` | Does thinking help on one example, and what do the saved batch rows show? GPU for the example; `execution/04_thinking_run.ipynb` writes the batch rows. | `setup_notebook`, `load_config`, `load_models`, `load_gqa`, `load_textvqa`, `item_inputs`, `read_answer`, `read_results`, `plot_thinking_off`, `save_figure` |
| `03_loop_one_example` | What changes across loop passes for one saved full-image example? CPU, saved captures only. | `setup_notebook`, `load_config`, `load_loop_inspect`, `loop_samples`, `pick_sample`, `item_answers`, `vector_table`, `pass_cosines`, `readout_table`, `plot_item_images`, `plot_pass_vectors`, `plot_pass_geometry`, `plot_top_tokens`, `plot_readout`, `plot_attention`, `plot_patch_change`, `plot_layers`, `save_figure` |
| `04_loop_results` | How does full-image accuracy, transition type, example prediction, FLOPs, and batch-1 latency vary with R by task? CPU, saved `grid_main` and timing rows only. | `setup_notebook`, `load_config`, `result_path`, `load_b_grid`, `task_accuracy_by_r`, `loop_transition_table`, `loop_examples`, `plot_loops_by_task`, `summarize_loop_flops`, `load_loop_latency`, `save_figure`, `save_table` |
| `05_loop_signals` | Which saved full-image pass signals distinguish loop outcomes? CPU, saved grid features only. | `setup_notebook`, `load_config`, `grid_config`, `load_loop_signals`, `loop_pattern_labels`, `pattern_table`, `pass_feature_table`, `plot_pass_distributions`, `pca_points`, `trajectory_items`, `plot_pass_embedding`, `plot_state_values`, `state_dim_change`, `plot_changing_dims`, `right_wrong_difference`, `difference_summary`, `plot_right_wrong_diff`, `probe_table`, `stop_rule_table`, `load_loop_inspect`, `answers_table`, `loop_task_table`, `plot_task_signals`, `summary_table`, `plot_inspect_summary` |
| `execution/01_grid_run` | GPU host: runs the resumable main and extra-task grids through `scripts/mvp.py`; use its sample flags before its full flags. | `setup_notebook`, `grid_config`, `load_config` |
| `execution/02_loop_captures` | GPU host: calls the resumable loop-capture command for a sample or the configured full capture set. | `setup_notebook`, `load_config` |
| `execution/03_cost_timing` | GPU host: calls `scripts/cost_timing.py` for a sample or the configured batch-1 timing run. | `setup_notebook`, `grid_config`, `load_config` |
| `execution/04_thinking_run` | GPU host: writes the resumable P-versus-T thinking batch rows. | `setup_notebook`, `load_config`, `load_models`, `load_gqa`, `load_textvqa`, `run_evaluation` |

## `02_pruning_effects/` : Pruning effects

| Notebook | DEC3 stage | `api` functions used |
|---|---|---|
| `01_pruning_one_example` | GPU: one image through the token selectors and pruning path. | `setup_notebook`, `load_config`, `load_gqa`, `load_model`, `set_loops`, `inspect_pruning_selectors`, `plot_pruning_selection`, `compress`, `item_inputs`, `generate_answers`, `read_answer`, `score` |
| `02_best_method` | CPU: reads saved method-comparison and Pareto results. | `setup_notebook`, `load_config`, `is_gpu_host`, `result_path`, `set_paper_style`, `plot_pareto`, `pareto_front`, `read_results`, `cost_params_from_config`, `row_flops`, `pick_winner` |
| `03_pruning_with_loops` | CPU: compares saved DivPrune `(k, R)` rows across the set-B datasets. | `setup_notebook`, `load_config`, `is_gpu_host`, `load_b_grid` |
| `04_pruning_results` | CPU: reports saved main-grid, noise, headroom, batch, and multi-turn results. | `setup_notebook`, `load_config`, `is_gpu_host`, `result_path`, `require_saved`, `load_grid`, `cell_table`, `set_paper_style`, `plot_kr_accuracy`, `plot_cell_pareto`, `plot_accuracy_vs_r`, `save_figure`, `noise_rate`, `headroom_table`, `grid_config`, `grid_dir` |
| `execution/01_grid_one_sample` | GPU host: one GQA and one TextVQA item across every grid cell before the full grid run. | `setup_notebook`, `config_hash`, `git_hash`, `is_gpu_host`, `grid_config`, `load_models`, `load_gqa`, `load_textvqa`, `run_item_cells` |
| `execution/02_resolution_check` | GPU host: one-item resolution check first; `RUN_FULL` resumes the full resolution and latency passes and saves F09b. | `setup_notebook`, `config_hash`, `git_hash`, `is_gpu_host`, `resolution_cells`, `load_models`, `load_gqa`, `load_textvqa`, `resolution_token_counts`, `resolution_memory`, `run_resolution`, `n_keep_for`, `resolution_table`, `save_table`, `set_paper_style`, `plot_resolution`, `save_figure` |
| `execution/03_compression_comparison` | GPU host: compression checks, batch checks, the method comparison and its latency pass; every `RUN_*` flag is off. | `setup_notebook`, `config_hash`, `git_hash`, `is_gpu_host`, `METHODS`, `comparison_cells`, `load_models`, `set_loops`, `load_gqa`, `load_textvqa`, `compress`, `item_inputs`, `generate_answers`, `n_keep_for`, `batchable_items`, `check_batched`, `diagnose_batch`, `run_comparison`, `comparison_table`, `pick_winner` |
| `execution/04_pareto_sweep` | GPU host: runs `scripts/mvp.py pareto` per benchmark (sample, then full) and saves F06 from its CSVs. | `setup_notebook`, `config_hash`, `git_hash`, `is_gpu_host`, `pareto_cells`, `set_paper_style`, `plot_pareto`, `save_figure` |
| `execution/05_multiturn` | GPU host: delegates the resumable multi-turn sample or full run to `scripts/mvp.py`, then reads its report. | `setup_notebook`, `load_config`, `grid_config`, `config_hash`, `git_hash`, `is_gpu_host`, `grid_dir`, `load_turns`, `check_run` |

## `03_training_adaptor/` : Training adaptor (grid, loop signals, controller)

| Notebook | DEC3 stage | `api` functions used |
|---|---|---|
| `01_stop_or_loop` | stop-or-loop gate at k = 1 and low k, LOOK labels (CPU only, reads the saved tables of `scripts/stop_gate.py` under `execution_results/mvp/stop_gate/`; no training, no model): items and image splits, gate against the simple rules at equal cost with intervals, lambda sweep and action mix, low-k results, vision_limited / loop_fixable shares and probe; Step-7 grounding as a stop signal (reads the CSVs of `scripts/grounding_analysis.py`) | `setup_notebook`, `load_config`, `load_stop_gate`, `plot_stop_gate`, `load_grounding_tables` |
| `02_stop_loop_look` | S11-S14 on saved tables: tree, controller and heuristic, baselines, headline, headroom gate, F10; `SYNTHETIC = True` reads the made-up grid (training: `execution/04_controller_run.py`, CPU) | `setup_notebook`, `load_config`, `config_hash`, `git_hash`, `grid_config`, `is_gpu_host`, `controller_settings`, `SYNTHETIC_PARAMS`, `cost_params_from_config`, `split_label`, `report_split`, `controller_dir`, `grid_dir`, `require_saved`, `load_controller_inputs`, `load_item_images`, `build_tree`, `top_features`, `chosen_arch`, `set_paper_style`, `plot_iso_cost`, `save_figure`, `write_synthetic_grid`, `load_pool`, `run_tree`, `tree_data`, `train_policy`, `greedy_exits`, `policy_rows`, `run_policies`, `collapse_table`, `best_fixed_rows`, `best_fixed_cell_rows`, `oracle_rows`, `early_exit_rows`, `main_only_rows`, `no_h_rows`, `load_upfront`, `upfront_dir`, `load_pool_upfront`, `tokens_only_rows`, `upfront_15way_rows`, `random_rows`, `save_baseline_rows`, `run_headline`, `headroom_gate`, `headroom_by_lambda` |

## `04_post_training_encoder/` : Post-training encoder

| Notebook | DEC3 stage | `api` functions used |
|---|---|---|
| `01_post_training_data` | post-training data (candidate store built by `scripts/build_post_data.py`: build summary, 2 samples per bucket, counts and caps, no eval overlap, train / val image-disjoint; no GPU, no model) | `setup_notebook`, `load_config`, `post_data_dir`, `load_post_data`, `post_data_eval_hashes`, `near_eval`, `phash` |
| `02_teacher_cache` | S8 on the saved cache: one item, cache = live, probabilities, resume, quality and size, full count (runs: `execution/02_teacher_sample.py`, `scripts/mvp.py teacher`) | `setup_notebook`, `config_hash`, `git_hash`, `is_gpu_host`, `teacher_dir`, `require_saved`, `teacher_records`, `teacher_summary`, `read_index`, `teacher_total_records`, `load_models`, `teacher_items`, `build_teacher_cache`, `check_teacher_live` |
| `03_post_training` | S9 on saved checks: pairing, one step, gradients, loop count, loss at k = 1, smoke losses, eval probe (runs: `execution/03_lora_*.py`) | `setup_notebook`, `config_hash`, `git_hash`, `is_gpu_host`, `pairing_table`, `require_saved`, `teacher_depth`, `teacher_items`, `load_targets`, `variant_config`, `load_models`, `one_step_check`, `attach_lora`, `lora_target_names`, `expected_target_count`, `lora_parameters`, `lora_grad_norms`, `student_layer_calls`, `expected_layer_calls`, `schedule_table`, `probe_loss`, `remove_lora`, `load_gqa`, `load_textvqa`, `lora_run_dir`, `load_lora`, `lora_eval_probe`, `train_lora`, `lora_run_estimate` |
