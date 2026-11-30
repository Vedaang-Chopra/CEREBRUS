# notebooks

## Main notebooks and `execution/`

A main notebook holds the hypothesis and the analysis of saved results. Code that runs the model or builds data over many items lives in the stage's `execution/` folder, or in an existing `scripts/` command. A main notebook that is split runs on the CPU with no model and no dataset load; where its data is missing it stops and names the path and what makes it. Saved-run reads use `api.result_path(name, ROOT)` from `configs/results.yaml`; it never changes writer destinations.

| Main notebook | Run first (GPU host unless marked CPU), from the repo root | Saves under `execution_results/` |
|---|---|---|
| `02_pruning_effects/04_pruning_results` | `02_pruning_effects/execution/01_grid_one_sample.ipynb`, `02_resolution_check.ipynb`, and `05_multiturn.ipynb`; `01_looping/execution/01_grid_run.ipynb` runs the full grid | reads `grid_main` from `results.yaml`; execution notebooks write `nb04/`, `nb08/`, and `multiturn_*` under `execution_results/` |
| `02_pruning_effects/02_best_method` | `02_pruning_effects/execution/04_pareto_sweep.ipynb` (`scripts/mvp.py pareto --only <benchmark>`); `03_compression_comparison.ipynb` for the method choice | `mvp/nb07/pareto_cli_n128_{gqa,textvqa}.csv`, `mvp/nb07/compare_dev/` |
| `01_looping/01_load_model`, `02_thinking`, `03_loop_set_a` | GPU host: one-item load/thinking checks and the live Set-A loop run (`RUN_LIVE`); Set A is two dev items per dataset at full image resolution | `execution_results/01_looping/set_a_loops.jsonl` |
| `01_looping/04_loop_results`, `05_loop_signals` | CPU analysis of saved Set-B full-image grid and pass features | `grid_main` and its saved features |
| `01_looping/execution/01_grid_run`, `02_loop_captures`, `03_cost_timing`, `04_thinking_run` | GPU host: run the Set-A sample checks first, then the configured Set-B full runs; the GQA/TextVQA grid uses 128 dev items per dataset, and captures cover 11 curated tasks plus GQA and TextVQA | grid rows/features, loop captures, timing rows, and thinking-run rows under `execution_results/` |
| `03_training_adaptor/01_stop_or_loop`, `03_low_k_and_grounding` | `03_training_adaptor/execution/01_stop_gate_run.ipynb`; for low k and grounding also `03_grounding_run.ipynb` (both CPU) | `mvp/stop_gate/`, `mvp/validation1_analysis/` |
| `03_training_adaptor/02_stop_loop_look` | `03_training_adaptor/execution/02_controller_run.ipynb` (CPU) | `mvp/controller/` |
| `04_post_training_encoder/01_post_training_data` | `04_post_training_encoder/execution/01_data_build.ipynb` (`scripts/build_post_data.py`, no GPU) | `post_training_data/` |
| `04_post_training_encoder/02_teacher_cache` | `04_post_training_encoder/execution/02_teacher_cache_run.ipynb` (sample, then `scripts/mvp.py teacher --shard i/n`) | `mvp/nb09/`, `teacher/` |
| `04_post_training_encoder/03_post_training` | after the teacher cache: `04_post_training_encoder/execution/03_lora_checks.ipynb`, `04_lora_smoke.ipynb`, `05_lora_eval_probe.ipynb` | `mvp/nb10/`, `lora/` |

Two things differ from running everything in one notebook:
- **Copies against shards.** The notebooks ran several model copies in threads in one process. `scripts/mvp.py` runs one copy per process, one process per `--shard i/n` (GPU group). Items, batches and file formats are the same. The execution files keep the threaded copies where the notebook had them (the one-sample files for the grid load one copy).
- **Sample first.** `mvp.py grid` and `teacher` do not repeat their sample checks and do not stop on them. Run the sample first (`grid --limit 20` plus `02_pruning_effects/execution/01_grid_one_sample.ipynb`, `04_post_training_encoder/execution/02_teacher_cache_run.ipynb` (`RUN_SAMPLE`)) and look at the result before the full run.

Outside `execution/`, `01_looping/01_load_model` and `02_thinking` run one-item model checks, and `03_loop_set_a` runs the configured quick Set-A evaluation live behind `RUN_LIVE` (the approved exception in `AGENTS.md`). `02_pruning_effects/01_pruning_one_example` also loads a model. These run on a GPU host.

## `00_dataset_prep/` : Dataset preparation

| Notebook | Purpose | `api` functions used |
|---|---|---|
| `01_set_a` | Build and inspect the first two dev items of every manifest; save `execution_results/sets/A.jsonl` | `setup_notebook`, `load_config`, `set_items`, `set_rows`, `save_set` |
| `02_set_b` | Build and inspect up to 32 dev items per manifest; verify set A ids are prefixes; save `execution_results/sets/B.jsonl` | `setup_notebook`, `load_config`, `set_ids`, `set_items`, `set_rows`, `read_set`, `save_set` |
| `03_set_c` | Counts-only training-set plan from manifests and config; writes no data and waits for approval | `setup_notebook`, `load_config`, `load_manifest` |
| `04_verifiers` | Read set A, check deterministic graders, and optionally query the Mac-local judge | `setup_notebook`, `load_config`, `read_set`, `check_set_verifiers`, `check_judge_verifiers` |
| `05_datasets` | CPU-only inventory of manifests, split sizes, source repository, graders, and saved-grid coverage | `setup_notebook`, `load_config`, `dataset_table` |

## The notebooks

Stages are from `docs/DEC3_MVP.md`. Notebooks live in four stage folders, `NN_<stage>/NN_<feature>.ipynb`; names below are relative to the section's folder. Notebooks and execution files import only `adaloop.api`, with one exception: the GPU choice from `utils.gpus`, called before `adaloop.api` is imported because it must precede CUDA init (`select_for_notebook`, `select_gpu_group`). The copy count and sample size are `n_copies` and `sample_items` in `configs/mvp.yaml`. The `api` columns below list what a main notebook and its execution files call together.

## `01_looping/` : Basic load

Set A is built from two dev items per dataset. Set B contains up to 32 dev items per dataset; execution notebooks run a Set-A sample before the Set-B batch. The GQA/TextVQA grid uses 128 dev items per dataset. Loop captures cover 11 curated tasks plus GQA and TextVQA. Set C is not built; proposed counts await approval.

| Notebook | DEC3 stage | `api` functions used |
|---|---|---|
| `01_load_model` | Does the model load, and does changing R change the looped forward pass? GPU. | `setup_notebook`, `load_config`, `load_model`, `load_image`, `prepare_inputs`, `set_loops`, `count_layer_calls`, `expected_layer_calls`, `generate` |
| `02_thinking` | Does thinking help on one example, and what do the saved batch rows show? GPU for the example; `execution/04_thinking_run.ipynb` writes the batch rows. | `setup_notebook`, `load_config`, `load_models`, `load_gqa`, `load_textvqa`, `item_inputs`, `read_answer`, `read_results`, `plot_thinking_off`, `save_figure` |
| `03_loop_set_a` | How do full-image scores and answers change from R=1..5 across Set A? Live GPU run behind `RUN_LIVE`; captures one item live for readout, attention, and patch-change plots. | `setup_notebook`, `load_config`, `grid_config`, `config_hash`, `load_model`, `set_items`, `run_set_loops`, `loop_score_table`, `save_set_loop_rows`, `capture_item`, `shared_layers`, `plot_readout`, `plot_attention`, `plot_patch_change` |
| `04_loop_results` | How does full-image accuracy, transition type, example prediction, FLOPs, and batch-1 latency vary with R by task? CPU, saved `grid_main` and timing rows only. | `setup_notebook`, `load_config`, `result_path`, `load_b_grid`, `task_accuracy_by_r`, `loop_transition_table`, `loop_examples`, `plot_loops_by_task`, `summarize_loop_flops`, `load_loop_latency`, `save_figure`, `save_table` |
| `05_loop_signals` | Which saved full-image pass signals distinguish loop outcomes? CPU, saved grid features only. | `setup_notebook`, `load_config`, `grid_config`, `load_loop_signals`, `loop_pattern_labels`, `pattern_table`, `pass_feature_table`, `plot_pass_distributions`, `pca_points`, `trajectory_items`, `plot_pass_embedding`, `plot_state_values`, `state_dim_change`, `plot_changing_dims`, `right_wrong_difference`, `difference_summary`, `plot_right_wrong_diff`, `probe_table`, `stop_rule_table`, `load_loop_inspect`, `answers_table`, `loop_task_table`, `plot_task_signals`, `summary_table`, `plot_inspect_summary` |
| `execution/01_grid_run` | GPU host: run the Set-A sample first, then Set-B full grids; GQA and TextVQA use 128 dev items each. | `setup_notebook`, `grid_config`, `load_config` |
| `execution/02_loop_captures` | GPU host: run a Set-A sample, then capture the configured 11 curated tasks plus GQA and TextVQA for Set B. | `setup_notebook`, `load_config` |
| `execution/03_cost_timing` | GPU host: check a Set-A sample, then run configured Set-B batch-1 timing. | `setup_notebook`, `grid_config`, `load_config` |
| `execution/04_thinking_run` | GPU host: check a Set-A sample, then write the configured Set-B P-versus-T thinking rows. | `setup_notebook`, `load_config`, `load_models`, `load_gqa`, `load_textvqa`, `run_evaluation` |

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

| Notebook | Question | main `api` functions |
|---|---|---|
| `01_stop_or_loop` | Can a gate after each pass decide to stop or loop, against simple rules at equal cost? CPU, saved tables. | `setup_notebook`, `load_config`, `require_saved`, `load_stop_gate`, `plot_stop_gate` |
| `02_stop_loop_look` | Does the stop / loop / look controller beat the simple baselines? CPU, saved `mvp/controller/` files. | `setup_notebook`, `load_config`, `controller_settings`, `controller_dir`, `require_saved`, `plot_iso_cost`, `save_figure` |
| `03_low_k_and_grounding` | Do fewer visual tokens or gold-box attention help the stop decision? CPU, saved tables. | `setup_notebook`, `load_config`, `require_saved`, `load_stop_gate`, `load_grounding_tables` |
| `execution/01_stop_gate_run` | CPU: stop-gate sample, then the full tables. | `setup_notebook`, `load_config`, `require_saved`, `run_stop_gate` |
| `execution/02_controller_run` | CPU: trees, controller training, baselines, headline tables; the `SYNTHETIC` code check lives here. | `setup_notebook`, `load_controller_inputs`, `build_tree`, `train_policy`, `run_policies`, `run_headline`, `headroom_gate` |
| `execution/03_grounding_run` | CPU: grounding tables from the saved captures. | `setup_notebook`, `load_config`, `require_saved`, `run_grounding_analysis` |

## `04_post_training_encoder/` : Post-training encoder

| Notebook | Question | main `api` functions |
|---|---|---|
| `01_post_training_data` | What training data do we have and does it avoid eval items? CPU, saved candidate store. | `setup_notebook`, `post_data_dir`, `require_saved`, `load_post_data`, `load_manifest`, `near_eval`, `phash` |
| `02_teacher_cache` | Is the saved teacher cache correct and complete? CPU, saved caches. | `setup_notebook`, `teacher_dir`, `require_saved`, `teacher_records`, `teacher_summary`, `read_index`, `teacher_total_records` |
| `03_post_training` | Does the LoRA setup work and what did the smoke checks show? CPU, saved checks. | `setup_notebook`, `pairing_table`, `require_saved`, `teacher_depth` |
| `execution/01_data_build` | CPU with network: smoke and full build of the candidate store. | `setup_notebook`, `post_data_dir`, `load_post_data` |
| `execution/02_teacher_cache_run` | GPU host: sample checks, then the full teacher cache shard. | `load_models`, `teacher_items`, `build_teacher_cache`, `check_teacher_live`, `teacher_total_records` |
| `execution/03_lora_checks` | GPU host: one step, targets, gradients, loop count, loss at k = 1. | `load_models`, `attach_lora`, `one_step_check`, `lora_grad_norms`, `probe_loss` |
| `execution/04_lora_smoke` | GPU host: smoke training per variant, probe loss before and after. | `load_models`, `attach_lora`, `train_lora`, `lora_run_dir`, `probe_loss` |
| `execution/05_lora_eval_probe` | GPU host: base against smoke adapter on dev items. | `load_models`, `load_lora`, `lora_eval_probe`, `load_gqa`, `load_textvqa` |

## Nov 30 training-free execution and analysis notebooks

GPU execution notebooks save resumable rows. Main notebooks read those rows and make analysis tables or figures; they do
not rerun model work. The CPU main analysis notebook `mvp_results.ipynb` reads configured artifacts and rebuilds the
paper tables and figures.

| Notebook | Role | Saves or reads |
|---|---|---|
| `01_looping/execution/05_loop_depth_run` | GPU: `PART=loop_depth` runs missing Set B128 loop-depth cells; `PART=noise` reruns configured Set B rows. | Saves loop rows/features to `execution_results/01_looping/loop_depth_b128/` and `execution_results/01_looping/noise_rerun/`. |
| `02_pruning_effects/execution/07_kr_and_compress_run` | GPU: `PART=compress_k075` or `PART=kr_k075`. | Saves comparison rows to `execution_results/02_pruning/k075/` or `execution_results/02_pruning/kr_k075/`. |
| `02_pruning_effects/execution/08_latency_run` | GPU: batch-1 timing pass for configured cells. | Saves latency rows to `execution_results/02_pruning/latency_b1/`. |
| `04_post_training_encoder/execution/06_evidence_run` | GPU: compares deployable selectors and privileged evidence conditions. | Saves per-item rows to `execution_results/04_post_training_encoder/evidence/`. |
| `04_post_training_encoder/execution/07_qafe_d1_run` | GPU: frozen-model thumbnail/crop conditions, with a one-item check first. | Saves per-item rows to `execution_results/04_post_training_encoder/qafe_d1/`. |
| `04_post_training_encoder/04_evidence_patches` | CPU: evidence accuracy, recall, attention, costs, overlays, and examples. | Reads evidence rows from the evidence output folder. |
| `04_post_training_encoder/05_qafe_d1` | CPU: matched-token tables, condition costs, ablations, and qualitative panels. | Reads QAFE D1 rows from the QAFE output folder. |
| `mvp_results` | CPU: paper summary of datasets, loop depth, compression, k × R, evidence, QAFE, and controller. | Reads saved rows through configured result paths; writes paper tables and figures under `execution_results/`. |

The queue runs execution jobs with `scripts/run_queue.py configs/queue_smoke.yaml` or
`scripts/run_queue.py configs/queue_overnight.yaml`; see `docs/OPERATIONS.md` for group and restart rules.
