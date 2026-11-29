# Codebase map

What exists in this repo, where it lives, and how to use it. Written so an AI agent (or Vedaang) can build a new
notebook from this file alone. Checked against the code at commit `45ca42c` (Nov 28, 2026); notebook sections updated for the
execution-folder split (uncommitted when written).

**Two files:**
- this file: layout, how to build a notebook, package areas, every notebook, scripts, configs, outputs.
- `docs/ai_context/API_REFERENCE.md`: **all 403 names `adaloop.api` exports**, with signature, one-line description,
  source file and the notebooks that use each. Generated from the code; look a function up there before writing one.

Contents: 1 how to build a notebook · 2 layout and layers · 3 package areas · 4 notebooks · 5 scripts and CLI ·
6 configs · 7 outputs · 8 notes and results · 9 rules.

---

## 1. How to build a new notebook (instructions for an agent)

1. **Find the functions.** Search `API_REFERENCE.md` by area (section 3 below says which area does what). Use only
   `api.<name>`. If a step needs logic that does not exist, it goes into the package (and `adaloop/api.py`), not into
   the notebook. Never import `adaloop.core...` or `adaloop.orchestration...` directly.
2. **Find a model notebook.** Section 4 lists every notebook with its steps and `api` calls. Copy the closest one's
   structure. Style reference: `notebooks/03_training_adaptor/05_stop_gate.ipynb` (CPU) and
   `notebooks/01_looping/execution/04_positions_one_sample.ipynb` (GPU one-sample).
3. **Split run from analysis.** Model or dataset-building work goes to `notebooks/NN_<stage>/execution/` (batch runs
   `NN_<feature>_<what>.py`, model try-outs `NN_<feature>_one_sample.ipynb`) or an existing `scripts/` command, and
   saves to `execution_results/`. The main notebook only reads the saved data: no GPU, no model, no dataset load;
   `api.require_saved(path, made_by)` stops it where data is missing, `api.save_preview` / `load_preview` carry items.
4. **Settings come from `configs/*.yaml`.** Show the key ones near the top as UPPER_CASE names read from `cfg`; do not
   hard-code values in cells.
5. **Place it** in `notebooks/NN_<stage>/NN_<feature>.ipynb` (stage folders: `01_looping`, `02_pruning_effects`,
   `03_training_adaptor`, `04_post_training_encoder`) and add a row to `notebooks/README.md` and section 4 here.

### Header cells (copy these)

CPU notebook (reads saved data):
```python
%load_ext autoreload
%autoreload 2
```
```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only; before adaloop.api is imported
```
```python
from adaloop import api

ROOT, cfg = api.setup_notebook("configs/mvp.yaml")   # chdir to repo root, sys.path, env, quiet logs
gate = api.load_config(ROOT / "configs/stop_gate.yaml")  # a second config if the feature has one
print("ROOT", ROOT, "| config_hash", api.config_hash(cfg), "| git", api.git_hash())
```

GPU notebook (loads the model; runs on the GPU host). The GPU choice must come **before** `adaloop.api` is imported,
because importing the model classes starts CUDA. This is the one allowed import outside `adaloop.api`:
```python
from utils.gpus import select_gpu_group          # or full_gpu_overrides / select_for_notebook, as in the execution files
select_gpu_group("configs/mvp.yaml")             # picks one of cfg["gpu_groups"] by free memory
```
```python
import socket
from adaloop import api

ROOT, cfg = api.setup_notebook("configs/mvp.yaml")
print("host", socket.gethostname(), "| GPU host:", api.is_gpu_host())
```

### Body pattern
- `### Step-N:- <Title>` markdown with 1-3 sentences on what and why; `#### <Title>` for sub-steps.
- One call per cell; leave the result as the last line (`df.head()`, `items[0]`).
- Load → prepare → one sample → inspect → batch. A tiny run (1 item / 1 batch) with checks before the real run.
- Checks: plain `assert ..., "message"` then `print(f"✓ <what>")`. `[STAGE] <name>` print before model work.
- Expensive cells behind a flag set near the top: `RUN_FULL = False`.
- Figures: a plot function from `api` (section 3, area 12), then `api.save_figure(fig, "Fxx_name")`. No plotting
  logic in cells. Outputs go under `ROOT / "execution_results" / ...`.

### The most-used calls, with signatures
| Task | Call |
|---|---|
| set up a session | `api.setup_notebook(config, overrides) -> (ROOT, cfg)`; `api.load_config(path) -> dict` |
| load the model | `api.load_model(cfg, force_reload) -> LoadedVLM` |
| build model inputs for an item | `api.item_inputs(vlm, item, cfg)`; lower level `api.prepare_inputs(vlm, question, image, prefill, system, reasoning_effort)` |
| set loop count R | `api.set_loops(vlm, R)` |
| generate | `api.generate(vlm, inputs, max_new_tokens, think_budget, stop_ids) -> GenerationResult`; batched: `api.generate_answers(vlm, inputs_list, cfg, batched)` |
| prune visual tokens | `api.compress(vlm, inputs, item, k, cfg, vision, n_keep) -> (inputs, info)` |
| load items | `api.load_gqa(cfg, split, limit, ...)`, `api.load_textvqa(...)`, `api.load_extra(cfg, name, split, limit)`, `api.load_multiimage`, `api.load_androidcontrol`, `api.load_vstar` |
| read an answer and grade it | `api.extract_answer(raw_output, hit_limit, prefilled, answer_format)`; `api.score(benchmark, prediction, answers)`; `api.grade(grader, pred, answers, choices)` |
| saved grid results | `api.load_grid(path) -> DataFrame`; `api.cell_table(grid, splits, variant)`; per-item pass features `api.load_features(path)` |
| hidden states per pass | `api.record_pass_states(vlm, batch)` (context manager); features `api.pass_features(...)` |
| cost | `api.row_flops`, `api.flops_total`, `api.cost_ref`, `api.cost_params(model)` |
| statistics | `api.paired_bootstrap_ci(a, b, n_boot, seed) -> (mean diff, lo, hi)`; `api.holm_adjust` |
| figures | `api.set_paper_style()`; `api.plot_*`; `api.save_figure(fig, name, final)`; `api.save_table` |

---

## 2. Layout and layers

```
adaloop/            the package (all logic)
  api.py            L2  the only import for notebooks and scripts (re-exports, no logic)
  orchestration/    L3  workflows: runs, grids, captures, analyses; composes core
  core/             L4  algorithms: model + hooks, tokens, eval, cost, inspect, signals, controller, train, plots
  data/             L4  dataset loaders, split builders, post-training data
  schemas/          L5  dataclasses: Item, LoadedVLM, GenerationResult, CostParams (+ runs, grounding, signals, train)
utils/              L5  stateless helpers: env/setup, gpus, hashing, images, io, paths, servers, timing
scripts/            CLI entry points (thin; call adaloop.api); scripts/pace/*.sbatch for PACE jobs
configs/            YAML settings; configs/splits/*.json frozen, hashed split manifests (34 files)
notebooks/          16 main notebooks: dataset preparation plus 4 stage folders (hypothesis + analysis); they are the tests
  NN_<stage>/execution/   runs that build the saved data (10 .py, 2 one-sample notebooks)
tests/              optional pytest for CPU logic
execution_results/  all run outputs (git-ignored)
docs/               IMPLEMENTATION.md (master), STATUS.md, decisions.md, notes/, ai_context/
```
`qafe/` (question-aware encoder, PT-2) is planned in `docs/IMPLEMENTATION.md` but **not created**.

```mermaid
graph LR
  NB[notebooks/NN_stage/*.ipynb] --> API[adaloop/api.py]
  CLI[scripts/*.py, scripts/pace/*.sbatch] --> API
  API --> ORCH[orchestration: runs, grids, captures, analyses, controller, gates, post-training]
  ORCH --> CORE[core: model + hooks, tokens, eval, cost, inspect, signals, controller, train, plots]
  ORCH --> DATA[data: gqa, textvqa, extra, cauldron, multiimage, multiturn, agentic, gate_train, post]
  CORE --> SCHEMAS[schemas]
  DATA --> SCHEMAS
  API --> UTILS[utils]
  ORCH --> OUT[(execution_results/)]
  NB -.reads.-> OUT
  EXEC[notebooks/NN_stage/execution/*] --> API
  EXEC --> OUT
```

---

## 3. Package areas

Each area is a section of `API_REFERENCE.md` (same numbers). "Start with" = the calls a new notebook usually needs.

| # | Area | Main files | Start with |
|---|---|---|---|
| 1 | Setup, config, GPUs, files | `utils/env.py`, `gpus.py`, `hashing.py`, `images.py`, `io.py`, `servers.py` | `setup_notebook`, `load_config`, `config_hash`, `git_hash`, `load_image`, `is_gpu_host` |
| 2 | Data contracts | `adaloop/schemas/` | `Item` (one question), `LoadedVLM` (model + processor), `GenerationResult`, `CostParams` |
| 3 | Model | `core/model/load.py`, `prompting.py`, `inference.py`, `budget.py`, `loops.py`, `hooks.py`, `stage_hooks.py`; `orchestration/inputs.py` | `load_model`, `item_inputs`, `set_loops`, `generate`, `generate_answers`, `record_pass_states`, `count_layer_calls` |
| 4 | Datasets and splits | `adaloop/data/gqa.py`, `textvqa.py`, `extra.py`, `extra_train.py`, `multiimage.py`, `multiturn.py`, `agentic.py`, `splits.py` | `load_gqa`, `load_textvqa`, `load_extra`, `load_extra_train`, `load_multiimage`, `load_androidcontrol`, `load_vstar`, `load_manifest` |
| 5 | Answers, scoring, statistics, judge | `core/eval/` (`extract`, `scorers`, `extra_scorers`, `regrade`, `bootstrap`, `judge`) | `extract_answer`, `score`, `grade`, `add_correct_clean`, `paired_bootstrap_ci`, `wrong_predictions` |
| 6 | Visual tokens, compression, key patches | `core/tokens/` (`prune`, selectors, `methods/`, `keypatch`); `orchestration/compress.py`, `compare.py`, `pareto.py`, `resolution.py`, `keypatch.py` | `extract_visual_tokens`, `compress`, `METHODS`, `n_keep_for`, `run_keypatch`, `keypatch_report` |
| 7 | Evaluation runs, grids, extra tasks | `orchestration/evaluate.py`, `full_run.py`, `grid.py`, `cells.py`, `features.py`, `extra_grid.py`, `multiimage.py`, `multiturn.py`, `agentic.py`, `noise_check.py`, `analysis.py`, `pool.py` | `run_evaluation`, `run_grid`, `load_grid`, `cell_table`, `noise_rate`, `load_features`, `load_pool`, `noise_report` |
| 8 | Cost and timing | `core/cost/flops.py`, `meta.py`; `orchestration/cost_timing.py`, `profile.py` | `cost_params`, `row_flops`, `flops_total`, `cost_ref`, `flops_readout`, `time_prefill`, `profile_item` |
| 9 | Loop inspection, signals, grounding | `core/inspect/`, `core/signals/`; `orchestration/loop_inspect.py`, `loop_tasks.py`, `loop_signals.py`, `loop_grounding.py`, `grounding_*.py`, `stage_b.py`; `core/model/gold_nll.py` | `load_loop_inspect`, `pass_cosines`, `readout_table`, `load_loop_signals`, `probe_table`, `stop_rule_table`, `load_grounding_tables` |
| 10 | Controller, stop gate, baselines | `core/controller/` (tree, policy, objectives, baselines, stop_gate, probe_gate, look_labels); `orchestration/controller.py`, `baselines.py`, `upfront.py`, `headline.py`, `stop_gate.py`, `gate_train.py` | `pass_features`, `load_controller_inputs`, `run_controller`, `best_fixed_rows`, `oracle_rows`, `load_upfront`, `load_stop_gate`, `run_gate_train` |
| 11 | Post-training (S8-S10) | `core/train/` (teacher, lora, distill, schedule); `orchestration/teacher_cache.py`, `lora_data.py`, `train_lora.py`, `lora_checks.py`, `post_data.py`; `data/post/` | `build_teacher_cache`, `teacher_records`, `attach_lora`, `train_lora`, `one_step_check`, `load_post_data` |
| 12 | Plots, figures, tables | `core/plots/` | `set_paper_style`, `save_figure`, `save_table`, `METHOD_COLORS`, and one `plot_*` per figure (list in `docs/FIGURES.md`) |

Owner: all modules are A (agent-built), except `core/model/hooks.py`, `orchestration/audit.py`, `pass_state.py` (B).

---

## 4. Notebooks (all 16)

Generated from the notebook files (headings, `api` calls; `RUN_*` flags as currently set for the notebooks not yet split). "GPU host" = the
notebook loads the model. The purpose of each, in one line, is in
`notebooks/README.md`.

| Folder | Notebook | What it is for | Runs on |
|---|---|---|---|
| `00_dataset_prep` | `02_verifiers` | set A from saved grid rows; gold/wrong rule-verifier checks without models or judges | CPU |
| `01_looping` | `01_load_model` | S0: load the model, loops change the output | GPU |
| | `02_data_and_scoring` | S1: GQA/TextVQA splits, items, answer extraction, scoring, evaluation runner, audit | CPU (run: `execution/02_*`) |
| | `03_thinking_off` | S2: answer prefill vs thinking budget; resolution check (`RUN_RESOLUTION`) | GPU |
| | `04_positions_and_loops` | S3/S3b: positions after pruning, loop control, pass states | CPU (runs: `execution/04_*`) |
| | `05_full_baseline` | full-token baseline (sample, batch check, shard commands), S6 cost, profiling | CPU (runs: `execution/05_*`) |
| `02_pruning_effects` | `01_pruning_methods` | S0: visual tokens, selectors, pruning | GPU |
| | `02_compression_pareto` | S4/S4b/S5: compression methods, features, comparison, Pareto sweep | GPU |
| `03_training_adaptor` | `01_kr_grid` | S7: the k × R grid: figures, noise, headroom, multi-turn | CPU (runs: `scripts/mvp.py`, `execution/01_*`) |
| | `02_loop_inspection` | one sample inside the shared block across passes (reads `scripts/loop_capture.py` output) | CPU |
| | `03_loop_signals` | stop-or-loop signals on saved grid features: patterns, PCA, probes | CPU |
| | `04_controller` | S11-S14: tree, controller, heuristic, baselines, headline, headroom gate | CPU (training: `execution/04_*`) |
| | `05_stop_gate` | stop/loop gate at k=1 and low k, LOOK labels, grounding (Step-7) | CPU |
| `04_post_training_encoder` | `01_post_training_data` | post-training candidate store: summary, samples, no eval overlap | CPU |
| | `02_teacher_cache` | S8: teacher cache (one item, live = cache, resume, summary) | CPU (runs: `execution/02_*`) |
| | `03_post_training` | S9: LoRA one step, gradients, teacher pairing, smoke train, eval probe | CPU (runs: `execution/03_*`) |

`notebooks/mvp_results.ipynb` (paper tables and figures from saved artifacts) is planned, not created.

### Per notebook: steps, flags, `api` calls

#### `notebooks/01_looping/01_load_model.ipynb`
- Runs on: **GPU host** (loads the model) · 30 cells
- Steps: Step-1: - Setup Model · Step-3: - Variable number of Loops · Compare Output Distibutions
- `api` used: `count_layer_calls`, `expected_layer_calls`, `generate`, `load_config`, `load_image`, `load_model`, `prepare_inputs`, `set_loops`

#### `notebooks/01_looping/02_data_and_scoring.ipynb`
- Runs on: CPU (reads saved data, no model) · 41 cells
- Steps: Step-1:- GQA splits · Step-2:- GQA items · Step-3:- Answer extraction and scoring · Step-4:- TextVQA: splits, items, VQA accuracy · Step-5:- Evaluation runner (R=3, full tokens): the saved rows · Step-6:- Audit of wrong predictions
- `api` used: `config_hash`, `extract_answer`, `git_hash`, `is_gpu_host`, `load_manifest`, `load_preview`, `read_results`, `require_saved`, `score_gqa`, `score_gqa_lmms`, `score_textvqa`, `setup_notebook`, `wrong_predictions`
- `execution/02_data_eval.py` (GPU host) uses: `build_gqa_splits`, `build_textvqa_splits`, `config_hash`, `git_hash`, `load_gqa`, `load_manifest`, `load_model`, `load_textvqa`, `read_results`, `run_evaluation`, `save_preview`, `setup_notebook`

#### `notebooks/01_looping/03_thinking_off.ipynb`
- Runs on: **GPU host** (loads the model) · 61 cells
- Flags: `RUN_RESOLUTION = False`, `RUN_VARIANTS = False`
- Steps: Step-1:- Load the model · Step-2:- The prompt the model sees · Step-3:- One item per benchmark under both variants · Step-4:- P against T (done-when) · Step-5:- Resolution check: a sharper image plus DivPrune against 512 px · Step-6:- Decision to log · Step-7:- Figure F02
- `api` used: `GenerationResult`, `compare_copies`, `config_hash`, `evaluate_item`, `extract_answer`, `git_hash`, `item_inputs`, `load_gqa`, `load_models`, `load_textvqa`, `n_keep_for`, `plot_resolution`, `plot_thinking_off`, `read_answer`, `read_results`, `resolution_cells`, `resolution_gain`, `resolution_memory`, `resolution_table`, `resolution_token_counts`, `run_evaluation`, `run_resolution`, `save_figure`, `save_table`, `set_paper_style`, `setup_notebook`

#### `notebooks/01_looping/04_positions_and_loops.ipynb`
- Runs on: CPU (reads saved data, no model) · 26 cells
- Steps: Steps 1-7:- One item: what the model checks found · Step-8:- Pass state on a batch · Step-9:- Decisions to log · Step-10:- Figure F03
- `api` used: `config_hash`, `git_hash`, `is_gpu_host`, `latest_saved`, `plot_pass_state`, `require_saved`, `save_figure`, `set_paper_style`, `setup_notebook`
- `execution/04_pass_state.py` (GPU host) uses: `check_pass_state`, `config_hash`, `git_hash`, `load_gqa`, `load_model`, `setup_notebook`
- `execution/04_positions_one_sample.ipynb` (GPU host) uses: `config_hash`, `count_layer_calls`, `expected_layer_calls`, `extract_visual_tokens`, `generate`, `git_hash`, `is_gpu_host`, `item_inputs`, `last_logits`, `load_gqa`, `load_models`, `prune_inputs`, `question_embeddings`, `record_pass_states`, `resize_long_side`, `set_loops`, `setup_notebook`, `text_mean_selector`

#### `notebooks/01_looping/05_full_baseline.ipynb`
- Runs on: CPU (reads saved data, no model) · 65 cells
- Steps: Step-1:- Sample run at every R, and the batch check · Step-2:- Full run, one terminal per GPU group · Step-3:- Summary per benchmark x split x R · Step-4:- Cost model (stage S6) · Step-5:- Figure F04 · Step-6:- Figure F05 · Step-7:- Profiling: where the time goes
- `api` used: `REF_R`, `config_hash`, `cost_params_from_config`, `cost_ref`, `flops_prefill`, `flops_total`, `flops_vit`, `full_run_config`, `git_hash`, `is_gpu_host`, `latest_saved`, `load_config`, `plot_accuracy_vs_r`, `plot_cost_model`, `plot_token_scan`, `profile_cells`, `profile_table`, `read_results`, `require_saved`, `save_figure`, `save_table`, `set_paper_style`, `setup_notebook`, `summarize_full`, `token_scan_table`
- `execution/05_baseline_sample.py` (GPU host) uses: `config_hash`, `estimate_full_run`, `full_run_config`, `load_gqa`, `load_models`, `load_textvqa`, `read_results`, `run_evaluation`, `setup_notebook`
- `execution/05_cost_timing.py` (GPU host) uses: `REF_R`, `config_hash`, `cost_grid`, `cost_params`, `estimate_grid_hours`, `flops_prefill`, `generate_answers`, `git_hash`, `item_inputs`, `latency_table`, `load_config`, `load_gqa`, `load_models`, `load_textvqa`, `set_loops`, `setup_notebook`, `time_grid`, `time_prefill`, `time_throughput`
- `execution/05_profile.py` (GPU host) uses: `REF_R`, `count_hooks`, `load_gqa`, `load_models`, `load_textvqa`, `profile_cells`, `profile_item`, `profile_items`, `run_token_scan`, `set_loops`, `setup_notebook`, `trace_item`

#### `notebooks/02_pruning_effects/01_pruning_methods.ipynb`
- Runs on: **GPU host** (loads the model) · 42 cells
- Steps: Step-1: - Setup Model · Step-4: - Token pruning
- `api` used: `extract_visual_tokens`, `generate`, `last_logits`, `load_config`, `load_image`, `load_model`, `prepare_inputs`, `prune_inputs`, `question_embeddings`, `random_selector`, `set_loops`, `text_mean_selector`, `uniform_selector`

#### `notebooks/02_pruning_effects/02_compression_pareto.ipynb`
- Runs on: **GPU host** (loads the model) · 66 cells
- Flags: `RUN_BATCH_CHECK = False`, `RUN_BATCH_DIAG = True`, `RUN_FULL_DEV = False`, `RUN_PARETO = True`, `RUN_SAMPLE = False`
- Steps: Step-1:- Load the model and the noun tagger · Step-2:- Two items and the uncompressed reference · Step-3:- k = 100% changes nothing · Step-4:- Each method at 25% and 50% (paste this output) · Step-5:- Controller features, one item first (stage S4b) · Step-6:- Which method? (stage S5) · Step-7:- Pareto sweep (stage S5b)
- `api` used: `METHODS`, `batchable_items`, `check_batched`, `comparison_cells`, `comparison_table`, `compress`, `config_hash`, `diagnose_batch`, `encode_vision`, `generate_answers`, `git_hash`, `is_gpu_host`, `item_inputs`, `load_features`, `load_gqa`, `load_models`, `load_textvqa`, `n_keep_for`, `pareto_cells`, `pareto_front`, `pareto_seconds_per_answer`, `pareto_status`, `pareto_table`, `pick_winner`, `plot_pareto`, `read_answer`, `run_comparison`, `run_item_cells`, `run_pareto`, `save_features`, `save_figure`, `save_table`, `score`, `set_loops`, `set_paper_style`, `setup_notebook`

#### `notebooks/03_training_adaptor/01_kr_grid.ipynb`
- Runs on: CPU (reads saved data, no model) · 43 cells
- Steps: Step-1:- The full grid · Step-2:- Figure F07 and F08: the k x R surface · Step-3:- Nondeterminism: run 0 against run 1 · Step-4:- Headroom vs single-cell best_fixed (preliminary; official gate in nb11, hull) (T2, F09) · Step-5:- Batch 1 against the grid batch · Step-6:- The sample grid · Step-7:- Several questions on one image (multi-turn) · Step-8:- One item per benchmark and one grid batch
- `api` used: `cell_table`, `check_run`, `config_hash`, `git_hash`, `grid_config`, `grid_dir`, `headroom_table`, `is_gpu_host`, `load_config`, `load_grid`, `load_turns`, `noise_rate`, `plot_accuracy_vs_r`, `plot_cell_pareto`, `plot_headroom`, `plot_kr_accuracy`, `require_saved`, `save_figure`, `save_table`, `set_paper_style`, `setup_notebook`
- `execution/01_grid_one_sample.ipynb` (GPU host) uses: `batchable_items`, `config_hash`, `git_hash`, `grid_config`, `grid_items`, `is_gpu_host`, `item_chunks`, `load_gqa`, `load_models`, `load_textvqa`, `run_item_cells`, `run_items_cells`, `setup_notebook`

#### `notebooks/03_training_adaptor/02_loop_inspection.ipynb`
- Runs on: CPU (reads saved data, no model) · 38 cells
- Steps: Step-1:- Pick the sample · Step-2:- Image, question, gold · Step-3:- The answer after each pass · Step-4:- The last-token state per pass · Step-5:- Logit lens: what the model would answer after each pass · Step-6:- Where the last token looks · Step-7:- Which image patches still change · Step-8:- The other shared layers (only with an all-layers capture)
- `api` used: `config_hash`, `git_hash`, `grid_config`, `image_grids`, `is_gpu_host`, `item_answers`, `load_config`, `load_loop_inspect`, `loop_samples`, `missing_plots`, `pass_cosines`, `pick_sample`, `plot_attention`, `plot_item_images`, `plot_layers`, `plot_pass_geometry`, `plot_pass_vectors`, `plot_patch_change`, `plot_readout`, `plot_top_tokens`, `readout_table`, `sample_images`, `save_figure`, `set_paper_style`, `setup_notebook`, `split_by_image`, `vector_table`

#### `notebooks/03_training_adaptor/03_loop_signals.ipynb`
- Runs on: CPU (reads saved data, no model) · 55 cells
- Steps: Step-1:- Load outcomes and pass states · Step-2:- Right / wrong patterns over R = 1..P · Step-3:- The features pass by pass · Step-4:- Where the states sit (embedding view) · Step-5:- Single dimensions · Step-6:- Linear probes · Step-7:- Stop when the answer repeats · Step-8:- Inside the shared block: the saved captures · Step-9:- Per pass, one line per task · Step-10:- The 32-item summary set by benchmark
- `api` used: `PATTERNS`, `answers_table`, `config_hash`, `difference_summary`, `git_hash`, `grid_config`, `is_gpu_host`, `load_config`, `load_loop_inspect`, `load_loop_signals`, `loop_pattern_labels`, `loop_samples`, `loop_task_table`, `pass_feature_table`, `pattern_table`, `pca_points`, `plot_changing_dims`, `plot_inspect_summary`, `plot_pass_distributions`, `plot_pass_embedding`, `plot_right_wrong_diff`, `plot_state_values`, `plot_task_signals`, `probe_table`, `right_wrong_difference`, `save_figure`, `setup_notebook`, `state_dim_change`, `stop_rule_table`, `summary_table`, `trajectory_items`, `umap_points`

#### `notebooks/03_training_adaptor/04_controller.ipynb`
- Runs on: CPU (reads saved data, no model) · 60 cells
- Steps: Step-1:- The trajectory tree (S11) · Step-2:- The controller and the heuristic (S12) · Step-3:- Baselines (S13) · Step-4:- Headline (S14) · Step-5:- Figure F10
- `api` used: `SYNTHETIC_PARAMS`, `build_tree`, `chosen_arch`, `config_hash`, `controller_dir`, `controller_settings`, `cost_params_from_config`, `git_hash`, `grid_config`, `grid_dir`, `is_gpu_host`, `load_config`, `load_controller_inputs`, `load_item_images`, `plot_iso_cost`, `report_split`, `require_saved`, `save_figure`, `set_paper_style`, `setup_notebook`, `split_label`, `top_features`
- `execution/04_controller_run.py` (CPU) uses: `SYNTHETIC_PARAMS`, `best_fixed_cell_rows`, `best_fixed_rows`, `build_tree`, `chosen_arch`, `collapse_table`, `controller_dir`, `controller_settings`, `cost_params_from_config`, `early_exit_rows`, `greedy_exits`, `headroom_by_lambda`, `headroom_gate`, `load_config`, `load_controller_inputs`, `load_item_images`, `load_pool`, `load_pool_upfront`, `load_upfront`, `main_only_rows`, `no_h_rows`, `oracle_rows`, `policy_rows`, `random_rows`, `run_headline`, `run_policies`, `run_tree`, `save_baseline_rows`, `setup_notebook`, `tokens_only_rows`, `train_policy`, `tree_data`, `upfront_15way_rows`, `upfront_dir`, `write_synthetic_grid`

#### `notebooks/03_training_adaptor/05_stop_gate.ipynb`
- Runs on: CPU (reads saved data, no model) · 52 cells
- Steps: Step-1:- Items and image-level splits · Step-2:- Which architecture val picks · Step-3:- Gate minus each rule at the same mean cost · Step-4:- The lambda sweep and the action mix · Step-5:- Low k (k = 0.5 and 0.25) · Step-6:- What would fix an item at low k: loops or tokens · Step-7:- Grounding (H3): attention in the gold box as a stop signal
- `api` used: `load_config`, `load_grounding_tables`, `load_stop_gate`, `plot_stop_gate`, `setup_notebook`

#### `notebooks/04_post_training_encoder/01_post_training_data.ipynb`
- Runs on: CPU (reads saved data, no model) · 24 cells
- Steps: Step-1:- What the build did · Step-2:- The store · Step-3:- Samples · Step-4:- Counts · Step-5:- No eval overlap · Step-6:- Train and val share no image
- `api` used: `is_gpu_host`, `load_config`, `load_post_data`, `near_eval`, `phash`, `post_data_dir`, `post_data_eval_hashes`, `setup_notebook`

#### `notebooks/04_post_training_encoder/02_teacher_cache.ipynb`
- Runs on: CPU (reads saved data, no model) · 26 cells
- Steps: Step-2:- One item at R = 1..5 (paste this output) · Step-3:- 20 items per benchmark, then cache = live · Step-4:- Resume · Step-5:- Teacher quality, speed and size · Step-6:- Full run
- `api` used: `config_hash`, `git_hash`, `is_gpu_host`, `read_index`, `require_saved`, `setup_notebook`, `teacher_dir`, `teacher_records`, `teacher_summary`, `teacher_total_records`
- `execution/02_teacher_sample.py` (GPU host) uses: `build_teacher_cache`, `check_teacher_live`, `load_models`, `setup_notebook`, `teacher_items`, `teacher_records`

#### `notebooks/04_post_training_encoder/03_post_training.ipynb`
- Runs on: CPU (reads saved data, no model) · 35 cells
- Steps: Step-1:- Teacher lookup · Step-2:- The adapter: one optimizer step and the target modules · Step-3:- Gradients at R = 1, 3, 5 · Step-4:- Loop count of the student · Step-5:- Loss at k = 1 · Step-6:- Smoke training · Step-7:- Eval probe
- `api` used: `config_hash`, `git_hash`, `is_gpu_host`, `pairing_table`, `require_saved`, `setup_notebook`, `teacher_depth`
- `execution/03_lora_checks.py` (GPU host) uses: `attach_lora`, `expected_layer_calls`, `expected_target_count`, `git_hash`, `load_models`, `load_targets`, `lora_grad_norms`, `lora_parameters`, `lora_target_names`, `one_step_check`, `probe_loss`, `remove_lora`, `schedule_table`, `setup_notebook`, `student_layer_calls`, `teacher_items`, `variant_config`
- `execution/03_lora_eval_probe.py` (GPU host) uses: `load_gqa`, `load_lora`, `load_models`, `load_textvqa`, `lora_eval_probe`, `lora_run_dir`, `remove_lora`, `require_saved`, `setup_notebook`, `variant_config`
- `execution/03_lora_smoke.py` (GPU host) uses: `attach_lora`, `load_models`, `load_targets`, `lora_run_dir`, `lora_run_estimate`, `probe_loss`, `remove_lora`, `setup_notebook`, `teacher_items`, `train_lora`, `variant_config`

---

## 5. Scripts and CLI

Run from the repo root on the GPU host unless marked CPU. Each script's header has its exact commands.

### `scripts/mvp.py <command>` (thin CLI over `adaloop.api`)
| Command | What it does |
|---|---|
| `smoke` | load the model and answer one item |
| `splits` | build the GQA/TextVQA split manifests |
| `eval` | evaluation run (`run_evaluation`) |
| `full --shard i/n` | full-token baseline, one shard |
| `grid --shard i/n`, `grid-check`, `grid-merge` | the k × R grid (S7): run, check, merge shards |
| `pareto` | compression Pareto sweep (S5b) |
| `upfront [--limit n]` | upfront (before pass 1) controller features |
| `probe-splits`, `probe`, `probe-report` | headroom probe on extra datasets |
| `extra-splits`, `extra-grid`, `cross-gpu-check` | extra controller datasets: splits, grid, GPU-type check |
| `multiturn`, `multiturn-report` | multi-turn GQA |
| `multiimage` | multi-image probe (MuirBench; Cauldron with `--config`) |
| `agentic --task androidcontrol\|vstar` | agentic tasks (AndroidControl steps, V* zoom loop) |
| `loop-inspect` | loop inspection capture |
| `judge --dir`, `judge-validate` | LLM judge for open-ended rows |
| `regrade --dir` | re-grade saved rows with the current graders |
| `teacher --shard i/n`, `train --variant A\|B [--smoke]` | S8 teacher cache, S9 LoRA training |

### Other scripts
| Script | What it does | GPU? |
|---|---|---|
| `scripts/loop_capture.py` | save per-pass tensors for loop inspection; `--grounding` for gold-box items | GPU |
| `scripts/validation1.py` | validation track: H1 noise re-run, H4 key patches (`configs/validation1.yaml`) | GPU |
| `scripts/gate_train.py` | t1 gate training data (`configs/gate_train.yaml`) | GPU |
| `scripts/stage_b_capture.py` | Stage B capture: labels, features, internals, gold NLL of R = 1..5 → `execution_results/stage_b/` (`configs/stage_b.yaml`, `docs/notes/stage_b.md`) | GPU |
| `scripts/check_padding.py` | one left-padded batch of 8 vs batch 1 through the grid path | GPU |
| `scripts/stop_gate.py` | stop/loop gate on saved grids → `execution_results/mvp/stop_gate/` | CPU |
| `scripts/hypothesis_checks.py` | H2, H5, H6 on saved rows | CPU |
| `scripts/grounding_analysis.py` | H3 grounding tables → `execution_results/mvp/validation1_analysis/` | CPU |
| `scripts/build_post_data.py` | post-training candidate store (data only) | CPU |
| `scripts/check_run.py` | check a grid folder, write `manifest.sha256` | CPU |
| `scripts/nb_report.py` | print checks, errors and last outputs of an executed notebook | CPU |
| `scripts/sync_server.sh <inara\|pace> [rev]` | send the committed repo to a server | Mac |
| `scripts/pull_results.sh` | pull run folders into `execution_results/mvp/` | Mac |
| `scripts/sync_inara.sh` | send committed `main` to the Inara clone | Mac |
| `scripts/setup_env.sh` | create the env on a Linux GPU server (under `$HOME/scratch`) | server |

### PACE jobs (`scripts/pace/`, submit only on Vedaang's yes)
`gpu_request.sh` (`status`, `plan <profile>`, `submit <profile>`), `loop_capture.sbatch`, `v1a_noise.sbatch` (H1),
`v1b_grounding.sbatch` (H3), `v1c_keypatch.sbatch` (H4), `c1_cauldron.sbatch`, `n1_grid_noise.sbatch`,
`t1a_gate_data.sbatch`, `t1b_gate_calls.sbatch`. Logs: `~/scratch/projects/cerebrus_extra/execution_results/logs/`.

---

## 6. Configs (`configs/`)

| File | Used by |
|---|---|
| `mvp.yaml` | everything: model, GPUs, prompts merge, compressor, grid; its hash (`config_hash`) names result files |
| `prompts.yaml`, `prompts_agentic_*.yaml` | prompt text (part of the config hash) |
| `full_baseline.yaml` | full-token baseline |
| `extra_datasets.yaml` | extra controller datasets (sources, manifests) |
| `probe.yaml` | headroom probe |
| `multiimage.yaml`, `multiimage_cauldron.yaml`, `multiturn.yaml` | multi-image, Cauldron, multi-turn |
| `agentic_androidcontrol.yaml`, `agentic_vstar.yaml` | agentic tasks |
| `loop_inspect.yaml`, `loop_grounding.yaml`, `loop_signals.yaml` | loop inspection, grounding capture, signals |
| `controller.yaml` | S11 tree, S12 controller |
| `stop_gate.yaml`, `gate_train.yaml` | stop gate analysis, t1 gate data |
| `stage_b.yaml` | Stage B capture |
| `sets.yaml` | set A prefixes, saved-grid search roots and output path for `00_dataset_prep/02_verifiers` |
| `hypothesis_checks.yaml`, `grounding_analysis.yaml`, `validation1.yaml` | H2/H5/H6, H3, validation track |
| `judge.yaml` | LLM judge |
| `train_lora.yaml`, `post_training_data.yaml` | post-training |
| `splits/*.json` | frozen split manifests (34), read with `api.load_manifest` (checks the stored hash) |

---

## 7. Outputs (`execution_results/`, git-ignored)

| Folder | Holds | Read with |
|---|---|---|
| `mvp/grid_b8_padded/` | main k × R grid, GQA + TextVQA (1,280 items × 15 cells, hash `9a2efe447ebd`): `grid.parquet`, `features/` | `api.load_grid`, `api.load_features` |
| `mvp/extra_b8_padded/<set>/` | extra sets (13+) grid folders, same layout | `api.load_pool`, `api.load_grid` |
| `mvp/multiimage_b1/`, `multiturn_sample_b8_padded/` | MuirBench probe; multi-turn sample | `api.multiimage_table`, `api.multiturn_report` |
| `mvp/agentic_androidcontrol/`, `agentic_vstar/` | agentic rows and tables | `api.agentic_table` |
| `mvp/loop_inspect/` | loop-inspection captures (`summary.pt`, `items/`) | `api.load_loop_inspect` |
| `mvp/controller/` | controller and capacity results | `api.load_controller_inputs` and notebook 04 |
| `mvp/stop_gate/` | stop-gate tables | `api.load_stop_gate` |
| `stage_b/<task>/` (`stage_b_sample/`) | Stage B capture, one `.pt` per item | `api.load_stage_b_item` |
| `mvp/validation1_analysis/` | H3 grounding CSVs | `api.load_grounding_tables` |
| `mvp/nb07/`, `mvp/eval/`, `mvp/judge_validate/` | Pareto sweep; sanity evals; judge validation | notebooks 02_compression_pareto, 02_data_and_scoring |
| `mvp/probe_*.csv` | headroom probe summaries | pandas |
| `pace_pull/cerebrus_extra/` | results pulled from PACE (`mvp/validation1/h1_noise`, `h3_grounding`, `h3_tasks`, `h4_keypatch`; `logs/`) | as above |
| `figures/`, `tables/` | drafts written by `api.save_figure` / `api.save_table` (finals go to `paper/`) | — |
| `notebook_runs/` | backed-up executed notebooks | `scripts/nb_report.py` |

Test rows are sealed: `api.load_grid` refuses a table that holds test rows.

---

## 8. Notes and results (where to read what was found)

| Topic | File |
|---|---|
| current state of every stage | `docs/STATUS.md` |
| all controller results, papers, stop-signal plan | `docs/notes/gate_signal_review.md` |
| controller plan, phases, status | `docs/notes/controller_roadmap.md` |
| H2/H5/H6 | `docs/notes/hypothesis_checks.md` |
| stop gate | `docs/notes/stop_gate.md` |
| Stage B capture | `docs/notes/stage_b.md` |
| grounding (H3) | `docs/notes/grounding.md` |
| datasets and graders | `docs/notes/task_catalog.md`, `grader_spotcheck.md`, `evaluation.md` |
| model internals (Inkling2Loop) | `docs/notes/modeling_code.md` |
| decisions with reasons | `docs/decisions.md` |
| what agents tried before | `docs/ai_context/AGENT_EXECUTION_LOG.md` (not created yet; history is in `docs/decisions.md` and git log) |

---

## 9. Rules that matter when adding code or notebooks

- Notebooks import only `adaloop.api` (plus `utils.gpus` in the first cell of a GPU notebook).
- New public function: write it in the right area (section 3), add it to `adaloop/api.py`, then regenerate
  `API_REFERENCE.md` and update section 4 if a notebook uses it.
- Config values live in `configs/`; outputs in `execution_results/`; never next to a notebook.
- Prints, not logging; `raise ValueError(f"...")` with a clear message; one-line docstring and type hints on public
  functions (`AGENTS.md`).
- GPU work is a script that saves data; a notebook reads it. Slurm jobs only on Vedaang's yes.
- Reported numbers use one batch regime (batch size changes about 6% of ScreenSpot grades; `docs/decisions.md`).
