# Codebase map

> Status (rewritten Nov 29, 2026): current orientation guide | Check code and `notebooks/README.md` for live paths. The API usage inventory and several saved-output examples below are snapshots and may lag the repository.

What exists in this repo, where it lives, and how to use it. Use this as orientation, then verify paths and public names in the current repository before relying on details. The map was last checked against code at commit `45ca42c` (Nov 28, 2026); its API-use references and some output paths are known to be stale.

**Two files:**
- this file: layout, how to build a notebook, package areas, every notebook, scripts, configs, outputs.
- `docs/reference/API_REFERENCE.md`: API signature snapshot from Nov 28, 2026. It may not include later exports or current notebook usage; verify names in `adaloop/api.py` and definitions before writing code.

Contents: 1 how to build a notebook · 2 layout and layers · 3 package areas · 4 notebooks · 5 scripts and CLI ·
6 configs · 7 outputs · 8 notes and results · 9 rules.

---

## 1. How to build a new notebook (instructions for an agent)

1. **Find the functions.** Search `API_REFERENCE.md` by area (section 3 below says which area does what). Use only
   `api.<name>`. If a step needs logic that does not exist, it goes into the package (and `adaloop/api.py`), not into
   the notebook. Never import `adaloop.core...` or `adaloop.orchestration...` directly.
2. **Find a model notebook.** Section 4 lists every notebook with its steps and `api` calls. Copy the closest one's
   structure. Style reference: `notebooks/03_training_adaptor/01_stop_or_loop.ipynb` (CPU) and
   `notebooks/02_pruning_effects/execution/01_grid_one_sample.ipynb` (GPU one-sample).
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
notebooks/          13 main notebooks: dataset preparation plus 4 stage folders (hypothesis + analysis); they are the tests
  NN_<stage>/execution/   runs that build the saved data (6 .py, 1 one-sample notebook)
tests/              optional pytest for CPU logic
execution_results/  all run outputs (git-ignored)
docs/               IMPLEMENTATION.md (master), STATUS.md, decisions.md, 00_vision/ through 04_post_training_encoder/, operations/, prompts/, ai_context/
```
`qafe/` (question-aware encoder, PT-2) is planned in `docs/IMPLEMENTATION.md` but **not created**.

```mermaid
graph LR
  NB[notebooks/NN_stage/*.ipynb] --> API[adaloop/api.py]
  CLI[scripts/*.py, scripts/pace/*.sbatch] --> API
  API --> ORCH[orchestration: runs, grids, captures, analyses, result-path lookup, controller, gates, post-training]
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
| 7 | Evaluation runs, grids, extra tasks, dataset sets | `orchestration/evaluate.py`, `full_run.py`, `grid.py`, `cells.py`, `features.py`, `extra_grid.py`, `sets.py`, `set_loops.py`, `multiimage.py`, `multiturn.py`, `agentic.py`, `noise_check.py`, `analysis.py`, `pool.py`; `analysis/b_grid.py`, `analysis/loops_by_task.py`, `analysis/loop_cost.py` | `run_evaluation`, `run_grid`, `load_grid`, `load_b_grid`, `set_ids`, `set_items`, `set_rows`, `save_set`, `read_set`, `run_set_loops`, `loop_score_table`, `save_set_loop_rows`, `task_accuracy_by_r`, `loop_transition_table`, `loop_examples`, `cell_table`, `noise_rate`, `load_features`, `load_pool`, `noise_report` |
| 8 | Cost and timing | `core/cost/flops.py`, `meta.py`; `orchestration/cost_timing.py`, `profile.py` | `cost_params`, `row_flops`, `flops_total`, `cost_ref`, `flops_readout`, `time_prefill`, `profile_item` |
| 9 | Loop inspection, signals, grounding | `core/inspect/`, `core/signals/`; `orchestration/loop_inspect.py`, `loop_tasks.py`, `loop_signals.py`, `loop_grounding.py`, `grounding_*.py`, `stage_b.py`; `core/model/gold_nll.py` | `load_loop_inspect`, `pass_cosines`, `readout_table`, `load_loop_signals`, `probe_table`, `stop_rule_table`, `load_grounding_tables` |
| 10 | Controller, stop gate, baselines | `core/controller/` (tree, policy, objectives, baselines, stop_gate, probe_gate, look_labels); `orchestration/controller.py`, `baselines.py`, `upfront.py`, `headline.py`, `stop_gate.py`, `gate_train.py` | `pass_features`, `load_controller_inputs`, `run_controller`, `best_fixed_rows`, `oracle_rows`, `load_upfront`, `load_stop_gate`, `run_gate_train` |
| 11 | Post-training (S8-S10) | `core/train/` (teacher, lora, distill, schedule); `orchestration/teacher_cache.py`, `lora_data.py`, `train_lora.py`, `lora_checks.py`, `post_data.py`; `data/post/` | `build_teacher_cache`, `teacher_records`, `attach_lora`, `train_lora`, `one_step_check`, `load_post_data` |
| 12 | Plots, figures, tables | `core/plots/` | `set_paper_style`, `save_figure`, `save_table`, `METHOD_COLORS`, and one `plot_*` per figure (list in `docs/FIGURES.md`) |

Owner: all modules are A (agent-built), except `core/model/hooks.py`, `orchestration/audit.py`, `pass_state.py` (B).

---

## 4. Notebooks

Generated from the notebook files (headings, `api` calls; `RUN_*` flags as currently set for the notebooks not yet split). "GPU host" = the
notebook loads the model. The purpose of each, in one line, is in
`notebooks/README.md`.

| Folder | Notebook | What it is for | Runs on |
|---|---|---|---|
| `00_dataset_prep` | `01_set_a`, `02_set_b`, `03_set_c`, `04_verifiers`, `05_datasets` | see `notebooks/README.md` | CPU dataset preparation and analysis |
| `01_looping` | `01_load_model`, `02_thinking`, `03_loop_set_a`, `04_loop_results`, `05_loop_signals`, `execution/01_grid_run`, `execution/02_loop_captures`, `execution/03_cost_timing`, `execution/04_thinking_run` | see `notebooks/README.md` | live Set-A run behind `RUN_LIVE` (approved `AGENTS.md` exception); Set-B model runs in `execution/` |
| `02_pruning_effects` | `01_pruning_one_example`, `02_best_method`, `03_pruning_with_loops`, `04_pruning_results`, `execution/01_grid_one_sample`, `execution/02_resolution_check`, `execution/03_compression_comparison`, `execution/04_pareto_sweep`, `execution/05_multiturn` | see `notebooks/README.md` | CPU analysis; model runs in `execution/` |
| `03_training_adaptor` | `01_stop_or_loop`, `02_stop_loop_look`, `03_low_k_and_grounding`, `execution/01_stop_gate_run`, `execution/02_controller_run`, `execution/03_grounding_run` | see `notebooks/README.md` | CPU analysis; model runs in `execution/` |
| `04_post_training_encoder` | `01_post_training_data`, `02_teacher_cache`, `03_post_training`, `execution/01_data_build`, `execution/02_teacher_cache_run`, `execution/03_lora_checks`, `execution/04_lora_smoke`, `execution/05_lora_eval_probe` | see `notebooks/README.md` | CPU analysis; model runs in `execution/` |

`notebooks/mvp_results.ipynb` reads saved artifacts and builds paper tables and figures; GPU execution remains in stage execution notebooks.

### Nov 30 training-free additions

The training-free experiment additions are implemented in these modules. Run notebooks are listed in
`notebooks/README.md`; GPU outputs remain under `execution_results/`.

| Area | Modules / entry points | Main outputs |
|---|---|---|
| Dataset growth and taxonomy | `adaloop/data/extra.py`, `extra_train.py`, `splits.py`, `capabilities.py`; `adaloop/orchestration/sets.py` | Grown split manifests, capability table, Set B128 |
| Runs | `adaloop/orchestration/grid.py`, `compare.py`, `latency_pass.py`; `scripts/run_queue.py` | loop-depth, k=0.75, batch-1 latency, evidence and QAFE rows; resumable queue status |
| Paper analysis | `adaloop/analysis/paper_rows.py`, `loop_depth.py`, `compression.py`, `kr_grid.py`, `retention.py`, `stats.py` | Combined rows, statistics, tables |
| Evidence selection | `adaloop/orchestration/evidence.py`, `adaloop/analysis/evidence.py`, `adaloop/core/tokens/evidence_select.py` | Evidence-condition rows and analysis |
| Controller analysis | `adaloop/analysis/controller.py`, `adaloop/orchestration/headroom_gate.py` | Policy, signal, and headroom tables; configured grid lookup |
| QAFE D1 | `qafe/core/`, `qafe/orchestration/d1.py`, `qafe/analysis/d1_tables.py`, `qafe/plots.py`, `qafe/api.py` | Frozen-model global-thumbnail/local-crop rows and tables |

`qafe/` is a separate package. Its notebook API is `from qafe import api as qapi`; host model and dataset functions are
accessed through `adaloop.api`. `configs/capabilities.yaml`, `configs/exp_*.yaml`, `configs/paper_analysis.yaml`,
`configs/qafe_d1.yaml`, and `configs/queue_*.yaml` define these runs. Controller analysis uses saved data only; the
`headroom_gate` path fix resolves the configured result through `result_path`.

### Per notebook: steps, flags, `api` calls

Per-notebook questions and `api` functions: `notebooks/README.md`.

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
| `scripts/stage_b_capture.py` | Stage B capture: labels, features, internals, gold NLL of R = 1..5 → `execution_results/stage_b/` (`configs/stage_b.yaml`, `docs/03_training_adaptor/stage_b.md`) | GPU |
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
| `set_loops.yaml` | Set-A loop counts, full-image keep fraction, and JSONL output path for `03_loop_set_a` |
| `controller.yaml` | S11 tree, S12 controller |
| `stop_gate.yaml`, `gate_train.yaml` | stop gate analysis, t1 gate data |
| `stage_b.yaml` | Stage B capture |
| `sets.yaml` | set A/B sizes and output paths, manifest selection, and proposed set-C training counts |
| `hypothesis_checks.yaml`, `grounding_analysis.yaml`, `validation1.yaml` | H2/H5/H6, H3, validation track |
| `judge.yaml` | LLM judge |
| `train_lora.yaml`, `post_training_data.yaml` | post-training |
| `splits/*.json` | frozen split manifests (34), read with `api.load_manifest` (checks the stored hash) |

---

## 7. Outputs (`execution_results/`, git-ignored)

| Folder | Holds | Read with |
|---|---|---|
| `mvp/grid_b8_padded/` | main k × R grid, GQA + TextVQA (1,280 items × 15 cells, hash `9a2efe447ebd`): `grid.parquet`, `features/` | `api.load_grid`, `api.load_features` |
| `configs/results.yaml` | newest-first read-only candidates for saved run folders; `api.result_path(name, root, subfolder)` resolves them | grid / pool / notebook analysis loaders |
| `mvp/extra_b8_padded/<set>/` | extra sets (13+) grid folders, same layout; `chartqa/grid_regraded.parquet` remains in the old fallback only | `api.load_pool`, `api.load_grid` |
| `mvp/multiimage_b1/`, `multiturn_sample_b8_padded/` | MuirBench probe; multi-turn sample | `api.multiimage_table`, `api.multiturn_report` |
| `mvp/agentic_androidcontrol/`, `agentic_vstar/` | agentic rows and tables | `api.agentic_table` |
| `mvp/loop_inspect/` | loop-inspection captures (`summary.pt`, `items/`) | `api.load_loop_inspect` |
| `mvp/controller/` | controller and capacity results | `api.load_controller_inputs` and notebook 04 |
| `mvp/stop_gate/` | stop-gate tables | `api.load_stop_gate` |
| `stage_b/<task>/` (`stage_b_sample/`) | Stage B capture, one `.pt` per item | `api.load_stage_b_item` |
| `mvp/validation1_analysis/` | H3 grounding CSVs | `api.load_grounding_tables` |
| `mvp/nb07/`, `mvp/eval/`, `mvp/judge_validate/` | Pareto sweep; sanity evals; judge validation | notebook 02_best_method; archived S1 workflow |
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
| all controller results, papers, stop-signal plan | `docs/03_training_adaptor/gate_signal_review.md` |
| controller plan, phases, status | `docs/03_training_adaptor/controller_roadmap.md` |
| H2/H5/H6 | `docs/03_training_adaptor/hypothesis_checks.md` |
| stop gate | `docs/03_training_adaptor/stop_gate.md` |
| Stage B capture | `docs/03_training_adaptor/stage_b.md` |
| grounding (H3) | `docs/03_training_adaptor/grounding.md` |
| datasets and graders | `docs/00_datasets/task_catalog.md`, `docs/00_datasets/grader_spotcheck.md`, `docs/00_datasets/evaluation.md` |
| model internals (Inkling2Loop) | `docs/01_looping/modeling_code.md` |
| decisions with reasons | `docs/decisions.md` |
| prior decisions and implementation history | `docs/decisions.md` and git history |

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
