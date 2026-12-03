# notebooks

## Start here
`paper_results.ipynb` rebuilds every table, figure and number of the paper (including the learned exit gate) from the saved per-item rows shipped in `execution_results/`. CPU only, about 5 minutes, no model and no data download.

```
pip install -r requirements-cpu.txt
PYTHONPATH=. jupyter lab notebooks/paper_results.ipynb      # from the repo root
```

It checks its own numbers with `assert` lines (for example full image R1..R5 = 54.0, 58.2, 62.3, 61.5, 62.1) and writes the tables to `execution_results/tables/final_dec02/`. The same tables come from `PYTHONPATH=. python scripts/paper_tables.py`.

## How the folders work
- A main notebook holds the question and reads saved results. It never runs the model.
- A notebook in an `execution/` folder runs the model or builds data. It needs a GPU host (we used Inara, A40 GPUs) unless marked CPU. Its output goes to `execution_results/`.
- Notebooks marked **saved runs** read files that the GPU host wrote (`configs/results.yaml` gives the paths). Most of those files are too large for git and are not shipped; the repo (and the course ZIP) ships the per-item rows, the final tables, a few Nov 30 / Dec 2 result tables and the exit-gate rows.
- Main notebooks import `adaloop.api`; it loads the model code, so it needs the full environment (`environment.yml`). `paper_results.ipynb` imports only `adaloop.analysis.setb_tables`, so it runs without torch.

## The research sequence
Section numbers are in `docs/RESULTS.md`.

| Step | Notebook | What it shows | Runs on | RESULTS |
|---|---|---|---|---|
| 0 | `00_dataset_prep/01_set_a`, `02_set_b` | Build the 2-item (Set A) and 32-item (Set B) dev samples per dataset | CPU + dataset cache | §1 |
| 0 | `00_dataset_prep/03_set_c`, `04_verifiers`, `05_datasets` | Training-set plan, answer graders, inventory of datasets and what ran on each | CPU | §1 |
| 1 | `01_looping/01_load_model`, `02_thinking`, `03_loop_set_a` | The model loads; loop count R changes the forward pass; thinking vs no thinking; quick live Set-A run | GPU | §3 |
| 1 | `01_looping/04_loop_results`, `06_loop_inspection` | Accuracy, cost and latency by task as R grows; what changes between passes | CPU, saved runs | §3 |
| 1 | `01_looping/05_loop_signals` | Which per-pass signals tell that another loop helps | CPU, saved runs | §3, §8 |
| 2 | `02_pruning_effects/01_pruning_one_example` | One image through each token selector | GPU | §4 |
| 2 | `02_pruning_effects/02_best_method`, `04_pruning_results` | Which compression method wins; noise, headroom, multi-turn | CPU, saved runs | §4 |
| 3 | `02_pruning_effects/03_pruning_with_loops` | Joint keep fraction k x loops R: do loops win back pruned accuracy | CPU, saved runs | §5 |
| 4 | `04_post_training_encoder/04_evidence_patches` | Does question-relevant patch selection help | CPU, saved runs | §6 |
| 4 | `04_post_training_encoder/05_qafe_d1` | QAFE (question-aware feature encoder): matched-token results and ablations | CPU, saved runs | §7, §7b |
| 5 | `03_training_adaptor/01_stop_or_loop`, `03_low_k_and_grounding` | Stop gate vs fixed R at equal compute; low k; gold-box attention | CPU, saved runs | §8 |
| 5 | `03_training_adaptor/02_stop_loop_look` | EXIT / LOOP / LOOK controller vs baselines | CPU, saved runs | §8, §8b |
| 6 | `03_training_adaptor/05_compute_router` | Choose R before running, from the question | CPU, saved runs | §8e |
| 7 | `03_training_adaptor/04_depth_sft` | Variable-depth SFT pilot and v2 | CPU, saved runs | §8c, §8d |
| 8 | `03_training_adaptor/06_halting_gate` | Learned early-exit gate at layer 17 | CPU, saved runs | §8f |
| 9 | `mvp_results` | Early master tables and figures (Nov 29); `paper_results` supersedes its headline numbers | CPU, saved runs | §0 |
| 4 | `04_post_training_encoder/01_post_training_data`, `02_teacher_cache`, `03_post_training` | Post-training data, teacher cache, LoRA smoke checks (Nov 27-29, not headline) | CPU, saved runs | §11 |

### GPU execution notebooks (`execution/`)
Run on the GPU host only. Run the one-item sample first, then the full run.

| Folder | Notebooks | Makes |
|---|---|---|
| `01_looping/execution` | `01_grid_run`, `02_loop_captures`, `03_cost_timing`, `04_thinking_run`, `05_loop_depth_run` | Full-image grids, loop captures, batch-1 timing, thinking rows, loop-depth rows |
| `02_pruning_effects/execution` | `01_grid_one_sample` to `08_latency_run` (pareto sweep, set compare, k x R and compress run, latency) | Pruning and compression rows, latency rows |
| `03_training_adaptor/execution` | `01_stop_gate_run`, `02_controller_run`, `03_grounding_run` | Gate, controller and grounding tables (CPU on saved grids) |
| `04_post_training_encoder/execution` | `01_data_build` (no GPU) to `07_qafe_d1_run` | Post-training data, teacher cache, LoRA checks, evidence and QAFE rows |

The final per-item file `execution_results/paper_rows/paper_rows_dec02.parquet` was built from these runs with `adaloop.analysis.paper_rows.load_paper_rows(configs/paper_analysis.yaml)`.

## Claim map
Config for the first seven rows is `configs/paper_analysis.yaml` (`headline:`). Tables are in `execution_results/tables/final_dec02/`.

| Headline claim | RESULTS | Notebook | Artifact |
|---|---|---|---|
| Loops help: full image R3 is 8.3 points above R1; no gain after R3 | §0, §3 | `paper_results` Steps 4-5 | `macro_setB_cells.csv`, `paired_differences.csv` |
| Low resolution beats DivPrune at k = .25 and .5, ties at .75 | §0, §4 | `paper_results` Step 5 | `paired_differences.csv` |
| Question-scored selection does not beat random | §0, §4, §6 | `paper_results` Step 5; `04_evidence_patches` | `paired_differences.csv` |
| Preregistration is not met under any reading | §0, §2 | `paper_results` Step 6 | `prereg_verdict.csv` |
| R3/R4/R5 differences are inside run-to-run spread | §0 | `paper_results` Step 7 | `rerun_spread.csv` |
| Latency follows R, not k | §0 | `paper_results` Step 8 | `latency_b1.csv` |
| Loop gains differ by capability | §0 | `paper_results` Step 9 | `capability_gains.csv` |
| Joint k x R: loops partly recover compressed accuracy | §5 | `03_pruning_with_loops` | `macro_setB_cells.csv` |
| QAFE vs matched-token baselines | §7, §7b | `05_qafe_d1` | `execution_results/inara_pull/nov30/tables/` (CSV + meta.json) |
| Adaptive stopping at matched compute | §8, §8b | `01_stop_or_loop`, `02_stop_loop_look` | `execution_results/inara_pull/dec02/stop_gate/*.csv` |
| Depth SFT pilot and v2 | §8c, §8d | `04_depth_sft` | `inara_pull/dec02/depth_sft/tables/*.csv`, `depth_sft_v2/` |
| Upfront compute router | §8e | `05_compute_router` | `inara_pull/dec02/router/{compare,lambda_table,transfer}.csv`, `arch.json` |
| Layer-17 exit gate (in progress) | §8f | `06_halting_gate` | `execution_results/` (GPU host) |
