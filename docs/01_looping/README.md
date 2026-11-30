# Phase 01: Looping
This phase asks how full-image answers, internal pass states, and compute change as the model loops.
Notebooks: `notebooks/01_looping/` · DEC3 stages: S0–S3b, S6–S7 · IMPLEMENTATION steps: 1–3, 4

## 1. Why this phase
The project vision in `docs/STATUS.md` gives the model a choice to exit, loop again, or look again. This phase establishes the model-loading and loop-control facts, then measures full-image loop effects and costs. Pruning and controller work rely on this fixed-image baseline and its pass features.

## 2. How it is built
| Step | Notebook | Code (`adaloop.api` names / module) | Config | Output (`execution_results/...`) |
|---|---|---|---|---|
| Load model; verify R changes loop execution | `notebooks/01_looping/01_load_model.ipynb` | `load_model`, `set_loops`, `count_layer_calls`, `generate` | `configs/mvp.yaml` | Notebook check |
| Check thinking on one example / inspect saved rows | `notebooks/01_looping/02_thinking.ipynb` | `load_models`, `load_gqa`, `load_textvqa`, `read_results` | `configs/mvp.yaml` | `execution_results/01_looping/` |
| Run live Set-A loop sample | `notebooks/01_looping/03_loop_set_a.ipynb` | `run_set_loops`, `capture_item`, `save_set_loop_rows` | `configs/sets.yaml`, `configs/mvp.yaml` | `execution_results/01_looping/set_a_loops.jsonl` |
| Analyze saved loop grid, transitions, FLOPs, latency | `notebooks/01_looping/04_loop_results.ipynb` | `load_b_grid`, `task_accuracy_by_r`, `loop_transition_table`, `summarize_loop_flops`, `load_loop_latency` | `configs/mvp.yaml` | `execution_results/` saved grid and timing rows |
| Analyze pass signals and loop inspection | `notebooks/01_looping/05_loop_signals.ipynb` | `load_loop_signals`, `pass_feature_table`, `load_loop_inspect`, `probe_table` | `configs/mvp.yaml` | `execution_results/` saved features and captures |
| Run full Set-B grid and supporting capture/timing jobs | `notebooks/01_looping/execution/01_grid_run.ipynb`, `02_loop_captures.ipynb`, `03_cost_timing.ipynb`, `04_thinking_run.ipynb` | `grid_config`, `load_models`, `run_evaluation` | `configs/mvp.yaml` | `execution_results/` grid, captures, timing, thinking rows |
| Loop-depth Set B128 and noise rerun | `notebooks/01_looping/execution/05_loop_depth_run.ipynb` | `run_grid`, `load_b_grid`, `PART` selects loop depth or noise | `configs/exp_loop_depth.yaml` | `execution_results/01_looping/loop_depth_b128/`, `execution_results/01_looping/noise_rerun/` |

Gate 0 order is mandatory: first test that logits differ for R=1 and R=3; next test readout equivalence (pass r against a fresh R=r run); only then run a grid. The Nov 29 notebook run is complete. The thinking evidence uses older res512 `nb04` files; the current-config run has not been done. Set-A live checks are allowed behind `RUN_LIVE`. The main grid/analysis notebooks read saved results; heavy GPU runs belong in execution notebooks.

## 3. Status (Nov 29, 2026)
| Item | State | Evidence |
|---|---|---|
| Model load and R control check | Done (verified) | `notebooks/README.md`; Nov 29 handoff |
| Readout equivalence | Done (verified) | `DETAILS.md`, loop passes section; `docs/decisions.md` S3b |
| Set-A live loop | Done (verified) | `execution_results/01_looping/set_a_loops.jsonl`; Nov 29 handoff |
| Set-B loop grid | Done (verified) | `docs/session_state.md`; 32 datasets, 480 rows per dataset |
| Thinking at current config | Not started | Existing `02_thinking` data uses older res512 `nb04`; `docs/session_state.md` |
| Loop signals, inspection, FLOPs, latency analyses | Done (verified) | `docs/STATUS.md` §Nov 29 set-B results; handoff reports 01 notebooks PASS |
| Loop-depth B128 and noise rerun | Built, smoke pending | `configs/exp_loop_depth.yaml`; execution notebook `05_loop_depth_run` |

## 4. Results
Full-image accuracy improves with loop count at higher compute and latency. The best-R figure is an optimistic same-item upper bound; the current-config R=3 thinking comparison is unavailable.

See [looping results](../RESULTS.md#looping) and [DETAILS.md](DETAILS.md) for numerical results, caveats, model positions, prompt semantics, and pass behavior.

## 5. Missing and next
- Run thinking with current configuration; do not present res512 `nb04` as current-config evidence.
- Continue controller tests using the verified full-image loop baseline and recorded features.
- Keep FLOPs and measured latency distinct; the reported latency is batch 1 for GQA/TextVQA.

## 6. Notes in this folder
| File | What it holds | Current or history |
|---|---|---|
| `DETAILS.md` | Model abstractions, model positions, prompts, pass semantics, checks, and teacher-cache contract | Merged reference |
