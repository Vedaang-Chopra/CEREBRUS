# Phase 03: Training adaptor (controller)

Notebook folder `03_training_adaptor` is the stop/loop/look controller phase (DEC3 S11–S15). This is not the LoRA “adaptor”: PT-1 (S8–S9) lives in phase 04, `04_post_training_encoder`.
Can a controller choose to stop, loop again, or look again better than fixed settings and simple rules?
Notebooks: `notebooks/03_training_adaptor/` · DEC3 stages: S11–S15 · IMPLEMENTATION: controller steps (frozen-model controller)

## 1. Why this phase

The project vision in `docs/VISION.md` gives the loop state three actions: exit, loop, or seek more visual evidence. This phase tests those decisions on the frozen model, after the loop and pruning grids establish accuracy and cost. Later post-training phases can use its findings as a baseline, not as evidence that a learned controller already works.

## 2. How it is built

| Step | Notebook | Code (`adaloop.api` names / module) | Config | Output (`execution_results/...`) |
|---|---|---|---|---|
| Stop/loop gate | `notebooks/03_training_adaptor/01_stop_or_loop.ipynb`; `execution/01_stop_gate_run.ipynb` | `load_stop_gate`, `run_stop_gate`, `plot_stop_gate` | `configs/stop_gate.yaml` | `execution_results/mvp/stop_gate/` |
| Stop/loop/look controller | `notebooks/03_training_adaptor/02_stop_loop_look.ipynb`; `execution/02_controller_run.ipynb` | `controller_settings`, `controller_dir`, `load_controller_inputs`, `build_tree`, `train_policy`, `run_policies`, `run_headline`, `headroom_gate` | controller settings; `configs/stage_b.yaml` for capture | `execution_results/mvp/controller/` |
| Grounding and low-k checks | `notebooks/03_training_adaptor/03_low_k_and_grounding.ipynb`; `execution/03_grounding_run.ipynb` | `load_stop_gate`, `load_grounding_tables`, `run_grounding_analysis` | `configs/stop_gate.yaml` | `execution_results/mvp/validation1_analysis/` |
| Analyze controller policies, signals, and headroom | `notebooks/03_training_adaptor/01_stop_or_loop.ipynb` | `controller_tables`, `headroom_gate` | `configs/controller_analysis.yaml` | `execution_results/mvp/controller/`, analysis tables |

Execution captures/model work precede CPU analysis. Stage B capture is built and CPU-tested, but not yet run on a GPU. Do not treat its planned richer features as collected evidence.

## 3. Status (Nov 29, 2026)

| Item | State | Evidence |
|---|---|---|
| Stop/loop/look controller results | Interim; no demonstrated learned-gate win | `DETAILS.md`, frozen-state review and gate results |
| Stage B capture | CPU-tested design; not run on GPU | `DETAILS.md`, Stage B capture specification |
| Phase 03 notebooks | Not started (audit/run) | `docs/STATUS.md`; `docs/session_state.md` |
| Controller analysis, headroom path fix, audit result | Built, smoke pending | `controller_tables`; configured result path via `result_path` |

## 4. Results

The frozen state predicts current-answer correctness, but evidence that it predicts a later fix remains inconclusive. Interim learned gates have not beaten simple rules. See [controller results](../RESULTS.md) and `DETAILS.md` for evidence, protocols and caveats.

## 5. Missing and next

- Audit the phase 03 notebooks against their requests, then run them on Inara (agent may run notebooks, Nov 29 mandate).
- Stage B needs a GPU run (agent may run it on Inara). Its note says capture is not yet run on GPU.
- `headroom_gate.py` reads `mvp/grid_b8_padded` instead of `result_path`; open issue in `docs/session_state.md`.
- Grounding H3 does not establish that grounding predicts a later fix. Hypothesis checks remain small or inconclusive for “loop again?”

## 6. Notes in this folder

| File | What it holds | Current or history |
|---|---|---|
| `DETAILS.md` | Controller roadmap, analyses, evidence tables and capture specification | Current technical detail |


