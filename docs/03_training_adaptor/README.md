# Phase 03: Training adaptor (controller)

Notebook folder `03_training_adaptor` is the stop/loop/look controller phase (DEC3 S11–S15). This is not the LoRA “adaptor”: PT-1 (S8–S9) lives in phase 04, `04_post_training_encoder`.
Can a controller choose to stop, loop again, or look again better than fixed settings and simple rules?
Notebooks: `notebooks/03_training_adaptor/` · DEC3 stages: S11–S15 · IMPLEMENTATION: controller steps (frozen-model controller)

## 1. Why this phase

The vision in `docs/00_vision/README.md` gives the loop state three actions: exit, loop, or seek more visual evidence. This phase tests those decisions on the frozen model, after the loop and pruning grids establish accuracy and cost. Later post-training phases can use its findings as a baseline, not as evidence that a learned controller already works.

## 2. How it is built

| Step | Notebook | Code (`adaloop.api` names / module) | Config | Output (`execution_results/...`) |
|---|---|---|---|---|
| Stop/loop gate | `notebooks/03_training_adaptor/01_stop_or_loop.ipynb`; `execution/01_stop_gate_run.ipynb` | `load_stop_gate`, `run_stop_gate`, `plot_stop_gate` | `configs/stop_gate.yaml` | `execution_results/mvp/stop_gate/` |
| Stop/loop/look controller | `notebooks/03_training_adaptor/02_stop_loop_look.ipynb`; `execution/02_controller_run.ipynb` | `controller_settings`, `controller_dir`, `load_controller_inputs`, `build_tree`, `train_policy`, `run_policies`, `run_headline`, `headroom_gate` | controller settings; `configs/stage_b.yaml` for capture | `execution_results/mvp/controller/` |
| Grounding and low-k checks | `notebooks/03_training_adaptor/03_low_k_and_grounding.ipynb`; `execution/03_grounding_run.ipynb` | `load_stop_gate`, `load_grounding_tables`, `run_grounding_analysis` | `configs/stop_gate.yaml` | `execution_results/mvp/validation1_analysis/` |

Execution captures/model work precede CPU analysis. Stage B capture is built and CPU-tested, but not yet run on a GPU. Do not treat its planned richer features as collected evidence.

## 3. Status (Nov 29, 2026)

| Item | State | Evidence |
|---|---|---|
| Stop/loop/look controller results | Done (not verified here); interim, no demonstrated learned-gate win | `gate_signal_review.md`; `stop_gate.md` |
| Stage B capture | Done (not verified); not run on GPU | `stage_b.md` |
| Phase 03 notebooks | Not started (audit/run) | `docs/STATUS.md`; `docs/prompts/handoff_nov29_morning.md` |

## 4. Results

- Frozen layer-17 state predicts whether the current answer is right: AUROC 0.76 on GQA and 0.78 on TextVQA. Whether another pass fixes a wrong answer is weak: within-task AUROC 0.54 (95% CI 0.41–0.68), eval n=349. Source: `docs/03_training_adaptor/hypothesis_checks.md`; also `docs/STATUS.md`.
- Interim stop-gate comparison: 0 clear wins, 8 unclear, 9 clear losses versus simple rules (95% confidence-interval criterion). Source: `docs/STATUS.md`.
- Nov 28 best interim probe-threshold result: −1.7 points versus best fixed R per task (95% CI −4.8 to 1.4); exploratory because selected after seeing results. Source: `docs/03_training_adaptor/gpt_brief_nov28.md`.
- H3 grounding capture used 95 items: ScreenSpot 32, V* 32, AndroidControl 31. Grounding is not a useful simple stop signal; rule accuracy was 44–47% at 3.6–3.7 passes versus fixed R=3 at 51.6% and 3 passes. Small sample; gold boxes are unavailable at inference. Source: `grounding.md`.
- Set-B pruning × loops: at about 4.2 TFLOPs, full-image R=3 reaches 60.1% and beats every pruned cell (best 56.3%); below about 3 TFLOPs, low-resolution input plus more loops can pay. “Look less, loop more” is a tight-budget result, not a general rule. Mean over 30 rule-graded datasets, 32 items each, no CIs. Source: `docs/STATUS.md`.

## 5. Missing and next

- Audit the phase 03 notebooks against their requests, then run them on Inara (agent may run notebooks, Nov 29 mandate).
- Stage B needs a GPU run (agent may run it on Inara). Its note says capture is not yet run on GPU.
- `headroom_gate.py` reads `mvp/grid_b8_padded` instead of `result_path`; open issue in `docs/session_state.md`.
- Grounding H3 does not establish that grounding predicts a later fix. Hypothesis checks remain small or inconclusive for “loop again?”

## 6. Notes in this folder

| File | What it holds | Current or history |
|---|---|---|
| `controller_roadmap.md` | Controller research phases and hypotheses | Current plan / mixed progress record |
| `gate_signal_review.md` | Frozen-state signal and controller evidence review | Current evidence review |
| `stop_gate.md` | Interim stop/loop results | Current evidence |
| `grounding.md` | H3 grounding analysis | Current evidence |
| `hypothesis_checks.md` | H2, H5, H6 saved-data checks | Current evidence |
| `stage_b.md` | Planned capture design and run instructions | Current; not run on GPU |
| `gpt_brief_nov28.md` | Nov 28 controller brief snapshot | History |


