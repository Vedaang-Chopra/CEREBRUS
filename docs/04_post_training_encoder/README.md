# Phase 04: Post-training encoder
Current focus: training-free QAFE global + local D1. Its code is built; GPU smoke remains pending. See `DETAILS.md`, PT-2 QAFE.

Notebook folder `04_post_training_encoder` contains PT-1 LoRA “adaptor” (S8–S9) and the planned encoder work. This is distinct from notebook folder `03_training_adaptor`, which is the stop/loop/look controller (S11–S15).
Can post-training make the model tolerate fewer visual tokens, then add question-aware selection and joint training?
Notebooks: `notebooks/04_post_training_encoder/` · DEC3 stages: S8–S10 (later than Dec 3) · IMPLEMENTATION: PT-1, PT-2 (QAFE), PT-3 (joint RL)

## 1. Why this phase

The project vision in `docs/VISION.md` includes post-training to improve the accuracy-cost trade-off. PT-1 trains LoRA adapters for compressed visual inputs; PT-2 is the question-aware foveated encoder (QAFE); PT-3 is joint reinforcement learning. QAFE global + local is the current focus, with D1 proposed first pending approval.

## 2. How it is built

| Step | Notebook | Code (`adaloop.api` names / module) | Config | Output (`execution_results/...`) |
|---|---|---|---|---|
| Candidate training data (draft path) | `notebooks/04_post_training_encoder/execution/01_data_build.ipynb` | `post_data_dir`, `load_post_data`; `scripts/build_post_data.py` | `configs/post_training_data.yaml` | `execution_results/post_training_data/` |
| S8 teacher cache | `notebooks/04_post_training_encoder/execution/02_teacher_cache_run.ipynb` | `teacher_dir`, `teacher_items`, `build_teacher_cache`, `check_teacher_live`, `teacher_total_records` | `configs/train_lora.yaml` | `execution_results/mvp/nb09/`, `execution_results/teacher/` |
| S9 LoRA checks and smoke | `execution/03_lora_checks.ipynb`, `04_lora_smoke.ipynb` | `attach_lora`, `one_step_check`, `train_lora`, `lora_run_dir`, `probe_loss` | `configs/train_lora.yaml` | `execution_results/mvp/nb10/`, `execution_results/lora/` |
| Smoke evaluation probe | `execution/05_lora_eval_probe.ipynb` | `load_lora`, `lora_eval_probe` | `configs/train_lora.yaml` | `execution_results/mvp/nb10/` |
| Question-relevant evidence comparison | `notebooks/04_post_training_encoder/04_evidence_patches.ipynb`; `execution/06_evidence_run.ipynb` | `evidence_tables`, `evidence_examples`, `plot_evidence_accuracy`, `plot_recall_accuracy`, `plot_evidence_overlay` | `configs/exp_evidence.yaml` | `execution_results/04_post_training_encoder/evidence/` |
| Training-free QAFE D1 | `notebooks/04_post_training_encoder/05_qafe_d1.ipynb`; `execution/07_qafe_d1_run.ipynb` | `qafe.api.run_d1`, `qafe.api.qafe_tables`, `qafe.api.qafe_examples`, `qafe.api.plot_cost`, `qafe.api.plot_qualitative` | `configs/qafe_d1.yaml` | `execution_results/04_post_training_encoder/qafe_d1/` |
| S10 and PT-3 joint RL | Planned only; follow validated S9 and later gates | See `docs/DEC3_MVP.md` and `docs/IMPLEMENTATION.md` | Not started | Not started |

QAFE D1 compares full, lowres, divprune, global-only, local-only, random-crop, relevant-crop, attention-crop, and oracle conditions. Budgets, global shares, crop scales, loop counts, prompts, and token-match tolerance live in `configs/qafe_d1.yaml`. Rows outside `max(tol_tokens, tol_frac × target_tokens)` remain saved but are excluded from matched-budget tables. Oracle arms are marked `oracle: true`; selector and attention costs are included in FLOPs. The evidence experiment also labels keymap and gold-box conditions as oracle; see `DETAILS.md` for the condition matrix. PT-1 GPU work remains gated on Set C/compressor decisions and approval. Its readiness sequence is preserved in `DETAILS.md`, PT-1 LoRA adaptor.

## 3. Status (Nov 29, 2026)

| Item | State | Evidence |
|---|---|---|
| PT-1 code/config readiness | Implemented; GPU execution not verified | `DETAILS.md`, PT-1 LoRA adaptor |
| S8 teacher-cache execution | Not started | `DETAILS.md`, PT-1 LoRA adaptor |
| S9 training and probe | Not started | `DETAILS.md`, PT-1 LoRA adaptor |
| PT-2 QAFE | Current focus; proposed D1 first, pending approval | `DETAILS.md`, PT-2 QAFE |
| Evidence comparison and QAFE D1 | Built, smoke pending | `configs/exp_evidence.yaml`, `configs/qafe_d1.yaml`; `qafe/` |
| S10 and PT-3 joint RL | Not started; planned only | `docs/DEC3_MVP.md`; `docs/IMPLEMENTATION.md` |
| Phase 04 notebooks | Not audited or run | `docs/STATUS.md`; `docs/session_state.md` |
| Training-data proposal | Draft, not approved | `DETAILS.md`, PT-1 LoRA adaptor |

## 4. Results

No PT-1 training/evaluation gain, S10 result or PT-3 result is established. Readiness facts are not evidence of training success. See [post-training results](../RESULTS.md) and `DETAILS.md`.

## 5. Missing and next

- Two decisions block a safe training path: what role Set C has (draft dev IDs are not plug-compatible with the current `lora_train` cache/trainer); and whether the student compressor should remain DivPrune or switch to lowres. `docs/STATUS.md` gives the set-B evidence favoring lowres, but the choice is Vedaang’s.
- Training-data mix and overlap filtering remain draft; decide whether to use current GQA/TextVQA `lora_train` or build/integrate the proposed candidate store. See `DETAILS.md`, PT-1 LoRA adaptor.
- Begin QAFE with the D1 foveation test after approval; do not start later build steps before prerequisites pass. PT-1 GPU work waits on Set C/compressor decisions and approval.
- PT-3 joint RL remains planned, not built or run; S10 is also planned only.

## 6. Notes in this folder

| File | What it holds | Current or history |
|---|---|---|
| `DETAILS.md` | PT-1 readiness and proposals; complete QAFE design and build sequence | Current technical detail |


