# Phase 04: Post-training encoder
Current focus (Vedaang, Nov 29 afternoon): QAFE global + local first; see `docs/STATUS.md` "Current focus".

Notebook folder `04_post_training_encoder` contains PT-1 LoRA “adaptor” (S8–S9) and the planned encoder work. This is distinct from notebook folder `03_training_adaptor`, which is the stop/loop/look controller (S11–S15).
Can post-training make the model tolerate fewer visual tokens, then add question-aware selection and joint training?
Notebooks: `notebooks/04_post_training_encoder/` · DEC3 stages: S8–S10 (later than Dec 3) · IMPLEMENTATION: PT-1, PT-2 (QAFE), PT-3 (joint RL)

## 1. Why this phase

The vision in `docs/00_vision/README.md` includes post-training to improve the accuracy-cost trade-off. PT-1 trains LoRA adapters for compressed visual inputs; PT-2 proposes a question-aware foveated encoder (QAFE); PT-3 is joint reinforcement learning. The current Dec 3 priority is the frozen-model work; S8–S10 follow it, and QAFE is explicitly after Dec 3.

## 2. How it is built

| Step | Notebook | Code (`adaloop.api` names / module) | Config | Output (`execution_results/...`) |
|---|---|---|---|---|
| Candidate training data (draft path) | `notebooks/04_post_training_encoder/execution/01_data_build.ipynb` | `post_data_dir`, `load_post_data`; `scripts/build_post_data.py` | `configs/post_training_data.yaml` | `execution_results/post_training_data/` |
| S8 teacher cache | `notebooks/04_post_training_encoder/execution/02_teacher_cache_run.ipynb` | `teacher_dir`, `teacher_items`, `build_teacher_cache`, `check_teacher_live`, `teacher_total_records` | `configs/train_lora.yaml` | `execution_results/mvp/nb09/`, `execution_results/teacher/` |
| S9 LoRA checks and smoke | `execution/03_lora_checks.ipynb`, `04_lora_smoke.ipynb` | `attach_lora`, `one_step_check`, `train_lora`, `lora_run_dir`, `probe_loss` | `configs/train_lora.yaml` | `execution_results/mvp/nb10/`, `execution_results/lora/` |
| Smoke evaluation probe | `execution/05_lora_eval_probe.ipynb` | `load_lora`, `lora_eval_probe` | `configs/train_lora.yaml` | `execution_results/mvp/nb10/` |
| PT-2 QAFE | Planned after Dec 3; see `qafe_spec.md` and `qafe_build_spec.md` | Planned QAFE API and stages in the specs | Not started | Not started |
| S10 and PT-3 joint RL | Planned only; follow validated S9 and later gates | See `docs/DEC3_MVP.md` and `docs/IMPLEMENTATION.md` | Not started | Not started |

Ordered GPU sequence in the current readiness plan: teacher-cache sample, full cache, LoRA checks, one-step then smoke, evaluation probe (`execution/02`–`05`). These GPU steps wait for Vedaang’s two decisions (Set C role and compressor); after that, the agent may run them on Inara (Nov 29 mandate). Begin with the sample; analyze saved outputs in the main CPU notebook.

## 3. Status (Nov 29, 2026)

| Item | State | Evidence |
|---|---|---|
| PT-1 code/config readiness | Done (not verified by GPU run) | `adaptor_readiness.md` |
| S8 teacher-cache execution | Not started | `adaptor_readiness.md`; no execution output found there |
| S9 training and probe | Not started | `adaptor_readiness.md`; no execution output found there |
| PT-2 QAFE | Not started; after Dec 3 | `qafe_spec.md`; `qafe_build_spec.md` |
| S10 and PT-3 joint RL | Not started; planned only | `docs/DEC3_MVP.md`; `docs/IMPLEMENTATION.md` |
| Phase 04 notebooks | Not audited or run | `docs/STATUS.md`; `docs/prompts/handoff_nov29_morning.md` |
| Training-data proposal | Draft, not approved | `post_training_data.md`; `post_training_open_questions.md` |

## 4. Results

No S8/S9 training result or S10/PT-3 result is reported in the readiness audit. PT-1 architecture/config details are readiness facts, not evidence of training success. Do not report a performance gain until the GPU smoke and evaluation artifacts are reviewed.

## 5. Missing and next

- Two decisions block a safe training path: what role Set C has (draft dev IDs are not plug-compatible with the current `lora_train` cache/trainer); and whether the student compressor should remain DivPrune or switch to lowres. `docs/STATUS.md` gives the set-B evidence favoring lowres, but the choice is Vedaang’s.
- Training-data mix and overlap filtering remain draft; decide whether to use current GQA/TextVQA `lora_train` or build/integrate the proposed candidate store. `adaptor_readiness.md` notes the loader integration gap.
- Follow the ordered GPU sequence in `adaptor_readiness.md` and the `execution/02`–`05` notebooks. The steps wait for Vedaang’s two decisions (Set C role and compressor); after that, the agent may run them on Inara (Nov 29 mandate).
- PT-2 QAFE follows its high-level and build specs after Dec 3. PT-3 joint RL remains planned, not built or run; S10 is also planned only.

## 6. Notes in this folder

| File | What it holds | Current or history |
|---|---|---|
| `adaptor_readiness.md` | PT-1 readiness, data path, blockers and ordered run plan | Current |
| `s8_design.md` | S8 teacher-data design review | History / proposal; not approved |
| `post_training_data.md` | Candidate training data proposal | Current draft |
| `post_training_open_questions.md` | Post-training decisions for review | Current open questions |
| `qafe_spec.md` | QAFE rationale, hypotheses and phases | Current plan; after Dec 3 |
| `qafe_build_spec.md` | QAFE implementation sequence | Current plan; after Dec 3 |


