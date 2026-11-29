# Documentation index

Start with `STATUS.md` for the vision, current phases, verified work, results, compute, and next actions. For the full project build specification, use `IMPLEMENTATION.md`. Until Dec 3, the course MVP sequence in `DEC3_MVP.md` takes priority.

## Current project guides

| Path | Purpose |
|---|---|
| `STATUS.md` | Current entry point: phase table, work done, results, compute, and next steps |
| `DEC3_MVP.md` | Dec 3 course build, stages S0–S17 |
| `IMPLEMENTATION.md` | Full-project master reference, architecture, gates, and stages |
| `decisions.md` | Recorded design and gate decisions |
| `FIGURES.md` | Paper figures, tables, and plotting rules |
| `00_vision/simple.md` | Plain-language project and stage overview; background snapshot |
| `TEAM_PLAN.md` | Roles, ownership, and handoffs |
| `session_state.md` | Latest working-session state and verified run/host facts |
| `00_datasets/task_catalog.md` | Dataset tasks, verifiers, licences, and status |
| `03_training_adaptor/gate_signal_review.md` | Controller evidence and the review plan |
| `operations/restructure_plan.md` | Dataset and notebook restructure plan |
| `00_datasets/evaluation.md` | Scoring, grading, and evaluation protocol |
| `02_pruning/compression_baselines.md` | Pruning-method reference and prior comparison record |
| `03_training_adaptor/controller_roadmap.md` | Controller work sequence and progress |
| `notebooks/README.md` | Notebook index, execution instructions, and output locations |

## Notebook phases

| Phase | Folder | Focus |
|---|---|---|
| 00 Datasets | `notebooks/00_dataset_prep/` | Sets A/B/C and verifiers |
| 01 Looping | `notebooks/01_looping/` | Full-image loop behavior and signals |
| 02 Pruning | `notebooks/02_pruning_effects/` | Method choice and pruning × loops |
| 03 Training adaptor | `notebooks/03_training_adaptor/` | Stop/loop/look control and adaptor work |
| 04 Post-training encoder | `notebooks/04_post_training_encoder/` | Post-training data, teacher cache, and encoder work |
| Results | `notebooks/mvp_results.ipynb` | Reads saved artifacts for paper tables and figures |

GPU/model runs use the phase's `execution/` notebooks or approved scripts; analysis notebooks read saved artifacts. See `AGENTS.md` and `notebooks/README.md` for the workflow.

## Current research and design docs

| Folder | Current references |
|---|---|
| `00_vision/` | `vision_and_findings.md`, `reading_brief.md`, `simple.md` |
| `01_looping/` | `modeling_code.md`, `model_abstractions_design.md` |
| `02_pruning/` | `compression_baselines.md` |
| `03_training_adaptor/` | Controller evidence and design docs |
| `04_post_training_encoder/` | Post-training and QAFE specs |
| `operations/` | Host, run, and repository plans |
| `prompts/` | Current handoff prompt |
| `literature/model_cards/` | Backbone model cards |

## History and background

These documents are useful for context, but are not the current execution authority unless a current guide points to them.

| Path | Status |
|---|---|
| `archive/2026-11/docs/02_loop/adaloop_execution_plan.md` | History; superseded by `IMPLEMENTATION.md` |
| `archive/2026-11/docs/02_loop/sprint_plan_nov30.md` | History; sprint snapshot |
| `archive/2026-11/docs/notes/study_brief_s8_s14.md` | History; Nov 27 snapshot, controller design has since changed |
| `04_post_training_encoder/s8_design.md`, `04_post_training_encoder/post_training_data.md`, `04_post_training_encoder/post_training_open_questions.md` | Background/design notes; use current stage guidance in `IMPLEMENTATION.md` and `DEC3_MVP.md` |
| `literature/` | Earlier literature review and paper index; use `reading_brief.md` for current paper claims |
| `proposal/` | Superseded proposal and GRA research questions |
| `cerebrus/`, `OLD_CODE_REFERENCE.md` | Pre-reset CEREBRUS history; consult only for approved porting work |

Thresholds belong in `configs/prereg.yaml`. Record each decision in `decisions.md`.
