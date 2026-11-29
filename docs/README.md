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
| `simple.md` | Plain-language project and stage overview; background snapshot |
| `TEAM_PLAN.md` | Roles, ownership, and handoffs |
| `session_state.md` | Latest working-session state and verified run/host facts |
| `notes/task_catalog.md` | Dataset tasks, verifiers, licences, and status |
| `notes/gate_signal_review.md` | Controller evidence and the review plan |
| `notes/restructure_plan.md` | Dataset and notebook restructure plan |
| `notes/evaluation.md` | Scoring, grading, and evaluation protocol |
| `notes/compression_baselines.md` | Pruning-method reference and prior comparison record |
| `notes/controller_roadmap.md` | Controller work sequence and progress |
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
| `01_research/` | `vision_and_findings.md`, `reading_brief.md` |
| `02_loop/` | `adaloop_build_spec.md` |
| `03_encoder/` | `qafe_spec.md`, `qafe_build_spec.md` |
| `04_prompts/` | `handoff_three_sessions.md`, `session_starters.md` |
| `literature/model_cards/` | Backbone model cards |

## History and background

These documents are useful for context, but are not the current execution authority unless a current guide points to them.

| Path | Status |
|---|---|
| `02_loop/adaloop_execution_plan.md` | History; superseded by `IMPLEMENTATION.md` |
| `02_loop/sprint_plan_nov30.md` | History; sprint snapshot |
| `notes/study_brief_s8_s14.md` | History; Nov 27 snapshot, controller design has since changed |
| `notes/s8_design.md`, `notes/post_training_data.md`, `notes/post_training_open_questions.md` | Background/design notes; use current stage guidance in `IMPLEMENTATION.md` and `DEC3_MVP.md` |
| `literature/` | Earlier literature review and paper index; use `reading_brief.md` for current paper claims |
| `proposal/` | Superseded proposal and GRA research questions |
| `cerebrus/`, `OLD_CODE_REFERENCE.md` | Pre-reset CEREBRUS history; consult only for approved porting work |

Thresholds belong in `configs/prereg.yaml`. Record each decision in `decisions.md`.
