# Documentation index

## Reading order
1. [`STATUS.md`](STATUS.md) — current state, decisions, blockers, compute.
2. [`00_vision/README.md`](00_vision/README.md) — research question and project story.
3. Phase guides in order: [00 datasets](00_datasets/README.md) → [01 looping](01_looping/README.md) → [02 pruning](02_pruning/README.md) → [03 controller](03_training_adaptor/README.md) → [04 post-training](04_post_training_encoder/README.md).
4. [`RESULTS.md`](RESULTS.md) — verified measurements and caveats.
5. [`IMPLEMENTATION.md`](IMPLEMENTATION.md) and [`DEC3_MVP.md`](DEC3_MVP.md) — full project and Dec 3 build specifications.
6. [`operations/README.md`](operations/README.md) — host, sync, and run procedures.

Older moved documentation is in `archive/2026-11/docs/`. Files marked history are snapshots; use STATUS and RESULTS for current state.

## Folder map

```
docs/
  README.md STATUS.md RESULTS.md session_state.md
  00_vision/ 00_datasets/ 01_looping/ 02_pruning/
  03_training_adaptor/ 04_post_training_encoder/
  operations/ prompts/ ai_context/ literature/ proposal/ cerebrus/
  DEC3_MVP.md IMPLEMENTATION.md adaloop_build_spec.md TEAM_PLAN.md
  FIGURES.md decisions.md
```

## File inventory

| Path | Purpose | State |
|---|---|---|
| `README.md` | Reading order and complete inventory | Current |
| `STATUS.md` | Live phase state, decisions, issues, compute | Current |
| `RESULTS.md` | Verified results and caveats grouped by phase | Current |
| `session_state.md` | Nov 29 handoff facts and verified context | Current snapshot |
| `DEC3_MVP.md` | Dec 3 stages S0–S17 | Current build spec |
| `IMPLEMENTATION.md` | Full-project master guide | Current build spec |
| `adaloop_build_spec.md` | Low-level execution design | Current design reference; some assumptions historical |
| `TEAM_PLAN.md` | Roles and ownership | Reference / schedule history |
| `FIGURES.md` | Paper figure and table plan | Current plan |
| `decisions.md` | Recorded design and gate decisions | Current record |

### `00_vision/`
| Path | Purpose | State |
|---|---|---|
| `00_vision/README.md` | Project motivation, phases, evidence boundary | Current |
| `00_vision/vision_and_findings.md` | Research synthesis and dated findings | Current with history |
| `archive/2026-11/docs/00_vision/simple.md` | Plain-language explanation and stage snapshot | History snapshot |
| `00_vision/reading_brief.md` | Literature cards and novelty evidence boundary | History snapshot |

### `00_datasets/`
| Path | Purpose | State |
|---|---|---|
| `00_datasets/README.md` | Phase guide and status | Current |
| `00_datasets/task_catalog.md` | Dataset/task, grader, license, wiring catalog | Current reference; dated counts |
| `00_datasets/evaluation.md` | Scoring and evaluation protocol | Current |
| `00_datasets/grader_spotcheck.md` | Manual grader spot-check and limitations | Current record; limited |

### `01_looping/`
| Path | Purpose | State |
|---|---|---|
| `01_looping/README.md` | Phase guide and results | Current |
| `01_looping/modeling_code.md` | Model positions, prompts, loop semantics | Current technical reference |
| `01_looping/model_abstractions_design.md` | Model-loading and loop API design | Current design record |

### `02_pruning/`
| Path | Purpose | State |
|---|---|---|
| `02_pruning/README.md` | Phase guide and Set-B findings | Current |
| `02_pruning/compression_baselines.md` | Method implementation and comparison protocols | Current record; includes superseded choice |

### `03_training_adaptor/`
| Path | Purpose | State |
|---|---|---|
| `03_training_adaptor/README.md` | Controller phase guide and status | Current |
| `03_training_adaptor/stage_b.md` | Stage B capture design | Current plan; not GPU-run |
| `03_training_adaptor/hypothesis_checks.md` | Saved-data hypothesis checks | Current evidence |
| `03_training_adaptor/grounding.md` | Grounding analysis | Current evidence; exploratory |
| `03_training_adaptor/stop_gate.md` | Interim stop/loop results | Current evidence |
| `03_training_adaptor/gate_signal_review.md` | Controller evidence review and plans | Current review |
| `03_training_adaptor/controller_roadmap.md` | Controller research sequence | Current plan / progress record |
| `03_training_adaptor/gpt_brief_nov28.md` | Nov 28 result brief | History snapshot |

### `04_post_training_encoder/`
| Path | Purpose | State |
|---|---|---|
| `04_post_training_encoder/README.md` | PT-1/QAFE/PT-3 phase guide | Current |
| `04_post_training_encoder/adaptor_readiness.md` | PT-1 data, configuration, blockers, run order | Current audit |
| `04_post_training_encoder/post_training_data.md` | Candidate training data proposal | Draft |
| `04_post_training_encoder/post_training_open_questions.md` | Post-training decisions | Current open questions |
| `04_post_training_encoder/s8_design.md` | Teacher-cache design review | History / proposal |
| `04_post_training_encoder/qafe_spec.md` | QAFE rationale and plan | Current plan; after Dec 3 |
| `04_post_training_encoder/qafe_build_spec.md` | QAFE implementation steps | Current plan; after Dec 3 |

### `operations/`
| Path | Purpose | State |
|---|---|---|
| `operations/README.md` | Hosts, sync, notebooks, Hermes, outputs | Current |
| `operations/agents_md_execution_folders.patch` | Proposed AGENTS.md change; unapplied | Proposal; Vedaang decision needed |
| `archive/2026-11/docs/operations/restructure_plan.md` | Notebook rewrite plan | History snapshot |
| `operations/inference_server_setup_generic.md` | Generic Rivertam inference-server procedure | Reference |
| `operations/results_inventory.md` | Results cleanup/storage inventory proposal | History / proposal |

### `prompts/`
| Path | Purpose | State |
|---|---|---|
| `prompts/handoff_nov29_morning.md` | Nov 29 supervisor handoff | Current handoff snapshot |

### `ai_context/`
| Path | Purpose | State |
|---|---|---|
| `ai_context/API_REFERENCE.md` | Public API reference | Current; “used by” columns have known staleness |
| `ai_context/CODEBASE_MAP.md` | Codebase orientation | Current reference |

### `literature/`
| Path | Purpose | State |
|---|---|---|
| `literature/Recommended_Reading_Order.md` | Suggested literature sequence | Reference |
| `literature/Methodology_Comparison.md` | Method comparison | Reference |
| `literature/Research_Gap_Analysis.md` | Literature gap analysis | Reference |
| `literature/Project_Proposal_Reference.txt` | Proposal text source | History / reference |
| `literature/Paper_Classification.csv` | Classified paper inventory | Reference data |
| `literature/VLM_Research_Papers_INDEX.csv` | VLM paper index | Reference data |
| `literature/Literature_Review.md` | Literature review | History / background |
| `literature/Research_Strategy.md` | Literature search strategy | Reference |
| `literature/model_cards/2026_TML-d24-varloop-research-model-card.txt` | Varloop model card text | Reference |
| `literature/model_cards/2026_TML-d24-varloop-research-model-card.html` | Varloop model card HTML | Reference |
| `literature/model_cards/2026_Inkling-2-Mini-technical-article.txt` | Inkling-2 article text | Reference |
| `literature/model_cards/2026_Inkling-2-Mini-technical-article.html` | Inkling-2 article HTML | Reference |
| `literature/model_cards/2026_MiniCPM-V-4.7-1B-model-card.md` | MiniCPM-V model card | Reference |

### `proposal/`
| Path | Purpose | State |
|---|---|---|
| `proposal/GRA_Research_Questions.pdf` | Graduate research questions | Reference |
| `proposal/Proposal_v2.docx` | Earlier proposal | Superseded |

### `cerebrus/`
| Path | Purpose | State |
|---|---|---|
| `cerebrus/AUDIT_LEDGER.md` | Legacy code audit record | History |
| `cerebrus/OLD_CODE_REFERENCE.md` | Legacy source pointers | History |
| `cerebrus/RESUME_PROJECT_BRIEF.md` | Pre-reset project brief | History |
| `cerebrus/PROJECT_RESUME_CONTEXT.md` | Pre-reset resume context | History |
