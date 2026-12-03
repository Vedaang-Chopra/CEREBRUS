# Documentation index

## Reading order
1. [STATUS](STATUS.md) — current state and next decisions.
2. [VISION](VISION.md) — research question and claims.
3. Phase guides: [00](00_datasets/README.md) → [01](01_looping/README.md) → [02](02_pruning/README.md) → [03](03_training_adaptor/README.md) → [04](04_post_training_encoder/README.md).
4. [RESULTS](RESULTS.md) — headline measurements and caveats.
5. [IMPLEMENTATION](IMPLEMENTATION.md) / [DEC3_MVP](DEC3_MVP.md) — full guide / Dec 3 build spec.
6. [OPERATIONS](OPERATIONS.md) — hosts, sync, and run procedures.

## Folder map
```
docs/
  README.md STATUS.md RESULTS.md session_state.md VISION.md
  IMPLEMENTATION.md DEC3_MVP.md FIGURES.md decisions.md OPERATIONS.md
  00_datasets/ 01_looping/ 02_pruning/ 03_training_adaptor/ 04_post_training_encoder/
    each: README.md DETAILS.md
  reference/ (CODEBASE_MAP.md, API_REFERENCE.md, old_code.md, literature.md)
    literature/model_cards/ (reference data, not documentation inventory)
```

## Fixed file list (24 documentation files; model-card Markdown is reference data)
| File | Purpose (one line) | Update mode |
|---|---|---|
| `README.md` | Index, inventory, and documentation rules | in place |
| `STATUS.md` | Current project state and next decisions | overwrite |
| `RESULTS.md` | Headline results with source and caveats | in place |
| `SUBMISSION.md` | Dec 3 rubric assessment, readiness checklist, report handoff | in place |
| `PRESENTATION.md` | Teammate onboarding: narrative, verified numbers, figures, slide plan | in place |
| `presentation/` | Video deck: `slides.tex` → `slides.pdf` and `slides_notes.pdf` (speaker notes) | in place |
| `session_state.md` | Session handoff and resume context | overwrite |
| `VISION.md` | Research problem, hypotheses, and claims | in place |
| `IMPLEMENTATION.md` | Full-project architecture and build guide | in place |
| `DEC3_MVP.md` | Dec 3 MVP stages and acceptance criteria | in place |
| `FIGURES.md` | Paper figure and table plan | in place |
| `decisions.md` | Dated design and execution decisions | append-only |
| `OPERATIONS.md` | Hosts, synchronization, and run procedures | in place |
| `00_datasets/README.md` | Dataset phase guide and status | in place |
| `00_datasets/DETAILS.md` | Dataset protocols, evidence, and technical detail | in place |
| `01_looping/README.md` | Looping phase guide and status | in place |
| `01_looping/DETAILS.md` | Looping design, protocols, and evidence | in place |
| `02_pruning/README.md` | Pruning phase guide and status | in place |
| `02_pruning/DETAILS.md` | Pruning methods, protocols, and evidence | in place |
| `03_training_adaptor/README.md` | Controller phase guide and status | in place |
| `03_training_adaptor/DETAILS.md` | Controller design, analysis, and evidence | in place |
| `04_post_training_encoder/README.md` | Post-training phase guide and status | in place |
| `04_post_training_encoder/DETAILS.md` | PT-1/QAFE/PT-3 design and technical detail | in place |
| `reference/CODEBASE_MAP.md` | Package map and code entry points | in place |
| `reference/API_REFERENCE.md` | Public API reference | in place |
| `reference/old_code.md` | Legacy-code pointers | in place |
| `reference/literature.md` | Literature review and research analysis | in place |

## Doc rules
1. This file list is fixed. Put new information in the file that owns its topic; update it in place.
2. A new doc needs a purpose no listed file covers. Add its row here in the same commit.
3. A fact or number lives in one file; other files link to it. Headline numbers: RESULTS.md. Detail tables: phase DETAILS.md.
4. STATUS.md and session_state.md are overwritten each session, not appended. decisions.md is append-only.
5. No dated handoff or prompt files: the handoff is session_state.md. Superseded material goes to archive/YYYY-MM/ (git keeps history).
6. Each phase folder holds exactly README.md and DETAILS.md.
