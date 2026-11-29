# docs/ — index

**Start here in simple words: `simple.md`.** Then `IMPLEMENTATION.md` is the master reference: steps, gates, architecture, agent prompt. It wins on any conflict.

| Path | What it is | Read when |
|---|---|---|
| `simple.md` | **Start here in simple words:** the idea, stages S0-S17, controller phases, what we know | First |
| `STATUS.md` | **Progress tracker:** stage table, your next action, open decisions | Every day
| `FIGURES.md` | Paper figures and tables: which notebook makes each, plotting rules | Before writing any results notebook
| `DEC3_MVP.md` | **Course deadline build (Dec 3):** minimal version, stages S0–S17, one results notebook, agent prompt. Wins over other docs until Dec 3 | Now
| `TEAM_PLAN.md` | Who does what: roles, step ownership, code ownership, handoffs, timeline, per-person agent prompts | Before assigning or starting work |
| `IMPLEMENTATION.md` | Master to-do list, architecture, data contracts, gates, ablations, agent prompt | Always first |
| `decisions.md` | Gate outcomes and design decisions, one entry each | After every gate |
| `ai_context/CODEBASE_MAP.md` | Layout, how to build a notebook, package areas, all 15 notebooks (steps, flags, `api` calls), scripts, configs, outputs | Before editing code or building a notebook |
| `ai_context/API_REFERENCE.md` | Every name `adaloop.api` exports (386): signature, one-line doc, source file, notebooks that use it (generated from the code) | Before writing a function or a notebook cell |
| `notes/` | Agent/Vedaang notes, e.g. `modeling_code.md` (Inkling2Loop internals) | When a step asks |
| `notes/task_catalog.md` | Every dataset with its verifier, licence, size, status and wiring order | Before adding or running a task |
| `notes/gate_signal_review.md` | All controller results checked against files, four adaptive-depth papers, plan + fixed success criteria for the stop-signal study (Nov 28, for review) | Before any gate / stop-signal work |
| `notes/restructure_plan.md` | Notebook and dataset restructure: A/B/C/test sets, new stage folders, what to run vs skip, GPU estimates, order (Nov 28, plan) | Before moving notebooks or building sets |
| `notes/results_inventory.md` | What is already run per dataset; every results folder with keep / move / archive / delete; the one layout notebooks read (Nov 28, plan, nothing moved yet) | Before cleaning results or skipping a run |
| `notes/controller_roadmap.md` | Controller plan step by step (phases 1–6, grounding hypothesis, key-patch maps), status, open items | Before any controller work |
| `notes/grader_spotcheck.md` | 10 wrong answers per dataset vs gold: which graders are safe for training | Before using a dataset's labels |
| `notes/study_brief_s8_s14.md` | Study brief for a chat assistant (snapshot Nov 27; controller since redesigned) | Learning background |
| `notes/evaluation.md` | Answer extraction, scoring, grader policy, inference protocol | Before quoting a number |
| `notes/compression_baselines.md` | Token-pruning methods, licences, S4/S5 record (DivPrune frozen) | History / reference |
| `notes/s8_design.md`, `notes/post_training_data.md`, `notes/post_training_open_questions.md` | Post-training design, data, open questions (after Dec 3; history of the Nov 26 review) | Before S8-S10 |
| **01_research/** | | |
| `01_research/vision_and_findings.md` | Vision, hypotheses (current list in §2b), decision history, findings Nov 27 (§4.4), gap, prior-work map | Any new design session |
| `01_research/reading_brief.md` | Paper cards with page anchors, novelty verdict, objections; Ouro and AdaptVision cards | Writing related work; checking a claim |
| **02_loop/** (AdaLoop: loop + controller) | | |
| `02_loop/adaloop_build_spec.md` | Detailed build spec: models, eval, safety tests, recipes, reward, controller, gates | Phases 1–6, 8, 9 |
| `02_loop/adaloop_execution_plan.md` | Original phase plan A1–C4 (history; superseded by IMPLEMENTATION) | Background |
| `02_loop/sprint_plan_nov30.md` | Nov 30 sprint split and compute budget (history) | Background |
| **03_encoder/** (QAFE) | | |
| `03_encoder/qafe_spec.md` | Encoder idea, evidence, hypotheses, D1–D6 decisions; after Dec 3; Phase 4c training signal | Phase 7 |
| `03_encoder/qafe_build_spec.md` | Encoder build spec: modules, interfaces, trainers, tests; after Dec 3 | Phase 7 |
| **04_prompts/** | | |
| `04_prompts/handoff_three_sessions.md` | **Current session setup:** main-discussion (Sonnet) → supervisor (Opus) → implementation (Hermes); paste blocks, message formats, state | Starting any session |
| `04_prompts/session_starters.md` | Copy-paste prompts for design sessions (execution, encoder, loop, safety) | Starting a chat session |
| `04_prompts/vision_encoder_session.md` | Full prompt for the encoder literature session | Encoder design session |
| **Other** | | |
| `literature/` | Earlier literature review + paper index (Nov 2026 review, history; known errors in reading brief §4) | Reference |
| `literature/model_cards/` | varloop and Inkling-2 cards | Backbone facts |
| `proposal/` | Proposal_v2 (superseded) + GRA research questions | History |
| `cerebrus/`, `OLD_CODE_REFERENCE.md` | Pre-reset CEREBRUS project | Only when porting old utilities |

Rules: one decision = one entry in `decisions.md`. Thresholds live in `configs/prereg.yaml`.
