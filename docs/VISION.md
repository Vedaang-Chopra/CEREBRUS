# AdaLoop-VLM: Vision and Research Evidence

Contents: project framing and phase overview; research synthesis and dated findings; paper cards and literature evidence boundary.

## AdaLoop-VLM: vision

### Problem
A vision-language model normally spends the same visual and decoder compute on every question. Some questions need more visual detail; others benefit from more reasoning passes. Fixed image-token and loop budgets cannot respond to either need.

### Idea
AdaLoop-VLM uses the shared recurrent block of a vision-language model. After each pass, the loop state chooses one of three actions:

- **Exit** and answer.
- **Loop again** to reason more over the current visual evidence.
- **Look again** by restoring visual tokens or acquiring a more useful view.

The research measures accuracy against FLOPs and measured latency, and evaluates safety. Controller-feature computation is included in the cost.

### Research questions
1. Which tasks improve with more passes, and how much do those passes cost?
2. When does reducing visual tokens preserve accuracy, and can more passes compensate?
3. Can the model's own pass state select exit, loop, or look better than fixed budgets and simple rules?
4. Can post-training make compressed inputs more reliable, and can a question-aware encoder or joint training improve the trade-off?
5. How do token budget and loop depth affect safety, conditional on capability?

### Five phases

```
00 Datasets -> 01 Looping -> 02 Pruning -> 03 Controller
                                      \-> 04 Post-training encoder
```

| Phase | Purpose | Evidence so far |
|---|---|---|
| [00 Datasets](../00_datasets/README.md) | Build evaluation sets and trustworthy verifiers. | Set A and B built; Set C remains a Vedaang decision. |
| [01 Looping](../01_looping/README.md) | Establish full-image loop behavior, pass signals, and cost. | Set-B results show mean accuracy 51.2% at R=1 and 60.1% at R=3; small task samples limit precision. |
| [02 Pruning](../02_pruning/README.md) | Compare token reduction and its interaction with loops. | On Set B low-resolution input leads selector methods; it is not yet the chosen adaptor input. |
| [03 Controller](../03_training_adaptor/README.md) | Test stop/loop/look decisions on a frozen model. | Interim learned-gate results do not show a win; further controller work is unaudited/unrun. |
| [04 Post-training encoder](../04_post_training_encoder/README.md) | PT-1 LoRA, then QAFE and joint training. | Readiness only; no S8/S9 GPU result is reported. |

### Dec 3 paper and full project
The Dec 3 submission focuses on the frozen-model MVP: setup, data/scoring, loop and pruning measurements, cost, controller baselines and analysis (S0–S7 and S11–S17 as applicable). It does **not** claim completed PT-1/2/3, QAFE, joint reinforcement learning, or safety results. The full project in `../IMPLEMENTATION.md` extends the study with those post-training and safety phases. The MVP may report negative or exploratory controller findings; it must not present an unverified controller gain as established.

### Evidence boundary and evolution
The Nov 24 framing established the scientific motivation and literature gap. Since Nov 27, the design distinguishes the frozen-model controller stages from PT-1 LoRA, and evidence has expanded to Set-B looping/pruning comparisons. The Nov 29 handoff records those runs as complete, while phase 03/04 notebook audit and execution remain outstanding. Detailed numbers and caveats are in [RESULTS](../RESULTS.md); live state is [STATUS](../STATUS.md).

### Vision notes
- “AdaLoop-VLM — Vision, Discussion and Findings” below — source note merged here; dated sections preserve its historical research synthesis.
- `archive/2026-11/docs/00_vision/simple.md` — Nov 27 plain-language snapshot; historical status table, not the live tracker. History.
- “Reading brief — Adaptive Looped VLM” below — source note merged here; its evidence boundary and page-specific claims remain intact.

## AdaLoop-VLM — Vision, Discussion and Findings

v1 · Nov 24, 2026 · research synthesis; dated findings below
> Status (rewritten Nov 29, 2026): use `README.md` for the current vision, `../STATUS.md` for live state, and `../RESULTS.md` for measured results. The Nov 27 framing is retained as dated history, not current status.
Read this first in any new session. Details: `docs/reference/literature.md` (paper cards with page anchors), `docs/IMPLEMENTATION.md` (how), `archive/2026-11/docs/02_loop/adaloop_execution_plan.md` + `archive/2026-11/docs/02_loop/sprint_plan_nov30.md` (when, who).

---

### 1. The vision in five lines

1. A VLM spends the same compute on every question: all visual tokens, a fixed number of loop passes.
2. In a **looped** decoder, which visual tokens matter **changes from pass to pass** (LoopZip, Fig. 2a), so deciding the token set once, up front, is wrong by construction.
3. We let the decoder's own loop state decide, after each pass, to **exit**, **loop again** (think more), or **look again** (restore dropped tokens / re-encode a region).
4. We start each question with few, question-relevant tokens (CRISP-style) and let the loop ask for more only when needed.
5. Backbone: `TML-d24-varloop-research` (Inkling-2 family, loops 1–5). Frozen first; light post-training later.

**Research question:** *Can a looped VLM use its own loop state to decide when to stop thinking and when to look more — and does that beat fixed budgets, learned token counts, early exit alone, and LoopZip at the same measured cost?*

```mermaid
flowchart LR
  Q[Question + image] --> S["Few question-relevant tokens"] --> P["Pass r"]
  P --> D{"Loop state"}
  D -->|confident| E[Exit]
  D -->|unsure| P
  D -->|missing evidence| L["Look again:<br/>restore / re-encode"] --> P
```

---

### 2. Hypotheses

| ID | Hypothesis | How tested | Status |
|---|---|---|---|
| H1 | Per-item allocation has headroom over the best fixed (k, R) at matched cost, **beyond noise** | 15-cell grid; oracle per cost cap minus noise-ceiling oracle | to test (A7) |
| H2 | Extra loops help only when the evidence survived pruning (loops can re-read, not add pixels) | evidence-retention label from annotated answer regions × Δacc from loops | to test (A7) |
| H3 | A per-pass controller (exit / loop / look) beats fixed, upfront-15-way, tokens-only, early-exit-only, LoopZip-lite | Phase B, matched measured cost | to test (B7) |
| H4 | Attack success changes with tokens, loops and early exit, conditional on clean capability | GUI injection + typographic jailbreak on the grid and policy | to test (B7) |
| H-noise | Question-relevant pruning *raises* accuracy over full tokens on clutter/hallucination-prone items, and lowers it on detail-heavy items | dedicated vision-encoder session (`archive/2026-11/docs/04_prompts/vision_encoder_session.md`) | to design |

Update Nov 27, 2026: H1 and H3 as written above are superseded by the redesign below (§2b). H3 "per-pass exit / loop / look" stays the long-term goal; v1 of the controller failed (decisions.md, Nov 27). History above is kept.

#### 2b. Hypotheses, Nov 27, 2026 (current)

| ID | Hypothesis | How tested | Status |
|---|---|---|---|
| H-task | Loop benefit is task-dependent (pointing, reasoning, counting, multi-image, agents gain; yes/no, charts, documents do not) | per-task accuracy at R = 1..5, 100% tokens (controller_roadmap Phase 2) | supported on 32-item probes (±9 pts); scale to 128 items |
| H-hidden | The hidden state knows when to stop | linear probe on layer-17 last-token state, predicts "correct now" | supported on GQA/TextVQA: AUROC 0.76-0.82 vs 0.64-0.67 for scalars; not yet a trained gate (Phase 5) |
| H-ground | Grounding is the stop signal: if the shared block attends to the answer region at pass p, the answer is right | AIR / lift / align per pass vs gold boxes (Phase 4b) | capture script ready, not run |
| H-keypatch | Key patches (self-teacher attention maps, confirmed by a cut test vs DivPrune) give question-aware pruning and a training target | Phase 4c | proposed, not approved to run |

---

### 3. How the idea evolved (decision log)

| Date | Decision | Reason |
|---|---|---|
| Sep–Oct | AdaptiVis: question-conditioned patch count + Matryoshka depth | original framing |
| Nov 22 | Proposal_v2 "Adaptive Looped VLM", Version B: frozen varloop, upfront (k, R) controller, 3×5 grid | backbone with trained elastic depth just released (Nov 20) |
| Nov 24 | Reading brief: controller and generic k×R grid largely taken (StepPrune, SmartVL, TPRL, GRIP-VLM, LoopZip) | literature read |
| Nov 24 | **Reframe:** loop state drives exit / loop / look-again, decided **per pass** | only gap found that the reading supports; uses the looped decoder for something non-looped models cannot do |
| Nov 24 | Text-conditioned pruning is **reused** (CRISP), not the contribution; trained encoder adapter → January, gated | crowded area |
| Nov 24 | "Edge efficient" = the Inkling-family model, not an on-device small model | clarified by Vedaang |
| Nov 24 | Sprint to **Nov 30**; team does inference, Vedaang does training; hardware 4×A40 + A100s (+ H200 if available) | team decision |
| Nov 24 | Upfront 15-way controller becomes a **baseline**; Dec scope adds C1 LoRA (mid-loop insertion) | method change |

---

### 4. What we found

#### 4.1 About the backbone (model card, `Papers/.../05- VLM models frontier/2026_TML-d24-varloop-research-model-card.txt`)
- 26.4B MoE, 3.4B active at R=1, +1.0B per extra pass (5.4B at 3, 7.4B at 5). Middle 12 layers looped 1–5. ~20 GB native NVFP4/MXFP8; ≥ 32 GB needed.
- Trained with R sampled 1:2:6:2:1, then **post-trained at R=3**; card warns behaviour at R ≠ 3 may be unpredictable.
- Task-dependent depth: MMMU-Pro 63.6 → 73.2 from R=1 to R=5; PerceptionBench peaks at R=3 (53.9), 52.7 at R=5.
- Safety on the card is **flat across R**: StrongREJECT 98.2–99.4 (98.8 at R=1), FORTRESS-adversarial 89.0–90.4.
- Engineering facts (Nov 24 notebooks): loads in BF16 on 2 A40s (~49 GB); runtime R works, load-time override ignored; thinking not disabled by `reasoning_effort="none"` (100–400 tokens); post-projector pruning exact at k=100%; 512 px → 130 tokens, 4032×3024 → 7,676; HF eager ≈ 0.13 s per decoded token.

#### 4.2 About the literature (numbers and pages in `docs/reference/literature.md`)
- **Learned per-input token count with a frozen decoder exists** (StepPrune). Its adaptive-vs-fixed gain at matched mean K is only −0.57 to +0.90 pp (Fig. 3c).
- **Joint token + compute control exists** (SmartVL), but in a non-recurrent model, with a supplied budget, and its token mask does **not** see the question. Its Fig. 6 grid already shows "no single token/compute configuration is optimal across tasks."
- **Compression inside a looped VLM exists** (LoopZip): training-free, fixed loop schedule, only removes tokens. Token importance shifts across calls.
- **RL for pruning exists** (TPRL PPO, GRIP-VLM GRPO, AdaptVision, VisionThink). RL over its own supervised warm-up adds only 0.1–1.5 pp (GRIP Table 1).
- **Encoder-side loops exist** (LoopLook, AdaLoop): question-conditioned, adaptive depth, but in the vision encoder; perception-heavy tasks take more loops there.
- **Per-item oracles are inflated:** Matryoshka's 5-scale oracle adds ~16 pts on MMMU (Table 2) — mostly noise on multiple choice.
- **Pruning rarely beats full tokens:** a few cases slightly above (GRIP-VLM 100.22% at 192 tokens; TPRL MMBench 101.8%), most at or below. "Pruning removes noise" is unproven.
- **Cost traps:** decode dominates with thinking (SmartVL names decode as open); the ViT can dominate (AdaptMerge: 0.53 s ViT vs 0.17 s LLM); post-projector pruning saves no ViT compute.
- **Safety priors conflict:** fewer loops removes refusal in text LoopLMs (Running Fewer Loops), and per-request depth selection does not fix it; SafeBridge finds attack success can **rise** with depth; query-based token compression **improves** VLM safety (Token-Pruning-Induced Vulnerabilities).
- **No second depth-elastic looped VLM:** LoopVL collapses off its trained schedule (Table 4); SenseNova-Loop-9B runs a fixed 2×; RR-VLM unverified.

#### 4.3 Corrections to our own earlier documents
- Proposal_v2 marks SmartVL as text-conditioned (its token mask is not) and misreads its Fig. 6; it omits StepPrune, LoopZip, TPRL, GRIP-VLM, AdaptMerge, LoopLook, AdaLoop, LoopVL.
- The earlier literature review treats LoopVL as a candidate backbone (it is not depth-elastic), misses SenseNova-Loop, and has page anchors off by 1–2 in places.

---

### 4.4 Findings and hypotheses, Nov 27, 2026 (historical)

Source: `docs/03_training_adaptor/DETAILS.md` (controller roadmap material), `docs/decisions.md` (Nov 27), `archive/2026-11/docs/00_vision/simple.md`. Probes: n = 32 per task, +-9 pts, thinking off.

**Setup at the time**
- Inara was reported down; PACE-ICE was the temporary host. Inara is the main host now; see `OPERATIONS.md`.
- The initial method selection favored DivPrune. Set-B later ranked lowres first; see `../RESULTS.md` and `../STATUS.md`.
- Dec 3 stage scope and live work have since changed; use `../DEC3_MVP.md` for the build spec and `../STATUS.md` for current status.

**What we found**
- Controller v1 failed: 57.3 vs best_fixed 58.5 at 0.5 x cost, equal to random. It saw mostly easy items and could not start at full image.
- On GQA/TextVQA at 100% tokens: 57% of items always right, 29% never, 6% need looping, 3% hurt by looping.
- Loops help pointing (ScreenSpot 19 to 53 from R1 to R3), reasoning (MMStar +19, CLEVR +15, MathVista +12), multi-image (MuirBench +9), agents (AndroidControl +12; at R = 1 the model copies earlier actions 75% of the time). They do not help yes/no, charts, documents. Gains stop at R = 3.
- Image fraction matters most for documents, charts and pointing (ScreenSpot 3% at k = 25%).
- Layer-17 hidden state predicts "correct now" (AUROC 0.76-0.82) better than confidence scalars (0.64-0.67).
- "Stop when the answer repeats" matches R = 3 accuracy with 22% fewer passes (64.8% at 2.33 passes vs 65.0% at 3).
- First-token readout saturates at pass 1 while image-patch states keep changing (loop capture, 32 dev items,
  layer 17, medians: readout entropy and KL(p‖p−1) ~0.000x from pass 2; relative patch-state change 0.46 / 0.49 /
  0.22 / 0.18 at passes 2–5; `execution_results/tables/loop_inspect_summary.csv`).
- LLM judge failed validation (94.9% < 95%). Rule verifiers per dataset; ChartQA uses `correct_clean`. Cauldron items carry `s8_check: pending`.

**Next at the time**
- Phase 4b: is attention on the answer region a stop signal? Phase 4c: key-patch maps + cut test vs DivPrune (feeds post-training and the QAFE encoder later).
- Then the loop gate (Phase 5, Ouro half) and vision tokens vs loops (Phase 6, AdaptVision half).

---

### 5. What we did not find (the gap, with its evidence boundary)

Within 15 P0 + 2 P1 corpus papers, 4 external papers (HTML) and 10 abstract-checked citations:

1. **No method lets the decoder's per-pass loop state decide between exit, more loops, and acquiring more visual evidence.**
2. **No study crosses variable weight-shared loop depth with visual token budget** on one checkpoint (SmartVL crosses tokens with non-recurrent layer skipping).
3. **No study adds visual tokens mid-recurrence** (LoopZip only removes).
4. **No capability-conditioned safety measurement across both token budget and loop depth in a VLM.**

This is not a claim about the whole field. Re-search arXiv weekly for "varloop", "looped VLM", "recurrent depth vision".

---

### 6. Prior work map — what each solves and what it leaves open

#### 6.1 Vision side (token selection and adaptive encoding)

| Paper | Problem it solves | How | Leaves open → our use |
|---|---|---|---|
| InstructBLIP [019] | question-blind visual features | instruction-aware Q-Former, frozen ViT + LLM | fixed 32 tokens, decided once → count changes per pass |
| LLaVA-Mini [027] | too many tokens | text pre-fusion, ~1 token | decoder retrained, decided once → frozen decoder, re-expandable |
| Matryoshka M3 [013] | one budget for all | nested token scales | user picks scale; oracle only → loop picks |
| SparseVLM [050] | irrelevant tokens in LLM | text-attention pruning inside LLM | weak in looped VLMs → baseline |
| CRISP [052] | pre-LLM pruning ignores text | noun–token cosine + diversity, pre-LLM | one-shot fixed K → our first-pass selector |
| AdaptMerge [007] | fixed reduction ratio | diversity + text-relevance merging, thresholds | never revisited → loop decides if more needed |
| Hier. Query-Aware Pruning [055] | global vs local budget | thumbnail + crops; image sets K, question allocates | once, pre-LLM → crops as look-again action |
| MVP [056] | heuristic pruners | trained question pruner, frozen VLM | variable K poorly calibrated → loop feedback |
| StepPrune [059] | uniform K | sequential pointer + learned STOP | stops before decoding → stop inside the loop |
| TPRL [061] | hand-crafted scores | PPO policy, query in state | one-shot at inference; LLM tuned → per pass, frozen |
| GRIP-VLM [053] | gradient relaxations | GRPO scorer, budget-aware FiLM | budget supplied → loop chooses budget |
| TOP-RL [060] | static pruning layers | PPO inside decoder layers | remove-only → restore action |
| Glance-ETD [054] | extreme compression loses evidence | glance + evidence scorer + regional re-encode | once, pre-decode → triggered by loop state |
| AdaptVision [051] | always high-res | low-res + RL crop tool | tool calls outside the model → inside recurrence |
| VisionThink | always high-res | low-res, RL requests full image | all-or-nothing, outside model → per pass, per region |
| InternVL3.5 ViR [043] | uniform tile budget | router 256/64 per tile, frozen backbone | image-only, once → question- and loop-conditioned |
| SmartVL | token and compute treated separately | budget-token mask + layer/head gates | mask ignores question; no recurrence → both |

#### 6.2 Loop side (recurrent depth and early exit)

| Paper | Problem it solves | How | Leaves open → our use |
|---|---|---|---|
| varloop / Inkling-2 | depth effects confounded across checkpoints | one checkpoint, loops 1–5 | R user-chosen → chosen per input |
| Ouro | reasoning via depth in pretraining | looped LM, learned depth allocation | text only → multimodal + vision action |
| Mixture-of-Recursions | uniform depth per token | per-token routers, recursion-wise KV | pretraining-scale → post-hoc on frozen model |
| LoopFormer | loops collapse at other depths | time/step conditioning, shortcut consistency | no input-adaptive choice → input-adaptive |
| RecursiveVLM [039] | single-pass VLM reasoning | re-run decoder with feedback connector | fixed depth, no tokens → both adaptive |
| RR-VLM* | building looped VLMs is expensive | retrofit TinyLLaVA | little adaptivity → native looped model |
| LoopVL | parameter-efficient VLM | two shared stacks, fixed schedule | not depth-elastic → needs varloop |
| LoopZip [038] | repeated token cost in loops | cross-call selection + value correction, training-free | remove-only, fixed R → restore + exit |
| LoopLook | single-pass encoder perception | loop ViT window, question FiLM, learned exit | encoder loops, decoder fixed → decoder drives encoder |
| AdaLoop | question-blind encoding | loop frozen ViT span with question AdaLN, stability halting | heuristic halt, LM LoRA → learned halt, frozen decoder |
| AdaVSkip* | uniform visual compute per layer | routers skip attention/MLP for visual tokens | non-recurrent → recurrent |
| Running Fewer Loops | safety vs depth unknown | measure refusal vs loops (text) | text only → VLM + early exit |
| SafeBridge | depth-specific jailbreaks | depth-aware alignment (text) | text only → multimodal |

\* abstract-level only.

**Where we sit:** LoopZip (prune between passes) + Glance-ETD/AdaptVision (look again) + LoopLook (adaptive loops), joined by the **decoder's loop state** as the decision signal.

---

### 7. Known risks and open questions

| Risk / question | Where it gets answered |
|---|---|
| Can tokens be added mid-loop without breaking the model? | A3 test 3 → Gate G1 |
| Does early readout after pass r equal running R=r? | A3 test 1 |
| Is there headroom beyond noise? | A7 → Gate G2 |
| Thinking mode: skip or count? | A2 |
| Results are "this checkpoint" (no second elastic looped VLM) | state as scope; re-check January |
| Does pruning ever *improve* reasoning (noise reduction)? | vision-encoder session |
| Does early exit lower refusal in a VLM? | B7 safety |
| Concurrent work on varloop (released Nov 20) | weekly arXiv check |

---

### 8. Session starters

Use `docs/README.md` for copy-paste prompts to start focused sessions on: execution, vision encoder, looping and controller, safety.


## Reading brief — Adaptive Looped VLM (Proposal_v2)

2026-11-24. Evidence boundary: the proposal, the varloop model card, the earlier review notes, 15 P0 + 2 P1 corpus PDFs (page-numbered text; page = 1-based PDF page), 4 external papers read as arXiv HTML extractions (arXiv blocked for download; notes in `Papers/External_Fetched/`), and 10 cited papers checked at abstract level. Nothing here is a field-wide novelty claim.
> Status (Nov 29, 2026): history / literature snapshot closed to later experimental evidence. Since Nov 24/27, Set-B results and the controller review have updated the project evidence; use `README.md` and `../RESULTS.md` for current findings.

---

### 1. Cards

#### Pass 1 + SmartVL (full)

**StepPrune [059]** (arXiv 2609.13804, Sep 2026)
- Method: cross-modal pointer decoder selects visual tokens one at a time, conditioned on question and prior picks; learned STOP sets K (§3.1–3.2, pp.3–4).
- Acts: pre-LLM, after projector. Question-conditioned: yes (text jointly encoded, Eq.3, p.4).
- Budget: varies per input, **learned** (STOP); λ=0.03 length penalty sets the mean (Eq.10, p.5; §4.6, p.11).
- Trained: encoder, pointer decoder, denoiser, START/STOP. Frozen: ViT, projector, LLM (p.6). Objective: answer CE + expected length, noise-gated surrogate; **not RL**.
- Headline: LLaVA-1.5-7B, 88.9% pruned → 94.6% retention (Table 1, p.8); prefill 59.95→40.05 ms (§4.4, p.9).
- **Matched-mean adaptive vs fixed K: −0.57 to +0.90 pp** across 6 benchmarks (Fig.3c, p.10).
- Takes: "learned per-input visual budget with frozen decoder." Leaves: depth axis; recurrence. Its Fig.3c also calibrates expectations for H1/H3: realized per-input allocation gains are ≲1 pp.

**LoopZip [038]** (arXiv 2611.22728, 17 Nov 2026)
- Method: training-free; VisionZip-style aggregation N→K0 before backbone, then token selection from mean instruction attention over the **first two calls of a shared layer**, value correction fitted to both calls' outputs, compaction to K1 for later calls (§3.2–4.5, pp.2–5; Fig.3 p.4).
- Acts: pre-LLM + **inside the loop, across passes**. Question-conditioned: yes (instruction attention).
- Budget: externally supplied average pruning ratio; **fixed loop schedule**, no learned K or R (§3.1, p.2).
- Trained: nothing. Backbones: LoopVL-1B and **SenseNova-Loop-9B-Preview** (middle 24 layers ×2, fixed; §5.1, p.5).
- Headline: LoopVL-1B 50% pruning 60.58→59.02 avg, 97.16% rel. (Table 1, p.6); 2.01–2.47× end-to-end, −58% peak memory at 8192 tokens (§5.3, p.7). Token importance shifts across calls (Fig.2a, p.3).
- Side result that matters: **SparseVLM is among the weakest selectors in looped VLMs** (87.5% / 90.9% rel. at 50%, Table 1 p.6).
- Takes: "visual compression in a looped VLM." Leaves: variable R; per-item allocation; k×R interaction.

**TPRL [061]** (arXiv 2603.13394, Mar 2026)
- Method: autoencoder-compressed state + query embedding → policy outputs per-token keep probs; multi-step at training, **one-shot threshold τ at inference** (§3, Eq.16, p.7; p.8).
- Acts: pre-LLM. Question-conditioned: yes (q in state, p.5). Budget: per-example via threshold; τ tuned to hit an average.
- Trained: policy (BC init → PPO), **and the LLM in the headline**; frozen-LLM ablation separate (Table 5, p.12). Reward: score improvement + compression (Eq.4–6, p.5).
- Headline: LLaVA-1.5-7B, 192* tokens → 99.3%, −54.2% FLOPs (Table 4, p.13; Table 1, p.11). Frozen vs fine-tuned: 98.8 vs 99.6% VQAv2 (Table 5, p.12). PPO ≈ GRPO ≈ MAPO (Fig.3, p.13–14).
- Takes: "RL, question-conditioned token budget." Leaves: depth axis.

**AdaptMerge [007]**
- Method: training-free merging in ViT path (diversity, ρ=0.05) and after projector by text relevance (τ=0.15) using the jointly-trained SigLIP text encoder (§3, pp.3–5).
- Acts: encoder + connector. Question-conditioned: yes. Budget: varies per input, set by thresholds (not learned).
- Trained: nothing. Headline: Gemma-3-4B AI2D 68.10→65.12 at 7.91→5.12 TFLOPs (Table 1, p.6).
- **Cost lesson:** vision encoder 0.532 s vs LLM 0.172 s per sample on Gemma-3-4B (Table 2, p.7) — post-projector pruning cannot touch the dominant term.
- Takes: frozen, query-aware variable-count reduction. Leaves: depth axis.

**GRIP-VLM [053]** (arXiv 2605.13375, May 2026)
- Method: FiLM budget-aware scorer (inputs: token reps, current and target ratio), SFT distillation warm-up then GRPO, G=16 (§4, Eq.6–7, pp.8–9).
- Acts: encoder-side pre-LLM or decoder-side. Question-conditioned: only implicitly (decoder variant reads LLM hidden states); explicit question input not documented.
- Budget: **supplied**. Trained: scorer only; LLM frozen (p.10). Objective: SFT then GRPO with task + over-budget reward.
- Headline: 64 tokens encoder+RL 94.14% vs decoder+RL 90.71% (Table 1, p.10). **RL over its own SFT: +1.0–1.5 pp (decoder), +0.1–0.4 pp (encoder)** (Table 1, p.10).
- Takes: "GRPO scorer with frozen backbone." Leaves: budget choice; depth.

**SmartVL** (external, arXiv 2607.20357, Jul 2026; HTML read, no tables in HTML)
- Method: budget token in ViT input → Gumbel-sigmoid token mask; budget token in prompt → per-layer (L) or per-head-group (LH) gates after P full prefix layers; differentiable FLOPs estimator (§3.1–3.3, Eq.5–10).
- Acts: inside ViT (mask) + inside decoder (layer/head skip). **Question conditioning: token mask NO (image + budget only, §3.1); compute gates indirectly via prefix attention (§3.2).**
- Budget: **supplied** target b, sampled at training; allocation per input. Trained: LLM, projector, controllers. Frozen: ViT. Objective: supervised + FLOPs penalty; not RL.
- Headline: LLaVA-1.5-7B VQAv2 @50% FLOPs 74.4 vs AdaLLaVA 67.9, vs AdaLLaVA-PruMerge 74.5 (§4.2); TextVQA @50% 54.4 vs 29.8.
- **§4.4 / Fig.6: manual token-ratio × compute-ratio grid; POPE best at T=0.8,C=0.5; VQAv2/TextVQA at T=0.9,C=0.8 (7 TFLOPs); "no single configuration … optimal" across tasks.** Prefill-only; decode named as open; no wall-clock.
- Takes: joint token + compute allocation; dataset-level token×compute grid. Leaves: weight-shared recurrence; item-level causal analysis; frozen decoder.

#### One line each

| Paper | Line (anchor) |
|---|---|
| InstructBLIP [019] | Instruction-aware Q-Former, ViT+LLM frozen, fixed 32 queries; instruction-awareness GQA 48.4 vs 45.9 (Table 2, p.7). Takes question-conditioned frozen-decoder connector. |
| Matryoshka M3 [013] | Nested pooled scales, LLM fine-tuned. **Per-item oracle over 5 scales: MMMU 50.44 vs ~34–36 single-scale; POPE 94.29 vs ~87** (Table 2, p.6) — oracle inflation precedent. |
| LLaVA-Mini [027] | Text pre-fusion + 1 visual token; VQAv2 77.6 vs LLaVA-1.5 78.5 (Table 1, p.7); decoder trained after alignment. |
| InternVL3.5 [043] | ViR router 256/64 tokens per tile, router-only stage with frozen backbone; 80.2→79.8 avg (Table 17, p.24); 2.71→10.97 throughput is DvD+ViR combined (Table 18, p.24). |
| RecursiveVLM [039] | Whole decoder re-run with feedback connector, per-pass CE, backbone trained; pass-2 62.60 vs 58.60 (Table 1, p.6); more depth can hurt (Table 6, p.8). |
| AdaptVision [051] | Low-res + RL crop tool, policy fine-tuned; 33% tokens at 97.9% (Table 1, p.6). |
| Glance-ETD [054] | Question evidence scorer at 5% budget; frozen scorer 82.0 vs self-distilled 91.6 retention; OCRBench 590 vs 848 dense (Table 1, p.6). |
| HQAP [055] | Training-free; image complexity sets K, question sets allocation; adaptive vs fixed **97.8→98.0** (Table I, p.5). |
| MVP [056] | Frozen-VLM question pruner; fixed-64 96.38% vs threshold-variable mean 63.7 → 94.42%; TextVQA 56.3→43.6 (App. Table 6, p.14). Variable K can lose to fixed K. |
| TOP-RL [060] | PPO pruning inside decoder layers; 192/576 → 97.6% (Table 1, p.6); weak cross-task transfer (Table 4, p.7). |
| SparseVLM [050] | Training-free, text-raters' attention inside LLM + recycling. Weak in looped VLMs (LoopZip Table 1, p.6). |
| CRISP [052] | Pre-LLM: cosine of projected visual tokens vs LLM input embeddings of extracted nouns, then diversity fill; CLS-attention fallback (§III-B/C, p.3); up to 99.5% retention (p.1). ≈ the proposal's "text-sim" selector. |
| LoopLook (ext.) | Loops ViT layers with question FiLM + learned exit, LLM frozen; **fine-grained tasks get more encoder loops** (V* 2.62 vs POPE 1.28, Fig.5); Qwen2.5-VL-3B avg +4.6 (Table 1). |
| AdaLoop (ext.) | Loops frozen ViT span with question AdaLN, deep supervision, answer-stability halting; LM LoRA-trained; Qwen ID 60.0→64.6 over single-pass (Table 1). |
| LoopVL (ext.) | 1B, two 16-layer shared stacks, H2L3 schedule; **each schedule trained separately; off-schedule inference collapses** (MMStar H2L3 63.47 → H4L3 24.00; Table 4, §5.3). |

---

#### Added Nov 27, 2026: the two papers behind the controller halves

| Paper | What it does | How we use it |
|---|---|---|
| Ouro | Looped language model, text only, with a learned exit / stop gate; more depth helps reasoning (unverified beyond this line) | Ouro half: a gate after each pass decides stop / loop (controller_roadmap Phase 5) |
| AdaptVision (arXiv 2512.03794) | Starts at low resolution, requests crops via a tool; RL with DTPO and an LLM judge; trains on Senqiao/VisionThink-Smart-Train; about 33% of tokens at 97.9% of accuracy | AdaptVision half: decide when to ask for more image instead of looping (Phase 6) |

- Related, to verify: attention-based visual-token selection papers look related to Phase 4c (key-patch maps from the model's own attention). Not read; do not cite yet.

---

### 2. Novelty verdict (§9.1 contributions)

| Contribution | Verdict | Evidence |
|---|---|---|
| (1) k×R grid on one set of looped weights | **Partly taken** | SmartVL Fig.6 does a token×(non-recurrent) compute grid at dataset level and reports task-dependent optima. LoopZip compresses tokens in looped VLMs at a fixed schedule. Varloop card / LoopVL Table 4 sweep R at full tokens. No paper found crossing variable *weight-shared* R with k. Open only in that narrow form, and time-sensitive (model released Nov 20). |
| (2) H2 substitution (reasoning vs perception) | **Partly taken (dataset level) / open (item level)** | SmartVL Fig.6, Matryoshka Table 2 (dataset-level token bias), LoopLook Fig.5 and AdaLoop (perception-heavy tasks want more *encoder* loops). Open: item-level, non-circular labels, decoder recurrence specifically. |
| (3) Controller (H3) | **Taken** | Learned per-input k with frozen decoder (StepPrune); joint token+compute (SmartVL); RL budget/pruning (TPRL, GRIP-VLM, AdaptVision, VisionThink, AdaVSkip). Full-table training is weighted classification. |
| (4) Safety on both axes (H4) | **Partly taken** | Loop axis, text: Running Fewer Loops, SafeBridge. Token axis, VLM: Token-Pruning-Induced Vulnerabilities. Open: joint, multimodal, capability-conditioned, GUI injection. |

---

### 3. Three strongest reviewer objections

1. **"This is one checkpoint, and it cannot generalise."** Varloop was post-trained at R=3, and the card warns of unpredictable behaviour at other R. No second depth-elastic VLM exists in what I read: LoopVL collapses off-schedule (Table 4), and SenseNova-Loop runs a fixed 2× schedule (LoopZip §5.1, p.5). Any k×R surface confounds "looping" with this checkpoint's 1:2:6:2:1 training mix, and §9.5's own remedy (a second backbone) has no viable candidate.
2. **"The headroom is noise, and the controller gain will be within error bars."** A per-item oracle over 15 binary cells is an OR over noisy outcomes. Matryoshka's 5-scale oracle already adds about 16 points on MMMU (Table 2, p.6). Realised adaptive gains in the closest work are ≤0.9 pp (StepPrune Fig.3c), 0.2 pp (HQAP Table I) or negative (MVP App. Table 6). RL over supervised is ≤1.5 pp (GRIP Table 1). Against ±3-point CIs at n=1000, H1 can pass spuriously and H3's gap-closed ratio has an ill-conditioned denominator.
3. **"The cost model is wrong for this model."** Thinking adds 100–400 decode tokens and changes with k and R, so prefill FLOPs (§1.1) are not the cost. SmartVL itself names decode as unsolved. Post-projector pruning saves no ViT cost, and the ViT can dominate (AdaptMerge Table 2, p.7) at 7,676 tokens per image. With prelude+coda ≈2.4B against the core's 1.0B per pass, the 3×5 grid has few iso-cost pairs, so H2's iso-FLOP comparison has little to compare.

---

### 4. Corrections

**Proposal_v2**
- §2.2 novelty matrix: SmartVL "text-conditioned: Yes" is wrong for the token mask, which uses the image and budget only (§3.1). Only the compute gates see the question, indirectly.
- §2.3: "SmartVL: POPE prefers tokens, TextVQA prefers compute." Fig.6 shows TextVQA/VQAv2 move to *both* high (T=0.9, C=0.8). It comes from a manual grid ablation, not the learned controller.
- §2 omits StepPrune, LoopZip, TPRL, GRIP-VLM, AdaptMerge, LoopLook, AdaLoop and LoopVL. All of them bear directly on the claims.
- §1.3 frames the safety priors as opposite *across* axes. On the loop axis alone they conflict: SafeBridge reports attack success *rising* at deeper loops. Varloop's own card shows StrongREJECT at 98.8 at 1 pass against 98.2 at 3 (range 98.2–99.4 across R) and FORTRESS-adversarial flat at 89.0–90.4, so "fewer loops removes refusal" may not transfer to this model.
- Running Fewer Loops reports that per-request depth selection does not recover refusal. A (k,R) controller is a per-request depth selector, so this bears directly on H4.
- AdaVSkip "text-conditioned … GRPO": neither is in the abstract. Unverified.
- TL;DR contribution (3) "reward-trained controller" contradicts §9.1 ("weak novelty") and §13.2 (Dec method is not RL).
- §1.4 "loop count set via text_config — Verified": your Nov 24 notebook shows it was ignored.
- Venues (ICML/ICLR/NeurIPS) for Token-Pruning Vulnerabilities, VPI-Bench, LoopFormer, MoR and VisionThink are not stated on arXiv. Unverified.

**Earlier review** (incorporated in `docs/reference/literature.md`)
- It treats LoopVL as a candidate backbone "after validation". The paper already shows it is not depth-elastic (Table 4), so it is not usable for R sweeps.
- It never mentions SenseNova-Loop-9B (in LoopZip), the only other open looped VLM in the corpus.
- Page anchors are off by 1–2 pages in places: TPRL Table 1 is p.11 (review: p.9) and Table 5 is p.12 (review: p.11); StepPrune Table 1 is p.8 (review: p.7); TOP-RL Table 1 is p.6 (review: p.5).
- It misses SmartVL Fig.6, the closest existing result to the k×R grid.

---

### 5. Not verified

- External papers: read as HTML extractions, not PDFs. SmartVL has no table numbers in HTML. LoopVL §6–8 and appendices are unread. LoopLook and AdaLoop were read up to ~100k characters.
- The 10 cited papers: abstracts only. RR-VLM details (layers 4–9, ×6, 60B tokens, KL-exit, a sampled-depth variant) are unverified, which matters because §9.5 names RR-VLM as a second backbone.
- Whether SenseNova-Loop-9B supports variable loop counts: only LoopZip's description was read.
- Pass 2/3 papers: headline numbers confirmed on the cited pages, not full reads.
- Not read: Literature_Review.md (beyond overlap), the Inkling-2-Mini article, the MiniCPM-V card, and the HF blog behind the text_config claim.
