# Controller roadmap, step by step (Nov 27, 2026; Vedaang's plan)

One problem at a time. Pruning = DivPrune. All runs: frozen TML-d24-varloop, thinking off unless a phase says otherwise.

## Phase 1: task catalog + verifiers
- One table: dataset | task type | single-turn / multi-turn / multi-image / agentic | answer type | verifier | HF id,
  licence, size | eval-image overlap check | status.
- Every task needs a rule verifier (exact, number with cleaning, mc letter, yes/no, ANLS, OCR contains, point-in-box,
  action match). LLM judge only for free-form, kept out of training until the judge passes validation on hand labels.
- Spot-check per dataset: 10 "wrong" answers next to gold before its labels are used (the ChartQA format bug).
- Categories wanted: plain QA, documents/OCR, charts/tables, math/reasoning, puzzles, spatial, pointing/GUI,
  multi-image, **multi-turn conversation**, **agentic multi-step (tau-bench / SWE-bench style, for VLMs)**.
- Agentic tasks run offline: recorded episodes, gold history teacher-forced, each step graded. Live environments
  (OSWorld, VisualWebArena, AndroidWorld) are out of scope before Dec 3.

## Phase 2: baselines at 100% tokens, loops R = 1..5
- Per task: accuracy at R = 1..5; for multi-turn and agentic also per turn / step and per conversation; tokens and KV
  cache per conversation.
- Screening at 32 items per task; then 128 items on the tasks that show a loop effect.

## Phase 3: DivPrune at k = 10, 25, 50, 75% × R = 1..5
- Adds k = 10% and 75% cells to the existing 25/50/100 (separate config, main grid hash unchanged).
- Output: per task, accuracy over the (k, R) grid.

## Phase 4: inside the loop, one sample per task (notebook 03_training_adaptor/02_loop_inspection)
- Layer-17 last-token hidden state per pass, differences between passes, logit-lens answer + KL per pass,
  attention on the image per pass (overlay), which image patches still change.
- Embedding distribution across the 5 passes (notebook 03_loop_signals, all items, per task).

## Phase 4b: grounding hypothesis (Vedaang, Nov 27)
"If after pass p the shared block attends to the right image region, strongly enough, the final answer is right."
Per item: gold region G (answer box), visual patches V. Per pass p, layer 17 (also 10, 14), per head and head-mean,
at the last prompt token and at the answer tokens:
- AIR_p = sum_{i in G} a_{p,i} / sum_{i in V} a_{p,i}  (share of image attention in the region)
- lift_p = AIR_p / (|G| / |V|)  (1 = chance; how strongly it focuses there)
- align_p = cos(h_p, mean_{i in G} z_{p,i}) - cos(h_p, mean_{i in V\G} z_{p,i})  (last-token state vs region patch states)
- concentration: entropy over patches; stability: JS(a_p, a_{p-1})
- labels: y_p = correct after the LM head at pass p; fix_p = wrong at p, right at a later pass
Tests: AUROC of AIR / lift / align for y_p; does AIR rise across passes on needs-loop items; a threshold rule.
At inference G is unknown, so G is privileged information: train the gate to predict AIR / lift from h_p as an
auxiliary target, and stop on predicted grounding + stability. Gold regions: ScreenSpot, V*, AndroidControl now;
Visual-CoT (key-region boxes for TextVQA, DocVQA, GQA, VSR, ... train images), GQA scene graphs, TextOCR later.
Attention sinks are removed before AIR is computed.

## Phase 5: the loop gate (the Ouro half)
- A small gate after each pass of the shared block decides stop / loop, like an MoE router decides experts.
- Train on the Phase-2 data at 100% tokens; inputs: the hidden state + "answer still changing".
- Compare with fixed R = 1/2/3 and the "stop when the answer stops changing" rule, at equal cost.

## Phase 6: vision tokens vs loops (the AdaptVision half)
- Per task, from the Phase-3 grid: does fewer tokens + more loops recover accuracy
  (e.g. 50% at R=3 vs 25% at R=4/5)? Map pruning vs loop trade-off across tasks.
- Only then design and train the "ask for more image" action (upfront choice and/or LOOK; zoom loop task).

## Then
- Prereg sentence, freeze, test set once, paper.
