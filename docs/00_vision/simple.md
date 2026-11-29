# AdaLoop-VLM in simple words (Nov 27, 2026)
> Status (Nov 29, 2026): history / plain-language snapshot. Since Nov 27, Set-B comparisons are complete and the current next decisions are in `../STATUS.md`; this stage table is not a live tracker.

## The idea
We use a vision-language model (TML-d24-varloop, "Inkling varloop") whose middle 12 layers can run **1 to 5 times**
(loops, R). More loops = more "thinking" but more compute. We can also **drop image tokens** (DivPrune keeps 25%, 50%
or 100%). Fewer tokens = cheaper, but detail may be lost.
**Goal:** per question, spend only the compute it needs. Easy questions stop early with few image tokens; hard ones
loop more or ask for the full image. Two papers inspire the two halves: **Ouro** (stop looping early) and
**AdaptVision** (ask for more image when needed). Baseline: the released model at its default (100% tokens, R = 3)
and the best fixed setting at the same cost.

Running example: a photo of a shop, question "What does the sign say?"

## Stages S0–S17

| Stage | What it does | Example | State |
|---|---|---|---|
| S0 Setup | Load the model; set loops; drop tokens | Answer one question at R = 3 | Done |
| S1 Data + scoring | Load GQA, TextVQA; split; grade answers | "kraft" vs gold "kraft" → right | Done |
| S2 Answer format | Thinking off, short answer, 768 px image | "ANSWER: kraft", not a paragraph | Done |
| S3 / S3b Checks | Dropping 0% changes nothing; pass 3 of a 5-loop run = a fresh 3-loop run | Same answer, bit for bit | Done |
| S4 Pruning methods | Four ways to drop image tokens + controls | Keep 25% of the photo's patches | Done |
| S5 Pick pruning | Compare at 25 / 50 / 100% | **DivPrune** won | Done |
| S6 Cost model | FLOPs and KV-cache memory per setting | R = 3 full image = 1.0; R = 1 at 25% = 0.39 | Done |
| S7 The grid (dataset) | Every question at 15 settings (3 image sizes × 5 loops): right/wrong, cost, internal signals | Sign: wrong at R = 1, right at R = 2..5 | Main grid done; new tasks in progress |
| S8–S10 Post-training | Teach the model to cope with fewer tokens | Read the sign from 25% of patches | After Dec 3 |
| S11 Decision tree | Every path a controller could take, with its outcome | "50% → loop → stop at R = 2: right, cost 0.6" | Built (v1) |
| S12 Controller | Small network: after each loop, stop / loop / ask for full image | Sees the state after pass 1, says "loop" | v1 failed; redesign |
| S13 Baselines | Best fixed setting, early exit only, choose up front, best R per task, random, oracle | "Always R = 1 at 50%" at the same cost | Built; best-R-per-task to add |
| S14 Analysis | Accuracy at half cost vs baselines, with confidence intervals | Controller 60 vs best fixed 58 at cost 0.5 → claim | Ran for v1 (no win) |
| S15 Ablations | Remove one part at a time | Controller without the hidden state | Later |
| S16 Results notebook | Paper tables + figures from saved data | — | Later |
| S17 Reproduction | Clean package to rerun the headline | — | Later |

## How S11–S14 are done now (`docs/03_training_adaptor/controller_roadmap.md`)
v1 failed: it saw only easy questions and could not start at full image. One problem at a time:

| Phase | What | Example | State |
|---|---|---|---|
| 1 Tasks + verifiers | Many task kinds, each with a reliable grader | Pointing: right if the tap is inside the box | Done (32 tasks) |
| 2 Loops at full image | Which tasks gain from loops? | Pointing 19 → 53% from R1 to R3; yes/no no gain | Mostly done |
| 3 Image size × loops | Add 10% and 75% | 25% + R = 4 vs 50% + R = 3? | Partly |
| 4 Look inside the loop | Hidden state + attention per pass, one sample per task | Where does it look at pass 1 vs pass 3? | Done (11 tasks) |
| 4b / 4c Grounding | Is "looking at the right spot" the stop signal? Which patches are key? | 8× chance attention on the sign → right answer? | Script ready |
| 5 Loop gate (Ouro half) | Train stop / loop at full image | Stop at R = 1 for yes/no, loop to R = 3 for pointing | Next |
| 6 Image vs loops (AdaptVision half) | When to ask for more image instead of looping | Documents: more image; puzzles: loop | After 5 |

## What we know so far
- Loops help pointing, reasoning, counting, multi-image and agent tasks, up to R = 3; not yes/no, charts, documents.
- Documents, charts and pointing need the full image more than more loops.
- Most plain QA questions need no decision (always right or always wrong).
- The layer-17 hidden state predicts whether the answer is right (AUROC 0.76–0.82).

## The claim, if it works
On a looped VLM, a small gate reading the model's own hidden state saves compute (stop early, ask for more image
only when needed) at the accuracy of the best fixed setting at the same cost, or better.
