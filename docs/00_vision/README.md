# AdaLoop-VLM: vision

## Problem
A vision-language model normally spends the same visual and decoder compute on every question. Some questions need more visual detail; others benefit from more reasoning passes. Fixed image-token and loop budgets cannot respond to either need.

## Idea
AdaLoop-VLM uses the shared recurrent block of a vision-language model. After each pass, the loop state chooses one of three actions:

- **Exit** and answer.
- **Loop again** to reason more over the current visual evidence.
- **Look again** by restoring visual tokens or acquiring a more useful view.

The research measures accuracy against FLOPs and measured latency, and evaluates safety. Controller-feature computation is included in the cost.

## Research questions
1. Which tasks improve with more passes, and how much do those passes cost?
2. When does reducing visual tokens preserve accuracy, and can more passes compensate?
3. Can the model's own pass state select exit, loop, or look better than fixed budgets and simple rules?
4. Can post-training make compressed inputs more reliable, and can a question-aware encoder or joint training improve the trade-off?
5. How do token budget and loop depth affect safety, conditional on capability?

## Five phases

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

## Dec 3 paper and full project
The Dec 3 submission focuses on the frozen-model MVP: setup, data/scoring, loop and pruning measurements, cost, controller baselines and analysis (S0–S7 and S11–S17 as applicable). It does **not** claim completed PT-1/2/3, QAFE, joint reinforcement learning, or safety results. The full project in `../IMPLEMENTATION.md` extends the study with those post-training and safety phases. The MVP may report negative or exploratory controller findings; it must not present an unverified controller gain as established.

## Evidence boundary and evolution
The Nov 24 framing established the scientific motivation and literature gap. Since Nov 27, the design distinguishes the frozen-model controller stages from PT-1 LoRA, and evidence has expanded to Set-B looping/pruning comparisons. The Nov 29 handoff records those runs as complete, while phase 03/04 notebook audit and execution remain outstanding. Detailed numbers and caveats are in [RESULTS](../RESULTS.md); live state is [STATUS](../STATUS.md).

## Vision notes
- `vision_and_findings.md` — living research synthesis; current sections are dated, earlier framing is retained as history.
- `archive/2026-11/docs/00_vision/simple.md` — Nov 27 plain-language snapshot; historical status table, not the live tracker. History.
- `reading_brief.md` — Nov 24 literature evidence snapshot; keep its evidence boundary and page-specific claims.