# Presentation guide (10-minute video)

This file is all you need to build the slides. Every number here is in the paper and comes from a saved result file.
Paper: [main.pdf](report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/main.pdf).
Slide figures (PNG, 200–250 dpi): [figures/png/](report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/figures/png/).
Caption and data source of each figure: [figures/CAPTIONS.md](report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/figures/CAPTIONS.md).

Course rules for the video: 10 minutes; every team member appears and speaks; link (YouTube unlisted or GT
MediaSpace) goes on page 1 of the report; test it in a signed-out browser.

## 1. The problem in one minute

A vision-language model (VLM) spends compute in two places:

```
image ──► vision encoder ──► visual tokens ──┐
                                             ├──► language model ──► answer
question ──► text tokens ────────────────────┘
          "LOOK" cost: how many visual tokens    "THINK" cost: how many layers run
```

Today every question gets the same budget. An easy question ("is there a dog?") pays as much as a hard one.
Our model, **TML-d24-varloop** (Thinking Machines Lab, Nov 2026), is the variable-loop research twin of
**Inkling 2 Mini**, a released looped model that always runs 3 passes. Its decoder has a block of 12 layers with
shared weights that can run **R = 1 to 5 times** ("loops"). So we can turn two knobs without retraining:

- **k** = fraction of visual tokens we keep (look less)
- **R** = number of loops (think more)

**Question:** how do the two knobs trade accuracy for compute, and can a cheap policy pick them per question?

## 2. What we planned vs what we did

| Proposal (Oct 1) | What we did | Why |
|---|---|---|
| Question-aware patch selection + Matryoshka embedding depth | Visual compression (8 methods) + native loop depth R | The looped model gives a depth knob with no retraining; Matryoshka needed nested training we could not afford |
| Success rule: within 2% of full-image accuracy at lower visual FLOPs | Kept the rule unchanged, tested 3 readings of "2%" | Preregistration is graded on commitment |
| Learned controller | 4 trained policies + training-free rules, all at matched compute | — |

## 3. Model and method (diagram)

![architecture](report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/figures/png/fig_architecture.png)

- Blue boxes = "look" cost. **Resizing** the image (lowres) cuts vision-encoder cost. **Pruning** tokens after the
  encoder (DivPrune, VisionZip, …) cannot: the encoder already ran on the full image.
- Orange = "think" cost. 24 decoder layers = 4 blocks of 6. Prelude (layers 1–6) runs once; the shared core
  (layers 7–18) runs R times; the coda (19–24) runs once. Every pass reads the prelude output; later passes also read
  the previous pass's output (the "message") through a learned gate. Each extra loop adds about 1B active parameters.
  MoE: 8 of 128 experts per token; 26.4B total, 3.4B active at one pass.
- **How it was trained matters:** passes were sampled 1:2:6:2:1 for R = 1..5 in mid-training, and post-training
  used R = 3 only. This is why gains stop at R = 3, and the developers warn the model "may behave unpredictably at
  pass counts other than 3". Early-exit policies must run the model at depths it saw less in training.
- Green = adaptive policies: stop early, or choose (k, R) before decoding.
- Cost per item = vision FLOPs + decoder FLOPs (+ any extra passes a method needs). We also measure latency.

Data: 29 datasets × 32 items = **928 items** (OCR, documents, charts, math, counting, GUI pointing, …). Every
method is scored on the same items; 95% confidence intervals by paired bootstrap. All results are on the
development split (exploratory).

## 4. Experiments in order: what, why, what we learned

| # | Experiment | Why it matters | Result | Figure |
|---|---|---|---|---|
| 1 | Loop depth R = 1..5, full image | Does thinking longer help? | **+8.3 points** from R1 to R3 [5.8, 10.9]; nothing after R3 (matches the R = 3 training focus); pointing/reasoning/math gain most | `fig_loops` |
| 2 | 8 compression methods at k = .25/.5/.75 | Which way of looking less works? | **Resize wins**: +5.7 points over DivPrune at k = .25; question-scored pruning is no better than random | `fig_compression` |
| 3 | Joint k × R grid + Pareto curve | Can loops buy back lost pixels? | Partly: +8.5 points from R1 to R5 at k = .75, but never back to the baseline | `fig_pareto`, `fig_heatmap` |
| 4 | Preregistered rule | Did we meet our goal? | **No**, under every reading. Closest: resize .75 at R5, −2.2 points [−4.6, 0.0], and it costs 27% more total FLOPs | `fig_pareto` (b), paper Table 2 |
| 5 | Latency | Do FLOPs savings become speed? | No: latency follows R; a 78% vision-FLOPs cut saves 4% time | `fig_heatmap` (c) |
| 6 | Evidence oracle (model's own attention) | Is the right 25% of tokens enough? | Yes: DocVQA 93.8% (full 90.6%). Deployable selectors reach 47–63% | `fig_evidence_qafe` (a) |
| 7 | QAFE foveation (thumbnail + crop) + ablations | Can a crop add detail cheaply? | No: thumbnail does the work; no variant beats resize | `fig_evidence_qafe` (b, c) |
| 8 | Stop rules + linear stop heads (3 seeds) | Can we stop early when done? | No win at matched FLOPs; heads do not transfer to new tasks | `fig_policies` (a) |
| 9 | Upfront router (3 seeds) | Can we pick (k, R) before decoding? | Ties best fixed; "best setting per task" does as well | `fig_policies` (b) |
| 10 | Depth fine-tuning (LoRA) + standard control | Can training make loops adaptive? | Gain equals the standard fine-tuning control → no depth effect | `fig_depth_sft` |

**Why the policies fail (the key insight):** a stop rule must know whether the *next* loop will fix a wrong
answer. A linear probe on the model's state tells us if the *current* answer is right (AUROC 0.78) but not if another
loop will fix it (AUROC 0.54, CI includes chance). After removing batch noise, the per-question depth headroom is only
3 points. And the model was post-trained only at R = 3, so stopping early uses depths it was trained on less.

## 5. Three contributions (say these on the "contributions" slide)

1. **A controlled map of looking vs thinking** on one set of looped weights: 8 compressors × 3 budgets × 5 loop
   counts × 29 datasets, with vision FLOPs, total FLOPs and latency kept separate.
2. **Where the headroom is:** privileged oracles show a 25% token subset and a per-question depth exist that
   beat fixed settings; deployable methods do not find them.
3. **A negative result for cheap adaptive policies:** stop rules, linear stop heads and an upfront router tie or lose
   to the best fixed setting at matched compute; variable-depth fine-tuning gains no more than a standard fine-tuning
   control.

## 6. Key numbers (verified)

| Claim | Number | Source file |
|---|---|---|
| Baseline (full image, R3) | 62.3% [59.6, 65.0] | `execution_results/tables/final_dec02/macro_setB_cells.csv` |
| Loops R3 − R1 | +8.3 [5.8, 10.9] | `paired_differences.csv` |
| R5 − R3 | −0.2 [−1.7, 1.3] | `paired_differences.csv` |
| Resize − DivPrune, k = .25, R1 | +5.7 [3.1, 8.3] | `paired_differences.csv` |
| Text-mean − random, k = .25 | −3.3 [−5.8, −0.8] | `paired_differences.csv` |
| Preregistered rule | not met (all 21 checks fail) | `prereg_verdict.csv` |
| Latency R1 → R5 (median) | 0.36 s → 1.20 s | `latency_b1.csv` |
| Keymap oracle, DocVQA | 93.8% vs full 90.6% | `inara_pull/nov30/tables/final_nov30/evidence_v2_accuracy.csv` |
| Linear stop head B vs fixed R3 | +0.5 [−1.5, 2.4]; unseen tasks −5.8 [−9.1, −2.6] | `docs/RESULTS.md` §8b |
| Router vs best fixed (cap 0.5) | +0.7 [−0.8, 2.1] (no-question variant) | `inara_pull/dec02/router/compare.csv` |
| Batch-noise spread (seed stand-in) | SD ≤ 0.96 points; 2–3% of answers change correctness | `rerun_spread.csv` |
| Compute used | ≈ 113 GPU-hours (A40 + H200) | `gpu_hours.csv` |

## 7. Limitations (one slide; say them plainly)

- Development split only; 32 items per dataset; oracles are in-sample.
- One backbone, post-trained only at R = 3; compressors are host-model adaptations of published methods (some ported from the authors' code).
- Latency from 2 items per dataset; no k = .75 latency.
- Fine-tuning runs small, one seed. The learned exit gate (two short runs) finds a weak per-question signal (AUROC 0.62) but does not beat fixed depth.

## 8. The slide deck

Main deck (Dec 3): a Claude Slides artifact, https://claude.ai/artifact/NBLFyWjyvvxCiaCB8XVi7g (private until
shared; 20 main slides + 4 backup; speaker notes on every slide with time, speaker and click cues; exports to
PowerPoint or PDF from its Share menu). It follows the course's suggested structure; each slide shows its segment:

| Segment (course time) | Clock | Slides | Speaker |
|---|---|---|---|
| Motivation (1.5 min) | 0:00–1:30 | Title, Today, "Same compute?", Pays twice | A |
| Background (1.5 min) | 1:30–3:00 | Two ways to look less, Two dials (model diagram) | A |
| Method (3 min) | 3:00–6:00 | Three questions + rule, Test bed, Cost accounting, Policies diagram | B |
| Results (2.5 min) | 6:00–8:30 | At a glance, Findings 1–4, Finding 5 (headroom + policies) | C |
| Analysis & conclusion (1.5 min) | 8:30–10:00 | Why policies fail (B), We also trained (C), What worked / didn't / next (A), Close (all) | B, C, A |
| Backup | — | Real examples, headroom detail, policies detail, capability heatmap | — |

The Beamer deck below is the older order (kept as an offline backup).

Beamer version: [`presentation/slides.pdf`](presentation/slides.pdf) (22 slides, click-by-click builds) and
[`presentation/slides_notes.pdf`](presentation/slides_notes.pdf) (each slide with its speaker notes: who speaks, time,
numbered beats per click). Source: [`presentation/slides.tex`](presentation/slides.tex) (Beamer, metropolis theme;
figures come straight from the paper's `figures/` folder). Build commands are at the top of `slides.tex`.
Style follows the reference talk: a question slide opens each section, one idea per slide, big numbers and cards,
a one-line takeaway at the bottom. The notes assign speakers A, B, C; swap in names.

## 8b. Earlier slide plan (superseded by the table in §8)

| Time | Slide | Content | Figure | Speaker |
|---|---|---|---|---|
| 0:00 | 1 Title | Title, team, one-line question | — | A |
| 0:20 | 2 Motivation | Look cost vs think cost; same budget for every question | ASCII diagram §1 | A |
| 1:00 | 3 Our knobs | k and R on one looped model (Inkling 2 Mini's variable-loop twin); proposal → what we did | `fig_architecture` | A |
| 1:30 | 4 Background | Token pruning vs resize; looped decoders (prelude / gated core / coda; trained mostly at R = 3); cost = vision + decoder | `fig_architecture` | A |
| 3:00 | 5 Setup | 928 items, 29 datasets, paired CIs, preregistered rule | — | B |
| 3:30 | 6 Method: policies | Stop rules, linear heads, router, depth SFT; matched-compute scoring | — | B |
| 5:00 | 7 Result 1 | Loops help then saturate | `fig_loops` | B |
| 5:40 | 8 Result 2 | Resize beats pruning; latency follows R | `fig_compression`, `fig_heatmap` (c) | C |
| 6:20 | 9 Result 3 | Pareto + preregistration not met | `fig_pareto` | C |
| 7:00 | 10 Result 4 | Oracles show headroom; QAFE | `fig_evidence_qafe` | C |
| 7:30 | 11 Result 5 | Policies tie fixed; depth SFT = standard SFT | `fig_policies`, `fig_depth_sft` | A |
| 8:30 | 12 Why | Correct-now is predictable, will-fix is not; examples | paper Table 4 (qualitative) | B |
| 9:00 | 13 Limits + future | §7 above; future: trained evidence scorer, halting gate, sealed test | — | C |
| 9:40 | 14 Takeaways | 3 contributions | — | all |

## 9. Where to look for more

| Need | File |
|---|---|
| Every result with caveats | [RESULTS.md](RESULTS.md) (§0 is authoritative) |
| Rebuild all numbers (CPU) | [notebooks/paper_results.ipynb](../notebooks/paper_results.ipynb) |
| Which notebook shows which experiment | [notebooks/README.md](../notebooks/README.md) |
| Design decisions and dates | [decisions.md](decisions.md) |
| Model cards (local copies) | [reference/literature/model_cards/](reference/literature/model_cards/) — Inkling 2 Mini article, TML-d24-varloop card |
| Submission checklist | [SUBMISSION.md](SUBMISSION.md) |
