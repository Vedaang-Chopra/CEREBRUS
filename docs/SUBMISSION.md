# Dec 3 submission: assessment, checklist, report handoff

Updated Dec 2, 2026, ~19:30 EST. Deadline Dec 3, 23:59 ET (Canvas: report PDF + code ZIP in one submission).
Numbers below come from `docs/RESULTS.md` §0 (rebuilt from per-item rows by `scripts/paper_tables.py`) unless a
section is named. Exploratory throughout: dev split, protocol not frozen, sealed test untouched.

## 1. Assessment against the rubric (35 points)

| Component | Now | Main risks to marks | What fixes it |
|---|---|---|---|
| Technical contribution (10) | Medium. Careful empirical study of k × R on one looped VLM, honest vision-FLOPs accounting, privileged-oracle decomposition, and four trained policies that all fail at matched FLOPs. No positive method. | Reads as "many negative experiments" unless framed as one question with a mechanism. Baselines are host re-implementations. Draft report omits all trained work (§8b–8e). | Frame as a measurement + falsification study (§3). Put trained controllers and depth SFT in the paper with their controls. |
| Experimental rigor (9) | Medium-good after Dec 2 fixes. Paired CIs on common items; reruns; standard-SFT control; 3 seeds for adaptors/router. | 32 items per dataset; thresholds tuned on dev in §8; depth SFT single seed, 64 val items; latency means were outliers; earlier vision FLOPs wrong (fixed); rubric asks for "std from multiple seeds". | Report run-to-run spread as the seed stand-in and say why (greedy). Report medians for latency. State dev-only and in-sample oracle in every caption. |
| Reproducibility (8) | Good after this session: one-command CPU rebuild of all headline numbers from a 1.1 MB rows file; pinned model/dataset revisions; CPU tests; ZIP script. | Full rerun needs 2× A40 and HF access; GPU-hours not recorded; no LICENSE; trained LoRA checkpoints not uploaded. | Fill GPU-hours (§4 open items). Checkpoints are not needed for the headline (training-free); say so. |
| Report + video (8) | Draft `docs/report/.../main.tex` exists (9 pages, preview style). | No video yet; no AI-tools appendix; draft says raw rows were unavailable (false now); figures drawn from typed-in summary values; vision FLOPs 458 in places; post-training missing; author list unconfirmed. | Handoff §5–6. |

**Biggest single mark risk:** the report and video, not the experiments. They are not finished, and the deadline is 28 h away.

## 2. Decision: freeze experiments

**Recommendation: freeze all new GPU experiments now. Move everything to analysis, writing and packaging.**

- The preregistration verdict is settled: no lower-vision-FLOPs cell is within 2 points under any reading (best:
  lowres .75 R5, −2.2 [−4.6, 0.0]). No feasible run changes it.
- The exit gate (§8f) is a 22-item sanity run at step 26/60. Its validation set contains its training items and τ is
  tuned on the scored set. The mix2k run would take ~5 h + evaluation, one seed, dev-tuned. Even a positive number
  would be exploratory and would need a new paper section written in < 1 day. Let the sanity run finish (it costs
  nothing to watch); report the gate as "design + passing checks + incomplete" in the appendix or future work.
- Optional only if Vedaang wants it and starts tonight: none recommended. Every remaining gap is analysis or writing.

| Task | Class | Cost |
|---|---|---|
| Paired CIs on common items, prereg verdict, rerun spread, median latency | Mandatory (done) | CPU |
| Fix vision-FLOPs artifact, noise-scope claim, latency claim in docs | Mandatory (done) | docs |
| Paper: add §8b–8e trained work and the standard-SFT control | Mandatory | writing |
| Paper: regenerate figures from `final_dec02` CSVs, not typed values | Mandatory | CPU |
| AI-tools appendix, video link on page 1, NeurIPS 2026 style, 8–10 pages | Mandatory | writing |
| GPU-hours / wall-clock table | Mandatory (rubric lists total compute) | from logs |
| Qualitative examples: 3 loop-fixes, 2 loop-breaks, 2 lowres-vs-DivPrune OCR failures from the rows file | High-value | CPU |
| Per-capability breakdown of the R3 gain (`configs/capabilities.yaml`) | High-value | CPU |
| Exit gate mix2k + λ sweep; sealed test eval; thinking-mode comparison; Set C | Future work | GPU |
| QAFE trained encoder (PT-1/2), RL controller (PT-3), second backbone, safety axis | Future work | GPU |

## 3. Research narrative

**Title stays.** Primary category: 1 (Architecture & Efficiency: early exit, token compression).

Research questions:
1. How much does recurrent depth R help a frozen looped VLM, and on which tasks?
2. Under honest cost accounting (vision vs total FLOPs, latency), which visual compression works, and can extra loops
   buy back what compression loses?
3. Is there per-question headroom in choosing k or R, and can cheap training-free or trained policies capture it at
   matched compute?

Three contributions:
1. **A controlled k × R map on one set of looped weights** (8 compressors, 3 budgets, R1–R5, 29 datasets, paired
   CIs), with vision and total FLOPs separated. Loops help (+8.3 [5.8, 10.9] R1→R3) and saturate at R3. Resizing
   before the encoder beats every post-encoder selector at low budget (+5.7 vs DivPrune at k = .25), and
   question-scored selectors are no better than random. Loops recover part of the compression loss (lowres .75:
   +8.5 R1→R5) but never reach the baseline: extra passes cannot add pixels.
2. **A privileged-oracle decomposition of where the headroom is.** Evidence: the model's own attention (keymap) keeps
   DocVQA at 93.8% (full 90.6%) with 25% of tokens, while deployable selectors reach 46.9–62.5%. Depth: per-question
   oracle R is +4.1 points over best fixed R, of which +1.1 is batch noise (corrected +3.0; zero on 12/23 datasets).
   QAFE ablations show the global thumbnail carries most of the value.
3. **A falsification of cheap adaptive policies with matched-compute controls.** Confidence thresholds, linear stop
   adaptors on hidden states (3 seeds; AUROC 0.78 for "correct now" but not "stop now"), an upfront (k, R) router,
   and variable-depth SFT (which matches a standard R3-only SFT control) all fail to beat the best fixed setting at
   matched FLOPs, and none transfers to unseen tasks. Mechanism: current correctness is predictable, but whether more
   loops will fix an error is not (AUROC 0.54 [0.41, 0.68]).

Hypotheses (proposal blueprint H1–H3; course prereg) and outcomes:

| Hypothesis | Outcome |
|---|---|
| Prereg: some config matches full-image accuracy within 2% with lower visual FLOPs | **Not supported** under every reading |
| H1: per-item best (k, R) beats best fixed at matched FLOPs | Oracle yes (in-sample, privileged); after noise correction the headroom is +3.0 points on average |
| H2: loops substitute for tokens on reasoning-limited items, not perception-limited ones | Partly: loops recover 5–8.5 points of compression loss but never close it; no independent task taxonomy, so not causal |
| H3: a learned controller closes part of the oracle gap | **Not supported** (§8b, §8e, §8c–d) |
| H4 (safety) | Not tested (dropped for time) |

Deviations and why (`docs/decisions.md` 2026-11-30): Matryoshka depth → native loop depth R (no nested retraining
budget); conventional VLM → TML-d24-varloop (same reason); question-conditioned patch selection → resize/QAFE after
Set B showed scored pruning loses to resize; visual-only cost → joint vision + reasoning cost because loops move
accuracy by 8 points. The decision rule was not changed; it is reported as failed.

Do not claim: a successful adaptive encoder, controller, post-training method, or efficiency win; latency savings from
compression; any test-set result; that R3 beats R4/R5 (inside run noise).

Limitations: dev only, 32 items per dataset (CI half-widths ~2.5 points macro, ~15 points per dataset); oracles
in-sample; batch composition changes ~11% of answers; compressors are host re-implementations; latency from 2 items
per dataset per cell, no k = .75; one backbone; thinking mode not compared; trained runs small (≤ 1k items).

## 4. Submission-readiness checklist

Submission-ready = every Mandatory box ticked, the ZIP rebuilt from the final commit and its CPU command run from a
fresh unzip, and the report PDF compiled in the official NeurIPS 2026 style.

Research and numbers
- [x] Headline grid rebuilt from per-item rows on 928 common items; matches Nov 30 within 0.3 points (RESULTS §0)
- [x] Paired bootstrap CIs for headline comparisons (`paired_differences.csv`)
- [x] Preregistration verdict written, reading-independent (`prereg_verdict.csv`, RESULTS §2)
- [x] Vision-FLOPs artifact (458 → 479.1) found and corrected
- [x] Noise claim corrected (3.4% was GQA+TextVQA; 23-dataset rate ~11% answers / 2–3% correctness)
- [x] Latency reported as medians; k = .75 latency missing stated
- [x] Exit gate status recorded as incomplete, with validation-leak caveat (RESULTS §8f)
- [ ] Qualitative examples and failure cases pulled from the rows file (High-value)
- [ ] GPU-hours / wall-clock per experiment (Mandatory: total compute). Sources: queue status JSON
      `execution_results/logs/queue/`, `history.jsonl` wall times, PACE logs

Reproducibility
- [x] `scripts/paper_tables.py` + `adaloop/analysis/setb_tables.py` + `tests/adaloop/test_setb_tables.py` (3 pass;
      clean venv run verified)
- [x] README: headline numbers, CPU and GPU commands, model/dataset revisions, versions, seeds, attribution
- [x] `scripts/make_submission_zip.sh` (tracked files minus `archive/`, plus rows and tables)
- [x] ZIP built at 2d8f862 (551 files, 2.9 MB), unzipped in a fresh folder, CPU command + tests run there: headline
      reproduced, 3 passed. **Rebuild once more after the last commit before upload.**
- [ ] LICENSE file (team decision; e.g. MIT for our code)
- [ ] Optional: upload `paper_rows_dec02.parquet` to an HF dataset repo and link it (it is also in the ZIP)

Report (teammates) and video
- [ ] Official `neurips_2026.sty`, 8–10 pages main text, references and appendix extra
- [ ] Video link (YouTube unlisted / MediaSpace) on page 1, tested signed-out; all members appear and speak; ≤ 10 min
- [ ] Author list and order confirmed on Canvas
- [ ] "AI Tools Used" appendix
- [ ] All numbers from RESULTS §0 / §6–8e; corrections in §5 below applied
- [ ] Figures regenerated from `execution_results/tables/final_dec02/*.csv` and the Nov 30 CSVs
- [ ] Reproducibility paragraph: hyperparameters (§8b–8d), compute, seeds, versions, preprocessing
- [ ] One submitter uploads PDF + ZIP together; check both files and the time show on Canvas

## 5. Corrections the current draft (`docs/report/.../main.tex`) needs

| Draft text | Fix |
|---|---|
| "Raw item-level exports were not available … figures reproduce summary tables" (Limitations, Appendix) | Rows exist: `paper_rows_dec02.parquet`; CIs recomputed from them |
| "Other post-encoder costs in the source table are near full vision cost" / any 458 GFLOPs | All post-encoder selectors: 479.1 vision GFLOPs, by construction |
| Table "Selected configurations" | Add 95% CI column from `prereg_verdict.csv` (lowres .75 R3 −3.7 [−5.9, −1.5]) |
| §Primary comparison "not fixed … illustrative readings" | State verdict: not met under all three readings |
| Noise "3.4% full-image prediction changes" | "3.4% on GQA/TextVQA; ~11% of answers and 2–3% of correctness across 23 datasets" |
| Hardware "four A40 GPUs" | 8× A40 host; runs used GPU pairs (0,1), (2,3); some grids on PACE-ICE |
| Abstract and Intro | Add the trained policies (adaptors, router, depth SFT + standard control) as contribution 3 |
| "R5 consumes 44.7% more … no aggregate improvement" | Add: R3 vs R4/R5 differences are inside run-to-run spread (≤ 1.4 points) |
| DivPrune .25 R1 39.4, R5 42.7; lowres .5 R3 57.6 | 39.1, 43.0, 57.7 |
| No latency results | Add median latency row: latency follows R; lowres .25 saves ~4% at R3 |
| Missing | AI-tools appendix; video URL; benchmark citations (GQA, TextVQA, DocVQA, ChartQA, ScreenSpot, MMStar, MathVista, POPE, the Cauldron) |

## 6. Report and presentation handoff

Recommended paper (≈ 9 pages):

| Section | Pages | Content | Sources |
|---|---|---|---|
| Abstract, Intro | 1 | Problem; 3 RQs; 3 contributions (§3); headline: loops +8.3, prereg not met, cheap policies fail | RESULTS §0 |
| Related work | 0.75 | Token pruning (DivPrune, VisionZip, SparseVLM, CRISP, ReDiPrune); multi-scale (Matryoshka MM); looped/recursive models (RecursiveVLM, LoopZip, Ouro, MoR); early exit / halting | draft §2, `docs/reference/literature.md` |
| Backbone + method | 1.5 | L(R) = 12(R+1) layer calls; compressors; keymap; QAFE budget split; cost C = C_vis + C_dec + C_sel; macro accuracy eq.; stop-adaptor and router objectives (reward = correct − λ·FLOPs/cost_ref); depth SFT losses | draft §2–3, RESULTS §8b–8e |
| Setup | 0.75 | Set B, 928 common items; graders; CIs; reruns; prereg mapping | RESULTS §0–2 |
| Results 1: depth | 1 | Fig: macro vs R with CI band; per-task R1→R3 gains; transitions; rerun spread table | §0, §3 |
| Results 2: compression + joint | 1.5 | Table: 8 methods × 3 k (vision, total GFLOPs); Fig: accuracy vs total GFLOPs Pareto; prereg table with CIs; latency medians | §0, §4–5 |
| Results 3: evidence + QAFE | 1 | Evidence table; QAFE ablation table; paired diffs | §6–7b |
| Results 4: adaptive policies | 1 | Controller table (§8), adaptor table (§8b), router table (§8e), depth SFT vs standard SFT (§8d) | §8–8e |
| Error analysis | 0.5 | Why: correctness predictable, fixability not (AUROC 0.54); right→wrong after R3; OCR loss under pruning; examples | §3, §8, §11 |
| Limitations, conclusion | 0.5 | §3 limitations; future work: learned exit gate (design + checks done), trained evidence scorer, sealed test | |
| Appendix | — | Full grid; per-dataset tables; hyperparameters; compute; AI tools; exit-gate design | |

Key equations: macro accuracy A(k,R) = (100/|D|) Σ_d (1/n_d) Σ_i a_di(k,R); decoder layer calls L(R) = 12(R+1);
prefill cost ≈ 2(P_pre+coda + R·P_core)(k·N_v + N_t) + C_ViT(N_patch); router/adaptor reward r = correct − λ·FLOPs/C_ref;
exit-gate loss q_r = p_r Π_{j<r}(1 − p_j) (appendix only).

Video (10 min, every member speaks): motivation 1.5 (two costs: look vs think) → background 1.5 (looped core, R knob,
vision vs decoder FLOPs) → method 3 (k × R grid, compressors, oracles, policies; one diagram) → results 2.5 (loops
+8.3; resize > pruning; prereg not met; oracles show headroom; trained policies tie fixed) → analysis 1.5 (why
policies fail; limits; future work).
