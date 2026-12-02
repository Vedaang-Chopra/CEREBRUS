# Decisions log

One entry per gate or design decision. Newest at the bottom. Format:

```
## <date> · <step / gate ID> · <short title>
- Result: <numbers, with file path to the run>
- Decision: <what we do now>
- Changes: <which later steps change>
```

---

## 2026-11-24 · Planning · Docs reorganized; IMPLEMENTATION.md is the master reference
- Decision: one master doc (`docs/IMPLEMENTATION.md`); older plans kept as background in phase folders and `archive/2026-11/docs/`.
- Decision: post-training (PT-1 LoRA-insert, PT-2 QAFE, PT-3 joint RL) is part of the paper's method; the frozen-model controller is the first system and a baseline.
- Decision: all mid-loop operations are implemented as schedules via mask emulation on HF modules (no reimplementation of Inkling2Loop); measured latency comes from compacted runs.
- Decision: TRL is not used for the per-pass controller RL (actions are not tokens); custom GRPO loop. TRL only for the optional answer-level GRPO.
- Decision: QAFE is built after Gate G1 and Q1; its loop coupling is the encoder's main contribution.

## Gates (fill in)
- G0 backbone: _pending_
- G1b early readout: _pending_
- G1 look-again: _pending_
- G2 headroom: _pending_
- Q1 encoder viability: _pending_
- P1 LoRA-insert: _pending_
- Q2 encoder training signal: _pending_
- Q3 encoder vs baselines: _pending_
- P3 joint RL: _pending_
- G3 final: _pending_

## Nov 25, 2026 — test split sealed
- Decision: the test split stays sealed until the LoRA, selector, controller, λ and thresholds are frozen. S7 and S10 grids run on ctrl_train + dev only; test rows are added once, after that freeze, before S12–S14 report on test. Reason: DEC3 S7/S10 ran on test, which conflicts with §9 rule 2 and would let test results steer choices. `configs/full_baseline.yaml` already uses `run_splits: [dev, ctrl_train]` and `full_run` refuses test.

## Nov 25, 2026 — S4/S5 revised: compression baselines from official code
- Decision: S4 integrates official code of CDPruner, ReDiPrune, TRIM, ToMe (+ DivPrune) instead of crisp_lite; S5 compares them at R = 3, k ∈ {25, 50, 100}% on dev with accuracy, FLOPs, latency, compression time and token count. Details, commits, licenses, glue and blockers: `docs/02_pruning/DETAILS.md` (compression baselines section).
- Blockers: faithful TRIM and CDPruner relevance need a CLIP text tower our model lacks → `TRIM-style`, `CDPruner-style`. ToMe merges 2×2 units (the merger needs 2×2 groups). CRISP and HQAP have no official code → excluded.

## Nov 25, 2026 · S2 · answer path: no thinking for the POC (git 1e456ae, nb04)
- Dev n=20 per benchmark, R=3, res_px 512, batch 1. P (no thinking, prefill "ANSWER:"): GQA 60.0, TextVQA 59.0, parse 100%, 1.5-2.6 s/item. T (thinking, effort 0.9, budget 256): GQA 60.0, TextVQA 63.0, parse 100%, 30-35% forced, 89-98 s/item.
- Decision (Vedaang): build and test the whole pipeline (S4 onward, incl. LoRA) with **no thinking** (`answer_prefill` = `no_think_prefill`). Final results add a **thinking** evaluation with a larger budget (forcing cut 30-35% of answers at 256) and the strict parser.
- Open for the final runs: think budget size; LoRA is trained without thinking, so base vs LoRA under thinking must be compared in the same format; thinking costs ~50x time per item. res_px stays 512 (768/1024 not compared).

## Nov 25, 2026 · S3 · token positions after pruning (git 3600fa8, nb05)
- Decision: pruning stays packed. Inkling2Loop builds token distances, masks and convolutions from the token index, so original positions are not supported (`docs/01_looping/DETAILS.md`, Modeling code section). On real weights: k=100% packed pruning is bit-exact; original position_ids change nothing at k=50%.

## Nov 25, 2026 · S3b · loop control and pass state (git 3600fa8, nb05)
- Layer calls = 6 + 12R + 6 for R=1..5; logits differ between R=1 and R=3.
- Pass state, GQA dev n=20, no thinking: the last-core-layer state at pass p of an R=5 run is **bit-identical** to the final pass of an R=p run for every p=1..5 (cosine 1.0, rel L2 0, h_equal 20/20).
- Decision: the tree assumption holds (stopping at pass p costs exactly the R=p run). Answers still need the coda after the last pass, so each R is generated on its own; per-pass states/features can come from one R=5 run.
- First look at loops (GQA dev n=20, k=100%): accuracy R=1 50, R=2 60, R=3 60, R=4 65, R=5 65; answer agreement with R=5: 75 / 85 / 85 / 95 / 100%.

## Nov 25, 2026 — S8/S9 distillation design: under discussion (not yet in DEC3)
- Proposal (Vedaang): depth-matched distillation (teacher 100% tokens at the student's R) instead of a fixed R=3 teacher. Literature check (LoopOPD 2610.10623, LoopFormer 2602.11451, ELT 2604.09168, MELT 2605.07721, InternVL3.5 ViCO 2508.18265): looped papers use the deepest loop as teacher to make short loops match long ones; ViCO (forward KL, full-token teacher, same model) is the direct precedent for depth-matched budget tolerance; none compares same-depth vs deep teacher or combines token budget with loop depth (within these 5 papers).
- main-discussion recommendation, pending Vedaang's OK: depth-matched main, cross-depth with R=5 teacher as the only ablation (drop fixed R=3); S8 caches only the planned (item, R) training samples; S10 grid for base + both LoRAs; S15 adds A7 (distillation target).

## Nov 25, 2026 · nb06 · loops at full tokens, batch check, cost model (git bca6a36, nb06)
- Dev n=20 per benchmark, k=100%, no thinking, batch 8. GQA accuracy R=1..5: 55 / 60 / 55 / 65 / 60. TextVQA: 53 / 63 / 54.5 / 54 / 59. Parse 95-100%. At n=20 the R trend is within noise (1 item = 5 pts); the full dev / grid decides.
- Batch 8 = batch 1 predictions on 8 items: batched runs are allowed.
- Cost: measured R5/R1 prefill time ratio 3.41 vs analytic 3.05 (within ±25%): the FLOPs model holds. Throughput at R=3: batch 1 1.08 s/item, batch 8 0.37 s/item per copy (2x A40).

## Nov 25, 2026 · S8 · multi-depth teacher cache approved
- Decision (Vedaang): S8 caches the frozen full-token teacher at R = 1..5 for all 8,549 lora_train items (42,745 records), schema and checks in DEC3 S8 and `archive/2026-11/docs/04_prompts/s8_build.md`. GPUs 0–7 may be used for the S8 cache run (exception to the 0–3 rule, S8 only). Estimate from nb06 throughput (0.37 s/item at R=3, batch 8): ~2 h on 2 copies, ~1 h on 4.
- S9 (not started until S8 is validated and Vedaang approves): A = depth-matched (teacher R = student R), B = fixed R=3 teacher; 10% full-token samples depth-matched in both; forward KL top-32 + tail bucket; identical training settings. S10 compares base, A, B on the 15-cell grid.

## Nov 25, 2026 · S5 · batching off for compressed runs
- nb07 batch check (8 items × rediprune, visionzip at k=25%, R=3): batched generation changed 2 of 16 outputs vs batch 1 (gqa 20442346 rediprune yes→no; textvqa 35744 visionzip). At k=100% (nb06) batch 8 = batch 1 on 8/8.
- Decision: `eval_batch_size: 1` for S5 (the rows already done were batch 1, so all methods are compared under the same regime). Speed comes from 2 copies. Root cause (BF16 numerics with padding vs a bug) is checked before the S7 grid uses batching.

## Nov 25, 2026 · GPUs for big runs
- Decision (Vedaang): big runs (S5b Pareto sweep in nb07, S7 grid, S8 cache, S9 full training runs A and B, S10 grids, final test runs) may use all GPUs 0–7 (4 model copies, `gpu_groups: [[0,1],[2,3],[4,5],[6,7]]` in the run's config). Notebook checks and small runs stay on 0–3.

## Nov 25, 2026 · S9 · teacher depth is a config rule
- Teacher depth of a compressed student comes from `lora.teacher_R` in `configs/train_lora.yaml`: `same` (R_teacher = R_student), `fixed:N` (N loops) or `plus:N` (min(R + N, 5)). Full-token samples (k = 1) always use `same`.
- Variants: A = `same`; B = `fixed:5` (default, to be confirmed by Vedaang; `fixed:3` still works). A later extension `plus:2` is possible. Changing B means editing `lora_variants` only.
- Code: `adaloop/core/train/schedule.py`. Written and CPU-checked on a tiny model; not run on GPU. Training waits for S8 validation and Vedaang's approval.
- peft pinned at `==0.22.0` (`environment.yml`, `pyproject.toml`).

## Nov 25, 2026 · S5 · compression comparison (git 69c92a9, nb07, dev n = 100 per benchmark, R = 3, batch 1, no thinking)
- Decision (Vedaang): compressor = **divprune**. Best accuracy at k = 25% and 50%. The automatic rule suggested visionzip (tied within CI, 1% fewer FLOPs); overruled because DivPrune is +2.4 pts on the mean of both k and the cost gap is ~1%.
- Latency: median of 10 items per benchmark, batch 1, one copy. Table also in `execution_results/tables/S5_compression.csv` on Inara.
- `configs/full_baseline.yaml` pins `compressor: none`, so its config hash is unchanged. The S5 cell hashes and the S8 teacher hash do not depend on this key.

| method | k | all | GQA | TextVQA | GFLOPs | latency s | kept tokens |
|---|---|---|---|---|---|---|---|
| divprune | 0.25 | 47.7 | 58 | 37.4 | 2112.7 | 0.78 | 31 |
| visionzip | 0.25 | 43.0 | 54 | 32.0 | 2118.9 | 0.77 | 31 |
| rediprune | 0.25 | 41.2 | 46 | 36.4 | 2105.1 | 0.78 | 31 |
| crisp_lite | 0.25 | 40.9 | 51 | 30.8 | 2093.4 | 0.78 | 31 |
| uniform | 0.25 | 40.4 | 57 | 23.7 | 2100.6 | 0.78 | 31 |
| random | 0.25 | 36.4 | 49 | 23.7 | 2099.2 | 0.78 | 31 |
| lowres | 0.25 | 35.8 | 49 | 22.5 | 1819.9 | 0.79 | 29 |
| text_mean | 0.25 | 31.4 | 46 | 16.7 | 2075.8 | 0.77 | 31 |
| divprune | 0.5 | 52.2 | 57 | 47.3 | 2393.6 | 0.91 | 63 |
| visionzip | 0.5 | 52.1 | 54 | 50.2 | 2343.0 | 0.79 | 63 |
| rediprune | 0.5 | 50.8 | 56 | 45.6 | 2390.4 | 0.92 | 63 |
| random | 0.5 | 49.2 | 53 | 45.4 | 2373.4 | 0.92 | 63 |
| uniform | 0.5 | 48.8 | 56 | 41.6 | 2338.6 | 0.91 | 63 |
| lowres | 0.5 | 48.5 | 54 | 42.9 | 2143.1 | 0.79 | 60 |
| crisp_lite | 0.5 | 47.5 | 53 | 41.9 | 2365.0 | 0.80 | 63 |
| text_mean | 0.5 | 43.5 | 53 | 34.0 | 2362.6 | 0.78 | 63 |
| none | 1.0 | 57.4 | 59 | 55.8 | 2925.6 | 1.02 | 126 |

- Findings: question-conditioned scoring with decoder input embeddings hurts (text_mean below random); TextVQA loses far more than GQA at 25%; batch-1 latency barely follows FLOPs (overhead-bound; profiled in S5b part 4).

## Nov 25, 2026 · S8/S9 paused
- Vedaang paused S8 (teacher cache) and S9: the dataset design is under review (no top-32 log-prob distillation as planned; SFT, distillation data and reward modeling need more focus). Vedaang will share a report. S8/S9 code stays on main unused; nothing is run.

## Nov 25, 2026 · S14 inputs · headroom definitions (main-discussion; for Vedaang's review before any number is quoted)
- Oracle per cost cap: per-item cell choice with **mean** FLOPs ≤ cap (exact DP). The stricter per-item reading is reported as `oracle_eligible`, not used.
- Noise oracle: the part of the oracle score that does not survive a re-run (choose cells on one run, score on the other, both directions averaged), on all re-run items (ctrl_train + dev). Chosen over the build-spec §2.4 simulated flip-rate version because it uses measured data only. If greedy runs are deterministic it is ~0; item-sampling noise is covered by paired bootstrap CIs.
- Caps {0.25 … 1.5} × cost_ref (k=100%, R=3), headline 0.5. FLOPs include the vision tower; by the nb06 cost table, k=25–50% at R=1–2 should fall under 0.5 (to confirm on the grid).

## Nov 26, 2026 · S2 · resolution check (git f613eb4, nb04, dev n=100 per benchmark, R=3, batch 1, no thinking)
| cell | GQA | TextVQA | all | visual tokens (mean) | GFLOPs |
|---|---|---|---|---|---|
| full 512 | 59.0 | 55.8 | 57.4 | 126 | 2926 |
| full 768 | 57.0 | **68.8** | **62.9** | 233 | 4243 |
| full 1024 | 57.0 | 68.3 | 62.6 | 339 | 5593 |
| DivPrune 768 → 512-px count | 56.0 | 63.1 | 59.5 | 126 | 3253 |
| DivPrune 1024 → 512-px count | 56.0 | 49.7 | 52.8 | 126 | 3633 |
| DivPrune 1024, k=25% | 52.0 | 50.7 | 51.4 | 85 | 3258 |
- GQA images are small (long side ~616 px): 768 and 1024 give the same input (178 tokens); 15/200 items do not grow at all. The GQA differences are noise.
- TextVQA gains +13 pts from 512 → 768 full (126 → 288 tokens). DivPrune at the 512-px token count from a 768 image: +7.3 vs 512 full [CI −2.2, +16.9]; from 1024 (keeping 25%): −6.1 [−17.4, +5.0].
- Latency of the reused 512 rows comes from another session (1.02 s vs 0.80 s here): not comparable across sessions.
- Decision on res_px: pending Vedaang (see main-discussion recommendation).
- **Decision (Vedaang, Nov 26): res_px = 768** for every run from now on (S5b Pareto, S6 timing, S7 grid, S8, S9, S10). 512-px results stay as the S5 record and an appendix comparison. The S5 winner is re-checked at 768 in the Pareto sweep (k = 25/50%).

## Nov 26, 2026 · batching is off for every run
- nb07 equal-length batch check (768 px, batch up to 8, no padding inside a batch, 16 dev items per benchmark × rediprune/visionzip/text_mean at k=25% + none at k=100%): **13 of 128 batched outputs differ from batch 1**, also at k=100% with no pruning (e.g. "sitting on a bench" vs "sitting on bench", "6:00" vs "6:30", "Firefox" vs "firefox"). Padding is not the cause; batch shape changes the BF16 kernels and flips near-ties.
- Decision: batch 1 everywhere (`eval_batch_size: 1`, full_baseline `batch_size: 1`, teacher `batch_size: 1`). Speed comes from model copies (4 on GPUs 0–7 for big runs). Equal-length grouping code stays, unused. The earlier nb06 "batch 8 = batch 1 on 8/8" was a small sample.

## Nov 26, 2026 · S7/S10 · grids run at batch 8 (supersedes "batching is off" for the grids)
- Decision (Vedaang, main-discussion agrees): the S7 grid (nb08) and the S10 LoRA/post-training grids run at batch 8 to save GPU time. Every compared cell uses the same regime (same item order, same batch composition). Latency (nb06), S5 and the nb07 Pareto sweep stay batch 1.
- Implementation (agent commit 1b17a20): equal-length batches (no padding), cut from the full item list so resume/shards/copies don't change them; output in `execution_results/mvp/grid_b8/` and `grid_sample_b8/` (existing hashes unchanged); unhashed key `grid_batch`. On 800 items: 216 batches, mean size 3.7, 54% of items in full batches, 9% alone → speedup well below 8×.
- Cost of batching is measured once (nb08 Step-2b: 100 dev items per benchmark, R = 3, k = 25% and 100%, batch 1 vs 8: accuracy, paired CI, % changed answers) and reported in the paper. The noise re-run keeps batch composition, so it excludes batching effects (superseded Nov 27, see below). Batch-8 rows have no TTFT/prefill/decode times.

## Nov 26, 2026 · Scope for Dec 3: controller first, post-training after
- Decision (Vedaang): the Dec 3 paper = S0–S7 + S11–S14 (controller on the frozen model, baselines, headline). S8–S10 (post-training) is the next step after S11–S14, added to the paper if time allows, otherwise future work.
- Reason: S11–S14 needs only the S7 grid (features saved per item) and little GPU; S8–S10 needs a new data/teacher/training stack on a 26.4B MoE model (whole-model fine-tuning does not fit on Inara) plus 3 more grids.
- Post-training prep continues on CPU only: FineVision data build and open questions are in `docs/04_post_training_encoder/DETAILS.md`; the proposal was sent for external review.

## Nov 27, 2026 · PACE runs: noise re-run reshuffles batches; 256 noise items
- Finding: at fixed batch composition the H200 kernels are run-to-run deterministic (smoke: 15/15 answers, token ids and all 45 saved feature tensors bit-identical). A re-run with the same batches gives 0 flips, so noise_oracle = 0 and the headroom gate would be overstated.
- Decision: the noise re-run puts the noise items into new, seeded batches (different neighbours and padding), so it measures the batch-shape noise the batch-8 grid really has (about 10-12% of answers flip between batch 8 and 1). 256 noise items (128 per benchmark; per-benchmark gate needs per-benchmark noise), set by the unhashed key `rerun_batches.per_benchmark: 128`; `n_rerun` stays 128 only to keep the grid hash (9a2efe447ebd) and is no longer used by the grid. 08b: 64 per dataset, same rule. Label in meta.json: "rerun = reshuffled batches".
- Order: grid main pass first, controller v1 trained on it with noise "pending"; the re-run runs on the next H200 job before the headroom gate is called final.


## Nov 27, 2026 · GPU work in scripts, viewing in notebooks
- Decision (Vedaang): new and heavy GPU work (loop capture, the k = 10/75% grid, gate training, agentic probes) runs as a
  python script that only saves data to `execution_results/`. Notebooks only read saved data, run on the Mac after the
  data is pulled, and split into a one-sample viewer and a batch-analysis notebook.
- Why: GPU time on PACE is short and interactive jobs die with the session; plots should not need a GPU.
- Old notebooks (01/02 stage folders) stay as they are until after Dec 3.

## Nov 27, 2026 · Compute: PACE is the main server while Inara is down
- Inara is down (power cut). PACE-ICE H200/H100 jobs (8 h, Slurm) run everything; results are pulled to the Mac.
  Every HF model, dataset and cache stays in `~/scratch` (never `~/.cache`). Nothing on PACE is deleted without Vedaang.
- One model copy per GPU: two copies on one H200 ran at about 1/3 of single-copy throughput (measured).
- Batch 8, left-padded to the batch max, for grids and probes (35/40 answers equal to batch 1; flips are counted as
  batch noise by the reshuffled re-run).
- Interactive jobs die with the ssh session; long queues go in unattended `sbatch` jobs (first: 7392663).
  Slurm jobs are submitted only with Vedaang's yes.

## Nov 27, 2026 · S7 · main grid done; nb07 done (GQA + TextVQA, H200, batch 8)
- nb07 (git 5d55caa): 9,728/9,728 rows, dev 128 per benchmark; DivPrune best (mean 65.3 / 62.1 / 61.6 / 51.4 at
  k = 100 / 75 / 50 / 25%). KV cache at R = 3: GQA 66 → 40 MB, TextVQA 88 → 46 MB from k = 100 to 25%.
- Grid main pass (hash 9a2efe447ebd): 19,200/19,200 rows, 1,280 items × 15 cells, `check_run --partial` passed.
  Noise re-run (256 items, reshuffled) is in batch job 7392663; headroom stays "pending" until it lands.

## Nov 27, 2026 · S12 · controller v1 does not beat best_fixed; redesign step by step
- v1 (GQA + TextVQA, dev n = 256, noise pending): at 0.5 × cost_ref controller 57.3 vs hull best_fixed 58.5
  (−1.2, CI [−2.5, +0.07]); equal to random. 10/16 (k0, λ) settings collapsed to one action. Oracle 75.7.
- Diagnosis: (1) the tree has no "start at k = 100%": full tokens cost a discarded low-k pass + LOOK (0.86 vs 0.58);
  (2) feature readouts add cost per loop; (3) scalar signals are weak; (4) underfit: the best first action is EXIT for
  88% of items, so the policy learns "always exit".
- Item patterns at k = 100%: 57% always right, 29% never, 6% need looping, 3% hurt by looping, 5.5% flip.
  Linear probe: layer-17 h_last predicts "correct now" at AUROC 0.76–0.82 vs 0.64–0.67 for scalars; pass-to-pass
  differences add nothing. "Stop when the answer repeats": 64.8% at 2.33 passes vs R = 3 65.0% at 3 passes.
- Decision (Vedaang): solve one problem at a time, `docs/03_training_adaptor/DETAILS.md` (Controller roadmap section): task catalog + verifiers →
  loops at 100% tokens → DivPrune k × R → inside-the-loop inspection → loop gate → vision tokens vs loops.

## Nov 27, 2026 · Graders: rule verifiers first; judge-graded data stays out of training
- Each dataset uses its official rule (exact, VQA accuracy, relaxed, ANLS, mc letter, yes/no, OCR contains,
  point-in-box). Registry: `docs/00_datasets/DETAILS.md` (task catalog and grader spot-check sections).
- ChartQA: the standard relaxed rule rejected right answers with %, units or digit spaces (31% → 78–84% after
  cleaning). Rows keep `correct`; the cleaned score is the extra column `correct_clean` (git 96b6699). Training uses
  `correct_clean` for ChartQA.
- LLM judge (Qwen3-4B-Instruct-2507) failed validation: 94.9% < 95% agreement, too lenient (accepts wrong names).
  visionthink and judge-graded BabyVision items stay out of training until a stricter judge passes on hand labels.

## Nov 27, 2026 · Task variety for the controller (probe n = 32, thinking off, 64 tokens)
- Loops help pointing, reasoning, counting and multi-image (R1 → R3: ScreenSpot +34, MMStar +19, CLEVR +15,
  MathVista +12, MuirBench +9; AndroidControl step accuracy +12); little on GQA/TextVQA/DocVQA/OCR; none on POPE and
  ChartQA. Gains stop at R = 3 (V* with a gold crop is the exception: best at R = 4).
- Image fraction matters more than loops on documents, charts and pointing (ScreenSpot 3% at k = 25%).
- Cauldron variety pack (17 subsets) is wired; its items carry `s8_check: pending` (the post-training store hashes
  are on Inara): base-model probes may use them, any post-trained adapter needs the hash re-filter first.
- Agentic tasks run offline (recorded episodes, gold history, each step graded): AndroidControl-Star and V* zoom
  wired; Mind2Web, OmniACT, CLEVR-Dialog, VisDial, GTA, WebLINX after Dec 3 (each needs a new grader). Live
  environments (OSWorld, VisualWebArena, AndroidWorld, SWE-bench Multimodal) are out of scope before Dec 3.
- Pointing has no native format in the model; we ask for (x, y) on 0–1000 (axis order and scale verified).

## Nov 27, 2026 · Notebooks reorganised into stage folders (git 33965a6)
- `notebooks/01_basic_load`, `02_pruning_effects`, `03_training_adaptor`, `04_post_training_encoder`; numbered in
  build order inside each. Loop inspection: `03_training_adaptor/02_loop_inspection` (one sample, no GPU) and
  `03_loop_signals` (batch analysis). Capture: `scripts/loop_capture.py`, `scripts/pace/loop_capture.sbatch`.

## 2026-11-29 · Set-B method ranking and documentation layout
- Result: Set-B method comparison ranks lowres first (49.9% at k=0.5; DivPrune 45.1%); full results and caveats are in `docs/RESULTS.md`.
- Decision: use lowres-first as the current evidence-based method ranking; do not treat the earlier DivPrune selection (Nov 25, above) as the final Set-B choice. This ranking is not an approval to change training configuration.
- Source: `docs/STATUS.md`, “Current focus” and `docs/RESULTS.md`, “Set-B method comparison at R=1”.
- Decision: organize current documentation into phase folders with a single STATUS/RESULTS entry point; moved snapshots are retained under `archive/2026-11/docs/`.
- Source: `docs/README.md` and `docs/STATUS.md`, updated Nov 29.
- Supersedes the operational state in “Nov 27, 2026 · Compute: PACE is the main server while Inara is down”: that entry remains as a dated record only. Inara is the main host as of Nov 29; see `docs/OPERATIONS.md`.
- The notebook names in “Notebooks reorganised into stage folders” are also a dated Nov 27 snapshot. Use current paths in `notebooks/README.md` and phase guides; the old names are not current folder recommendations.

## 2026-11-30 · Course preregistration, research evolution, training-free experiment plan
- **Original course preregistration (Oct 1 proposal, Vedaang + team):** question-conditioned joint choice of patch
  count and Matryoshka embedding depth. Metric: accuracy (exact match / VQA score) plus average active visual tokens and
  vision-encoder FLOPs, Pareto of accuracy vs visual FLOPs. Baseline: the unmodified VLM with 100% of visual patches at
  full depth. Decision rule: match baseline accuracy within a 2% margin while reducing overall visual FLOPs.
- The "controller beats best fixed at 0.5 × cost_ref" rule (`docs/DEC3_MVP.md` §1) is a later internal decision, not the
  course preregistration. Both are reported; the course rule is primary for the paper.
- **Evolution and why:** (1) Matryoshka depth → recurrent decoder loop depth: TML-d24-varloop exposes a native,
  frozen depth knob (R) with no retraining, while MRL depth needs nested training we could not afford (4×H200 for
  10-12 h per run). (2) Conventional VLM → TML-d24-varloop, for the same reason. (3) Question-conditioned patch
  selection → adaptive visual compression and foveation (QAFE), after Set B showed question-scored pruning does not beat
  lowres. (4) Visual compute only → joint visual and reasoning compute, because loops change accuracy by +9 pts.
- **Mapping of the course rule to this model (proposed Nov 30, awaiting Vedaang's yes before any final evaluation):**
  baseline = k = 1.0 at the reference loop count R = 3; a configuration "matches" if its accuracy is at most 2.0
  points (absolute) below baseline on the macro mean over rule-graded datasets, with the lower bound of the 95% paired
  item-bootstrap CI of the difference ≥ −2.0; and its vision-encoder FLOPs are lower. Vision FLOPs and total FLOPs are
  reported separately. Note: post-ViT pruning (DivPrune, etc.) cannot lower vision-encoder FLOPs; only lowres and QAFE can.
- **Training-free plan (Vedaang, Nov 30):** experiments 1-8 (visual-only, depth-only, joint k × R, compression methods,
  evidence selection, QAFE D1, adaptive looping, ablations/statistics); Hermes batches 060a-060f build the code; Set A is
  the integration test; full runs only after smoke review. GPUs 0-5 for these runs, 6-7 for post-training (configurable).
  ctrl_train items allowed for baseline analysis when labelled, not for controllers trained on them. Sealed test only
  after methods, thresholds and protocol are frozen. Dataset pools: the 32/64 dev limits are config sizes, not data
  limits; 12 core datasets grow to 128 dev items (prefix-preserving, same dedupe).

## 2026-11-30 · Training-free runs: fixes found on real data, reruns, GPU use
- Runs on Inara GPUs 0-3 only (Vedaang); 4-7 kept for post-training. One model copy needs 2 A40s, so 2 copies max.
- Bugs found after the first real-data analysis, fixed, and rerun (originals kept, never overwritten):
  (1) evidence `keymap` treated the top 5% of the question's own attention map as sinks (removed the most relevant
  patches); fixed to sinks from 3 unrelated questions (as H4); rerun to `evidence_v2` (v1 kept in `evidence/`).
  (2) QAFE crop search window covered the whole thumbnail, so every relevant/attention crop was a center crop; fixed to
  the crop footprint; 4 conditions rerun (backup `qafe_d1_v1_centercrop_20261130/`). Crops now sized in whole token units.
  (3) analysis: rerun pairing (flip rate 80% -> 3.4%), ChartQA `relaxed_clean` regrade of new rows, item-id type
  mismatch that double-counted items across sources.
- Inara rebooted ~10:53; all runs resumed from saved rows (append-only, skip done).
- Results are exploratory (dev only; protocol not frozen; sealed test untouched). The 2% preregistration verdict waits
  for Vedaang's reading of the margin; numbers are in `docs/RESULTS.md`.

## 2026-12-02 · Adaptor: stop depth SFT, train a learned exit gate at layer 17
- Depth SFT v2 (grader-matched targets) improved val accuracy, but standard R3-only SFT gave the same gain (RESULTS §8d),
  so depth SFT does not show depth adaptation. Vedaang stopped it and set the adaptor design: Inkling looping model,
  R_max 5, one sigmoid gate after layer 17 deciding exit vs loop, trained with SFT + an accuracy-vs-cost gate loss
  (MoE / early-exit style). LoRA + gate together; one decision per question from the last prompt token.
- Corrections adopted before training (Vedaang): gate init to a uniform exit distribution; gate reads the last prompt
  token only; threshold calibrated on validation and compared with probabilistic halting; auxiliary uniform-depth SFT
  against gradient starvation; KV-cache depth check. FLOPs reported for a simulated early exit (latency not measured).
- Data: sanity run on 2 items per mixture source first, then the 2k mixture (1 epoch, λ = 0.1), then a λ sweep.
