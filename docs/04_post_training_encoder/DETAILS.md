# Phase 04: Post-training encoder - technical details

Contents: PT-1 readiness; training-data proposal; post-training design questions; S8 design; PT-2 QAFE high-level spec; QAFE build spec.

## PT-1 LoRA adaptor (S8-S9)
> Status (Nov 29, 2026): current readiness audit, rewritten Nov 29 | Set C and compressor decisions remain open; QAFE global + local is the current focus. See `README.md` and `docs/STATUS.md`.

Read-only audit written Nov 29, 2026. Source of truth for current project state: `docs/STATUS.md`; the readiness details below distinguish implemented code from draft proposals. The raw notebook snapshots were inspected where present; no notebook execution was performed.

### 1. What “adaptor” means here

There are two related uses of “adaptor” in the docs. The immediate PT-1 implementation is a PEFT LoRA on the shared loop-core self-attention projections. It injects rank-16 adapters into q/k/v/o `.linear` modules in decoder layers 6–17: 48 target modules total. `attach_lora` checks targets and PEFT freezes the rest of the model; `lora_parameters` rejects trainable non-LoRA weights (`adaloop/core/train/lora.py:44-72,96-102`). Config sets `r: 16`, `alpha: 32`, no dropout, targets, and the A/B teacher-depth rules (`configs/train_lora.yaml:23-38`).

It is a budget-tolerance distillation adapter, not the future QAFE encoder. The student uses the configured frozen compressor at k=0.25/0.5 for 90% of scheduled samples and full tokens for 10%; R is sampled uniformly from 1–5 (`configs/train_lora.yaml:32-35`; see `adaloop/core/train/schedule.py`, exposed as `train_sample`). Teacher targets are cached full-token greedy answers and top-32 token log-probabilities plus residual mass at R=1..5 (`adaloop/orchestration/teacher_cache.py:75-90`; settings at `configs/train_lora.yaml:9-18`). A uses teacher R equal to student R; B uses fixed teacher R=5 for compressed samples. Full-token samples use the same R (`configs/train_lora.yaml:24-26,37-38`; `adaloop/orchestration/lora_data.py:50-53`).

Loss is forward KL(teacher ‖ student) on each answer token, including end token, over the coarsened top-32-plus-tail distribution. Student logits are live and teacher-forced on the cached teacher answer; gradient passes through every loop, without detach (`adaloop/core/train/distill.py:13-40`). This is not gold-answer CE or GRPO. The target is teacher behavior under reduced visual tokens, intended to improve compressed-token performance while retaining full-token behavior. The older `docs/IMPLEMENTATION.md:344-350` describes a different insertion/restart PT-1 objective; current implementation/config and Dec-3 S8–S10 section supersede that historical description.

### 2. Data path and set-C compatibility

#### Set C

`configs/sets.yaml:15-47` has unapproved draft counts: GQA 512, TextVQA 512, VisionThink 256, DocVQA 128, ChartQA 256, MathVista 128, MMStar 128, CLEVR 128, RealWorldQA 128; remaining listed datasets are zero. These sum to 2,176 requested rows (not a built set). Set-C notebook is explicitly counts-only and waits for approval (`notebooks/README.md:26-34,42`); `docs/STATUS.md:19,108-112` says approval is the next action. Set A/B artifacts are reported as built, but their existence was not independently verified in this local tree.

The current set builder is `set_ids` / `set_items` in `adaloop/orchestration/sets.py:23-57`, exported through `adaloop.api` and documented in `adaloop/README.md:31`. It reads the first N IDs from each configured manifest's `dev` split. Main GQA/TextVQA are loaded through their dev loaders. Other manifests are loaded through `load_extra_train` only when the dataset exists in `configs/extra_datasets.yaml` `extra_benchmarks.sets`; otherwise all requested IDs are marked missing. It returns `Item`s plus missing IDs. `set_rows` stores benchmark, ID, split, question, answers, grader/choices, image ID (`sets.py:60-68`); `save_set` writes JSONL (`:71-76`).

This builder is for dev sets, not training data. It does not read `configs/sets.yaml:set_c` itself (caller supplies `n`), and cannot select arbitrary set-C IDs from the current `lora_train` training loaders. In particular, the present S8 teacher path calls `teacher_items`, which loads only `lora_train` for `teacher.benchmarks: [gqa, textvqa]` (`adaloop/orchestration/teacher_cache.py:51-58`; config `train_lora.yaml:14`). `train_lora` rejects items not in split `lora_train` (`adaloop/orchestration/train_lora.py:123-124`). Thus set-C IDs are not plug-compatible with current training/cache APIs. Need a decision whether C itself is the teacher/training set, an evaluation/sample inventory, or only an approval/counts exercise; do not silently feed dev IDs into S8/S9.

#### Separate post-training candidate store

A second, implemented builder exists: `scripts/build_post_data.py` calls `build_post_data` (`adaloop/orchestration/post_data.py:64-104`). It reads FineVision parquet sources (text/rating columns then selected image bytes) and configured PixMo URL sources, via `adaloop/orchestration/post_read.py:33-67,81-123`; it applies turn/rating/answer/image/duplicate/eval-overlap filters from `configs/post_training_data.yaml:11-45,49-88`. Configured sources cover VQA, chart, document/table, OCR, diagrams/science, counting, and free-form buckets, with target total 12,000 candidates (`post_training_data.yaml:49-88`). It partitions a validation allocation and is resumable. This is not set C and not yet wired into `teacher_items`/`train_lora`; the S9 trainer still consumes `lora_train` rows and S8 cache records. Dataset sources/targets and filtering are draft/proposal state in `docs/04_post_training_encoder/post_training_data.md:31-51`; the note records PixMo download failures and an English filter/fallback at `:53-59`. The candidate-store smoke/full execution notebook says network or an existing HF cache is required (`notebooks/04_post_training_encoder/execution/01_data_build.ipynb:8-12`).

### 3. Training path, config, compute, outputs, evaluation

Entry path: `python scripts/mvp.py teacher --shard i/n` builds the frozen teacher cache; `python scripts/mvp.py train --variant A|B [--smoke]` runs S9. The public functions are re-exported via `adaloop.api` (`adaloop/README.md:16-17,48-49`; `adaloop/api.py:321,550-553`). Training orchestration is `adaloop/orchestration/train_lora.py:104-154`; one item/R is a microbatch, gradients accumulate over `eff_batch` samples. Optimizer is AdamW; gradient clipping/checkpointing and resumable state are implemented (`:128-153`).

Main config keys: `gpu_groups` pairs [0,1], [2,3], [4,5], [6,7]; teacher `R_list`, `top_n`, `max_new_tokens`, benchmarks, batch size, flush interval, output dir; LoRA `teacher_R`, rank/alpha/dropout, target regex, k/R schedule and seed; variants A/B; train learning rate, weight decay, grad norm, effective batch, 1,000 steps, checkpoint cadence, gradient checkpointing, output; smoke sample/step/probe/eval settings (`configs/train_lora.yaml:4-59`). It extends `mvp.yaml`, so model/prompt/compressor and data manifests are inherited.

The model is loaded with `load_models`; repository design says one BF16 model copy spans two A40s, so one training process uses a pair. Up to four independent shard/variant processes can use all 8×A40 46-GB GPUs, but A/B training is not configured as tensor-parallel replicas within one process. The config permits GPU pairs 0–7 for large S8/S9 work (`train_lora.yaml:4-7`); smoke is limited to pairs 0–3 (`:50-59`). No measured S9 peak memory or throughput was found in the inspected saved notebook snapshots, so fit/runtime on A40 must be established by the one-step and smoke runs, not assumed. The model card/context in `docs/04_post_training_encoder/post_training_open_questions.md:24-27` gives one BF16 copy as about 28 GB per A40 and rules out full-model fine-tuning; this LoRA path is the implemented low-memory option.

Teacher outputs: `execution_results/teacher/<hash>/` (config says `execution_results/teacher`, `train_lora.yaml:18`; hash construction/path at `teacher_cache.py:39-48`). Training outputs: `execution_results/lora/<variant>/<smoke|full>_<hash>/`, containing `adapter/`, `train_state.pt`, `history.jsonl`, and `run.json` (`adaloop/orchestration/train_lora.py:43-45,73-81,114-117`). Checks/probes go under `execution_results/mvp/nb10/` as notebook-described.

Eval hook: `04_post_training_encoder/execution/05_lora_eval_probe.ipynb` compares saved smoke adapter off/on using dev GQA + TextVQA, batch 1, at configured k and R; `lora_eval_probe` forbids test items (`adaloop/orchestration/lora_checks.py:112-137`; raw notebook lines 8-12, 169-189). Main CPU notebook `04_post_training_encoder/03_post_training` reads saved checks/smoke/eval artifacts (notebook map `notebooks/README.md:81-92`). Full S10 grid/evaluation is a later separate stage; the probe is not a full result.

### 4. Readiness sequence (proposal; subject to current priority and approvals)

This audit describes readiness and proposed execution order, not an executed run. Check `docs/STATUS.md` for current priority before scheduling work.

1. **Approve scope and count table** — `configs/sets.yaml:set_c`; inspect counts-only `notebooks/00_dataset_prep/03_set_c.ipynb`; check that every positive-count dataset has a manifest and loader and review unavailable/missing IDs. Check: notebook shows per-dataset requested/available/missing counts and no rows are written. This is Vedaang decision; can run counts after approval.
2. **Decide data contract** — no current code change identified inside the permitted audit scope: state explicitly whether Set C is only a set-ID inventory or the training source. If it is meant to replace `lora_train`, supervisor/Vedaang decision is required because trainer and cache enforce `lora_train`, and set-C counts include eval datasets. Check: approved source split, overlap/leakage policy, answer target, and evaluator split documented. Cannot safely proceed to training from Set C before this.
3. **Build the actual post-training data** — current simplest code path is `notebooks/04_post_training_encoder/execution/01_data_build.ipynb`: first one-source smoke (`RUN_SMOKE`, configured `vqav2`, 50 rows), then full resumable candidate store (`RUN_FULL`), with results in `execution_results/post_training_data/`. Check: smoke has >0 candidates; full source state files exist and validation count matches config. Network/HF cache needed; source mix/filters and FineVision/Cauldron overlap re-filter remain approval/open items (`docs/04_post_training_encoder/post_training_data.md:1-3,51-59`). Approval needed before the full multi-GB build.
4. **Make data consumable by S8/S9** — required if approved source is post-training store or Set C: add/extend a typed loader that produces `Item(split="lora_train")`, creates/cache-keyed IDs, and resolves teacher targets; update teacher cache and training orchestration/config/notebook. The current allowlist for this delegated batch does not permit those edits. Check: one item traverses loader → cache key → `item_loss` with correct split and non-eval image. Needs implementation decision and scope authorization; do not claim candidate-store completion means training readiness.
5. **Prepare and validate teacher cache** — for currently supported GQA/TextVQA `lora_train`, run `04_post_training_encoder/execution/02_teacher_cache_run.ipynb` with `RUN_SAMPLE=True`: one item at all R, then configured sample; verify parse/no token limit, top-32 shapes/greedy token, cached-vs-live tolerance, and resume adds zero. After reviewing, run full teacher shards. Check: sample assertions pass; then full cache record count equals `teacher_total_records`. GPU approval required; exact 8-GPU shard command is `python scripts/mvp.py teacher --shard i/4` for i=0..3, one process per pair. Set-C cannot substitute without step 4.
6. **Run adapter checks** — `execution/03_lora_checks.ipynb`, `RUN_CHECKS=True`, tiny sample. Check 48 targets; only LoRA weights train; nonzero gradients at R=1,3,5; expected layer calls; schedule maps to cached teacher records; k=1 loss <1e-2. GPU approval required.
7. **One-step, then smoke** — `execution/04_lora_smoke.ipynb`: first `RUN_SAMPLE=True` for one optimizer step/one sample, then `RUN_SMOKE=True` for 100 steps per A/B, 50 items total, eff batch 4. Check finite training and reduced fixed-probe loss for each fresh variant; record measured step time/memory. This is the first practical A40 capacity gate. GPU approval required.
8. **Evaluate smoke adapter** — `execution/05_lora_eval_probe.ipynb`: first one GQA dev item, then 10 dev items per benchmark, A/B adapter off/on, k=.25/1 and R=1/3/5. Check rows are dev only and expected variant/cell coverage; inspect accuracy and full-token retention. Then CPU `04_post_training_encoder/03_post_training` to read the artifacts. GPU approval required for inference; CPU analysis can follow saved output.
9. **Only then consider full run** — requires approval of data, teacher/trajectory choices, compressor, run budget, and successful smoke; run `python scripts/mvp.py train --variant A` and B as approved, then execute the later full-grid eval. The current config defaults to 1,000 optimizer steps, eff batch 16 per variant (`configs/train_lora.yaml:40-48`). Full run is not “tonight” until the data-contract and approval questions are resolved.

### Open decisions / blockers

- Approve or change the 2,176 draft Set-C counts and intended role of Set C.
- Decide if S9 uses current GQA/TextVQA eval-carved `lora_train` (Dec-3 config), or the proposed FineVision/mixed candidate store / Set C. These paths are not currently integrated, and the post-training data note is explicitly draft.
- Confirm whether current S8/S9 process should start now: project docs place S8–S10 after Dec 3 (`docs/DEC3_MVP.md:184-190`; `docs/04_post_training_encoder/post_training_data.md:3`), while Nov 29 `docs/STATUS.md:19,108-112` lists set C then adaptor post-training as next goal. Vedaang approval resolves priority.
- No S8/S9 execution output was present in the raw notebook snapshots read; those snapshots have null execution counts and empty outputs. This is readiness/code-path evidence, not a claim that training has passed.
### Post-training data: research and proposal (Nov 26, 2026; DRAFT, not approved)
> Status (Nov 29, 2026): current draft proposal, rewritten Nov 29 | not approved; overlap re-filter remains open. QAFE global + local is the current focus. See `README.md` and `docs/STATUS.md`.

> **Nov 27, 2026: post-training (S8-S10) comes after Dec 3.** Cauldron/FineVision overlap re-filter (S8 hash check) is pending. Phase 4c key-patch maps are a possible distillation target (`controller_roadmap.md`).

Purpose: the training set for the budget-tolerance LoRA (S8/S9 redesign). GQA and TextVQA stay evaluation only.
Sources: two read-only research passes by main-discussion subagents (Nov 26). "Verified" = checked in the paper or the
dataset card; "inferred" = from memory or reasoning.

### What the closest papers trained on
| Paper | Data | Size | Selection |
|---|---|---|---|
| ViCO / InternVL3.5 (2508.18265 §2.3, verified) | same as SFT (~56M samples) | ~30B tokens; router 270K OCR/VQA | none beyond SFT mix |
| LT-OPD (2609.32353 §3.4, App. A Tab. 8, verified) | OneThinker (MC, math, numeric, OCR, regression), PixMo-AMA 3k, LLaVA-1.5 mix 2.8k, Vision-OPD MC 1k | 14k | balanced quotas, leakage check, no quality filter |
| Glance-ETD (2611.20006 §4, App. B.5/D.3, verified) | LT-OPD-14K + 1.5k spatial MC | 14k | **700–7K coverage subsets retain 90.0–90.7% vs 90.4% for 14K**; dedupe dHash ≤6, pHash ≤10 |
| Token-Budget Distillation (2608.28138, verified) | LLaVA-Video-178K | n/a | KL only where the teacher is correct and confident |
| GRIP-VLM (2605.13375, verified) | LLaVA-665K | 10 epochs | selector only |

Findings: volume is not the limit (Glance); pruning hurts reading/document questions most and training helps them
most (Glance §4: DivPrune TextVQA 76.8 → 70.8); no paper ablates the mix composition.

### Source collection
**HuggingFaceM4/FineVision** (arXiv 2510.17269, verified): embedded images, `source` field, per-turn 1–5 ratings
(relevance, visual_dependency, image_correspondence, formatting; judges Qwen3-32B / Qwen2.5-VL-32B), 185 subsets
incl. CoSyn-400K. Rating filters did not beat unfiltered data (App. A.4): use them only to drop the worst items.
Licences per source (card states none). PixMo-Count / PixMo-AMA are not in FineVision (URLs + sha256; ~85–97% live).

**Excluded (eval image overlap):** `textvqa`, `textcaps`, `textocr(gpt4v)`, `localized_narratives` (OpenImages);
`tallyqa`, `visual7w`, `st_vqa` (Visual Genome). COCO subsets allowed only after a pHash check against GQA eval images.
**Excluded (resolution):** DocVQA / InfographicVQA images taller than ~1,536 px (unreadable at 768 px).

### Proposed mix (~12k items, one turn per image, 1 epoch)
| Bucket | Source (FineVision unless noted) | n |
|---|---|---|
| General VQA | `vqav2`, `aokvqa`, `vsr` (pHash vs eval) | 2,500 |
| Charts | `chartqa`, `dvqa`, `plotqa`, `CoSyn_400k_chart` (≤500 each dvqa/plotqa) | 2,500 |
| Docs / tables | `CoSyn_400k_document`, `_table`, `_nutrition`; `docvqa` only if height ≤1,536 px | 2,000 |
| OCR / scene text | `ocrvqa`, `est_vqa`, `cocotext` | 2,000 |
| Diagrams / science | `ai2d_merged`, `scienceqa`, `iconqa` | 1,000 |
| Counting | `clevr` + PixMo-Count | 1,000 |
| Free-form | PixMo-AMA or `LLaVA_Instruct_150K`, answer cap ~64 tokens | 1,000 |

### Filters, in order
1. Ratings: `relevance_min`, `image_correspondence_min`, `formatting_min` ≥ 4.
2. Short-answer turns ≤ 8 tokens (except free-form); strip style suffixes, normalize to our `ANSWER:` format.
3. Images: short side ≥ 224, aspect ≤ 2.5, long side ≤ 1,536 px.
4. pHash/dHash dedupe vs all GQA and TextVQA eval images (Glance thresholds).
5. Teacher pass (full tokens, R = 3): keep items the teacher answers correctly. Optional: prefer items whose answer
   changes at 25% tokens (the items that carry the signal; GRIP LV2/LV3 idea, inferred).
6. Drop multi-reference answers without a clear majority.

Open (Vedaang): approve the mix; R sampling (uniform vs 1:2:6:2:1); data-only control run.

### Deviations (candidate store build)
- Ratings filter applies to the chosen turn (`<key>_ratings`), not the row's `<key>_min` columns: the `_min` columns
  passed almost nothing in several configs.
- Counting falls back to `clevr`: PixMo-Count downloads fail (HTTP 429, sha256 mismatches).
- `est_vqa` (about 80% Chinese) has an English filter: a turn is kept only if the question and the answer are mostly
  ASCII letters (digits and punctuation ignored; a number answer is fine). If fewer than 30% of the first 500 turns
  pass, the whole source is dropped and `ocrvqa` takes its share. Thresholds: `configs/post_training_data.yaml`.
### Post-training design: open questions (for external review, Nov 26, 2026)
> Status (Nov 29, 2026): current historical review brief, rewritten Nov 29 | proposal is not approved; QAFE global + local is current focus. See `README.md` and `docs/STATUS.md`.

> **Nov 27, 2026: post-training (S8-S10) comes after Dec 3.** Cauldron/FineVision overlap re-filter (S8 hash check) is pending. Phase 4c key-patch maps are a possible distillation target (`controller_roadmap.md`).

Self-contained brief. Please answer each question in §4 with a recommendation and a short reason, and flag anything in §1–3
that looks wrong.

### 1. Project snapshot (Nov 26, 2026)
AdaLoop-VLM studies a **looped vision-language model** (TML-d24-varloop-research, Thinking Machines: 24-layer decoder,
sparse MoE (128 experts, 8 active), 26.4B total / 3.4B active parameters; the middle 12 layers (6–17) are shared and can
run R = 1..5 times at inference; trained at R = 1..5 in a 1:2:6:2:1 ratio during midtraining and post-trained at R = 3).
We cut visual tokens after the projector (DivPrune, keeping k = 25% or 50% of image tokens) and vary R. A controller later
decides per question: exit, loop again, or look again with more tokens. Goal of post-training: make the model **tolerate
25–50% visual tokens at every depth R = 1..5 while keeping full-token accuracy**. Deadline: Dec 3 (proof of concept + paper);
today is Nov 26.

### 2. Facts and constraints recorded Nov 26, 2026
- Inference setup: no thinking, short answers (prefill `ANSWER:`), greedy, image res 768 px; eval benchmarks GQA and
  TextVQA (evaluation only, never trained on).
- Measured (dev, R = 3, 768 px, n = 100 per benchmark): full tokens 62.9 avg (GQA 57, TextVQA 68.8). At 512 px DivPrune
  k = 25% = 47.7 vs 57.4 full; TextVQA loses most. Full Pareto at 768 px is running now.
- Greedy answers change with batch shape (13/128 answers differ batch 8 vs batch 1, BF16 kernels): reported numbers all
  use one regime per comparison; latency at batch 1.
- Hardware: Inara 8× A40 46 GB (reliable; training + all reported eval). One BF16 model copy = 2 A40s (~28 GB each).
  PACE: 2× A100 40 GB + 1× A100 80 GB, 8 h job limit, not always available. Other servers usable for inference.
- Whole-model fine-tuning does not fit: 26.4B params → ~53 GB weights + ~53 GB grads + ~320 GB Adam/master + teacher
  ≈ 480 GB > 368 GB on Inara, and it would block all GPUs.

### 3. Proposal snapshot (main-discussion, not approved as of Nov 26)
- **Data:** ~12k items from HuggingFaceM4/FineVision (embedded images, source tags, per-turn quality ratings), 7 buckets:
  general VQA 2.5k, charts 2.5k, docs/tables 2k, OCR/scene text 2k, diagrams/science 1k, counting 1k, free-form 1k.
  Excluded: every subset whose images overlap GQA (Visual Genome) or TextVQA (OpenImages); dense docs too tall for 768 px.
  Filters: ratings ≥ 4, short answers ≤ 8 tokens (except free-form ≤ 64), image size limits, perceptual-hash dedupe vs eval
  images, keep items the full-token teacher answers correctly. Precedent: Glance-ETD (2611.20006) retains the same with
  700–7K samples as with 14K; LT-OPD (2609.32353) used 14K mixed prompts.
- **Teacher:** same frozen model, 100% tokens. Off-policy (train on the teacher's greedy answer, teacher-forced). Teacher
  distributions computed **offline** in one inference pass and stored (full vocabulary is affordable: ~40k answer
  positions). The same pass gives the correctness filter.
- **What is trained:** full-rank update of the attention projections (q/k/v/o) of the 12 shared loop layers; experts,
  routers, vision tower, projector frozen. Fallback: LoRA r = 16 on the same modules.
- **Loss:** forward KL(teacher ‖ student) on every answer position incl. end token + λ·CE(ground truth), λ = 0.5.
- **Per sample:** R and k fixed in advance (seeded, identical across runs); k ∈ {25%, 50%} for 90%, k = 100% for 10%.
- **Runs:** A depth-matched (teacher R = student R), B fixed teacher R = 3, C data-only control (same data, k = 100% only,
  to separate "learned the data/format" from "learned to tolerate pruning"). 1 epoch, lr 1e-4 (LoRA) / lower for
  full-rank, effective batch 16, BF16, gradient checkpointing.
- **Checks:** smoke run (loss falls, only trained params change, peak memory at R = 5); success = dev accuracy at k = 25%
  above base and above C; k = 100% drop ≤ 0.5 pts at every R; thinking-mode check on 20 items.

### 4. Questions
1. **Off-policy vs on-policy.** Answers are 1–3 tokens except ~8% free-form. Is off-policy teacher-forced KL enough, or
   is on-policy (student samples, teacher scores, reverse KL / JSD as in GKD, MiniLLM, Thinking Machines OPD) worth the
   cost here? Mixed (on-policy only for free-form)?
2. **What to train.** Full-rank attention of the loop layers vs LoRA vs also experts/routers. Risk of forgetting
   (thinking mode, long answers) and router drift with ~12k samples? Learning rate for full-rank attention?
3. **Loss.** Forward KL vs reverse KL vs JSD for 1–3-token answers; is λ·CE on ground truth helpful or harmful when the
   teacher is filtered to be correct (CE can shift answer style: "Net." vs "net")? λ value? KL only where the teacher is
   confident (Token-Budget Distillation 2608.28138)?
4. **Depth sampling.** Student R uniform over 1..5 vs the model's own 1:2:6:2:1 prior. The model card warns that
   R ≠ 3 may behave unpredictably; training at R = 1 and 5 may also move R = 3.
5. **Teacher depth.** A (teacher at the student's R) vs B (teacher always R = 3) vs deepest (R = 5, as in looped-model
   distillation papers LoopOPD, LoopFormer, ELT, MELT). Which is the most informative comparison for a 3-run budget?
6. **Data.** Is ~12k enough / too much? Should we oversample items whose answer flips at 25% tokens (the items that carry
   the signal) rather than a balanced mix? Keep or drop items the teacher gets wrong?
7. **Gradients through loops.** Backprop through all R passes of the shared layers (memory, instability at R = 5) vs
   truncated backprop through the last pass(es)?
8. **Evaluation power.** With ~100 dev items per benchmark the CI is about ±7 pts. Minimum eval size to separate A, B, C
   with one seed each? Second seed or more eval items first?
9. **Anything we are missing** for a 5-day timeline (tuning shortcuts, known failure modes of distillation under token
   pruning, MoE-specific issues).
### S8 design review — teacher data for budget-tolerance distillation
> Status (Nov 29, 2026): history | Nov 26 proposal, not approved and superseded for current PT-1 details by `adaptor_readiness.md`. See `README.md` for current phase status.

> **Nov 27, 2026: post-training (S8-S10) comes after Dec 3.** Cauldron/FineVision overlap re-filter (S8 hash check) is pending. Phase 4c key-patch maps are a possible distillation target (`controller_roadmap.md`).

> **Nov 26 update:** after this review Vedaang set GQA/TextVQA as evaluation-only and asked for a varied training mix, possibly on-policy distillation and KL + CE. The current state of that discussion is in `archive/2026-11/docs/04_prompts/main_discussion_handoff.md` §5; parts of this document (data §1, trajectory choice) are superseded.

Status: **proposal for Vedaang's approval** (Nov 26, 2026). Nothing is generated or trained until approved.
Sources: three literature/data reviews (Nov 26), the S8 code on main (`adaloop/core/train/teacher.py`,
`orchestration/teacher_cache.py`), the nb05/nb07 results. Claims from papers are cited by section; items marked
*(inference)* are our reasoning, not a published result.

### 0. Summary of what changes

| Topic | Current S8 plan | Proposal | Why |
|---|---|---|---|
| Training data | `lora_train` carved from GQA testdev + TextVQA val (8,549 q) | **Official train splits**: GQA train_balanced + TextVQA train, ~5k q each, stratified, 1–2 q per image | GQA `lora_train` has **198 images** for 6,056 questions; training on eval splits is non-standard |
| Teacher distribution | Cached offline, top-32 + residual, taken from generation logits | **Online teacher** (same model, LoRA disabled, full vocabulary, exact KL) for training; S8 caches answer trajectories + diagnostics only | Answers are 2–6 tokens: one extra forward per step removes the K question, supports any teacher R and on-policy later (TBD §3.1 does exactly this) |
| Fallback if online is too slow | — | Offline top-K + residual, K chosen by the pilot | Pilot measures both |
| Supervised sequence | Teacher-specific greedy answer per R | **Main: ground-truth answer trajectory (same for A and B)**; teacher-specific trajectory as ablation | Removes the sequence-selection confound between A and B |
| Teacher scoring | Logits of the KV-cached generation | **Teacher-forced forward**, the same path as the student | Cache = live by construction |
| Wrong teacher answers | Kept | Kept for the KL (no depth-dependent filtering); imitation and accuracy reported separately; correctness mask = optional ablation | Your rule; TBD shows filtering adds ~0.1 pt |

### 1. Dataset quality and composition (audit, Nov 26)

Current `lora_train` (eval-carved, image-disjoint from test / ctrl_train / dev — verified 0 shared images):

| | GQA | TextVQA |
|---|---|---|
| questions / images | 6,056 / **198** | 2,493 / 1,582 |
| answer length | 1.06 words, 4.7 chars | 1.56 words, 8.5 chars |
| skew | yes/no 35%, top answer 18%, yes+no+left+right ≈ 41% | flat prior; 4% placeholder answers ("unanswerable", "answering does not require reading text") |
| skills | relations 43%, attributes 41%, object/category 15%, logical+compare 18%; **no counting** | OCR (answer in OCR tokens 47%); "how many" 1.9% |
| issues | 4 duplicate (image, question) pairs, 1 with conflicting answers | 9% of items have ≤ 3/10 annotator agreement |

Problems: 198 GQA images is too little visual diversity for a vision-compression LoRA (it can memorize images);
training on the benchmark's evaluation split is not the standard protocol even when image-disjoint.

Official train splits (verified loadable): GQA `train_balanced` 943k q / 72k images (not cached, ~10 GB images; a
subset can stream parquet shards); TextVQA `train` 34.6k q / 22k images (**cached on Inara**, 0 overlap with val images).

**Proposal**: `lora_train` = GQA train_balanced ~5,000 q on ~3,000–5,000 images + TextVQA train ~5,000 q, stratified:
GQA by structural × semantic type (floors for logical/compare; cap yes/no ≤ 35%, any single answer ≤ 5%); TextVQA by
answer type (number / brand-name / other) and answer-in-OCR, agreement ≥ 5/10, placeholders dropped; ≤ 2 questions per
image. ~10k questions is in the range of prior compression post-training (LT-OPD / Glance-ETD: 14k prompts).
ctrl_train / dev / test stay as they are (eval-carved, frozen). Counting is not covered: we state it as a limitation.
Cost: a new split builder for train sources (loaders already take `hf_split` / config names); GQA image subset download.

### 2. Teacher generation (multi-depth)

- Five execution configurations of one frozen model: k = 100%, R ∈ {1..5}, greedy, batch 1, 768 px, no thinking.
- Vision tower once per item, reused across R (exact: the vision tower does not depend on R). Intermediate loop
  states are **not** reused for answers: nb05 shows pass-p states equal the R=p run, but the coda and decoding need
  their own run (and our batch tests show the generation path itself is sensitive).
- Per (item, R): greedy answer ids (incl. end token), parse status, correctness, then a **teacher-forced** forward on
  (a) its own answer and (b) the ground-truth answer, giving per-position entropy, top-1 probability, margin,
  log-prob of the target token. With the online design, full distributions are not stored beyond the pilot.

### 3. Teacher reliability (measured in the pilot, reported per R and benchmark)

Accuracy per R; cross-R answer agreement; entropy / top-1 / margin; calibration (ECE of top-1 prob vs correct);
items where more loops help or hurt; items wrong at every R; answer length and parse rate. Note: the grid's k = 100%
cells (nb08) give teacher accuracy per R on dev/ctrl_train already; the pilot adds it on the training distribution.

### 4–5. KL objective and vocabulary truncation

Forward KL (teacher ‖ student) at temperature 1, fp32 log-softmax over the full vocabulary, gathered at the
teacher's support. Reasons: answers are 1–5 tokens and teacher-forced (no rollout, no exposure bias — *inference*);
reverse KL / on-policy matters for long generations (MiniLLM; GKD §4.1: divergence matters little under greedy).

| Variant | Exact? | Note |
|---|---|---|
| Full-vocab KL (online teacher) | yes | proposal for training |
| Top-K renormalized | biased (Sparse Logit Sampling §2.2: grad = (Σ_K t)·p − t, overconfident head) | not used |
| Top-K + residual bucket | proper divergence on the (K+1)-partition, lower bound of full KL; = LFM2 §3.3 decoupled loss at τ=1 *(our derivation)*; misses how the student spreads tail mass | offline fallback |
| Sampled logits (Sparse Logit Sampling §4, Gemma 3 §2.2) | unbiased (SLS) / biased (Gemma: no IS correction) | high variance on peaked short answers *(inference)* |

Storage (≈ 240k answer positions at 10k items × 5 R): top-K K=32 ≈ 46 MB, K=256 ≈ 0.4 GB; full vocab (~200k, bf16)
≈ 96 GB. The pilot keeps full vocab (≈ 3 GB) to measure every K.

Numerics: residual as `logsumexp` of the complement (already in `split_top`, avoids 1 − Σ rounding); clamp q_other
≥ 1e-12 in fp32; student probabilities gathered at the **teacher's** top-K ids.

### 6. Teacher–student alignment (correctness requirements)

- Same prompt (system + image + question + `ANSWER:` prefill) for teacher and student; only the visual tokens differ.
- Teacher-forced: feed target ids[:-1] after the prompt; the last n logit rows predict the n target ids (incl. end
  token) — as `answer_log_probs` already does; unit test with a shifted-by-one check.
- Mask: answer positions only; prompt and image positions never in the loss.
- Batch 1 throughout (batching changes outputs, decisions Nov 26), so no padding in training or teacher passes.
- Pruning changes only the image span; answer positions are counted from the end, so alignment is unaffected.
- **Trajectory choice**: main = ground-truth trajectory for every sample (identical for A and B, so the only
  difference is the teacher's depth); ablation = teacher-specific greedy trajectory (A: answer at R_s; B: answer at
  R=3). Without this control, A vs B mixes teacher depth with which answer string is supervised.
- Checks: cached = live (pilot), teacher with LoRA disabled = base model (bit-exact), loss = 0 at k=1 with a zero LoRA.

### 7. Offline vs on-policy

| | Offline (teacher-forced) | On-policy (student generates, teacher scores) |
|---|---|---|
| Evidence | ViCO (InternVL3.5 §2.3), TBD | Thinking Machines OPD blog; LT-OPD (+4 pts retention over offline at 5% tokens, long answers); Glance-ETD (JSD on top-100 + tail) |
| Exposure bias | none at train; small for 1–5-token answers *(inference)* | removed |
| Cost / step | student fwd+bwd + teacher fwd | + student decode (≤ 5 steps) |
| Storage | trajectories only (online teacher) | none |

One physical model serves both roles: `with peft_model.disable_adapter(), torch.no_grad():` teacher pass, then the
student pass with the adapter (TBD §3.1). Pitfalls: no checkpointing around the teacher pass; reset loop state / R
per call; teacher R set independently of student R. Plan: offline (teacher-forced, online teacher) is the S9
baseline; the code exposes `teacher_logits(model, inputs, target_ids, R, adapter=False)` and `student_generate(...)`
so on-policy is a later switch, not a rewrite.

### 8. Closest prior work (verified IDs)

ViCO (InternVL3.5, 2508.18265): forward KL full-token → compressed, teacher-forced on SFT data. TBD (2608.28138):
same model with LoRA off as teacher, CE + KL on correct-and-confident positions, gains over LoRA+CE small (58.3 →
58.9). LT-OPD (2609.32353) and Glance-ETD (2611.20006): on-policy self-distillation from a full-token copy, 14k
prompts. GRIP-VLM (2605.13375) and StepPrune (2609.13804) train only a selector (not comparable). Looped papers
(LoopOPD, LoopFormer, ELT, MELT) distill across depth, never with token budgets. Our contribution: the interaction of
distillation, visual compression and weight-shared depth (A vs B), not KL itself.

### 9. Schema

`items.parquet` (once per item): benchmark, item_id, image_id, image sha1, source split, question, question type
(GQA structural/semantic; TextVQA answer type, in-OCR), ground-truth answers, gt target ids.
`teacher.parquet` (per item × R): R, k=1.0, n_visual, pred, answer ids, parse_ok, correct, per-position
entropy / top1 / margin / logp(target) for own and gt trajectory, n_new, latency.
`pilot_logits/` (pilot only): full-vocab fp16 log-probs for own and gt trajectory.
Run metadata (once per run): model revision, tokenizer/processor versions, res_px, prompt hash, precision, generation
settings, config + git hash, code_version. Sharded by item, resumable, verified by a checksum per part.

### 10. Pilot (nb09 rewritten)

500 items (250 GQA + 250 TextVQA, stratified as in §1) × R 1..5 = 2,500 teacher records, 4 copies, batch 1.
Outputs: §3 reliability table; K study for K ∈ {16, 32, 64, 128, 256, full} — retained mass (mean, 5th pct, worst),
KL error vs full, logit-gradient cosine and norm ratio vs full, broken down by R, benchmark, correctness, position;
cached = live check; online-teacher step time vs offline; a 20-step backward pass for A and B (loss falls, grads reach
LoRA at R=1,3,5). Estimated time: generation + scoring ≈ 20–30 min on 4 copies; K study on CPU minutes; ~3 GB storage.

### 11. Acceptance criteria for scaling (and for S9)

1. Pilot cached = live: max |Δ log p| ≤ 1e-2 on target tokens; argmax equal.
2. Trajectory alignment tests pass; LoRA-off = base, bit-exact.
3. Teacher parse rate ≥ 98% at every R.
4. Online-teacher step ≤ 1.6× the student-only step, or else offline top-K with K = smallest K whose retained mass ≥
   0.99 at the 5th percentile, KL error < 1% and gradient cosine ≥ 0.99.
5. Backward smoke for A and B: loss falls over 20 steps, k=1 loss ≈ 0 at init.

### 12. Decisions for Vedaang

1. **Training data: official train splits** (recommended) or keep the eval-carved `lora_train` (state it in the paper)?
2. **Online teacher** (full vocab, no cache) as the main design, offline top-K as fallback?
3. **Supervised trajectory: ground truth** for both A and B (main) + teacher-specific as ablation?
4. B's teacher depth: R=3 (your spec) — confirmed?
5. Pilot of 500 items as specified, then the S9 smoke?

Mandatory for Dec 3: data switch (or documented keep), pilot §10, A and B with one trajectory choice. Optional: the
trajectory ablation, correctness-mask ablation, K study beyond the pilot. Future: on-policy, reverse KL / JSD,
counting data, thinking-mode teacher.
## PT-2 QAFE (global + local encoder)
> Status (Nov 29, 2026): current research/design spec, rewritten Nov 29 | QAFE global + local is the current focus; D1 is proposed first, pending Vedaang's go. See `README.md` and `docs/STATUS.md`.

> **Priority update (Nov 29, 2026):** QAFE global + local is now the stated focus; proposed first is the training-free D1 test in the build spec, pending Vedaang's go. The detailed design below remains a proposal, not an approved implementation plan.

v2 · Nov 24, 2026 · owner: Vedaang · working name, rename freely
**Read this first.** It covers the idea, the evidence, what is already done in the literature and what is not, the decisions still open, and the phases. Build details are in `docs/04_post_training_encoder/qafe_build_spec.md`.
Related: `archive/2026-11/docs/02_loop/adaloop_execution_plan.md` (AdaLoop phases A–C), `docs/adaloop_build_spec.md` (AdaLoop build), `docs/00_vision/reading_brief.md` (paper cards).

---

### 1. The idea in one paragraph

A vision encoder that reads **the image and the question** and gives the decoder **fewer, smarter tokens**. Regions the question needs stay at native patch size. Regions it does not need are **merged into bigger patches** inside the ViT, which also saves ViT compute. A few **global tokens** always summarise the whole image. Every output token is **text-conditioned**. The number of output tokens depends on the image, the question and a budget. The encoder is built as an **adapter on a host VLM's own ViT**, so it can plug into a normal VLM (Qwen3-VL) and into our looped VLM (varloop). In the looped VLM, the loop can later ask the encoder to **upgrade coarse regions to fine** or **zoom into a crop**.

```mermaid
flowchart LR
  IMG["Image (any resolution)"] --> STEM["ViT early layers<br/>all native patches"]
  Q["Question (optional)"] --> QC["Question signal"]
  STEM --> R{"Router<br/>image + question + budget"}
  QC --> R
  R -->|needed| FINE["Keep native patches"]
  R -->|not needed| COARSE["Merge to 2× / 4× patches"]
  STEM --> GLB["Global tokens (always kept)"]
  FINE & COARSE & GLB --> TOP["ViT later layers<br/>question-conditioned"]
  QC --> TOP
  TOP --> OUT["Variable number of<br/>text-conditioned tokens"] --> DEC["Decoder<br/>(Qwen3-VL or looped varloop)"]
```

**Physical limit:** the encoder cannot create detail finer than the input pixels. "Smaller patch" means *keep native size*; "bigger patch" means *merge*. Finer-than-input detail needs a **high-resolution crop**, which is a loop action, not an encoder feature.

---

### 2. Why this, and what the evidence says

#### 2.1 How frontier VLMs encode images today

| Model | Encoding | Question-aware? | Token count set by |
|---|---|---|---|
| Kimi K3 (MoonViT-V2) | Native resolution up to 3584², trained from scratch with next-token prediction, fixed 2×2 pixel shuffle (p.9–10) | No | Image size |
| Inkling 2 / varloop | Native-resolution ViT, 2D rotary, CLS token, 2×2 merge; 23L, 1024d, 20 px (NeMo code docs, model card) | No | Image size |
| Qwen2.5-VL / Qwen3-VL | Native resolution, 2×2 MLP merger; Qwen2.5 uses window attention; Qwen3 adds DeepStack | No | Image size |
| InternVL3.5 | 448² tiles, pixel shuffle; Flash adds per-tile router (256 vs 64 tokens) | No (image content only) | Size + content |
| Molmo / Molmo2 | Low-res global + overlapping high-res crops, 2×2 attention pooling | No | Size |
| LLaVA-UHD v4, NVILA | Slices / multi-scale tiles, compression inside or after the ViT | No | Size |

**Gap:** no frontier encoder uses the question while encoding. All adaptivity is from image size or image content.

#### 2.2 What question-conditioned pruning and selection achieve

- **Efficiency works:** 10–30% of tokens keeps ~95–99% of accuracy (CRISP, HQAP, GRIP, TPRL, StepPrune).
- **Adaptive count per question adds little:** ≤ 0.9 pp (StepPrune Fig. 3c), +0.2 pp (HQAP Table I), sometimes negative (MVP App. Table 6).
- **Question inside the ViT helps at the same token count:** +0.8–5 pts (QA-ViT Table 1).
- **Detail-heavy tasks break:** OCRBench 590 vs 848 at 5% tokens (Glance-ETD); DocVQA 66.8 vs 95.1 with SparseVLM at 50% (AdaptVision Table 1); training-free encoder pruning collapses grounding (Rescuing Table 1).

#### 2.3 Does "cleaner tokens → better answers" hold?

- **Beating full tokens is rare and small:** mostly POPE, ≤ 2 pts.
- **The POPE gain is probably not relevance.** A question-agnostic pruner (DivPrune) gets the same gain (GRIP Table 1). The likely cause is an answer-bias shift: less evidence → more "no".
- **On safety, relevance-only keeping is harmful:** it concentrates attention and raises jailbreak success (Token-Pruning Vulnerabilities).
- **Why accuracy usually doesn't rise:**
  1. The decoder's attention already selects what is relevant.
  2. A selector miss costs the whole item, while extra tokens cost little.
  3. The question often can't tell you where to look ("what's unusual?", counting).
  4. Decoders are trained on full token sets, so pruned inputs are out of distribution.

**Consequence for our claims:**

| Claim | Strength |
|---|---|
| **Main:** at a matched token budget, QAFE beats uniform downscaling and image-only compression; the gap grows as the answer region shrinks | Plausible, untested — first experiment |
| **Secondary:** at ≤ 25–35% of tokens, QAFE matches full tokens and cuts ViT + prefill time | Likely, given prior work |
| **Loop coupling:** loop-driven refinement beats encoder-only QAFE at matched cost | Open — the novel core |
| **Stretch:** beats full tokens on clutter / hallucination strata | Weak prior — test with controls, don't assume |

---

### 3. What is done, partly done, and not done

| Component | Status | Closest work (what they did) |
|---|---|---|
| Global thumbnail + local crops | **Done** | Molmo, LLaVA-UHD, InternVL, NVILA |
| Question injected into the ViT | **Done** | QA-ViT (top-L layers, token count unchanged); LoopLook / AdaLoop (zero-init FiLM / AdaLN, looped ViT) |
| Question-driven budget over thumbnail + crops + tokens | **Done (training-free)** | HQAP |
| Low-res glance → re-encode relevant regions | **Done (MLLM trained)** | Glance-ETD |
| Crop requested by the model | **Done (RL, generated token)** | AdaptVision, VisionThink |
| Merge tokens inside the ViT to save encoder cost | **Done (image-only)** | LLaVA-UHD v4, DynamicViT, ToMe, SmartVL (image + budget) |
| Variable token count per input | **Done** | StepPrune, TPRL, InternVL3.5 ViR |
| Variable patch size (quadtree-style) | **Exists image-only — not verified this session** | Adaptive-patch / quadtree ViTs |
| **Question-conditioned, in-ViT variable patch size, frozen decoder, plug-in** | **Partly open** | Nearest: Glance-ETD (trains MLLM), QA-ViT (no reduction), UHD v4 (no question) |
| **Matched-budget test vs uniform downscaling, stratified by evidence size** | **Open as a clean study** | — |
| **Decoder-loop state decides when/where to refine (coarse → fine, crop)** | **Open** | Nearest: LoopZip (drop-only, fixed schedule), AdaptVision / VisionThink (generated tool call), LoopLook (loops the encoder) |

**Positioning.** QAFE alone is mostly a combination, with a partly open slot (frozen-decoder, question-conditioned, in-ViT variable patching) and a clean matched-budget study. The **loop coupling** is the publishable core. QAFE is the module that makes it possible and gives the paper a strong ablation section.

#### 3.1 How prior work trained their modules (facts, not our choice)

| Paper | Signal |
|---|---|
| QA-ViT | CE on answers; LoRA on LLM + question MLPs |
| Glance-ETD | Single-rollout self-distillation; MLLM trained |
| InternVL3.5 ViR | Consistency KL (compressed vs full), then router CE on loss-ratio labels; backbone frozen in router stage |
| SmartVL | Supervised + FLOPs penalty; Gumbel-sigmoid mask |
| GRIP-VLM | SFT warm-up → GRPO; LLM frozen; RL over SFT +0.1–0.4 pp encoder-side |
| StepPrune | CE + expected-length penalty, noise-gated surrogate |
| AdaptVision / VisionThink | RL (VisionThink: LLM-as-judge reward + call-ratio penalty) |
| LoopLook / AdaLoop | Next-token loss + depth penalty / deep supervision; zero-init conditioning |
| DynamicViT | Gumbel + distillation + keep-ratio loss |

**We do not pre-select the training signal.** Phase P1 decides it by experiment (§5).

---

### 4. Hypotheses (falsifiable)

| ID | Hypothesis | Killed if |
|---|---|---|
| **H-F** (foveation) | Thumbnail + oracle crop beats uniform downscaling at the same token count on small-target items | Oracle crop gain < `<Y_F>` pts on the small-target stratum |
| **H-T** (tolerance) | A frozen decoder accepts merged (coarse) tokens with little loss | Coarse-merge emulation loses > `<δ>` pts vs dropping at the same count |
| **H-R** (relevance is learnable early) | ViT features at some layer ℓ ≤ ⅔ depth, plus the question, predict the evidence region | Probe AUROC < `<AUC_MIN>` at every layer ≤ ⅔ depth |
| **H-C** (conditioning helps) | Zero-init question conditioning improves accuracy at fixed tokens with a frozen decoder | No gain over the no-conditioning adapter at matched training |
| **H-N** (noise) | Question-relevant selection beats full tokens on clutter / hallucination strata after controls (random-k, mean-token replacement, yes-ratio) | Gain vanishes under controls |
| **H-L** (loop) | Loop-driven upgrade / zoom beats encoder-only QAFE at matched measured cost | No gain at matched cost |

---

### 5. Open design decisions and the experiment that decides each

| Decision | Options | Decided by |
|---|---|---|
| Is the main claim viable at all? | go / efficiency-only / stop | **D1** foveation oracle |
| Coarse token format | merged (pooled) vs dropped | **D2** tolerance test |
| Where global tokens go | separate thumbnail segment vs pooled in-grid vs none | **D2** |
| "Better than full" claim | keep / drop | **D3** noise controls |
| Router layer ℓ; single-stage vs two-stage (glance → re-encode) | ℓ ∈ {4, 8, 12, 16}; fallback to two-stage | **D4** relevance probe |
| Keep question conditioning? Mechanism? | AdaLN vs QA-ViT concat vs none | **D5** conditioning pilot |
| **Training signal** | distillation · SFT on answers · router labels (loss-ratio or oracle boxes) · RL (GRPO, rule-based reward) · mixes | **D6** training-signal bake-off |
| Host for development | Qwen3-VL vs varloop | Engineering check in P0 (DeepStack, positions) |
| Adaptive count vs fixed budget | router chooses n vs budget given | Ablation in P3 |

#### 5.1 How we decide distillation vs reward (D6 logic)

Run each objective on the **same small setup** (same host, same ~20K samples, same steps, same trainable params), then evaluate at **matched token budgets** on dev.

| Objective | What it optimises | Upper bound | When it is the right choice |
|---|---|---|---|
| **Distillation** (KL to the full-token teacher) | Copy the full model's answer distribution with fewer tokens | **The teacher** — cannot exceed it | Goal is parity at low cost (main + secondary claims) |
| **SFT** (CE on ground-truth answers) | Correct answers | Can exceed the teacher; noisier | Teacher is often wrong on the target strata |
| **Router supervision** (loss-ratio labels / oracle boxes) | Router picks the right regions | The label quality | Router is the weak link (low recall of evidence) |
| **RL** (GRPO, reward = correct − λ·tokens) | Final correctness under a budget | Can exceed the teacher | Above-teacher headroom exists **and** the reward signal isn't starved |

**Diagnostics logged for every objective:**
- Dev accuracy at b ∈ {0.2, 0.35, 0.5}, plus the sample-efficiency curve.
- Budget calibration |n/N − b|.
- Evidence recall: fraction of evidence units kept fine.
- Teacher-agreement rate; accuracy on teacher-wrong items.
- RL only: fraction of GRPO groups with zero advantage (all-correct or all-wrong) and reward variance.

**Decision rule (pre-registered):**
1. If D3 finds **no** above-full headroom → the target is the teacher. Pick the best dev objective at matched tokens; if tied within CI, take the cheapest (usually distillation).
2. If D3 **does** find headroom on some strata → add an outcome term (CE or RL). Keep RL only if it beats the best non-RL objective by ≥ `<RL_MARGIN>` pts **and** its zero-advantage fraction is < `<ZA_MAX>`.
3. If evidence recall is the bottleneck (low recall, high accuracy loss) → add router supervision whatever the objective.

---

### 6. Phases

```mermaid
flowchart TD
  P0["P0 Infra<br/>host adapters, data with evidence boxes,<br/>eval + timing"] --> P1
  P1["P1 Decision experiments (no / light training)<br/>D1 foveation · D2 tolerance · D3 noise · D4 relevance probe"] --> G1{"Gate Q1<br/>is QAFE worth building?"}
  G1 -->|yes| P2["P2 Build modules<br/>conditioning, router, merger, global, encoder"]
  G1 -->|efficiency-only| P2
  G1 -->|no| X["Stop QAFE<br/>keep CRISP selector for AdaLoop"]
  P2 --> P3a["P3a Pilots<br/>D5 conditioning · D6 training-signal bake-off"]
  P3a --> G2{"Gate Q2<br/>signal chosen?"}
  G2 --> P3b["P3b Full training + ablations<br/>on development host"]
  P3b --> G3{"Gate Q3<br/>beats baselines at matched tokens?"}
  G3 -->|yes| P4["P4 Port to varloop<br/>+ loop actions: upgrade / zoom"]
  G3 -->|no| Y["Report efficiency result;<br/>loop paper uses CRISP"]
  P4 --> G4{"Gate Q4<br/>loop coupling wins?"}
  G4 --> P5["P5 Optional<br/>RL / joint training with controller"]
```

| Phase | Goal | Output | Gate |
|---|---|---|---|
| **P0** Infra | Host adapters (varloop, Qwen3-VL) with identity tests; datasets with evidence boxes and strata; eval + A40 timing | Working harness | Identity tests pass |
| **P1** Decision experiments | D1–D4, mostly no training | `decisions.md` entries | **Q1:** D1 passes → full QAFE; D1 fails but D2 passes → efficiency-only QAFE; both fail → stop |
| **P2** Build | All QAFE modules; adapter off ⇒ host exactly | `qafe/` package | Unit + identity tests |
| **P3a** Pilots | D5 conditioning; D6 objective bake-off | Chosen conditioning + training signal | **Q2:** decision rule §5.1 |
| **P3b** Train + ablate | Full training on the development host; ablations A1–A10 | Main + ablation tables | **Q3:** beats uniform downscaling **and** the CRISP-style selector at matched tokens on ≥ 2 small-target benchmarks, CI excludes 0; grounding doesn't collapse |
| **P4** Loop integration | QAFE on varloop; LOOK actions = upgrade / zoom; plug into AdaLoop controller | Loop-coupled results | **Q4:** beats encoder-only QAFE and AdaLoop B6 baselines at matched measured cost |
| **P5** Optional | RL / joint controller + encoder | — | Only if P4 positive |

#### 6.1 How this plugs into the AdaLoop proposal

| AdaLoop step (`execution_plan.md`) | QAFE role |
|---|---|
| A6 selector | QAFE emulation (D2) and CRISP are both candidate first-pass selectors |
| A3 test 3 (insert / restart) | Decides whether upgrade / zoom tokens can be inserted mid-loop |
| B2 LOOK action | Implemented as **upgrade** (coarse → fine, reusing cached early-ViT features) or **zoom** (crop at higher resolution) |
| B1 features | Add "attention mass on coarse tokens" as a LOOK signal |
| C2 text-conditioned encoder | **Replaced by this spec** |
| C3 joint GRPO | P5 |

#### 6.2 Timeline (indicative)

| Window | Phase |
|---|---|
| Nov 25–30 | P0 + P1 (D1–D3 on the inference pipeline; D4 probe is cheap) |
| Dec 1–14 | P2 build; P3a pilots at small scale |
| Jan wk 1–2 | P3b full training + ablations (development host) |
| Jan wk 2–4 | P4 varloop port + loop coupling |

---

### 7. Evaluation (summary)

- **Strata:**
  - Small target / high-res: V*, HR-Bench, TextVQA, OCRBench, DocVQA, ChartQA
  - General: GQA, MMBench, MMStar
  - Hallucination: POPE with yes-ratio + F1, HallusionBench
  - Reasoning: MMMU, MathVista
  - Grounding guardrail: RefCOCO
- Every result is also split by **evidence-area ratio** where boxes exist.
- **Baselines at matched tokens:** full · uniform downscale · fixed pooling · ToMe (in-ViT, image-only) · uniform in-ViT merge (UHD-v4-lite) · CRISP-style · HQAP-style · DivPrune · Glance-ETD (if code available) · oracle-box upper bound.
- **Cost:** tokens, ViT ms, prefill ms, TTFT on A40.
- **Statistics:** paired bootstrap, ≥ 500 items per benchmark, pre-registered thresholds.

---

### 8. Risks

| Risk | Signal | Response |
|---|---|---|
| Oracle foveation doesn't beat uniform downscaling | D1 | Efficiency-only QAFE; loop-first paper |
| Frozen decoder rejects merged tokens | D2 | LoRA on projector / first decoder layers |
| Relevance not predictable early in the ViT | D4 | Two-stage design: glance → re-encode (closer to Glance-ETD) |
| Distillation caps us at the teacher | D3 + D6 | Outcome term (CE / RL) on strata with headroom |
| RL signal starved | D6 zero-advantage fraction | Drop RL |
| Qwen3-VL DeepStack complicates merging | P0 | Develop on varloop only |
| A competing paper releases a frozen-decoder version | Lit watch | Lean on loop coupling |

---

### 9. Not verified

- **Web extractions only:** QA-ViT, VisionThink (abstract), Token-Pruning Vulnerabilities (HTML).
- **Inkling ViT:** NVIDIA NeMo code docs, not a paper.
- **Qwen3-VL:** "no window attention" inferred from the report, not the code.
- **Adaptive-patch-size ViT literature:** not read this session.
- **LoopLook / AdaLoop:** existing notes, not PDFs.


### Training signal from Phase 4c (added Nov 27, 2026)
- Key-patch maps: the model's own attention over image patches (layer 17, also 10 and 14, sinks removed) on items it answers correctly, a self-teacher.
- The cut test confirms them: keep only the top 25% of patches by the map and re-ask; right answer kept = key patches confirmed. Compare with DivPrune at the same k.
- Use: target for question-aware token selection (which tokens go to the decoder). Source and risks: `docs/03_training_adaptor/controller_roadmap.md`, Phase 4c (proposed, not run).
### QAFE low-level build spec (agent-ready)
> Status (Nov 29, 2026): current plan, rewritten Nov 29 | QAFE global + local is current focus; D1 (S1.2) is the proposed first step, pending Vedaang's go. Build has not started. See `README.md` and `docs/STATUS.md`.

> **Priority update (Nov 29, 2026):** D1 is proposed as the first QAFE step, pending Vedaang's go. The detailed sequence below remains a build proposal; do not start later steps before prerequisites and approval.

v1 · Nov 24, 2026 · companion to `docs/04_post_training_encoder/qafe_spec.md` (the why and the phases)
Follow the steps **in order**. Each step lists: **Goal · Depends on · Do · Interface · Tests · Output · Feeds decision**. Do not start a step until its dependencies' tests pass.

Placeholders: `<REPO>`, `<MODEL_DIR>`, `<DATA_DIR>`, `<RESULTS_DIR>`, `<CKPT_DIR>`, `<HOST>` ∈ {`varloop`, `qwen3vl`}. Thresholds in `<ANGLE_BRACKETS>` go in `configs/prereg.yaml` **before** any test-split run.

---

### 0. Conventions for the agent

1. **Package:** `<REPO>/qafe/`, a sibling of `<REPO>/adaloop/`. QAFE never edits `adaloop/`; AdaLoop imports QAFE through `qafe/api.py` only.
2. **Layers** (strict, top to bottom):
   - `scripts/` and `notebooks/` (entry points, inspection only)
   - `qafe/api.py` (public entry points)
   - `qafe/orchestration/` (experiments, trainers)
   - `qafe/core/` (modules)
   - `qafe/schemas/` + `qafe/utils/`
   
   Notebooks call only `api.py`. No logic in notebooks.
3. **Identity rule:** every QAFE module must be bypassable. With QAFE disabled, or with all regions forced fine and gates at zero, outputs must be **token-exact** equal to the unmodified host on 20 items.
4. **Determinism:** greedy decoding, fixed seeds, short-answer mode (thinking skipped or capped per AdaLoop decision A2).
5. **Logging:** every evaluation row is written to `qafe_runs.parquet` (§2.3). Every decision goes in `<RESULTS_DIR>/qafe/decisions.md`.
6. **Never touch the test split** until Gate Q3.

---

### 1. Repository layout

```
<REPO>/
  qafe/
    api.py                      # build_encoder(), encode(), upgrade(), zoom(), run_experiment()
    schemas/
      items.py                  # Item, EvidenceBox
      tokens.py                 # VisualTokenSet, RouteMap, StemCache
      runs.py                   # parquet schemas + validators
    hosts/
      base.py                   # HostAdapter protocol
      varloop.py                # VarloopHost
      qwen3vl.py                # Qwen3VLHost
    core/
      grid.py                   # patch/unit/block index math, positions
      question.py               # QuestionPooler, NullQuestion
      condition.py              # AdaLNModulator (zero-init), QAViTConcat (ablation)
      router.py                 # Router, budget FiLM, gumbel/hard decisions, budget enforcement
      merge.py                  # QuadtreeMerger: build coarse virtual patch groups
      global_tokens.py          # GlobalPool, ThumbnailGlobal (ablation)
      scale_embed.py            # ScaleEmbedding (zero-init)
      encoder.py                # QAFEEncoder: assembles everything
      selectors.py              # emulation selectors for D1–D3: uniform, crisp, random, oracle_box
      emulate.py                # post-projector merge emulation (D2)
    orchestration/
      exp_d1_foveation.py
      exp_d2_tolerance.py
      exp_d3_noise.py
      exp_d4_probe.py
      teacher_cache.py          # cache full-token teacher logits
      labels_lossratio.py       # ViR-style router labels
      train_distill.py
      train_sft.py
      train_router_sup.py
      train_grpo.py
      bakeoff.py                # D6 driver: same setup, all objectives
      ablations.py
      eval_qafe.py              # matched-budget evaluation + baselines
    data/
      loaders.py                # benchmark + training loaders → Item
      evidence.py               # box extraction per dataset, evidence-area ratio
      strata.py                 # stratum assignment
    utils/
      timing.py  stats.py  io.py  seeds.py
  configs/qafe/
    base.yaml  prereg.yaml  hosts/{varloop,qwen3vl}.yaml  exp/*.yaml  train/*.yaml
  tests/qafe/
    test_grid.py test_identity.py test_router_budget.py test_merge_shapes.py
    test_positions.py test_schemas.py test_teacher_cache.py test_upgrade.py
  notebooks/qafe/
    01_host_inspect.ipynb  02_d1_d3_results.ipynb  03_probe.ipynb  04_bakeoff.ipynb
```

---

### 2. Data contracts

#### 2.1 Items (`qafe/schemas/items.py`)
```python
@dataclass
class EvidenceBox:
    x0: float; y0: float; x1: float; y1: float      # pixels, original image
    source: str                                     # "textvqa_ocr" | "vstar" | "gqa_sg" | "viscot" | "refcoco"

@dataclass
class Item:
    item_id: str; benchmark: str; split: str        # dev | train | test
    image_path: str; image_hw: tuple[int, int]
    question: str; answers: list[str]
    evidence: list[EvidenceBox] | None
    evidence_area_ratio: float | None               # union box area / image area
    stratum: str                                    # small_target | general | halluc | reasoning | grounding
```
Item manifests are stored as `<DATA_DIR>/qafe/manifests/<benchmark>_<split>.jsonl`, one `Item` per line. Split IDs are frozen and hashed into `configs/qafe/splits.lock`.

#### 2.2 Tokens (`qafe/schemas/tokens.py`)
```python
@dataclass
class RouteMap:                    # per image
    unit_hw: tuple[int, int]       # merge-unit grid (Hu, Wu)
    level: Tensor                  # [Hu, Wu] int8 in {0: fine, 1: 2x2-merged, 2: 4x4-merged}
    block_id: Tensor               # [Hu, Wu] int32, id of the output token covering each unit
    scores: Tensor | None          # [Hu, Wu] router relevance (for logging / upgrade)

@dataclass
class StemCache:                   # saved for upgrade() in the loop
    layer: int                     # ℓ
    feats: Tensor                  # [Hp*Wp, d_vit] patch features at layer ℓ (all patches)
    pos: Tensor                    # [Hp*Wp, 2]
    q: Tensor | None               # pooled question vector used

@dataclass
class VisualTokenSet:              # what the decoder receives (superset of adaloop VisualTokens)
    feats: Tensor                  # [N_out, d_dec] after host merge + projector
    pos: Tensor                    # [N_out, 2] float (row, col) in unit coordinates (block centre)
    level: Tensor                  # [N_out] int8 (-1 = global token)
    is_global: Tensor              # [N_out] bool
    route: RouteMap
    stem: StemCache | None
    n_vit_tokens: int              # tokens processed by ViT layers ≥ ℓ (cost)
```

#### 2.3 Run rows (`qafe_runs.parquet`)
```
item_id, benchmark, split, stratum, evidence_area_ratio,
host, method, budget_b, n_out_tokens, n_global, frac_fine,
evidence_recall,               # fraction of evidence units at level 0 (NaN if no boxes)
pred, correct, yes_ratio_flag, # POPE: 1 if pred == "yes"
t_vit_ms, t_prefill_ms, t_decode_ms, ttft_ms, peak_mem_gb,
flops_vit, flops_prefill,
exp_id, config_hash, git_hash, gpu_type, seed
```
`tests/qafe/test_schemas.py` validates every writer.

#### 2.4 Other artefacts
| File | Content |
|---|---|
| `<RESULTS_DIR>/qafe/teacher/<host>/<item_id>.pt` | `{"answer_ids": [T], "topk_ids": [T,32], "topk_logp": [T,32]}` from the full-token teacher |
| `<RESULTS_DIR>/qafe/labels/lossratio_<host>.parquet` | `item_id, block_r, block_c, level_tested, kl_increase` |
| `<RESULTS_DIR>/qafe/probe/<host>_layer<ℓ>.parquet` | `item_id, unit_r, unit_c, score, is_evidence` |
| `<RESULTS_DIR>/qafe/decisions.md` | one entry per gate / decision |

---

### 3. Host adapter (the only host-specific code)

```python
# qafe/hosts/base.py
class HostAdapter(Protocol):
    patch_px: int                  # varloop 20; qwen3vl <CHECK>
    merge: int                     # 2 (2x2 merge before projector)
    n_vit_layers: int              # varloop 23
    d_vit: int; d_dec: int

    def preprocess(self, image, max_px: int) -> tuple[Tensor, tuple[int,int]]: ...   # pixels, (Hp, Wp)
    def patch_embed(self, pixels) -> tuple[Tensor, Tensor]: ...                      # feats [Hp*Wp, d_vit], pos [Hp*Wp, 2]
    def vit_layers(self, x, pos, start: int, end: int, layer_hook=None) -> Tensor: ...  # variable-length OK
    def merge_project(self, x_groups: Tensor) -> Tensor: ...                         # [N, 4, d_vit] -> [N, d_dec]
    def build_inputs(self, vts: "VisualTokenSet", prompt: str) -> dict: ...          # splice tokens at their positions
    def generate(self, inputs: dict, max_new_tokens: int) -> str: ...
    def answer_logprobs(self, inputs: dict, answer_ids: Tensor) -> Tensor: ...       # teacher-forced, [T, V] or top-k
    def embed_text(self, ids: Tensor) -> Tensor: ...                                 # decoder input embeddings (frozen)
```

**Host notes the agent must resolve in step S0.1 and record in `docs/04_post_training_encoder/qafe_hosts.md`:**

| Item | varloop | qwen3vl |
|---|---|---|
| Patch size, merge | 20 px, 2×2 | `<CHECK>`, 2×2 |
| ViT attention | full, per image, 2D rotary (NeMo docs) | `<CHECK>` window attention? |
| Accepts float / arbitrary 2D positions in ViT | `<CHECK>` | `<CHECK>` |
| How visual positions reach the decoder | `<CHECK>` (relative bias + short convs; keep original positions) | M-RoPE (t, h, w) `<CHECK>` |
| Extra streams to merge consistently | — | **DeepStack** features from intermediate ViT layers → LLM layers 1–3 `<CHECK layer ids>` |
| Separate image segment possible (for thumbnail global) | `<CHECK multi-image>` | yes (multi-image) |

---

### 4. Index math (`qafe/core/grid.py`)

- Patch grid (Hp, Wp). **Unit** = merge × merge patches (2×2). Unit grid Hu = Hp/2, Wu = Wp/2. Pad to a multiple of 4 units with a pad mask.
- **Levels:** L0 = 1 unit → 1 output token; L1 = 2×2 units → 1 token; L2 = 4×4 units → 1 token.
- **Inside the ViT, every output token is represented by 4 "virtual patches"** (a 2×2 group), so the host projector is unchanged. For a block at level L, virtual patch (i, j) = mean of the patches in quadrant (i, j) of the block.
  - ViT tokens after ℓ = 4 × N_out (excluding global).
  - Virtual patch position = quadrant centre (float).
- **Output token position** = block centre in unit coordinates.
- Required functions:
```python
def unit_grid(Hp, Wp, merge=2) -> tuple[int,int]: ...
def blocks_from_levels(level: Tensor) -> tuple[Tensor, Tensor]: ...  # block_id map, block list [(r0,c0,size)]
def virtual_patches(feats, pos, blocks, Hp, Wp) -> tuple[Tensor, Tensor]: ...   # [4*N, d], [4*N, 2]
def evidence_units(boxes, image_hw, Hu, Wu, patch_px, merge) -> Tensor: ...     # [Hu, Wu] bool
```
- **Tests (`test_grid.py`):** all-L0 levels reproduce the original patch order and positions; any level map tiles the image exactly once; token count formula is correct; evidence-unit mapping round-trips on synthetic boxes.

---

### 5. Build steps

#### Phase P0 — Infrastructure

**S0.1 Host adapters**
- **Goal:** both hosts runnable through `HostAdapter`.
- **Do:** implement `VarloopHost` (reuse `adaloop/load.py` handles; R fixed at 3) and `Qwen3VLHost`. Fill the §3 table.
- **Tests:** `test_identity.py::host_passthrough` — `build_inputs` + `generate` with the unmodified token set equals the host's own `generate` (token-exact, 20 items per host).
- **Output:** `qafe/hosts/*.py`, `docs/04_post_training_encoder/qafe_hosts.md`.

**S0.2 Data + evidence + strata**
- **Do:** loaders for V*, HR-Bench, TextVQA (OCR boxes), DocVQA, ChartQA, OCRBench, GQA (scene-graph boxes for objects named in the question), MMBench, MMStar, POPE, HallusionBench, MMMU, RefCOCO; training sources (Visual-CoT boxes, LLaVA-665K subset, TextVQA/DocVQA/ChartQA train, GQA train, RefCOCO train). Compute `evidence_area_ratio` and `stratum`. Freeze splits: dev 200, test 500 per benchmark.
- **Tests:** boxes inside image bounds; ratio ∈ (0, 1]; no item ID shared between train and dev/test (also across sources: image-hash check).
- **Output:** manifests, `splits.lock`.

**S0.3 Evaluation harness**
- **Do:** `orchestration/eval_qafe.py`. Takes `(host, method, budget, items)` → rows (§2.3). Official scorers (reuse `adaloop/eval/scorers.py`). Timing on A40 at batch 1 via `utils/timing.py` (CUDA events, warm-up 5).
- **Tests:** full-token run on 50 dev items reproduces public numbers within plausible range; nondeterminism re-run on 50 items logged.

#### Phase P1 — Decision experiments

**S1.1 Selectors and emulation (`core/selectors.py`, `core/emulate.py`)**
- **Selectors** (all return a per-unit relevance map):
  - `uniform`: constant
  - `random`: seeded
  - `crisp`: cosine of projected visual tokens vs decoder input embeddings of question nouns (spaCy), + diversity fill — same definition as AdaLoop A6
  - `oracle_box`: `evidence_units`
- **Emulation** (`emulate.py`, post-projector, no training): given a level map, pool decoder tokens of merged blocks (mean over the units' projector outputs), position = block centre. Optional global tokens: pool to G×G.
- **Tests:** at budget 1.0 every selector reproduces the full run.

**S1.2 D1 — Foveation oracle (proposed first QAFE step; pending Vedaang's go)** (`exp_d1_foveation.py`)
- **Conditions at matched token count N_b** (b ∈ {0.15, 0.25}):
  - (a) uniform downscale to N_b
  - (b) thumbnail + crop around the oracle box
  - (c) thumbnail + crop around the `crisp` peak
  - (d) thumbnail + random crop
  - (e) full tokens (reference)
- **Thumbnail:** downscale to `<THUMB_TOKENS>` (e.g. 64). Crop fills the rest at native resolution. Crop box = evidence box expanded to the budget area, aspect clamped, inside the image.
- **Thumbnail + crop format:**
  - Qwen3-VL: two images.
  - varloop: two images if supported (S0.1); otherwise a side-by-side composite (logged as such).
- **Items:** dev splits of V*, TextVQA, GQA, ChartQA (300 each if dev is too small, drawn from the train manifest, marked `split=probe`).
- **Analysis:** accuracy by condition × stratum × evidence-area-ratio bins; paired bootstrap of (b − a), (c − a), (c − d).
- **Decision (Gate Q1 input):** H-F holds if (b − a) ≥ `<Y_F>` on small-target, CI excluding 0.

#### As built: training-free D1 (Nov 30)

The S1.2 experiment is implemented in `qafe/`, with execution in `notebooks/04_post_training_encoder/execution/07_qafe_d1_run.ipynb`
and saved-row analysis in `notebooks/04_post_training_encoder/05_qafe_d1.ipynb`. It runs a frozen model; it does not
implement a trainable QAFE encoder. Outputs go to `execution_results/04_post_training_encoder/qafe_d1/`.

The implementation differs from this proposal:

| Topic | As built |
|---|---|
| Relevance selection | Scores thumbnail tokens with the question-noun relevance scorer, then selects the best crop window. It does not run a separate full-resolution CRISP pass. |
| Conditions | Includes full, lowres, divprune, global_only, local_only, global_random, global_relevant, global_attn, global_oracle, and global_attn_full. The last two use privileged information and carry `oracle: true`. |
| Partial budgets | `global_only` and `local_only` use partial token budgets and remain separate conditions; matched-budget analysis filters by the recorded tolerance. |
| Prompts | Prompt text is config-driven. The two-image prompt identifies image 1 as the global thumbnail and image 2 as the crop; grounding coordinates refer to image 1. Separate prompts cover global-only, local-only, and side-by-side fallback layouts. |
| FLOPs | Thumbnail ViT cost is charged conservatively when the thumbnail pass supports scoring or attention. Selector and attention costs are recorded; oracle and full-attention arms are not deployable baselines. |

`configs/qafe_d1.yaml` sets budgets, shares, crop scales, R values, conditions, prompts, layout, token-match tolerance,
bootstrap count, and output directory. The run notebook checks one item before its batch. The analysis notebook reports
matched-token comparisons, costs, ablations, and qualitative examples. No result values are recorded here until the
GPU-host notebooks have run.

#### Question-relevant evidence comparison (Nov 30)

The separate evidence experiment runs at R=3 and k=0.25 on TextVQA, DocVQA, ScreenSpot, and GQA by default. It uses
Set B unless config selects B128. Rows are saved under `execution_results/04_post_training_encoder/evidence/`.

| Condition | Selection | Label / cost note |
|---|---|---|
| full | Full visual input | Reference, k=1.0 |
| random, divprune, lowres | Existing compression methods at the configured budget | Deployable comparisons |
| text_mean, crisp_lite, rediprune | Existing question-conditioned selectors | Deployable comparisons |
| keymap | Top patches by model attention, after a full-image pass | `oracle: true`; selector FLOPs include that pass |
| gold_box | Gold-box overlap first, then uniform fill to K | `oracle: true`; privileged evidence condition |

The runner reuses a vision pass per item and an attention pass for keymap. It records accuracy, full-condition correctness,
evidence recall, attention-in-box metrics, selector FLOPs, and total cost. Gold-box rows are skipped when annotations are
unavailable. The main notebook separates unconditional accuracy from accuracy on items answered correctly by `full`.

**S1.3 D2 — Tolerance to coarse tokens** (`exp_d2_tolerance.py`)
- At b ∈ {0.25, 0.5}, with the `crisp` and `oracle_box` level maps, compare:
  - (i) **drop** non-selected
  - (ii) **merge** non-selected into L1/L2 (emulation)
  - (iii) merge + 16 global tokens (pooled in-grid)
  - (iv) merge + thumbnail segment (if supported)
  - (v) full
- **Decision:** merge vs drop (H-T); global-token placement.

**S1.4 D3 — Noise with controls** (`exp_d3_noise.py`)
- **Items:** POPE (all three splits, dev subset), HallusionBench, and a clutter stratum (GQA items with ≥ `<N_OBJ>` scene-graph objects and evidence ratio < 0.05).
- **Conditions at k ∈ {0.25, 0.5}:** full · `crisp` · `oracle_box` · `random` · **mean-token replacement** (non-selected tokens replaced by the image-mean projector token; count unchanged).
- **Log:** accuracy, F1, yes-ratio.
- **Decision:** H-N holds only if selected > full **and** > random **and** > mean-replacement, with yes-ratio difference < `<YES_DELTA>`. Feeds the D6 decision rule (headroom above the teacher).

**S1.5 D4 — Relevance probe** (`exp_d4_probe.py`)
- Frozen host ViT. For layers ℓ ∈ {4, 8, 12, 16, 20}, extract unit features (mean of the 4 patches).
- Probe = `MLP([unit_feat ‖ q_pool ‖ unit_feat ⊙ W q_pool]) → logit`, where q_pool = mean of decoder input embeddings of the question.
- Train on 5K train items with evidence boxes (Visual-CoT, TextVQA, GQA); evaluate on 1K held-out.
- **Metrics:** AUROC; **evidence recall@b** = fraction of evidence units in the top-b units, b ∈ {0.1, 0.25}.
- **Decision:** choose ℓ = the earliest layer with recall@0.25 ≥ `<RECALL_MIN>`. If none ≤ ⅔ depth → **two-stage design** (record it in decisions.md; P2 then builds a glance → re-encode router).

**S1.6 Gate Q1** — write `decisions.md`: full QAFE / efficiency-only / stop; merge vs drop; global placement; router layer ℓ (or two-stage); H-N result.

#### Phase P2 — Build QAFE modules

**S2.1 `QuestionPooler` (`core/question.py`)**
```python
class QuestionPooler(nn.Module):
    # in: decoder input embeddings of question ids [Tq, d_dec]; out: q [d_q]
    def __init__(self, d_dec: int, d_q: int = 512, n_heads: int = 8): ...
    def forward(self, q_emb: Tensor, q_mask: Tensor) -> Tensor: ...  # 1 learned query, attention pool, LayerNorm, Linear
class NullQuestion(nn.Module): ...  # learned vector used when no question
```

**S2.2 `AdaLNModulator` (`core/condition.py`)**
```python
class AdaLNModulator(nn.Module):
    # per ViT layer in [ℓ, L): produces (shift, scale, gate) for attn and mlp branches from q (and optional budget b)
    def __init__(self, d_q: int, d_vit: int, layers: list[int]): ...   # final Linear zero-init ⇒ identity at init
    def forward(self, q: Tensor, layer: int) -> dict[str, Tensor]: ...
```
- Applied through a `layer_hook` in `HostAdapter.vit_layers`: `x_attn_in = LN(x)·(1+scale)+shift`; residual branch × (1 + gate).
- Ablation: `QAViTConcat` (append projected question tokens to attention keys/values in the top layers; outputs for question positions discarded).
- **Test:** zero-init ⇒ output identical to host (atol 1e-5).

**S2.3 `Router` (`core/router.py`)**
```python
class Router(nn.Module):
    # scores 4x4-unit blocks (L2 split?) and 2x2-unit blocks (L1 split?)
    def __init__(self, d_vit: int, d_q: int, hidden: int = 256): ...
    def forward(self, unit_feats: Tensor, q: Tensor, b: float) -> dict:  # unit_feats [Hu, Wu, d_vit]
        # returns logits_split_L2 [Hu/4, Wu/4], logits_split_L1 [Hu/2, Wu/2], unit_score [Hu, Wu]
    def decide(self, out: dict, b: float, mode: Literal["gumbel", "hard"], tau: float) -> RouteMap: ...
```
- Input features: unit features at layer ℓ (mean of 4 patches) → `[feat ‖ FiLM_b(feat) ⊙ proj(q)]` → MLP. Block logits = pooled unit logits + a learned bias per level.
- **Training (`gumbel`):** Bernoulli split decisions with Gumbel-sigmoid + straight-through; expected token count `E[n]` is differentiable.
- **Inference (`hard`):** split greedily by score until n ≤ b·N_full (tie-break by score); deterministic.
- **Tests (`test_router_budget.py`):** hard mode never exceeds the budget; b = 1 ⇒ all L0; b → min ⇒ all L2 + global; E[n] matches the Monte-Carlo mean within 2%.

**S2.4 `QuadtreeMerger` (`core/merge.py`)**
```python
class QuadtreeMerger(nn.Module):
    def forward(self, patch_feats, patch_pos, route: RouteMap, Hp, Wp) -> tuple[Tensor, Tensor, Tensor]:
        # returns vit_tokens [4*N, d_vit], vit_pos [4*N, 2], token_level [N]
```
- Default operator: mean pooling per quadrant. Ablation: attention pooling with a mean query (Molmo style), initialised to mean.
- `ScaleEmbedding` (`core/scale_embed.py`): learned vector per level, zero-init, added to the virtual patches.
- **Test (`test_merge_shapes.py`):** all-L0 ⇒ identical tensors; shapes; position centres.

**S2.5 `GlobalPool` (`core/global_tokens.py`)**
- Default: adaptive average pool of layer-ℓ patch features to (2G × 2G) → G×G tokens of 4 virtual patches each, flagged `is_global`.
- **Position:** per the D2 decision (separate segment, or in-grid with a global flag embedding).
- Ablation: `ThumbnailGlobal` runs a separate low-res ViT pass.

**S2.6 `QAFEEncoder` (`core/encoder.py`) and `api.py`**
```python
class QAFEEncoder(nn.Module):
    def __init__(self, host: HostAdapter, cfg): ...   # owns QuestionPooler, AdaLN, Router, Merger, ScaleEmbed, GlobalPool
    def forward(self, image, question: str | None, b: float, mode="hard") -> VisualTokenSet:
        # 1 patch_embed → 2 vit_layers[0, ℓ) on all patches (cache StemCache)
        # 3 q = pooler(embed_text(question)) or null
        # 4 route = router.decide(router(unit_feats, q, b), b, mode)
        # 5 tokens = merger(stem feats, route) + global tokens
        # 6 vit_layers[ℓ, L) with AdaLN(q) hooks → 7 merge_project → VisualTokenSet

# qafe/api.py
def build_encoder(host_name: str, cfg_path: str, ckpt: str | None) -> QAFEEncoder: ...
def encode(enc, image, question, b) -> VisualTokenSet: ...
def upgrade(enc, vts: VisualTokenSet, units: Tensor, q_override: Tensor | None) -> VisualTokenSet: ...  # §7
def zoom(enc, image, box, scale: float, question) -> VisualTokenSet: ...                                 # §7
```
- **Tests (`test_identity.py`):** `force_all_fine=True` with gates at zero ⇒ token-exact host outputs (20 items); `n_vit_tokens` equals the formula; timing shows ViT time falls with b.

#### Phase P3a — Pilots that choose conditioning and the training signal

**Common pilot setup** (fixed for every arm):
- Development host `<DEV_HOST>`; 20K training samples (stratified mix, §6); 1 epoch; same trainable modules; same LR schedule; same seed set {0, 1}.
- Dev evaluation at b ∈ {0.2, 0.35, 0.5} on TextVQA, V*, GQA, ChartQA, POPE dev.

**S3.1 Teacher cache** (`teacher_cache.py`)
- Full-token, full-resolution host; greedy answer; store top-32 log-probs per answer token (§2.4). Also store the teacher's correctness.
- **Test (`test_teacher_cache.py`):** cached log-probs match live within 1e-3 on 100 items.

**S3.2 Loss-ratio router labels** (`labels_lossratio.py`, 5K-item subset)
- For each L2 block: KL increase on the answer tokens when that block alone is merged to L2 (everything else fine).
- Batch block variants per image. Normalise per image to percentiles.

**S3.3 Trainers** (one file each, sharing `orchestration/_train_common.py`)

| Arm | Loss | Notes |
|---|---|---|
| **DIST** | `KL(teacher_topk ‖ student) + β·max(0, E[n]/N − b)²` | Teacher-forced on teacher answer ids |
| **SFT** | `CE(gt_answer) + β·budget` | Teacher-forced on ground truth |
| **DIST+SFT** | `KL + α·CE + β·budget` | α ∈ {0.1, 0.5} |
| **RSUP** | DIST + `γ·BCE(unit_score, label)` | Labels: oracle boxes where available, else loss-ratio |
| **GRPO** | Policy = router (Bernoulli splits); G = `<G>` (8) samples per item; reward `1[correct] − λ·n/N`; group-normalised advantage; KL to the init router β_KL | Decoder frozen, greedy short answers; correctness by the benchmark scorer; **no learned reward model** |
| **NOCOND** | Best of the above with AdaLN disabled | Answers D5 / H-C |

- b sampled per batch from {0.1, 0.2, 0.35, 0.5}. Gumbel τ annealed 1.0 → 0.3.
- **Diagnostics logged every `<EVAL_EVERY>` steps** (to `<RESULTS_DIR>/qafe/bakeoff/<arm>.parquet`):
  - dev accuracy per b
  - budget calibration |n/N − b|
  - evidence recall
  - teacher agreement
  - accuracy on teacher-wrong items
  - GRPO only: zero-advantage group fraction, reward mean / variance, mean n/N (collapse check)

**S3.4 Bake-off driver + decision** (`bakeoff.py`)
- Runs all arms × 2 seeds. Produces one table: accuracy at matched b with bootstrap CIs, and the sample-efficiency curve.
- **Apply the decision rule from the high-level spec §5.1** and write it to `decisions.md`:
  1. No headroom in D3 → best dev objective; ties → the cheapest.
  2. Headroom → include an outcome term; RL only if ≥ `<RL_MARGIN>` better and zero-advantage < `<ZA_MAX>`.
  3. Low evidence recall → include RSUP.
- **D5 decision:** keep conditioning if best-arm vs NOCOND ≥ `<COND_MIN>` with CI excluding 0; otherwise drop AdaLN (router still uses q).

#### Phase P3b — Full training and ablations (development host)

**S3.5 Full training**
- Chosen objective; full mix ~250K samples (§6); `<EPOCHS>` = 1; checkpoints every `<CKPT_EVERY>`.
- Trainable: pooler, AdaLN, router, scale embed, global pool (+ LoRA r = 16 on ViT layers ≥ ℓ if ablation A8 says so).

**S3.6 Evaluation vs baselines** (`eval_qafe.py`, test split only after Gate Q2)
- **Baselines** (all at matched N_out):

| Baseline | Implementation |
|---|---|
| full | host, unmodified |
| uniform | host downscaled to N_out |
| pool | fixed 2× / 4× pooling of all units |
| ToMe | in-ViT bipartite merging to N_out |
| uhd_lite | uniform in-ViT merge at layer ℓ (QAFE with a constant router) |
| crisp | post-projector selection (AdaLoop A6) |
| hqap_lite | training-free hierarchy: complexity-scaled budget + question allocation |
| divprune | diversity selection |
| glance_etd | only if code is released |
| oracle | `oracle_box` router |

- **Statistics:** paired bootstrap (10K); Holm across the headline claims; everything else labelled exploratory.

**S3.7 Ablations** (`ablations.py`; dev, then test for the final table)

| ID | Variant |
|---|---|
| A1 | Conditioning only, all units fine (no merge) |
| A2 | Merge with image-only router (q = null) |
| A3 | Full QAFE |
| A4 | No global tokens |
| A5 | ℓ ∈ {4, 8, 12, 16} |
| A6 | Pooled global vs thumbnail global |
| A7 | Router supervision none / oracle / loss-ratio |
| A8 | Frozen upper ViT vs LoRA |
| A9 | Best non-RL vs GRPO |
| A10 | Fixed b vs router-chosen n (add a STOP-style budget head) |
| A11 | Mean vs attention pooling in the merger |

**S3.8 Gate Q3** — criteria in the high-level spec §6. Write to `decisions.md`.

#### Phase P4 — Port to varloop and couple with the loop

**S4.1 Train QAFE on varloop** (R = 3 fixed) with the chosen recipe. Repeat S3.6 on varloop at R = 3.

**S4.2 Loop actions** (`qafe/api.py` → used by `adaloop/actions.py`)
```python
def upgrade(enc, vts, units, q_override=None) -> VisualTokenSet:
    # 1 pick coarse blocks containing `units` → set to L0 in RouteMap
    # 2 build their fine virtual patches from vts.stem (no stem recompute)
    # 3 run vit_layers[ℓ, L) only for the new tokens (with AdaLN(q_override or q))
    # 4 merge_project → return ONLY the new tokens (+ ids of the coarse tokens they replace)
def zoom(enc, image, box, scale, question) -> VisualTokenSet:
    # crop box, resize ×scale, full QAFE encode at budget b_zoom, positions mapped to original image coords
```
- **AdaLoop side** (owned by the inference team; QAFE provides the functions): `actions.restore(...)` gains `mode ∈ {insert, restart}` × `source ∈ {pool, upgrade, zoom}`.
- **Which units:** (a) top router scores among coarse blocks recomputed with `q_override = W·pool(h_pass_r)` (a small linear map, trained in P4 by distillation on items where the full-token teacher is right and pass-1 QAFE is wrong); (b) attention mass from the last token to coarse tokens (no training).
- **Tests (`test_upgrade.py`):**
  - Upgrading every unit then restarting equals a full-fine encode (token-exact on 10 items).
  - Ledger counts upgrade ViT cost.

**S4.3 Controller integration**
- AdaLoop B1 feature `vis_attn_mass_coarse` and B2 LOOK variants.
- Trajectory tree (`adaloop/controller/tree.py`) adds LOOK = upgrade / zoom branches.
- Evaluation per AdaLoop B6/B7 at matched measured cost.

**S4.4 Gate Q4** — loop-coupled QAFE vs encoder-only QAFE vs AdaLoop baselines.

#### Phase P5 — Optional
- Joint GRPO over controller + router (AdaLoop C3), only if Q4 passes and S3.4 showed RL is not starved.

---

### 6. Training data mix (P3a uses 20K stratified, P3b ~250K)

| Source | Share | Boxes | Role |
|---|---|---|---|
| LLaVA-665K subset | 40% | — | General |
| TextVQA / DocVQA / ChartQA / OCR-VQA train | 24% | TextVQA OCR | Detail pressure |
| Visual-CoT | 20% | yes | Evidence supervision |
| GQA train | 8% | scene graph | Compositional |
| RefCOCO/+/g | 4% | yes | Grounding guardrail |
| Caption / no-question samples | 4% | — | Null-question path |

Every sample is converted to **short-answer form**. Drop items whose image hash appears in any dev/test split.

---

### 7. Hyperparameters (starting points)

| Item | Value |
|---|---|
| d_q | 512 |
| Router hidden | 256 |
| G (global grid) | 4 → 16 tokens |
| LR (adapters) | 1e-4 AdamW, cosine, warm-up 3% |
| LR (LoRA) | 5e-5 |
| Batch | 16 (grad-accum to 64) |
| Budget penalty β | 1.0 (sweep 0.3–3) |
| Gumbel τ | 1.0 → 0.3 linear |
| DIST temperature | 1.0 |
| GRPO | G = 8, λ = 0.2, β_KL = 0.02, LR 1e-5, ≤ `<GRPO_STEPS>` |
| Probe | 2-layer MLP, 256 hidden, 5 epochs |

---

### 8. Experiment registry

| Exp | Script | Config | Output | Decision |
|---|---|---|---|---|
| D1 | `exp_d1_foveation.py` | `exp/d1.yaml` | `qafe_runs.parquet` (exp_id = d1) | Q1: viability |
| D2 | `exp_d2_tolerance.py` | `exp/d2.yaml` | same | merge vs drop; global placement |
| D3 | `exp_d3_noise.py` | `exp/d3.yaml` | same | headroom above teacher; noise claim |
| D4 | `exp_d4_probe.py` | `exp/d4.yaml` | `probe/*.parquet` | router layer ℓ / two-stage |
| D5 + D6 | `bakeoff.py` | `train/bakeoff.yaml` | `bakeoff/*.parquet` | conditioning; training signal |
| Main | `eval_qafe.py` | `exp/main_<host>.yaml` | `qafe_runs.parquet` | Q3 |
| Ablations | `ablations.py` | `exp/abl_*.yaml` | same | paper tables |
| Loop | AdaLoop `eval_policy.py` | AdaLoop configs | AdaLoop `runs.parquet` | Q4 |

---

### 9. Implementation hazards

| Hazard | Why | Check |
|---|---|---|
| Positions of merged tokens | Hosts may assume an integer grid; float block centres may break RoPE or relative bias | S0.1 table; `test_positions.py` compares integer-rounded vs float on dev |
| Qwen3-VL DeepStack | Intermediate-layer features are injected separately and must use the same RouteMap | Apply `QuadtreeMerger` to every DeepStack stream; identity test |
| Window attention (if present) | Variable token sets break window partitioning | Use only full-attention hosts, or move routing after the last window layer |
| Pad units | Padded units must never be L0 or counted | Pad mask in router + merger |
| Teacher / student tokenisation drift | KL needs identical answer ids | Teacher-force the student on the teacher's ids |
| Budget collapse in GRPO | Reward hacking toward minimum tokens | Monitor n/N; floor b_min |
| varloop thumbnail segment | Multi-image support unknown | Fall back to in-grid global tokens |
| Cost accounting | Upgrade and zoom must be charged | Every ViT call appends to the AdaLoop `CostLedger` |

---

### 10. Definition of done per phase

- **P0:** S0.1–S0.3 tests pass; host notes filled.
- **P1:** D1–D4 tables in `notebooks/qafe/02_*` and `03_*`; Gate Q1 entry written.
- **P2:** all `tests/qafe/*` pass; ViT time falls monotonically as b falls.
- **P3a:** bake-off table; decision entries for conditioning and the training signal.
- **P3b:** main table vs all baselines; ablation tables; Gate Q3 entry.
- **P4:** upgrade / zoom tests pass; loop-coupled results; Gate Q4 entry.

## Nov 30 training-free runs

Exploratory, frozen-model dev runs. Evidence and QAFE accuracy fractions are converted to percentages below.

### Experiment 4: evidence_v2

Accuracy (%) by dataset and condition (n=32 each). Source: `execution_results/inara_pull/nov30/tables/final_nov30/evidence_v2_accuracy.csv`.

| Dataset | Condition | Oracle | Accuracy (%) |
|---|---|---:|---:|
| DocVQA | crisp_lite | no | 50.0 |
| DocVQA | divprune | no | 62.5 |
| DocVQA | full | no | 90.6 |
| DocVQA | keymap | yes | 93.8 |
| DocVQA | lowres | no | 81.2 |
| DocVQA | random | no | 40.6 |
| DocVQA | rediprune | no | 62.5 |
| DocVQA | text_mean | no | 46.9 |
| GQA | crisp_lite | no | 43.8 |
| GQA | divprune | no | 53.1 |
| GQA | full | no | 59.4 |
| GQA | keymap | yes | 53.1 |
| GQA | lowres | no | 50.0 |
| GQA | random | no | 46.9 |
| GQA | rediprune | no | 40.6 |
| GQA | text_mean | no | 40.6 |
| ScreenSpot | crisp_lite | no | 6.2 |
| ScreenSpot | divprune | no | 0.0 |
| ScreenSpot | full | no | 56.2 |
| ScreenSpot | gold_box | yes | 12.5 |
| ScreenSpot | keymap | yes | 15.6 |
| ScreenSpot | lowres | no | 21.9 |
| ScreenSpot | random | no | 3.1 |
| ScreenSpot | rediprune | no | 3.1 |
| ScreenSpot | text_mean | no | 9.4 |
| TextVQA | crisp_lite | no | 21.9 |
| TextVQA | divprune | no | 49.4 |
| TextVQA | full | no | 72.8 |
| TextVQA | keymap | yes | 69.7 |
| TextVQA | lowres | no | 51.9 |
| TextVQA | random | no | 31.2 |
| TextVQA | rediprune | no | 43.1 |
| TextVQA | text_mean | no | 19.7 |

Full-correct subset accuracy: `final_nov30/evidence_v2_accuracy_full_correct.csv`; ScreenSpot recall: `final_nov30/evidence_v2_recall.csv`;
vision/selector/prefill/decode/total FLOPs: `final_nov30/evidence_v2_cost.csv` (all paths relative to
`execution_results/inara_pull/nov30/tables/`).

Bug and backup note: evidence v1 incorrectly used attention sinks from the same question; v2 uses sinks from three unrelated
questions. The invalid v1 rows were retained in backup and are excluded from this report. Keymap (full image + three probes,
all charged) and gold_box are oracle/privileged, not deployable variants.

### Experiment 5: QAFE D1 crop-window rerun

The complete paired-common accuracy, mean visible-token count, and n table is `final_nov30/qafe_paired_common.csv`;
paired differences with 95% CIs are `final_nov30/qafe_paired_common_differences.csv`; all-condition paired differences are
`final_nov30/qafe_paired_differences.csv`; matched-token exclusions are `final_nov30/qafe_unmatched.csv`; costs are
`final_nov30/qafe_cost.csv` (paths relative to the same tables directory). These CSVs preserve every dataset × budget ×
condition row without loss. The matched paired view is used; do not substitute absolute accuracy on unmatched items.

No deployable QAFE variant beat lowres. The sole significant positive paired result is oracle `global_attn_full` on
ChartQA at 25% budget: +12.5 percentage points [95% CI 3.1, 25.0], n=32. Crop-window bug: the search window previously
covered the entire thumbnail and forced relevant/attention crops to center crops. The four crop conditions were rerun
after fixing it. Original rows are backed up in `qafe_d1_v1_centercrop_20261130`; report only post-fix `qafe_*.csv`.
ChartQA uses the `relaxed` grader; paired differences are valid but absolute accuracy is low.


### Training signal from Phase 4c (added Nov 27, 2026)
- Key-patch maps: the model's own attention over image patches (layer 17, also 10 and 14, sinks removed) on items it answers correctly, a self-teacher.
- The cut test confirms them: keep only the top 25% of patches by the map and re-ask; right answer kept = key patches confirmed. Compare with DivPrune at the same k.
- Use: target for question-aware token selection (which tokens go to the decoder). Source and risks: `docs/03_training_adaptor/controller_roadmap.md`, Phase 4c (proposed, not run).
