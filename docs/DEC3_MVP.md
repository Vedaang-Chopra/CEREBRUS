# AdaLoop-VLM — Dec 3 Minimal Version (agent build spec)

v1 · Nov 25, 2026 · owner: Vedaang · deadline: **Thu Dec 3, 11:59 PM ET** (CSE 8803 final: report + video + rerunnable code)

## Stage status (Nov 29, 2026)

| Stage | Phase folder | State | Evidence |
|---|---|---|---|
| S0 | `docs/01_looping/` | Done (verified) | Model load and runtime loop control; `docs/01_looping/README.md` |
| S1 | `docs/00_datasets/` | Done (verified) | Sets, splits, scorers; `docs/00_datasets/README.md` |
| S2 | `docs/01_looping/` | Done with caveat | Prompt checks exist; current-config thinking comparison not run; `docs/01_looping/README.md` |
| S3 | `docs/01_looping/` | Done (verified) | Positions and loop passes; `docs/01_looping/README.md` |
| S3b | `docs/01_looping/` | Done (verified) | Readout-equivalence gate; `docs/01_looping/README.md` |
| S4 | `docs/02_pruning/` | Done (verified) | Selector comparison; `docs/02_pruning/README.md` |
| S5 | `docs/02_pruning/` | Done (verified; Set-B revises earlier pick) | Lowres leads Set-B comparison; `docs/02_pruning/README.md` |
| S6 | `docs/02_pruning/` | Done (verified) | Cost/results analysis; `docs/02_pruning/README.md` |
| S7 | `docs/01_looping/` | Done (verified coverage) | Set-B grid coverage; `docs/01_looping/README.md` |
| S8 | `docs/04_post_training_encoder/` | Not started | No teacher-cache execution; `docs/04_post_training_encoder/README.md` |
| S9 | `docs/04_post_training_encoder/` | Not started | No LoRA training/probe; `docs/04_post_training_encoder/README.md` |
| S10 | `docs/04_post_training_encoder/` | Not started | Later full grid/evaluation; `docs/04_post_training_encoder/README.md` |
| S11 | `docs/03_training_adaptor/` | Done (not verified here) | Controller phase assets, notebooks not audited/run; `docs/03_training_adaptor/README.md` |
| S12 | `docs/03_training_adaptor/` | Done (not verified here); interim gate results | No demonstrated learned-gate win; `docs/03_training_adaptor/README.md` |
| S13 | `docs/03_training_adaptor/` | Done (not verified here) | Baseline work in phase guide; notebooks not audited/run; `docs/03_training_adaptor/README.md` |
| S14 | `docs/03_training_adaptor/` | Done (not verified here) | Interim analyses in phase guide; notebooks not audited/run; `docs/03_training_adaptor/README.md` |
| S15 | `docs/03_training_adaptor/` | Not started (audit/run) | Phase guide; `docs/03_training_adaptor/README.md` |
| S16 | all phases (`notebooks/mvp_results.ipynb`) | Not started | Results deliverable not reported complete; `docs/RESULTS.md` / `docs/README.md` |
| S17 | all phases (`notebooks/mvp_results.ipynb`) | Not started | Reproduction deliverable not reported complete; `docs/RESULTS.md` / `docs/README.md` |

This file is the build spec for the course submission. It is a **subset** of `docs/IMPLEMENTATION.md`: same package layout, fewer steps. Where they conflict before Dec 3, **this file wins**.

> Current method note (Nov 29): earlier S5 planning and Nov 25 decisions favored DivPrune. The Set-B comparison ranks lowres first; this updates the evidence-based method ranking, not the configured training compressor. See `docs/RESULTS.md` and the Nov 29 entry in `docs/decisions.md`.

> **Amendment (Nov 25):** the agent implements **everything**, CORE items included (Vedaang reviews instead of writing). **Tests = notebooks:** a small fixed set of numbered notebooks in stage folders `notebooks/NN_<stage>/` (index in `notebooks/README.md`), each with a few `assert` checks for its stage; Vedaang runs them himself (rule in `AGENTS.md`, build prompt in `archive/2026-11/docs/04_prompts/agent_build_mvp.md`). Where this conflicts with §3, §8 or §9, the amendment wins.

---

## 0. What we are building

**Research question.** On one weight-shared looped VLM (`thinkingmachines/TML-d24-varloop-research`), does a **per-pass controller that reads the loop state** and chooses **exit / loop again / look again** beat the best **fixed (visual-token budget k, loop count R)** setting at matched FLOPs? And does a **budget-tolerance LoRA** (post-training for reduced visual tokens) move that trade-off?

**Deliverables**
1. Python package `adaloop/` (subset of the full layout), with one CLI: `python scripts/mvp.py <stage> --config configs/mvp.yaml`.
2. **One results notebook** `notebooks/mvp_results.ipynb`. It only reads saved artifacts and shows every table and figure for the report.
3. A top-level `README_MVP.md` with setup + the exact commands that reproduce the headline number.

**Key simplification (why this fits in 8 days).** With greedy decoding, every controller path is assembled from **fixed runs**:
- **Exit after pass r** = the fixed run at (k0, R = r).
- **Look again at pass p** = restart with all tokens. The outcome is the fixed run at (k = 100%, R = r′); the cost is the partial low-token run through pass p + the full run.
- So the **whole action tree comes from the 15-cell grid**. No mid-loop insertion, no masking engine, no custom forward pass.
- **Assumption to verify (Stage S3b):** the pass-p state inside a longer run equals the pass-p state of an R = p run. If it doesn't hold, we say so and charge each R as its own run.

**In scope:**
- GQA + TextVQA
- 3 × 5 grid
- oracle + noise ceiling
- heuristic + learned controller
- 4 baselines
- budget-tolerance LoRA
- ablations, seeds, bootstrap CIs

**Out of scope (report as future work):**
- mid-loop insertion LoRA
- question-aware encoder (QAFE)
- joint GRPO
- LoopZip
- safety
- MMMU and ChartQA (ChartQA only if Stage S15 has slack)

---

## 1. Preregistration (write to `configs/prereg.yaml` before any stage touches test, i.e. before S12)

```yaml
metric: accuracy on test items (GQA testdev-balanced + TextVQA val, macro-average of the two) at mean FLOPs = 0.5 × cost(k=100%, R=3)
baseline: best fixed (k, R) cell with mean FLOPs <= that cost, from our own grid, same items, same code
decision_rule: supported if (controller - best_fixed) >= 1.0 pt and the 95% paired-bootstrap CI (10k resamples over items) excludes 0
secondary: same comparison on each LoRA model (lora_depth_matched, lora_cross_depth)
headroom_check: oracle - best_fixed - noise_oracle >= 3 pts on >= 1 benchmark (else report the controller as exploratory)
changed_from_oct1_proposal: "<VEDAANG: one sentence on what changed and why>"
```

---

## 2. Facts the agent must respect (from notebooks `01_looping/01_load_model` and `02_pruning_effects/01_pruning_one_example`)

| Fact | Action |
|---|---|
| Load with `AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=bf16, device_map=..., experts_implementation="grouped_mm")`. Load-time loop override is ignored. | Set R at runtime: `model.config.text_config.loop_num_passes = R` **and** `model.model.language_model.config.loop_num_passes = R`. |
| Visual tokens: `model.model.get_image_features(pixel_values, image_grid_thw).pooler_output`; forward accepts `mm_encoder_outputs={"image": ...}`. | Pruning = drop image placeholders + matching rows (notebook `prune_inputs`). |
| `prune_inputs` **packs** kept tokens (positions shift). | Stage S3 tests original positions; use them if the model accepts `position_ids`. |
| Thinking is on by default (`<|message_model|><|content_thinking|>…`). | Stage S2 turns it off; every run uses the same prompt. |
| k = 100% via `prune_inputs` is bit-exact. | Keep as a test. |
| Python 3.13 + transformers 5.x on the GPU host; `pyproject.toml` pins are stale. | Fix pins first (S0). |
| Code doesn't run on the laptop. | Every stage prints the exact GPU-host command; results go to `execution_results/mvp/`. |

---

## 3. Package layout (build only these files)

Follows `design-layered-module`: notebook → `api.py` → `orchestration/` → `core/` → `schemas/` + `utils/`. The notebook imports **only** `adaloop.api`.

```
utils/                      io.py (parquet read/write + schema check)  seeds.py  hashing.py (config_hash, git_hash)  timing.py (CUDA events)  stats.py (paired bootstrap, McNemar)
adaloop/
  api.py                    # public: load_model, load_items, run_cell, run_grid, build_tree, train_lora, train_controller, evaluate, load_results
  schemas/
    items.py                # Item, EvidenceBox
    runs.py                 # GridRow, FeatureRecord, TreeLeaf, PolicyRow + pyarrow schemas
  data/
    gqa.py  textvqa.py      # → list[Item]
    splits.py               # image-disjoint splits, frozen to configs/splits/mvp_*.json
  core/
    model/   load.py  loops.py (set_loops, call counter)  prompting.py (thinking off)  hooks.py (per-pass last-token state, visual attention mass)
    tokens/  selectors.py (random, uniform, text_mean)  methods/ (crisp_lite, rediprune, divprune, visionzip: official code + glue, crisp_lite reimplemented, docs/02_pruning/DETAILS.md (compression baselines section))  prune.py (prune_inputs with original positions)
    cost/    flops.py       # analytic FLOPs per (n_tokens, R, partial_pass) from the model config
    eval/    extract.py  scorers.py (GQA exact match, TextVQA VQA-acc)  oracle.py
    controller/
      features.py           # per-pass feature vectors
      tree.py               # assemble leaves from the grid
      objectives.py         # supervised + full-information expected reward   ← CORE (Vedaang)
      policy.py             # MLP + masks
      heuristic.py
      baselines.py          # best_fixed, early_exit_only, tokens_only, upfront_15way
    train/
      teacher.py            # cache full-token answers + top-k log-probs
      lora_budget.py        # PEFT config + compute_loss                       ← CORE (Vedaang)
  orchestration/
    grid.py  tree.py  train_lora.py  controller.py  analysis.py (tables + figures data)
configs/  mvp.yaml  prereg.yaml  prompts.yaml  splits/
scripts/  mvp.py            # thin CLI: stage name → adaloop.api call
tests/adaloop/  test_identity.py  test_loop_control.py  test_prune_positions.py  test_flops.py  test_tree.py  test_objectives.py  test_schemas.py
notebooks/  NN_<stage>/NN_<feature>.ipynb   mvp_results.ipynb   (old notebooks → notebooks/archive/, unchanged)
README_MVP.md
```

**CORE (Vedaang)** items: the agent writes the typed signature, docstring, a test that defines the behaviour, and `raise NotImplementedError("TODO(vedaang)")`. Implement them only if Vedaang says "implement CORE <name>".

---

## 4. Config (`configs/mvp.yaml`)

```yaml
model_id: thinkingmachines/TML-d24-varloop-research
device_map: <balanced | custom>          # decide in S0, one policy
res_px: <RES_PX>                        # long side; TextVQA needs readable text — test 768 vs 1024 on dev in S2
prompt: configs/prompts.yaml#short_answer
max_new_tokens: 16
k_grid: [0.25, 0.5, 1.0]
R_grid: [1, 2, 3, 4, 5]
compressor: <none | random | uniform | text_mean | lowres | crisp_lite | rediprune | divprune | visionzip>   # frozen after S5
benchmarks:
  gqa:     {source: <HF_ID verified in S1>, split: testdev_balanced}
  textvqa: {source: <HF_ID verified in S1>, split: validation}
splits: {test: 512, ctrl_train: 512, dev: 128, lora_train: rest}   # per benchmark, image-disjoint
lora: {r: 16, alpha: 32, targets: <regex from state dict>, layers: "6-17", lr: 1e-4, eff_batch: 16, steps: <LORA_STEPS>, k_train: [0.25, 0.5], identity_frac: 0.1, seed: 0}
controller: {hidden: 512, epochs: 50, lr: 1e-3, seeds: [0, 1, 2], lambdas: [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]}
n_rerun: 128                              # items re-run per cell for the noise ceiling
out_dir: execution_results/mvp
```

---

## 5. Data contracts (`adaloop/schemas/runs.py`)

**`grid.parquet`** — one row per (item, k, R, model_variant)
```
item_id, benchmark, split, question_type, model_variant (base|lora), selector, k, R,
pred, correct (float; VQA-acc for TextVQA), parse_ok,
n_vis, n_txt, n_out_tokens,
flops_vit, flops_prefill, flops_decode, flops_total,
t_vit_ms, t_prefill_ms, t_decode_ms, peak_mem_gb,
rerun_id (0 = main, 1 = noise re-run), gpu_type, git_hash, config_hash, seed
```
**`features/<variant>/<item_id>.pt`** — per (k, pass p) from the R=p fixed run
```
{ (k, p): {"h_last": [d] (fp16), "delta_norm": float, "vis_attn_mass": float,
           "entropy": float, "kl_prev": float, "top1_prob": float} }
```
`entropy`, `kl_prev` and `top1_prob` come from the first answer-token logits of the R = p run (= an early readout; its coda cost is charged in the tree when used).

**`tree.parquet`** — one row per (item, leaf, variant)
```
item_id, benchmark, split, model_variant, k0, path ("X@r" | "L@p,X@r'"), look_pass, exit_pass, correct, flops_total
```
**`policy_eval.parquet`** — one row per (method, λ, seed, item)
```
method, lam, seed, model_variant, item_id, benchmark, path, correct, flops_total
```

---

## 6. Cost model (`core/cost/flops.py`)

- Active params per module from the **config + state dict**. Dense params count fully; MoE expert params count × (experts_per_token / n_experts). Split into: embed/vision projector, prelude (layers 0–5), core (6–17, per pass), coda (18–23), lm_head.
- `flops_prefill(n_tokens, R) = 2 · n_tokens · (P_prelude + R · P_core + P_coda) + attention term (2 · n_layers_called · n_tokens² · d_attn)`.
- `flops_partial(n_tokens, p) = 2 · n_tokens · (P_prelude + p · P_core)` (a pass-p state with no coda).
- `flops_readout(n_tokens) = 2 · n_tokens · P_coda + 2 · P_lm_head`.
- `flops_decode(n_out, ctx, R) = n_out · 2 · (P_prelude + R · P_core + P_coda + P_lm_head)`.
- `flops_vit(image)`: independent of k (pruning happens after the projector). Report it separately, and say so in the report.
- `cost_ref(item) = flops_total(k=1.0, R=3)`.
- **Test:** the ratio R = 5 / R = 1 of measured A40 prefill time is within ±25% of the analytic ratio, on 20 items.

**Path costs in the tree**
- `X@r` with k0: `flops_total(k0, r)` (+ the readout cost at each earlier pass whose features used logits).
- `L@p, X@r'`: `flops_partial(k0 tokens, p)` + readouts through p + `flops_total(1.0, r')`.

---

## 7. Stages (do them in order; each has a Done-when)

> **Scope change (Vedaang, Nov 26):** build S11–S14 right after S7, on the frozen model (`base` variant only). S8–S10 (post-training) come after S14 and are redesigned (Phase 04 DETAILS, post-training data and open questions sections); the S8/S9 rows below are outdated. S11 trees and S12–S14 use `base` only until S10 exists.

> **Controller redesign (Vedaang, Nov 27):** v1 (S12 on GQA/TextVQA) did not beat best_fixed. S11–S14 follow
> `docs/03_training_adaptor/DETAILS.md`, Controller roadmap section; Set-B loop and pruning evidence is summarized in `docs/RESULTS.md`.
> Inara is the main GPU host; see `docs/OPERATIONS.md` for host and run procedures. Current state:
> `docs/STATUS.md`.

Owner columns match the historical ownership roles recorded in `docs/OPERATIONS.md`: **V** = Vedaang, **A** = data/eval teammate, **B** = experiments teammate.

| Stage | Owner | What | Done when |
|---|---|---|---|
| **S0** | A | Env pins from the GPU host's `pip freeze`; package skeleton; move old notebooks to `notebooks/archive/`; port `load_model`, `set_loops`, `prepare_inputs`, `extract_visual_tokens`, `prune_inputs`, selectors into `core/` | `python scripts/mvp.py smoke` loads the model and answers 1 item |
| **S1** | A | Verify HF dataset IDs and splits; loaders → `Item`; image-disjoint splits frozen; scorers (GQA normalized exact match; TextVQA VQA-accuracy with lmms-eval normalization, provenance comment) | `tests/adaloop/test_schemas.py` passes; 20 items/benchmark score with plausible numbers |
| **S2** | A | **Thinking off.** Inspect chat template + special tokens; prefill an empty thinking block + answer start. Pick `res_px` (768 vs 1024 on 50 TextVQA dev items) | ≥ 95% parseable short answers on 20 GQA + 20 TextVQA. Decision in `docs/decisions.md`. **Deadline: Wed noon.** |
| **S3** | B | Original positions: read the modeling code for `position_ids` / `relative_distance`; `prune.py` keeps original positions if supported. Compare packed vs positioned at k = 50% on 50 dev items | Decision logged; `test_prune_positions.py` + `test_identity.py` (k = 100% bit-exact) pass |
| **S3b** | B | Loop control test (calls = 6 + 12R + 6). **Pass-state check:** h_last at pass p from hooks in an R = 5 run vs an R = p run, cosine + answer agreement over p, 30 items | Numbers in `decisions.md`. Drives the tree assumption. |
| **S4** | A | **(a)** `hooks.py` + `features.py` (loop-state extraction, unchanged). **(b) Compression baselines from official code** (revised Nov 25, Phase 02 DETAILS, compression-baselines section): final set (Nov 25 evening): controls random, uniform, text_mean, lowres; methods crisp_lite (reimplemented, no official code), ReDiPrune, DivPrune, VisionZip (official code at pinned commits); ToMe, TRIM, CDPruner later; copy their core functions verbatim with provenance; write glue to our vision tower / projected tokens. One interface `compress(vlm, inputs, question, k, cfg)`, chosen by `compressor` in config, `none` = bypass. Methods whose scorer had to change are named `-style`. HQAP excluded (no code) | Each method: exact kept-token count at k = 25/50%, k = 100% bit-exact with no compression, 1 item per benchmark runs end to end (nb07). Features saved for 5 items × 15 cells |
| **S5** | A | **Compression comparison** on dev (frozen model, R = 3, k ∈ {25, 50, 100}%, GQA + TextVQA): every integrated method + controls. Metrics: accuracy, FLOPs (ViT + decoder + compression overhead), latency, compression time, actual token count. 20 items per benchmark first, then full dev. Freeze the winner as `compressor` in `mvp.yaml` | Table + accuracy-vs-FLOPs figure (F06) in `decisions.md`; S9 smoke may start with text_mean and switch to the winner |
| **S6** | A | `flops.py` + timing; **throughput:** 50 dev items × 15 cells → s/item → final item counts | `test_flops.py` passes; budget line in `decisions.md` |
| **S7** | A | **Base grid** on ctrl_train + dev (test is added only after S12 is frozen, see §9 rule 2), all 15 cells, features on. Shard by item over replicas; merge shards. Plus noise re-run: `n_rerun` items × 15 cells with `rerun_id=1` | `grid.parquet` complete; row counts checked |
| **S8** | A | **Multi-depth teacher cache** (revised Nov 25): frozen model, 100% tokens, **R = 1..5** on every `lora_train` item (GQA 6,056 + TextVQA 2,493 → 42,745 records), greedy, S2 setup (no thinking, `ANSWER:` prefill, 512 px). Per (benchmark, item_id, R): gold answers, pred, answer ids incl. end token, top-32 ids + log-probs (full-vocab softmax, then cut) + tail log-mass, correct, parse_ok, provenance. Vision output reused across R; each R generated on its own; batches of one R; sharded over all GPU groups (0–7 allowed for S8), resumable. Serves both S9 experiments (depth-matched, fixed R=3) without new teacher runs. Notebook `04_post_training_encoder/02_teacher_cache` | 1-item print at R=1..5; cache = live teacher-forced log-probs on 20 items (BF16 tol); top-32 + tail sums to 1; resume adds no duplicates; 20-item summary (accuracy per R, cross-R agreement, throughput, storage); then the full run |
| **S9** | A | **Two budget-tolerance LoRAs** (revised Nov 25; starts only after S8 is validated and Vedaang approves). Same backbone, each LoRA initialized independently: **A `lora_depth_matched`** (teacher R = student R) and **B `lora_cross_depth`** (teacher R = 5 for every compressed student by default, `fixed:5`; the rule is config `lora.teacher_R`, see `decisions.md` Nov 25). Per sample: student R ~ U{1..5}, k ~ {25, 50}% with the frozen S5 compressor, 10% full-token samples (k = 100%, teacher at the **same** R in both A and B; a documented change from the original fixed-R=3 S9). Loss = forward KL(teacher top-32 + tail bucket ‖ student) on every answer position incl. the end token, teacher-forced on the cached teacher answer of that R; student logits live. No gold CE, GRPO or cost penalty. Identical in A and B: LoRA r 16, α 32 on core attention q/k/v/o (layers 6–17), lr 1e-4, eff. batch 16, steps, seeds, data (`lora_train`), vision tower + projector frozen. Gradients through every executed pass into the shared LoRA (no detach between passes); microbatches of one R; BF16, 2-GPU model parallel. Checks before training: gradient reaches LoRA at R = 1, 3, 5; only LoRA params change; loop count set correctly | Smoke: 50 items × 100 steps per variant, loss falls; step time measured → full-run budget. Full: dev accuracy at k = 25% improves vs base; k = 100% drop ≤ 0.5 pts at every R |
| **S10** | A | **LoRA grids**: `model_variant` ∈ {base, lora_depth_matched, lora_cross_depth} × the 15 k × R cells, same items as S7 (ctrl_train + dev; test only after S12 is frozen). Report: accuracy; retention vs base k = 100% at the same R; gain vs base pruned; gain per extra pass; k = 100% regression per R; teacher agreement and accuracy on teacher-wrong items; FLOPs, latency, peak memory; Pareto fronts; paired bootstrap CIs. A vs B compared at equal k and R on accuracy, never on training KL (targets differ) | `grid.parquet` has rows for both LoRA variants |
| **S11** | B | `tree.py`: leaves from the grid, per variant. k0 ∈ {25, 50}%, ≤ 1 look, look target = k = 100%. 5 exit leaves + 4 × 5 look leaves per k0. `test_tree.py`: costs and outcomes match the grid rows they come from | `tree.parquet` for base + lora |
| **S12** | V + B | **Controller.** `objectives.py` (CORE, V): (a) supervised to the argmax-Q action; (b) full-information expected reward by exact backward recursion (see `docs/IMPLEMENTATION.md`, controller objectives). `policy.py` (B): MLP `[F] → 512 → 512 → 3` with masks (LOOP forbidden at r = 5; LOOK only on the low-k branch and only once). Train on ctrl_train, select λ/epochs on dev, 3 seeds. `heuristic.py` (B): thresholds on `top1_prob`, `kl_prev`, `vis_attn_mass`, tuned on dev | `policy_eval.parquet` on test for every λ × seed |
| **S13** | B | **Baselines** on the same items: best_fixed (per cost cap); early_exit_only (k = 100% branch, actions {EXIT, LOOP}, same MLP + features); tokens_only (3-way k at R = 3, features = mean visual token + mean question embedding, no decoder pass); upfront_15way (15-way chooser, same upfront features, expected-reward objective); oracle | All in `policy_eval.parquet` |
| **S14** | A | **Analysis** (`orchestration/analysis.py`): (1) iso-cost curves per method (accuracy vs mean FLOPs over λ); (2) headline = accuracy at 0.5 × cost_ref by linear interpolation along each curve; (3) paired bootstrap vs best_fixed and vs every baseline, Holm over the headline claims; (4) oracle per cost cap; noise oracle from re-runs; headroom; (5) seed mean ± std | `tables/*.csv` + `figures_data/*.parquet` |
| **S15** | B | **Ablations** (all re-scored from existing data unless noted): A1 controller features: all / − h_last / − readout features (entropy, kl_prev, top1_prob; also drops their cost) / − vis_attn_mass. A2 look on vs off. A3 selector random vs chosen (R = 3 only; extra cells k ∈ {25, 50}% × random). A4 LoRA off vs on (base vs each LoRA tree). A7 distillation target: depth-matched vs fixed R=3 teacher (A vs B trees, controller retrained on each). A5 k0 = 25% vs 50%. A6 tree assumption: if S3b failed, cost each R as its own run and recompute. **Error analysis:** per GQA `question_type` breakdown; 6 qualitative examples (exit-early correct, look rescued, look wasted, loop helped) | `tables/ablations.csv` |
| **S16** | A | `notebooks/mvp_results.ipynb` (§8) built from artifacts only | Runs top to bottom on a CPU-only machine |
| **S17** | A | Repro: `README_MVP.md` (setup, data download, one command per table, headline command), LoRA + controller weights on HF Hub (< 5 GB), versions + GPU hours + seeds in `execution_results/mvp/repro.json`; test the zip in a clean env | Headline reproduced from the zip within bootstrap noise |

**Dependency order:** S0 → S1, S2 (parallel) → S3, S3b, S4 → S5 → S6 → S7 → S11 → S12, S13 → S14 → S15 → S16 → S17.
LoRA track: S2 → S8 (no S5 dependency) → S5 → S9 (A, B) → S10 → (S11 per LoRA variant) → S12/S13/S14 rows per variant.

**Day plan:**

| Day | Stages |
|---|---|
| Wed 25 | S0, S1, S2, S3, S3b |
| Thu 26 | S4, S5, S6, S8 |
| Fri 27 | S7 launch, S9 smoke → full |
| Sat 28 | S9 finish, S10, S11 |
| Sun 29 | S12, S13, S14 |
| Mon 30 | S15, S16, **results freeze** |
| Tue Dec 1 | S17 + report |
| Wed Dec 2 | video |
| Thu Dec 3 | submit |

---

## 8. The results notebook (`notebooks/mvp_results.ipynb`)

Inspection only: imports `adaloop.api`, loads `execution_results/mvp/*`, no GPU. Sections mirror the report:

| § | Title | Shows |
|---|---|---|
| 0 | Setup | config, `config_hash`, `git_hash`, versions, item counts per split |
| 1 | Sanity | identity test result, loop-call counts, thinking-off parse rate, packed vs positioned, S3b pass-state check, nondeterminism rate |
| 2 | Cost model | FLOPs per (k, R) table; analytic vs measured time ratio; ViT share of cost |
| 3 | The k × R surface | accuracy heatmaps per benchmark (base and lora); accuracy vs FLOPs scatter of the 15 cells |
| 4 | Headroom | oracle per cost cap vs best fixed vs noise oracle; headroom table (prereg check) |
| 5 | **Headline** | iso-cost curves (controller, heuristic, 4 baselines, oracle); headline table at 0.5 × cost_ref, mean ± std over seeds, CI, p-value; **prereg verdict line** |
| 6 | Post-training | base vs LoRA surface; controller on base vs LoRA; does the controller gain survive the LoRA? |
| 7 | Policy behaviour | action histograms (exit pass, look rate) per benchmark and question type |
| 8 | Ablations | A1–A6 table |
| 9 | Error analysis | per-question-type table; 6 qualitative examples with image, question, path, answers |
| 10 | Reproducibility | GPU type and count, total GPU hours per stage, seeds, hyperparameters (copied into the report) |

**Figures** saved to `paper/figures/` (PDF + PNG). Tables to `paper/tables/` as CSV + LaTeX.

---

## 9. Rules for the agent

1. One stage at a time. Before coding a stage: a layer plan (files, functions, signatures), then wait for approval.
2. Never touch the **test** split before S12. `configs/prereg.yaml` is filled before S12 runs on test. Test is sealed until the LoRA, selector, controller, λ and all thresholds are frozen; then the base and LoRA grids run on test once (S7/S10 test rows) and S12–S14 evaluate on them. No choice is changed after that.
3. Every run row carries `git_hash`, `config_hash`, `seed`, `gpu_type`. All config values live in `configs/mvp.yaml`.
4. Code doesn't run locally: give the exact GPU-host command and the expected output; don't report a pass without pasted output.
5. Long jobs are sharded by item (`--shard i/n`), resumable (skip existing rows), and checkpointed.
6. CORE (Vedaang) items: signature + docstring + defining test + `TODO(vedaang)`.
7. After each stage: tick it in this file, add a line to `docs/decisions.md` if it decided something, update `docs/reference/CODEBASE_MAP.md`, commit with an `agent:` prefix, ask before pushing.
8. If a stage fails its Done-when, stop and report. Don't work around it silently. Fallbacks:
   - thinking can't be turned off → cap at 64 tokens and log `n_think` as cost;
   - positions unsupported → packed, and say so;
   - S3b fails → A6 costing;
   - LoRA hurts k = 100% → raise `identity_frac`, lower lr.

---

## 10. Agent prompt (paste this)

> You are building the Dec 3 minimal version of AdaLoop-VLM in this repo. Read `docs/DEC3_MVP.md` fully (it wins over other docs until Dec 3), then `AGENTS.md` and `docs/reference/CODEBASE_MAP.md`. Build the package in §3, the CLI `scripts/mvp.py`, and the single results notebook in §8. Work one stage at a time from §7, in order. For each stage, first give me a layer plan and wait for my OK. Leave CORE (Vedaang) items as signatures + docstrings + defining tests + `TODO(vedaang)`. Code runs only on the GPU host: give me exact commands and tell me what output to paste back. Start with S0.
