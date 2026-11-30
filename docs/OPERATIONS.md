# AdaLoop-VLM Operations and Team Reference

Contents: hosts and sync; notebook runner and outputs; complete results inventory; team roles, ownership and handoffs.

## Operations guide

### Hosts and paths
- **Mac:** checkout `../cerebrus`; branch `main` at `6dbe797`.
- **Inara (main GPU host):** `ssh inara`; checkout `/coc/scratch/vchopra/cerberus_v2`; Python `/coc/scratch/vchopra/learning_env/learning_env/bin/python`; HF cache `/coc/scratch/vchopra/learning_env/Deep-Learning/model_training/.hf`.
- **PACE-ICE (secondary):** synced project path `~/scratch/projects/cerebrus`; use only under the project's run-approval rules. Slurm jobs require Vedaang's approval.

### Sync
The workflow is Mac commit on `main` → push `main` → Inara `git fetch && git merge --ff-only origin/main`. `agent/restructure` was merged into `main` at `6dbe797`; the Mac checkout `../cerebrus` and Inara checkout `/coc/scratch/vchopra/cerberus_v2` are on that commit. The restructure worktree `../cerebrus-restructure` remains historical. The Inara sync script backs up modified executed notebooks before its fast-forward and aborts if a touched notebook changed in the last 20 minutes. It may reset backed-up notebooks as part of its own flow; never manually reset the 16 current executed notebooks or the two stashes noted in `docs/session_state.md`.

### Notebook runner and logs
Run on Inara with `scripts/run_notebook.sh <notebook.ipynb> [NAME=VALUE ...]`. Without overrides, it executes in place and saves notebook outputs. With `NAME=VALUE`, it executes a flagged copy under `execution_results/notebook_runs/<date>/`. Logs are at `execution_results/logs/notebook_runs/<notebook-name>.log`; use timestamped `PASS|FAIL` lines, not bare matches. The runner uses the `learning_env` Jupyter kernel with no execution timeout.

The active tmux session used in the Nov 29 run is `cerebrus_runs` on Inara. Check the session before attaching or starting jobs.

### GPU groups and memory
Training config pairs GPUs as `[0,1]`, `[2,3]`, `[4,5]`, `[6,7]`; `gpu_groups` usually refers to 0–3, and `full_gpu_groups` to 0–7 for large approved jobs. All 8 A40 GPUs were reported free at 08:20 EST on Nov 29; recheck live before use. `06_set_compare` had an A40 out-of-memory event at batch size 8 on table images, so its notebook uses a smaller `BATCH_SIZE`. Do not infer a safe batch size for other work from this adjustment.

### Overnight queue

Use `scripts/run_queue.py` to run independent, resumable notebook jobs. Start or attach to the Inara tmux session, then inspect the plan before launching:

```bash
tmux new -s cerebrus_runs
python scripts/run_queue.py configs/queue_overnight.yaml --dry-run
python scripts/run_queue.py configs/queue_overnight.yaml --group 0
python scripts/run_queue.py configs/queue_overnight.yaml --group 1
```

Queue definitions are `configs/queue_smoke.yaml` and `configs/queue_overnight.yaml`. Each lists job name, notebook,
overrides, GPU group, priority, and dependencies. Status JSON files go to
`execution_results/logs/queue/<queue-name>/`; notebook logs go to
`execution_results/logs/notebook_runs/`. Follow logs with `tail -f` and inspect the matching job JSON for state.

Completed jobs are skipped on restart. Failed jobs are skipped unless `--retry-failed` is set. A stale RUNNING record
with no live process is marked failed. Each notebook runner resumes from saved rows, so retrying a failed job does not
overwrite completed item-condition rows. `--only job1,job2` limits the selected jobs; its dependencies must already be
DONE or included in the selection.

For this batch's training-free queue, use GPU pairs `[0,1]` and `[2,3]` only. GPUs 4–7 are reserved for post-training.
Run one queue process per group. Before the overnight queue, run the smoke queue and confirm its outputs. On Inara, run
pytest with `PYTHONPATH=execution_results/tools/pytest_pkg:.`; CUDA is required for tiny-model tests.

### Hermes workflow and quirks
The Nov 29 handoff used `hermes-delegate` scripts from `~/agent-governance/skills/optional/hermes-delegate/`, copied into session scratch with `models.json` set to profile `cerberus`. Commands were `python3 $D start --batch <id> --spec .hermes/plans/NNN.md --target luna [--group g]` and `resume --kind answer|fix`. The approval system may deny `python -c`, `git show`, or reads of governance files. Supply raw notebook JSON copies and approved context instead of repeatedly trying blocked commands. Hermes may write `<name>.new.ipynb` when it cannot overwrite a notebook; review before replacing. Static notebook checks do not catch runtime errors, wrong arguments, scorer issues, or OOM; the GPU-host notebook run remains the runtime verification. Do not bypass a denied command.

### Outputs
Run outputs go under `execution_results/`, not beside source notebooks or in the repository root. Executed notebooks are preserved in place for review or backed up under `execution_results/notebook_runs/`; notebook logs use `execution_results/logs/notebook_runs/`. Paper figures/tables use the paths specified in `docs/FIGURES.md`.

### Operations files

| File | Purpose | State |
|---|---|---|
| `archive/2026-11/docs/operations/agents_md_execution_folders.patch` | Proposed AGENTS.md execution-folder rules; it remains **unapplied** and was not adopted in this documentation merge. | Archived proposal |
| `archive/2026-11/docs/operations/restructure_plan.md` | Notebook rewrite and restructure plan, Nov 28. | History / plan snapshot |
| `archive/2026-11/docs/operations/inference_server_setup_generic.md` | Generic Rivertam inference-server setup guide, not Inara run instructions. | Archived reference |
| `OPERATIONS.md`, “Results inventory and cleanup plan” | Results storage inventory and cleanup proposal; no move/delete is authorized by the note. The source was removed after its full content was merged here. | Merged |


## Results inventory and cleanup plan (Nov 28, 2026)

> Status (rewritten Nov 29, 2026): historical inventory and proposed cleanup only. It is not an authorization to move or delete data. The Mac/remote inventories below are dated Nov 28 and were not refreshed by this document update; verify live storage before acting. Current results and caveats: `../RESULTS.md` and `../STATUS.md`.

Status: **plan only.** Nothing is moved or deleted on any machine until Vedaang has seen this list and said yes.
Checked on the Mac (`execution_results/`, 1.6 GB). Inara and PACE were not opened (Stage B writing on Inara,
PACE jobs pending from `cerebrus_extra`).

### 1. What is already run, per dataset

B = 32 dev items per dataset. "k × R" = k ∈ {1, .5, .25} × R 1–5, DivPrune, batch 8, H200.

| Dataset(s) | Loops (k = 1, R 1–5) | DivPrune k × R | Other pruning methods | Pass features (`h_last` etc., per R) | Extra captures |
|---|---|---|---|---|---|
| GQA, TextVQA | yes, 640 items each (512 ctrl_train + 128 dev), plus a noise rerun on PACE | yes, same 640 | **yes, only here**: 10 methods (random, uniform, text_mean, lowres, crisp_lite, rediprune, divprune, visionzip, cls_iqr, none), k 10/25/50/75 %, **R = 3 only**, 128 items | yes | loop inspect (1 item each), H1 noise (GQA) |
| ScreenSpot, POPE, MMStar, CLEVR | yes, B | yes, B | no | yes, B | loop inspect, H1 noise, **Stage B running on Inara** (layers 6–17, heads, gold NLL); t1 (ScreenSpot, POPE, MMStar, CLEVR among its sources) pending on PACE |
| MathVista, RealWorldQA, DocVQA | yes, B | yes, B | no | yes, B | loop inspect, H1 noise (MathVista, RealWorldQA); t1 pending |
| ChartQA | yes, B | yes, B (+ a regraded copy) | no | yes, B | loop inspect |
| VisionThink, BabyVision, MathVision, MMMU-Pro, OCRBench | yes, B | yes, B | no | yes, B | — |
| 17 Cauldron subsets | yes, B | yes, B | no | yes, B | — (screen2words: no grades, judge never run) |
| MuirBench (multi-image), AndroidControl, V* | probe runs only | — | — | — | loop inspect / H1 (MuirBench); t1 includes MuirBench + AndroidControl |

Checked against main-discussion's read: **correct.** DivPrune k × R exists for all 32 datasets (B only; GQA/TextVQA
also on ctrl_train). The pruning-method comparison exists only for GQA/TextVQA, and only at R = 3.

What this means for runs:
- **No 1–2 sample runs are needed for loops or DivPrune on any dataset.** If A is the first 2 items of B, A's rows
  are already saved. A live one-sample cell is only worth it for things not saved: attention maps, or what another
  pruning method keeps on the image.
- **Still missing:** other pruning methods on the 30 extras (and at R ≠ 3 anywhere); C (ctrl_train grids) for every
  extra; a test split for the extras; per-R latency (today's rows copy one run's time to every R).

### 2. Every folder on the Mac, with verdict

keep = stays where notebooks read it · move = into the one read place (`mvp/`) · archive = kept, not read
(`execution_results/archive/`) · delete = only exact duplicates or regenerable test data.

| Folder | Size | What it is | Used by | Verdict |
|---|---|---|---|---|
| `mvp/grid_b8_padded/` | 134 M | GQA/TextVQA k × R grid, rerun 0 only | nb 03/01, controller, stop gate | **replace** with the PACE copy (it is a superset: adds the rerun-1 noise rows and `features_rerun1/`); keep the old one in archive |
| `pace_pull/cerebrus/mvp/grid_b8_padded/` | 161 M | same grid + rerun 1 | nothing reads it today | **move** → `mvp/grid_b8_padded/` |
| `mvp/extra_b8_padded/` (13 sets) | 46 M | older copy of 13 of the 30 extra grids | `api.load_pool` | **replace** with the 30-set PACE copy; 12 sets are identical, keep `chartqa/grid_regraded.parquet` |
| `pace_pull/cerebrus_extra/mvp/extra_b8_padded/` (30 sets) | 108 M | all 30 extra grids + features | nothing reads it today | **move** → `mvp/extra_b8_padded/` |
| `mvp/nb07/` and the two `pace_pull/*/nb07/` | 10 + 10 + 9 M | pruning Pareto, GQA/TextVQA | 02_compression_pareto | keep `mvp/nb07/`; the PACE copies differ only outside `pareto/` → archive |
| `pace_pull/cerebrus_extra/mvp/validation1/` | 129 M | H1 noise, H3 grounding, H3 tasks, H4 key patch | grounding / hypothesis notes | **move** → `mvp/validation1/` |
| `mvp/controller/` | 582 M | controller tables (2 M) + 79 weight files (580 M) | 03/04 controller | keep tables; weights → archive except the chosen `h32_mlp_reach` (regenerable on CPU by `04_controller_run.py`) |
| `synthetic_nb11/` | 391 M | fake data made to test notebooks without a GPU | the notebook test runner only | **delete** (regenerable) |
| `mvp/stop_gate/`, `mvp/validation1_analysis/`, `tables/hypotheses/` | 2 M | CPU analysis outputs | notes stop_gate, grounding, hypothesis_checks | keep |
| `mvp/loop_inspect/` (= PACE copy) | 2.4 M | per-pass tensors, 11 tasks × 3 items | 03/02 loop inspection | keep; PACE copy is identical → delete the duplicate |
| `mvp/agentic_*`, `mvp/judge_validate/`, `mvp/multiimage_b1/`, `mvp/eval/` (= PACE copies) | 2 M | probes and sanity evals | notes, nb 02_data_and_scoring | keep; PACE duplicates → delete |
| `pace_pull/cerebrus_extra/mvp/multiimage_b1_{multihiertt,nlvr2}/` | 1 M | extra multi-image probes | notes only | **move** → `mvp/` |
| `pace_pull/cerebrus_extra/mvp/multiturn_sample_b8_padded/` vs `mvp/` copy | 1 M | multi-turn sample | multiturn report | keep the newer (PACE, 1.1 M), archive the other |
| `pace_pull/cerebrus_extra/mvp/extra_sample_b8_padded/`, `pace_pull/cerebrus/mvp/grid_sample_b8_padded/` | 8 M | smoke-test samples | nothing | archive |
| `pace_pull/*/eval_image_hashes.json` | 0.5 M | image dedupe hashes | split building | **move** → `mvp/` (needed for C and test) |
| `inara_pull/full_baseline/` | 0.3 M | timing by k and R (A40, batch 1), throughput, cost cells | 05_full_baseline, cost model | **move** → `mvp/timing/` |
| `mvp/probe_*.csv` | 12 K | headroom probe summaries | notes | keep |
| `figures/` | 34 M | draft figures (loop grid, loop inspect) | notes | keep; finals go to `paper/` |
| `logs/`, `pace_logs/`, `pace_pull/*/logs/` | < 1 M | old run logs and chain scripts | nothing | → `logs/<server>/` (one place), archive the chain scripts |
| `notebook_runs/` | 1.4 M | backed-up executed notebooks | `nb_report.py` | keep |

After this: about 1.6 GB → about 0.6 GB on the Mac (mostly the 391 M fixtures and 578 M controller weights
leaving `mvp/`).

### 3. Results that live only on a server (not opened today)

| Where | What | Action |
|---|---|---|
| Inara `execution_results/stage_b/` | Stage B capture (running) | pull when it finishes |
| Inara `execution_results/` (other) | unknown: old runs from before Nov 27 | list it after Stage B finishes, then decide |
| PACE `cerebrus_extra` | batch 7392663 and t1a/t1b outputs (pending) | pull when done |
| PACE `cerebrus` and `cerebrus_extra` | anything not already in `pace_pull/` | compare file lists after the jobs finish |

### 4. The layout notebooks read from

```
execution_results/
  mvp/              the only folder analysis notebooks read (api loaders already point here)
    grid_b8_padded/  extra_b8_padded/<set>/  nb07/  timing/  validation1/  stage_b/  gate_train_t1/
    loop_inspect/  controller/  stop_gate/  validation1_analysis/  agentic_*/  multiimage_*/  multiturn_*/  eval/
    INDEX.md        one line per run folder: what, datasets, k, R, method, batch, GPU, git rev, config hash
  figures/  tables/   drafts written by api.save_figure / save_table
  notebook_runs/      executed notebook backups
  logs/<server>/      every run log, one folder per server
  archive/            kept but not read (old copies, smoke samples, controller weights)
```

Run folder names stay as they are, so no loader changes. `pace_pull/` and `inara_pull/` disappear once emptied;
from then on `scripts/pull_results.sh` writes straight into `mvp/` (historical plan: `archive/2026-11/docs/operations/restructure_plan.md`, §7).
`INDEX.md` generation was part of that plan and is not verified as complete here.


### 5. Order (after Vedaang's yes)

1. Copy (not move) the PACE/Inara pulls into `mvp/`, replacing the two older grids; check row counts match.
2. Archive, then delete only `synthetic_nb11/` and the exact PACE duplicates.
3. Generate `INDEX.md`.
4. Server-side cleanup waits until Stage B and the PACE jobs finish.


## AdaLoop-VLM — Team Plan (who does what)

v1 · Nov 24, 2026 · owner: Vedaang (lead) · companion to `docs/IMPLEMENTATION.md` (step IDs refer to its §6)
> Status (Nov 29, 2026): roles remain reference; schedule and compute lines below are a historical plan. Current project state: `docs/STATUS.md`; current build guides: `docs/IMPLEMENTATION.md` and `docs/DEC3_MVP.md`.

> Current state and active ownership are in [`docs/STATUS.md`](STATUS.md). This document records roles and the original staffing plan; its schedule is historical.

---

### 1. Roles

| Person | Role | Owns | Does not own |
|---|---|---|---|
| **Vedaang (V)** — lead | Research design, all gate decisions, **post-training**, the schedule/masking engine, training infra, paper method + results | PT-1, PT-2 training, PT-3, `core/schedule/`, `core/train/`, `qafe/core/`, `docs/decisions.md`, `configs/prereg.yaml` | Data loaders, scorers, grid runs, baselines, safety sets |
| **`<TEAMMATE_A>` (A)** — Data & Evaluation | Everything that turns items into scored rows | Env, data, splits, prompts, scorers, cost ledger, grid / sweep runs, oracle + stats, final tables + figures | Training code |
| **`<TEAMMATE_B>` (B)** — Experiments & Baselines | Everything that probes the frozen model and every non-trained comparison | Hooks, positions, feasibility suite, selectors, noise test, QAFE decision tests, action trees, baselines, ablation runs, safety | Training code |

**Rule:** V decides; A and B build and run. Any change to a schema, threshold or prompt goes through V.

---

### 2. Principle: V does fast POCs, the team does the full versions

V needs a few answers **early** to start training. V gets them with **quick POCs** (≈ 50 items, notebook-level, rough). A and B later produce the **proper versions** (full items, pipelines, tests, CIs), which go in the paper.

| Question V needs answered | V's POC (week 1) | Proper version (team) |
|---|---|---|
| Can thinking be turned off? | — (A does it day 1; it's quick) | A · 1.1 |
| Does masking equal real pruning? | **POC-2:** 20 items, mask vs compacted | V owns 1.6 permanently |
| Insert vs restart vs drop? | **POC-3:** 50 GQA items, restore-all after pass 2 | B · 2.1–2.5 (G1, G1b) |
| Do gradients flow through a scheduled forward with LoRA, and does it fit in memory? | **POC-4:** 10 items, backward pass | — (V's infra) |
| Does a KL-to-teacher loss go down? | **POC-5:** 50 items, 100 steps | V · 6.4 |
| Does a GRPO loop over actions run and diagnose collapse? | **POC-6:** synthetic trajectory table | V · 8.3 |

---

### 3. Who owns which step

| Step | What | Owner | Hands to |
|---|---|---|---|
| **Phase 0** | | | |
| 0.1 | Environment pins | A | all |
| 0.2 | Package skeleton, `utils/` | A | all |
| 0.3 | Port notebook code; organize notebooks | A | all |
| 0.4 | `prereg.yaml`, `decisions.md` | **V** | all |
| **Phase 1** | | | |
| 1.1 | Thinking off | A (**day 1**) | V, B |
| 1.2 | Original positions + `docs/01_looping/DETAILS.md`, Modeling code section | B | V |
| 1.3 | Loop control test | A | — |
| 1.4 | Per-pass hooks | B | V, B |
| 1.5 | Early readout | **V** | B |
| 1.6 | Mask emulation (`run_scheduled`) + tests | **V** | B (all mid-loop runs) |
| 1.7 | Cost ledger | A | all |
| **Phase 2** | | | |
| 2.1–2.4 | Feasibility suite | B | V |
| 2.5 | Write G1 / G1b | **V** | all |
| **Phase 3** | | | |
| 3.1 | Loaders + evidence boxes | A | all |
| 3.2 | Resolution policy | **V** decides, A implements | all |
| 3.3 | Splits | A | all |
| 3.4 | Prompts, extraction, scorers | A | all |
| 3.5 | Sanity + nondeterminism | A | V |
| **Phase 4** | | | |
| 4.1 | Loop sweep | A | V |
| 4.2 | Selector bake-off (incl. CRISP) | B | V, A |
| 4.3 | Grid + features | A | B, V |
| 4.4 | Oracle + noise ceiling → G2 | A runs, **V** decides | all |
| 4.5 | Evidence retention | A | V |
| 4.6 | Noise test (D3) | B | V |
| 4.7 | Thinking study | A | V |
| **Phase 5** | | | |
| 5.1 | Action trees + outcome-variance statistic (v1 done; redone per roadmap) | B | V |
| 5.2 | Heuristic controller | B | — |
| 5.3 | Learned controller | **V** (objectives); B runs sweeps | — |
| 5.4 | Baselines (+ best fixed R per task, Nov 27) | B | A |
| 5.5 | Dev curves | A | V |
| **Phase 6 (PT-1)** | | | |
| 6.1–6.5 | Teacher cache, schedules, LoRA, train, P1 | **V** | — |
| 6.6 | Re-run grid / trees / baselines on `pt1` | A (grid), B (trees, baselines) | V |
| **Phase 7 (PT-2)** | | | |
| 7.1 | D1, D2, D4 decision tests | B | V |
| 7.2 | Gate Q1 | **V** | all |
| 7.3 | Qwen3-VL host adapter | B | V |
| 7.4 | QAFE modules | **V** (core), B (host / tests) | — |
| 7.5–7.6 | Bake-off, full training | **V** trains; A evaluates | — |
| 7.6 | Encoder baselines | B | A |
| 7.7 | upgrade / zoom loop actions | **V** | B |
| **Phase 8 (PT-3)** | | | |
| 8.1–8.5 | Joint RL | **V** | — |
| 8.4 | RL diagnostics dashboard | A | V |
| **Phase 9 (safety)** | | | |
| 9.1–9.4 | Sets, Inspect tasks, measurement | B | V |
| 9.5 | Safety term in the reward | **V** | — |
| **Phase 10** | | | |
| 10.1 | Freeze + tag | **V** | all |
| 10.2 | Main table runs + stats | A | V |
| 10.3 | Ablation runs | B (loop / safety / encoder baselines), V (T1–T4 training ablations) | A |
| 10.4 | Figures | A | V |
| 10.5 | Measured latency | B | A |
| 10.6 | Release | A | — |
| **Phase 11** | | | |
| 11.x | Writing | **V** (method, results, intro); A (experimental setup); B (related work draft, safety section) | V edits all |

---

### 4. Code ownership (to avoid merge fights)

| Path | Owner | Others may |
|---|---|---|
| `adaloop/schemas/`, `configs/prompts.yaml`, `configs/splits/` | A | read only; changes via V |
| `adaloop/data/`, `core/eval/`, `core/cost/`, `orchestration/grid.py`, `orchestration/final_eval.py`, `utils/` | A | open a PR |
| `core/model/hooks.py`, `core/tokens/`, `core/controller/` (except `policy.py` objectives), `core/safety/`, `orchestration/feasibility.py`, `orchestration/tree.py`, `orchestration/ablations.py`, `qafe/hosts/` | B | open a PR |
| `core/schedule/`, `core/model/` (except hooks), `core/train/`, `core/actions/`, `core/controller/policy.py`, `qafe/core/`, `qafe/orchestration/train_*`, `orchestration/train_*` | **V** | open a PR |
| `docs/IMPLEMENTATION.md`, `docs/decisions.md`, `configs/prereg.yaml` | **V** | suggest in a PR |

- Branches: `a/<step-id>`, `b/<step-id>`, `v/<step-id>` → PR into `main`; V reviews schema and config changes, peers review the rest.
- One step = one PR = one ticked box in `IMPLEMENTATION.md`.

---

### 5. Handoff contracts (what each person delivers, in what format)

| From → To | Deliverable | Format | Needed by |
|---|---|---|---|
| A → all | Working env + loaders + scorers | `adaloop.api.load()`, `data.load_items(bench, split)`, `eval.score(item, pred)` | end of week 1 |
| A → V | Thinking-off prompt | `configs/prompts.yaml` + `decisions.md` entry | **day 1** |
| B → V | Modeling-code notes (positions, masks, `final_input`, `message_input`) | `docs/01_looping/DETAILS.md`, Modeling code section | day 2 |
| V → B | `run_scheduled` + tests | `adaloop.api.run_scheduled(item, schedule)` | end of week 1 |
| B → V | G1 / G1b numbers + restore curve | `execution_results/feasibility/*.parquet` | week 2 |
| A → V | Best-R table per benchmark | `runs.parquet` (4.1) | week 2 |
| B → V | Frozen selector | `core/tokens/selectors.py` + dev table | week 2 |
| A → V | Grid + oracle + noise ceiling | `runs.parquet`, `headroom.md` | week 3 |
| B → V | Trees + features + **outcome-variance statistic** | `trajectories.parquet`, `features/` | week 3 |
| B → V | Noise test + D1 / D2 / D4 | `qafe_runs.parquet`, probe parquet | week 3 |
| V → A, B | PT-1 checkpoint | `execution_results/ckpt/pt1/` + `model_variant=pt1` | week 4 |
| V → A, B | QAFE checkpoint | `execution_results/ckpt/qafe/` | week 6 |
| V → A, B | PT-3 policy + LoRA | `execution_results/ckpt/pt3/` | week 7 |

---

### 6. Timeline (relative weeks; adjust after G1)

```mermaid
gantt
  dateFormat  YYYY-MM-DD
  axisFormat  W%W
  section Vedaang
  POCs 2-6 + masking (1.5,1.6)        :v1, 2026-11-25, 7d
  PT-1 trainer + train (6.x)          :v2, after v1, 14d
  QAFE build + bake-off + train (7.4-7.7) :v3, 2026-12-09, 21d
  PT-3 joint RL (8.x)                 :v4, after v3, 14d
  Final freeze + writing              :v5, after v4, 10d
  section A (Data & Eval)
  Env, loaders, scorers, ledger       :a1, 2026-11-25, 7d
  Loop sweep + grid + oracle          :a2, after a1, 14d
  Re-runs on pt1/qafe/pt3 + tables    :a3, after a2, 35d
  section B (Experiments)
  Hooks, positions, feasibility       :b1, 2026-11-25, 10d
  Selectors, noise, QAFE D-tests      :b2, after b1, 10d
  Trees, baselines, safety, ablations :b3, after b2, 35d
```

| Week | V | A | B |
|---|---|---|---|
| 1 | POCs 2–6; 1.5, 1.6 | 0.1–0.3, 1.1 (day 1), 1.3, 1.7, 3.1–3.4 | 1.2, 1.4, notes; start 2.x on V's POC code |
| 2 | 6.1–6.4 (PT-1 trainer on real schedules); decide G1 | 3.5, 4.1 | 2.1–2.4 proper; 4.2 |
| 3 | PT-1 training; decide G2 | 4.3–4.5 | 4.6, 5.1, 7.1 |
| 4 | 6.5 → P1; QAFE modules | 6.6 grid on pt1 | 5.2–5.4; 6.6 trees on pt1 |
| 5–6 | QAFE bake-off → full training | QAFE eval | encoder baselines, Qwen3-VL host, 9.1–9.3 |
| 7 | PT-3 joint RL | RL dashboard; re-runs | 9.4; ablation runs |
| 8 | Freeze, decide G3, write | 10.2, 10.4 | 10.3, 10.5 |

---

### 7. Decision calendar (V decides; inputs come from A and B)

| Decision | Input from | Changes |
|---|---|---|
| Thinking mode | A · 1.1 | all cost numbers, rollout budget |
| G1 insert / restart / drop | B · 2.3 | PT-1 size; look action in Phase 5 |
| Teacher R | A · 4.1 | PT-1 / PT-2 teacher |
| G2 headroom | A · 4.4 | Frozen controller = result or exploratory; re-check on `pt1` |
| RL viability | B · 5.1 outcome variance | PT-3 = GRPO, or full-information with RL as ablation |
| Q1 encoder | B · 7.1 | PT-2 scope; PT-3 includes the router or not |
| PT-2 objective | B · 4.6 noise test | distillation vs outcome term |
| C4 safety | B · 9.4 | μ > 0 in the reward |

---

### 8. Weekly rhythm

- **Mon:** 30 min sync. Each person: done / blocked / next. V updates `decisions.md`.
- **Daily:** async one-liner in the team channel: step ID + status.
- **Fri:** each person merges their steps; A refreshes the results dashboard.

---

### 9. Agent prompts per person

**A — Data & Evaluation**
> You are the agent for `<TEAMMATE_A>` on AdaLoop-VLM. Read `docs/IMPLEMENTATION.md`, `docs/OPERATIONS.md` (roles section), `AGENTS.md`, `docs/reference/CODEBASE_MAP.md`. You work only on steps owned by **A** in TEAM_PLAN §3 and only in paths A owns (§4). Start with Step 0.1, then 1.1 (deadline day 1). One step at a time: layer plan first, wait for approval, then code + tests + exact GPU-host commands. Never touch the `test` split, schemas or prompts without the lead's approval. Branch `a/<step-id>`, PR to `main`.

**B — Experiments & Baselines**
> Historical agent prompt: role ownership was defined in the archived TEAM_PLAN. Modeling notes now live in `docs/01_looping/DETAILS.md`, Modeling code section. Treat the remaining branch/PR and step instructions as historical, not current operating rules.

**V — Lead / post-training**
> You are the agent for the lead on AdaLoop-VLM. Read `docs/IMPLEMENTATION.md`, `docs/OPERATIONS.md` (roles section), `AGENTS.md`. You work on steps owned by **V** in TEAM_PLAN §3. Start with POC-2 (mask ≡ prune, 20 items) and Step 1.5–1.6. Leave CORE (Vedaang) items as typed signatures + docstrings + `TODO(vedaang)` + failing tests. Then POC-4 (backward through a scheduled forward with LoRA) and POC-5 (KL to teacher on 50 items). Branch `v/<step-id>`.
