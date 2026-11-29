# Notebook and dataset restructure plan (Nov 28, 2026)

Goal: analysing results never means rerunning inference. Each stage folder has notebooks that show an effect on a
few samples (A), notebooks that only load saved results, and an `execution/` folder that holds the only runs on B and C.
Latency and cost are recorded on every inference row, like accuracy and FLOPs.

Status: plan. Items marked **[assumption]** are not yet confirmed by Vedaang.

## 1. What already exists (checked Nov 28 against `execution_results/` and `configs/splits/`)

| Thing | State | Use in the new layout |
|---|---|---|
| 32 datasets with split manifests | GQA, TextVQA, 13 extra benchmarks, 17 Cauldron subsets (`configs/splits/*.json`) | the dataset list |
| 32-item dev set per dataset | all 30 extras: `dev` 32 (64 for 7 sets, first 32 used); GQA/TextVQA `dev` 128 | **B** (reused as is) |
| k × R grid on B | all 32 datasets: k ∈ {1, .5, .25} × R 1–5, DivPrune, batch 8, H200 (`pace_pull/.../extra_b8_padded/`, `mvp/grid_b8_padded/`) | loop and k results on B: **no rerun** |
| features per pass on B | `features/` next to each grid | loop-signal analysis |
| pruning comparison, 8 methods | GQA/TextVQA only (`mvp/nb07/`) | reused; other datasets missing |
| `ctrl_train` items | 256 for chartqa, clevr, docvqa, mathvista, mmstar, realworldqa, visionthink; 512 GQA/TextVQA; 0 for the other 22 | start of **C** |
| t1 gate data (128/source, k=1) | queued on PACE | becomes part of C (same item order) |
| Stage B capture (4 sets, batch 1) | running on Inara | gate notebooks in 03 |
| latency by k and R | `inara_pull/full_baseline/grid_timing/` (A40, batch 1) | until per-row latency exists |
| held-out test | GQA/TextVQA 512 each; **none for the 30 extras** | must be made (section 2) |

Two gaps found:
- **Latency is not per R in the grid rows.** In every extra grid the `t_*_ms` columns are the same for R = 1…5
  (one run, readouts after each pass, the run's time copied to every R). Per-R latency has to be timed at each pass.
- **Graders.** 28 datasets use rule graders. Three need the judge: `cauldron_screen2words` (judge only; all 480 rows
  ungraded), `visionthink` (judge), `babyvision` (part judge). Low scores on `finqa`, `hitab`, `tat_qa`, `geomverse`
  (`clean_num`) and `chartqa` (`relaxed`) need a grader spot check before they are trusted.

## 2. Datasets: A, B, C, test (`notebooks/00_dataset_prep/`)

| Set | Size per dataset | Source | Purpose |
|---|---|---|---|
| A | 2 | the first 2 items of B **[assumption: A ⊂ B, so A already has saved grid rows]** | quick look at a technique, verifier check |
| B | 32 | existing `dev` (first 32) | small hypotheses; all B runs in `execution/` |
| C | up to 256 | existing `ctrl_train`, else new from the source pool | train the gates (stop/loop, then stop/loop/look) |
| test | 64 | new, sealed **[assumption]** | final held-out numbers for the extras (GQA/TextVQA keep their 512) |

- C and test do not overlap A, B or each other; images are deduplicated as the extra manifests already do
  (`dhash`/`phash`). If a source pool is too small for 32 + 64 + 256, C shrinks first; the manifest records it.
- C keeps the t1 order, so t1's 128 rows are the first half of C for those sources.
- Judge-graded answers do not train the gates (rule kept from `gate_train.yaml`).
- C total ≈ 30 × 256 + 2 × 512 ≈ 8.7k items.

Verifiers: every dataset gets a check on its A items in `00/02_verifiers.ipynb` (gold, saved prediction, grader output,
an assert per dataset). Rule graders first. The judge (qwen3.8-27b, vLLM on the Mac at `localhost:8001`,
`enable_thinking: false`) is used only for open answers, and only after it agrees with hand labels:
the agent drafts 20–30 labels per judge dataset, Vedaang reviews them **[assumption]**. Judge input is text only.
The Mac runs judging; Inara cannot reach it.

## 3. Notebook layout

```
notebooks/
  00_dataset_prep/
    01_sets.ipynb                 sizes of A/B/C/test per dataset, overlap checks (loads manifests)
    02_verifiers.ipynb            A items through each dataset's verifier (judge cells run on the Mac)
    03_judge_check.ipynb          judge vs hand labels for the 3 judge datasets
  01_looping/                     (was 01_basic_load; full image only, k = 1)
    01_load_model.ipynb           kept
    02_thinking_off.ipynb         was 03_thinking_off
    03_loop_effects.ipynb         A items, R = 1..5 live, one sample per dataset (Inara)
    04_loop_inspection.ipynb      moved from 03_training_adaptor/02 (Vedaang's edits kept)
    05_loop_signals.ipynb         moved from 03_training_adaptor/03
    06_loop_analysis.ipynb        B results only: accuracy, FLOPs, latency by R, per dataset
    execution/                    B run with per-pass latency (if rerun); existing scripts kept if still used
  02_pruning_effects/             (pruning and its effect on the decoder)
    01_pruning_methods.ipynb      kept; A items live
    02_strategy_compare.ipynb     B results: 8 methods × k, at R = 3, winner per task
    03_strategy_vs_loops.ipynb    top-2 methods across R = 1..5
    04_pruning_analysis.ipynb     summary + figures; absorbs 02_compression_pareto (GQA/TextVQA)
    05_gate_dataset.ipynb         loads the C grid, checks it, writes the gate dataset (was 03/01_kr_grid)
    execution/                    prune_compare_B.py, grid_C.py
  03_training_adaptor/            ("adaptor" = the gate [assumption]; encoder stays in 04)
    01_stop_loop_gate.ipynb       from 05_stop_gate + gate_signal_review Stage A, trained on C
    02_stop_loop_look_gate.ipynb  from 04_controller
    execution/04_controller_run.py kept
  04_post_training_encoder/       unchanged for now
```

Archived (`archive/2026-11/`): `01_basic_load/02_data_and_scoring` (replaced by 00/02),
`04_positions_and_loops`, `05_full_baseline`, and the `01_basic_load/execution/` scripts nothing uses after the move.
Their latency/cost measurement moves into the inference rows.

## 4. What to run vs skip

| Step | Run? | Cost (estimate) |
|---|---|---|
| B k × R DivPrune grid, all 32 | **skip**, saved | 0 |
| GQA/TextVQA grid, nb07 pareto | **skip**, saved | 0 |
| Per-pass latency in the grid path | code change, CPU-tested | 0 GPU |
| B pruning comparison: 8 methods × k {.5, .25} × R 1–5 (one run gives all R), 30 extras, batch 1 **[assumption]** | **run** | ≈ 16k item-runs × ~1 s ≈ 5 GPU-h; ≈ 1.5 h on GPUs 0–3 |
| Key-patch map as upper bound | run on a subset (the 4 Stage B sets) | small; reuse v1c where it exists |
| C grid: k {1, .5, .25} × R 1–5, best method, batch 8, features saved | **run** after the pruning winner is fixed | ≈ 8.7k items × ~4 s ≈ 10 GPU-h; ≈ 1.5–2 h on 8 A40 |
| test grid (64/dataset) | run once, at the end, sealed | ≈ 2 GPU-h |
| A live cells | Vedaang runs on Inara | minutes |

Batch regime: accuracy tables use batch 8 (B already is), latency columns come from batch-1 runs, stated in each
table. Mixing them in one comparison is not allowed (batch changes ~6% of ScreenSpot grades).
DivPrune stays the method unless another one wins clearly on B (it was picked on GQA/TextVQA only); one overall top-2,
per-task tables reported.

## 5. Order

1. **P0 (CPU, now).** Worktree `agent/restructure`. `git mv` the notebooks to the layout, archive the dropped ones,
   apply the execution-folder rule to `AGENTS.md` (`docs/notes/agents_md_execution_folders.patch`, needs Vedaang's
   OK for AGENTS.md), update `notebooks/README.md`, `CODEBASE_MAP.md`, regenerate `API_REFERENCE.md`.
2. **P1 (CPU).** `scripts/build_sets.py` + `configs/sets.yaml`: A/B/C/test manifests (reuse the extra-splits code).
   `00/01`, `00/02`, judge hand-label drafts, `00/03`.
3. **P2 (code, CPU-tested).** Per-pass latency; `prune_compare_B.py`; `grid_C.py` (reuses `mvp.py extra-grid`);
   gate-dataset builder. Fix AndroidControl id parsing (`scripts/hypothesis_checks.py:40`, `dtype={"item_id": str}`).
4. **P3 (GPU, Vedaang's yes, after Stage B finishes on Inara).** Pruning compare on B, then C grid, then test.
5. **P4.** Analysis notebooks (01/06, 02/02–04) and the 03 gate notebooks on the saved data.

Not approved: Slurm jobs, large GPU runs, `git push`, deleting results, syncing Inara (Stage B running) or PACE.

## 6. Who does what

Implementation agent (`build-minimal-version-project`) supervises only. Code is written through Hermes
(profile `cerberus`): gpt-5.6-terra for medium and major work, a Sonnet subagent only for very hard work.
gpt-6-luna audits every phase. One light Sonnet check at the end. Probe the Hermes model names first
(the skill's `models.json` lists older targets; pass model and provider explicitly).

## 7. Code on the Mac, runs on servers, results back to one place (rule from Vedaang, Nov 28)

"All our code is always written in mac, then copied to inara or pace run there, results captured properly and then
brought here for analysis."

- **No edits on a server.** Code, configs and run scripts change only on the Mac. Flow: commit → `sync_server.sh` →
  run → `pull_results.sh` → analysis on the Mac. A server checkout with local changes refuses to run: the run scripts
  check `git status --porcelain` is empty and that the revision equals the synced one.
- **Every run is labelled.** Each run folder's `meta.json` holds git revision, config hash, GPU type, server, batch
  size and the command. Grid rows already carry `git_hash`, `config_hash`, `gpu_type`, `server`; scripts that write
  other outputs (Stage B, gate data, validation) get the same `meta.json`.
- **One fixed place on the Mac.** `scripts/pull_results.sh <inara|pace> <run…>` pulls into `execution_results/mvp/<run>/`,
  the folder the `api` loaders and notebooks read. If a local run of the same name has a different revision or config
  hash, it pulls to `execution_results/mvp/<run>__<server>_<rev>/` and prints a warning instead of mixing them.
  `execution_results/pace_pull/` and `inara_pull/` are folded into `mvp/` once by copying (nothing deleted);
  after that nothing new goes there.
- **Sockets.** `sync_server.sh pace` and `pull_results.sh pace` accept the PACE login socket as well as the
  compute-node one (scratch is the same filesystem); today only the login socket worked.
- **PACE: one checkout.** Merge `~/scratch/projects/cerebrus_extra` into `~/scratch/projects/cerebrus`: its
  `configs/splits` match the repo; only `execution_results/` differs (a Mac copy is in
  `execution_results/pace_pull/cerebrus_extra/`, 260 MB). Repoint the job scripts in `scripts/pace/` to `cerebrus`.
  Do the move on PACE only after batch 7392663 and t1a/t1b finish, and only on Vedaang's yes; never delete
  `cerebrus_extra` without his yes.
