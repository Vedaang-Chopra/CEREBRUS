# Results inventory and cleanup plan (Nov 28, 2026)

> Status (rewritten Nov 29, 2026): historical inventory and proposed cleanup only. It is not an authorization to move or delete data. The Mac/remote inventories below are dated Nov 28 and were not refreshed by this document update; verify live storage before acting. Current results and caveats: `../RESULTS.md` and `../STATUS.md`.

Status: **plan only.** Nothing is moved or deleted on any machine until Vedaang has seen this list and said yes.
Checked on the Mac (`execution_results/`, 1.6 GB). Inara and PACE were not opened (Stage B writing on Inara,
PACE jobs pending from `cerebrus_extra`).

## 1. What is already run, per dataset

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

## 2. Every folder on the Mac, with verdict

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

## 3. Results that live only on a server (not opened today)

| Where | What | Action |
|---|---|---|
| Inara `execution_results/stage_b/` | Stage B capture (running) | pull when it finishes |
| Inara `execution_results/` (other) | unknown: old runs from before Nov 27 | list it after Stage B finishes, then decide |
| PACE `cerebrus_extra` | batch 7392663 and t1a/t1b outputs (pending) | pull when done |
| PACE `cerebrus` and `cerebrus_extra` | anything not already in `pace_pull/` | compare file lists after the jobs finish |

## 4. The layout notebooks read from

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


## 5. Order (after Vedaang's yes)

1. Copy (not move) the PACE/Inara pulls into `mvp/`, replacing the two older grids; check row counts match.
2. Archive, then delete only `synthetic_nb11/` and the exact PACE duplicates.
3. Generate `INDEX.md`.
4. Server-side cleanup waits until Stage B and the PACE jobs finish.
