# AGENTS.md — AdaLoop-VLM

Project overrides only. Universal rules: `~/agent-governance/AGENTS.md` (read it first; do not duplicate it here).

## Project
AdaLoop-VLM: a looped VLM (varloop backbone) whose loop state decides after each pass to exit, loop again, or look again;
then post-trained (PT-1 LoRA-insert, PT-2 question-aware encoder QAFE, PT-3 joint RL). Reported as accuracy vs FLOPs and
measured latency, plus safety. **Master reference: `docs/IMPLEMENTATION.md`** (wins on conflicts; index in `docs/README.md`).
Controller-feature cost is counted in FLOPs from day one.

## Goal and priority
1. **Dec 3 first:** build `docs/DEC3_MVP.md` (S0–S17) to a working POC plus the course paper. It wins over other docs until Dec 3.
2. **Then the full project:** if time remains, continue with `docs/IMPLEMENTATION.md` steps not covered by the MVP, to add results to the paper.
The agent builds everything, CORE items included; Vedaang reviews.

## Notebooks are the tests
- Python packages (`adaloop/`, `qafe/`, `utils/`) hold all logic. Notebooks import them through `api.py` and use them to run the features and the research.
- **Every feature has a notebook** that runs it and checks it works: intermediate outputs shown, `assert` checks that print `PASS <feature>: <what>`.
- **Keep the set small and fixed.** One notebook per build stage group (list in `docs/DEC3_MVP.md` / the plan), not one per change. A new feature goes into the matching notebook as a section; a changed feature updates that section in the same commit. Replace outdated cells; do not stack new checks on old ones.
- Checks cover only the stage's Done-when, a few asserts each.
- A feature is done only when its notebook ran on the GPU host and the output was pasted back.
- **GPU work = script, viewing = notebook** (from Nov 27, 2026, for new and heavy work): a python script under `scripts/` only runs the model and saves data to `execution_results/`; a notebook reads the saved data (no GPU) and runs on the Mac after the data is pulled. One-sample viewing and batch analysis are separate notebooks.
  Exception (Vedaang, Nov 29): quick tests on set A (1-2 items per dataset) may run the model live in a main notebook, behind a `RUN_LIVE` flag.
- **Vedaang runs the notebooks himself**, step by step, on Inara. Agents write the code, say which notebook is ready, and wait for the output. Agents do not execute notebooks unless asked.
- **While Inara is down (from Nov 27, 2026): PACE-ICE is the GPU host** (`~/scratch/projects/cerebrus`, synced with `scripts/sync_server.sh`; Slurm jobs only on Vedaang's yes). GPU runs are scripts; notebooks read saved data on the Mac or PACE. The Inara lines below apply again when it is back.
- **Sync + results:** main-discussion reviews each commit and syncs it to Inara (`scripts/sync_inara.sh`; it backs up executed notebooks to `execution_results/notebook_runs/`). Vedaang runs notebooks on Inara and saves them; results are read over ssh with `scripts/nb_report.py`.
- **Keep it simple.** Notebooks are for understanding the project: short cells, one call per step, plain prints. Code reused in two places moves to a small function in the package and is exposed through `api.py`. No clever abstractions.
- Sometimes Vedaang builds a notebook himself: then guide (which `api` function, what to print, what to assert) instead of writing it.

### Notebook style (Vedaang's pattern; reference: `model_training/post_training/03-sft/01_a_instruct_tuning.ipynb`, `pre_training/llm/02-multi-architecture/02_qwen3.ipynb`)
- **Header cells, in order:** `%load_ext autoreload` + `%autoreload 2` → stdlib imports → `ROOT, cfg = api.setup_notebook(...)` printing the root → host check (`"inara" in socket.gethostname()`) + GPU list (name, GiB) → third-party imports (torch, pandas, matplotlib).
- **Key settings visible near the top** as UPPER_CASE names read from `cfg` (e.g. `MODEL_ID = cfg["model_id"]`, `R = 3`, `N_ITEMS = 20`). Values still live in `configs/`.
- **Sections:** markdown `### Step-N:- <Title>` with 1–3 sentences on *what* and *why* (the notebook teaches the project). Sub-steps `#### <Title>`.
- **Many small cells:** one step per cell; show results by leaving the object as the last line (`items[0]`, `df.head()`, `summary`) rather than wrapping in prints. Import the `api` names used by a section at the start of that section if it helps reading.
- **The notebook composes the workflow visibly:** load → prepare → run one sample → inspect → then the batch. The package provides the building blocks; don't hide a whole stage behind one call when its steps are worth seeing.
- **Sample run before the full run:** a tiny run (1 item / 1 batch) with checks, then the real run.
- **Checks:** at the end of a step, plain `assert` lines then `print(f"✓ <what> ...")`. A `[STAGE] <name>` print starts a step that runs model work. No check-registry helpers or summary tables.
- **Outputs** go to `ROOT / "execution_results" / ...`; never next to the notebook.
- **Figures:** planned in `docs/FIGURES.md`. A results notebook ends with its `Figure Fxx` steps: plot function from `adaloop.api`, show inline, `api.save_figure(...)`. No plotting logic in cells.
- **Don't copy:** deep imports into package internals (use `adaloop.api`), hard-coded hyperparameters in cells, commented-out code.
- Notebook names: `notebooks/NN_<stage>/NN_<feature>.ipynb` (stage folders `01_basic_load`, `02_pruning_effects`, `03_training_adaptor`, `04_post_training_encoder`; numbered in build order inside each). `notebooks/mvp_results.ipynb` only reads saved artifacts and shows the paper tables and figures.

## Branches
| Branch / ref | Purpose | Rule |
|---|---|---|
| `main` | Active AdaLoop-VLM work. Clean scaffold on top of the old history. | Commit small steps, `agent:` prefix. Ask before every push. |
| `cerebrus-v0` | All old CEREBRUS code and history (frozen). | Read-only reference. Do not commit. |
| `archive/historical-code-pre-retirement` | Old V0/V1/V2 source. | Read-only. |
| tag `cerebrus-v1-final` | Last CEREBRUS commit before the reset. | Never move. |
| `master` | Legacy remote branch. | Leave untouched. |

Never force-push or rewrite history without explicit approval. Do not merge `cerebrus-v0` into `main`.
To see old code: `git show cerebrus-v0:<path>`; do not restore old trees into `main`.

## Layout (tracked)
```
adaloop/ qafe/ utils/  packages, layered per docs/IMPLEMENTATION.md §4.2 (api → orchestration → core → schemas/utils)
tests/              optional pytest for pure CPU logic; notebooks are the main tests (see below)
configs/            YAML configs
notebooks/          one notebook per feature; they are the tests; no production logic
scripts/            thin CLI entry points
docs/               README.md (index + doc rules), STATUS, RESULTS, VISION, IMPLEMENTATION (master), DEC3_MVP,
                    FIGURES, decisions, OPERATIONS, session_state; phase folders 00_datasets/ .. 04_post_training_encoder/
                    (each README.md + DETAILS.md); reference/ (code map, API, old code, literature, proposal, model cards)
pyproject.toml, environment.yml
```

## Docs
- `docs/` has a fixed set of 25 files. The list, each file's purpose and its update mode are in `docs/README.md`.
- Put new information in the file that owns the topic. A new doc file needs a purpose no listed file covers, and its
  row in `docs/README.md` in the same commit. No dated handoff or prompt files: the handoff is `docs/session_state.md`.

## Local-only (git-ignored, never commit)
- `old_code/` — all old code in one place, read-only reference for porting:
  - `old_code/cerebrus-v0/` — git worktree of branch `cerebrus-v0` (CEREBRUS source, `edge_glass_modular/` etc.).
  - `old_code/archive-v0-v2/` — git worktree of `archive/historical-code-pre-retirement` (V0/V1/V2 source).
  - `old_code/third_party/TinyRecursiveModels/` — vendored upstream TRM repo (not ours, not in git).
  - Do not commit from these worktrees. Remove with `git worktree remove old_code/<name>`.
- `old_data/` — non-code leftovers (~25 GB): `legacy_data/` (v1/v2 datasets, checkpoints), `wandb/` (all wandb runs, by source), `logs/`, `plots/`, `v2_notebooks/`, `misc/`.
- `Papers/` — PDFs (~500 MB). Canonical set: `Papers/Complete Papers List/Shortlisted_Literature/` (P0–P3 tiers; `Paper_Classification.csv` maps each ID to its file).
- New wandb dirs, logs and run outputs go to `execution_results/` or `old_data/`, never the repo root.

## Code style (Vedaang's pattern; reference: `reference_and_learning_content/deep_learning/model_training/framework/`)
- **Prints, not logging.** Overrides the global observability rule (§6). No `logging` module and no entry/exit logs in new code. Library functions stay quiet. Where state helps understanding, one plain f-string print: counts, shapes, timings, a progress line every N items (`f"[{i}/{n}] R={R} | acc: {acc:.1f} | {dt:.2f}s"`). Errors: `raise ValueError/RuntimeError(f"...")` with a clear message, no log-then-raise.
- **Small pieces.** One file per concept (~10–150 lines). Plain functions for stateless steps. Classes only for real state (`nn.Module`, loaders, hooks). Dataclasses for data contracts (`schemas/`). No base classes, registries or factories; a dict preset is fine.
- **Returns:** a tuple for 2–3 values (`return logits, states`); a dataclass from `schemas/` only for a record that travels between stages.
- **Signatures:** modern type hints (`X | None`, `tuple[...]`), one-line docstring, a config dict or object passed as one argument.
- **Comments teach:** short why-comments, `### Step-N:- ...` inside longer functions, tensor-shape comments (`# (B, T, D)`). Paper/HF names for things (`n_layer`, `q_proj`), `B, T` for shapes.
- **Asserts** for shape/sanity checks with a message; `try/except` only around network or file IO.
- **Notebooks** guard expensive runs with a flag (`RUN_GRID = False`).
- **Kept from this repo (differs from model_training):** notebooks import only `adaloop.api` (no deep paths); config values live in `configs/*.yaml` (not in cells or code). One exception: the first notebook cell runs `from utils.gpus import select_gpu_group` before `adaloop.api` is imported, because importing transformers model classes initializes CUDA and the GPU choice must come first. Notebooks and small runs use `gpu_groups` (0–3 on Inara); big runs (Pareto sweep, grid, full baseline, S8 cache, S9 training, S10) may use `full_gpu_groups` (0–7), per `docs/decisions.md`.
- **Don't copy:** commented-out code, unused imports, empty files, hard-coded paths/URLs, mixed spacing.

## Code rules
- Port from old code only these: `qa_metrics`, bootstrap CI/stats utilities, trimmed config loading, LoRA/4-bit loading helpers. Do not port encoders, MRL, Perceiver, alignment, TRM, trainers.
- Every ported file keeps a provenance comment (`# Ported from cerebrus-v0:<path> @ <commit>`).
- `qa_metrics`: ROUGE-L is multiplied by 100.
- Gate 0 order: loop control test (logits R=1 vs R=3 differ) → readout-equivalence check (pass r == fresh run at R=r) → only then any grid run.
- Code does not run locally. All runs happen on the Inara GPU host (`conda env create -f environment.yml`). Run outputs go to `execution_results/` (ignored).
- Public functions: type hints and docstring. Config values live in `configs/`, not in code.
