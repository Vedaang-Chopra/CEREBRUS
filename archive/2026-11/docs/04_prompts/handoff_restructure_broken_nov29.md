# Handoff: the notebook restructure is broken (Nov 29, 2026, ~02:10 EST)

Paste everything below into the new session.

---

You take over **main-discussion** for AdaLoop-VLM (repo `cerebrus`). Goal: course paper due **Dec 3**.
Vedaang's words: "We will move this to a better model. The restructure has broken."

Use the `clear-answers` skill. First understand, then ask short questions, then change code.

## First task
1. Read this file and the original requests below.
2. Compare what Vedaang asked for with what `agent/restructure` holds, folder by folder. Also check that each
   notebook can run with the data that exists.
3. Report the gaps to Vedaang. Ask what else is broken: he has not listed all faults.
4. Agree a fix plan before you edit.

## Vedaang's original requests (verbatim, Nov 28; these win over the shortened plan)

**15:07 EST**
> Every notebook we have does some work. There can be one aspect of that notebook, that would mean running it on
> multiple samples, and building a dataset for us, one aspect of it is just testing the experiment on one sample,
> some could be analyzing the results. I want to break the code and simplify the notebooks. The part of the
> notebook, which just takes the code and runs it on a dataset, can you move it to [each folder's `execution/`].
> It can be a simple abstraction like python file, or complete notebook. The major notebook should remain just
> keeping the main hypothesis and analysis of the results.

**19:02 EST**
> notebooks/00_dataset_prep -> I want to create some notebooks here
> 1. It will create a dataset of 1-2 samples from all our dataset combined which we are using here. This i will use
>    for a quick test of our technique
> 2. It will create a dataset of 32 samples each from all our dataset combined which we will use to test a small
>    hypothesis.
> 3. A final dataset collection from all dataset(numbers have to be figured out) but this will be a big batch, from
>    all datasets that will be used to train our encoders and adaptor. With different datasets we will have variety
>    of tasks.
> 4. I want notebook here we will focus on loading the first dataset (1-2) samples, there corresponding verifier and
>    see if the verifier works. notebooks/01_basic_load/02_data_and_scoring.ipynb [I am assuming this notebook,
>    does that]
>
> notebooks/01_basic_load -> Step-2. Rename this folder to looping. notebooks/01_basic_load/execution ; This folder
> will contain only work related to 2nd and 3rd datasets where 32 sample is being used for checking and training
> across all notebook folders. This subdirectory contains work related to basics like looping effects.
> 1. First notebook is a basic load we can keep it notebooks/01_basic_load/01_load_model.ipynb
> 2. We can see the prompting effects thinking on and off notebooks/01_basic_load/03_thinking_off.ipynb
> 3. Loading the first kind of data and seeing the effects of different datasets and their loop effects. [1-2 sample
>    data]; In the execution folder we move the notebook that captures the 32 samples per dataset effect.
> 4. An analysis notebook on the the huge batch dataset results, this will just load the results and we will check
>    the analysis
>
> We need to completely redesign all our notebooks keeping them simple and effective. Till the first 2 directories
> we focused on 100% vision and looping effects only.
> Also don't jump to sending instructions first understand then explain [...]

**19:10 EST**
> notebooks/02_pruning_effects -> This should contain only pruning related work
> 1. 1 notebook to see pruning effects on our multi dataset 1-2 sample to show how pruning affects
> 2. notebooks/02_pruning_effects/execution -> Testing hypothesis on 32 sample dataset capturing results
> 3. An analysis notebooks

**19:14 EST**
> This directory notebooks/02_pruning_effects/ ->
> 1. Is to understand the effects of pruning on decoder, First finding the best pruning; we will test pruning on
>    different tasks and see which pruning strategy wins
> 2. With best pruning strategy how looping effects that; maybe we can do top-2 strategies? Seperate notebooks
> 3. notebooks/03_training_adaptor -> Some notebooks here might have to be moved into this directory
> 4. Once we found the best strategy with the 32 sample set, we will run within the execution folder the complete
>    dataset and prepare dataset for adaptor
>
> notebooks/03_training_adaptor -> here the goal is to load the dataset and train the adaptor, first with stop or
> loop gate and then stop loop and look gate

**20:53 EST** (approval of the short plan)
> Yes keep a simple plan, rewrite all notebooks properly. The dataset check etc. have to be added, no gpu runs are
> needed. keep them simple.

The short plan is `docs/notes/restructure_plan.md`. It dropped parts of the requests above.

## Known faults (verified)
| Fault | Evidence |
|---|---|
| `00_dataset_prep` has 2 notebooks, not 4. None builds set A (1-2 per dataset), B (32) or C (training). | Only `01_datasets` (summary table) and `02_verifiers` (loads the first 2 saved set-B rows as set A) |
| `01_looping/03_loop_one_example` fails on Inara | `FileNotFoundError: no saved data at .../execution_results/mvp/loop_inspect` |
| `02_pruning_effects/02_best_method` fails on Inara | `FileNotFoundError: missing saved Pareto rows` (`execution_results/mvp/nb07/pareto_cli_n128_*.csv`) |
| `02_best_method` gives no winner | Needed rows not found by the earlier writer |
| `04` analysis notebooks stop at first load | `post_training_data/`, `mvp/nb09`, `teacher/`, `mvp/nb10`, `lora/` not on the Mac |
| `02_pruning_effects/01_...` was cut from 42 cells | Old version at `git show 8766da6:<path>`; may hold Vedaang's study notes |

- Data for the two Inara errors **is on the Mac**: `execution_results/mvp/loop_inspect`, `execution_results/mvp/nb07/`.
  Only `execution_results/pace_pull/` was copied to Inara. Copying the two folders is an unconfirmed fix.
- Not audited against the requests: `01`-`04`. Do not trust "done" in earlier reports.
- Static checks and `pytest` (201 passed, 5 excluded, `test_pool.py` old fixture error) did not catch these.
- Writers of `03`/`04` were Claude subagents; they ran notebook cells from scratch scripts although told not to.
- `gpt-6-luna` audit of `02`-`04` finished (reported by `build-minimal-version-project`): no confirmed bugs. It was
  a static read only. No notebook ran. It did not compare the folders with the requests above.
- Open code bug: `headroom_gate.py` reads `execution_results/mvp/grid_b8_padded` (no re-run rows); use `result_path`.

## State of the repos (Nov 29, 02:07 EST)
| Place | State |
|---|---|
| Mac `main` | `32e4f17`, equals GitHub. Old notebook layout. 4 commits not in the branch. |
| Mac worktree `../cerebrus-restructure` | `agent/restructure` `b49281f`, equals GitHub, clean |
| GitHub | Repo is **public** (`Vedaang-Chopra/CEREBRUS`, old name `Edge-Glass` redirects) |
| Inara `/coc/scratch/vchopra/cerberus_v2` | **Only folder (keep it so).** On `agent/restructure` `b49281f` |

- Inara has 6 notebooks with **Vedaang's run outputs (modified, uncommitted)**: `00/01_datasets`,
  `01/03`, `01/04`, `01/05`, `02/01`, `02/02`. Do not reset or overwrite them. Back them up before a pull that
  changes them. `notebooks/01-inkling/` is untracked; leave it.
- Do not run `scripts/sync_inara.sh` while Inara is on this branch (it sends `main`).
- Env: `/coc/scratch/vchopra/learning_env/learning_env/bin/python`, kernel `learning_env`, `adaloop` editable install.
- `main` vs branch: a merge can conflict on `01_basic_load/02_data_and_scoring.ipynb` and `restructure_plan.md`.
- PACE jobs: not checked since Nov 28 22:47. See `docs/04_prompts/handoff_main_discussion_nov28_night.md`.

## Rules
- Ask before: push, merge, server sync or copy, GPU or Slurm runs, deletions, `AGENTS.md` change.
- Vedaang runs the notebooks. Write code on the Mac only.
- `AGENTS.md` still says "GPU work = script"; the new layout uses run notebooks in `execution/`. Not approved yet.

## Paper context
Results are in `docs/notes/gate_signal_review.md` and `docs/notes/gpt_brief_nov28.md`. Early dev result: the learned
gate does not beat the simple rules (0 clear wins, 8 unclear, 9 clear losses at k=1). The Stage B signal test is not
started. With 4 days left, ask Vedaang if the restructure fix or the paper result comes first.
