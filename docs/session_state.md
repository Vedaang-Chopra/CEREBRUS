# Session state — Nov 29, 2026, ~08:30 EST

## Mandate
Prepare the training dataset and post-train the adaptor after Vedaang resolves the data and compressor decisions. Dec 3 course paper remains the priority. The latest handoff grants GPU work authority to the supervisor; this documentation batch did not run notebooks or GPU jobs.

## Work locations
- Mac checkout: `../cerebrus`, branch `main` at `6dbe797`. `.hermes_audit/` is untracked scratch.
- Inara: `/coc/scratch/vchopra/cerberus_v2`, branch `main` at `6dbe797`. It has 15 executed notebooks with outputs for Vedaang to inspect. Do not reset them.
- Inara has two `git stash` entries, `@{0}` and `@{1}`, containing older run outputs. Do not reset or drop them; copies also exist under `execution_results/notebook_runs/pre_pull_20261129/`.
- GitHub repository: `Vedaang-Chopra/CEREBRUS`.

## Nov 29 commits
Nov 29 afternoon: `agent/restructure` was merged into `main` at `6dbe797`; `main` was pushed. The local tag `backup/main-pre-restructure-merge-20261129` preserves the old main tip.
From the current branch log: `c9db017` phase guides/status banners; `06892f4` docs phase-folder move; `32e45bc` session handoff; `33609c6` set-B results and next decisions; `8bf3876` pruning methods; `098b3e2` best-method row handling; `70ae9b0` Set-B batch-size setting; `10528c6` dataset scoring; `6463282` session state; `b0360b9` set-compare sample handling; `20b3fb9` GPU-group/config path; `4f3b671` pruning restructure; `affa135` notebook runner. The latest handoff identifies `33609c6` as the Inara revision at that time; later commits in this list are local branch history.

## Verified work
- Notebooks 00 (5), 01 (6), and 02 (4 plus `execution/06_set_compare`) passed on Inara according to the handoff. Phase 03/04 notebooks were not audited or run.
- Set A has two items per dataset; Set B has 32 dev items per dataset across 32 datasets.
- Set-B method comparison stage 1: 14,336 rows; stage 2: 8,192 rows. Results and caveats are in `docs/RESULTS.md`.
- Set-B full-image loops improve mean accuracy from 51.2% at R=1 to 60.1% at R=3. Lowres leads the Set-B pruning-method comparison. These are small development samples without CIs.
- All 8 Inara A40 GPUs were reported free at 08:20 EST. PACE-ICE is secondary.

## Open issues
- Decide Set C's role; its 2,176 draft IDs are from dev and may leak evaluation data. Current S8/S9 path expects GQA/TextVQA `lora_train` data.
- Decide adaptor student compressor: current config uses DivPrune; Set B favors lowres.
- Then run the ordered teacher-cache sample/full cache, LoRA checks, one-step and 100-step smoke, and dev probe, subject to the required approvals.
- `headroom_gate.py` uses `mvp/grid_b8_padded` rather than `result_path`.
- Current-config thinking run remains missing; existing `nb04` evidence uses res512.
- `02_thinking` Step-3 cell is too long; `API_REFERENCE.md` used-by columns are stale; `test_pool.py` has 5 old-fixture errors.

The handoff says all 8 GPUs were free at 08:20, while earlier session notes record GPUs 0–1 in use at 04:00. These observations are at different times, not a contradiction. The current checkout's git log has commits after the handoff's Inara revision; do not assume Inara is synced to them without checking.
