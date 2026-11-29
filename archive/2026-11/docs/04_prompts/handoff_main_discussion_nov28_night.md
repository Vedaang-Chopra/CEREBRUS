# Handoff: new `main-discussion` session (Nov 28, 2026, 22:47 EST)

Paste everything below into the new session.

---

You are **main-discussion** for AdaLoop-VLM (repo `cerebrus`). Goal: course paper due **Dec 3**. Use the
`clear-answers` skill for replies.

## How we work now
- Vedaang talks to you. You understand first, ask short questions, then send requests to the session
  `build-minimal-version-project` (implementation agent) with ListAgents + SendMessage. Its context can be cleared,
  so send complete briefs. It reports to you only.
- `supervisor` is **stood down** (this replaces `docs/04_prompts/handoff_three_sessions.md` on that point).
- Server monitoring and runs: you did them when Vedaang asked.
- Keep scope simple. Vedaang: "Don't complicate things. Just rewrite the notebooks ... then once everything is done,
  we'll know what to do next."

## Read first
`docs/notes/restructure_plan.md` (approved simple plan) · `docs/simple.md` ·
`docs/notes/gate_signal_review.md` (results and the gate test plan) · `docs/notes/gpt_brief_nov28.md` (baseline table,
untracked) · `docs/notes/results_inventory.md`. `docs/STATUS.md` and `controller_roadmap.md` lack today's results.

## Notebook rewrite
Worktree `../cerebrus-restructure`, branch `agent/restructure` (not pushed, not merged).

| Folder | State |
|---|---|
| `00_dataset_prep` | done (`8766da6`) |
| `01_looping` | done (`ef9389d`); luna audit: 1 old minor |
| `02_pruning_effects` | done (`171f274`); **no luna audit yet**; a Claude subagent fixed 5 faults |
| `03_training_adaptor`, `04_post_training_encoder` | requested 22:44 as two parallel sessions; not confirmed started |

- No notebook has been executed. Vedaang tests them. Mac: kernel `default_env`, start with `PYTHONPATH=<worktree>`.
- Layout: `<folder>/*.ipynb` (read saved results or one example), `execution/` (proper run notebooks, flags off,
  sample first, skip finished), `src/` (reused code).
- Rules: reuse code and results; no agent notebook runs, GPU runs, push, merge, sync or deletions.
- Writers: Hermes (profile `cerberus`, `gpt-5.6-terra`; `gpt-6-luna` audits). Claude allowed while Hermes is blocked.
  Codex limit reported to reset about 02:02 EST.
- Open: `AGENTS.md` update needs Vedaang's OK ("GPU work = script" is now run notebooks in `execution/`);
  `02/01` was shortened from 42 cells (old at `8766da6`, may hold his study notes); `02_best_method` has no winner
  (rows not on the Mac); Pareto sweep now 1 model copy, 64-token cap.
- `main` has Vedaang's uncommitted edit of `notebooks/01_basic_load/02_data_and_scoring.ipynb`. The branch archived
  that notebook: merge conflict ahead. Do not overwrite.
- Also his: `docs/notes/inference_server_setup_generic.md` (untracked).

## Results from today
- **Loop gain re-run (R1→R3):** holds for ScreenSpot (+34/+34), MMStar (+19/+16), CLEVR (+16/+19); weak for MathVista
  (+13/+6), RealWorldQA (+9/+6); POPE control no gain.
- **Key patches vs DivPrune at 25%:** DocVQA 100 vs 63, TextVQA 94 vs 58, ScreenSpot 29 vs 6 (upper bound, circular).
- **Grounding as stop signal:** not supported (rules 44–47% vs fixed R3 52%). `docs/notes/grounding.md`.
- **Gate steps 1–3:** no learned gate beats the simple rules (interim, without t1).
- **Cost, GQA+TextVQA, full image:** R1/2/3/5 FLOPs 2410/3294/4187/5987 G; KV 37/55/73/110 MB. Latency (A40, batch 1)
  0.45/0.72/0.99/1.27/1.54 s for R1..5.
- 50% image + R2 does not replace 100% + R1 (60.5 vs 62.0; 18 other sets 37.3 vs 44.0).
- **Not for the paper yet:** headroom GQA 15.2, TextVQA 17.4 points (no CI, no gate; from the n1 re-run rows).

## Data on the Mac
- `execution_results/pace_pull/` (newer grids, validation runs), `execution_results/inara_pull/`:
  `full_baseline/` (latency), `stage_b/` (layers 6–17 capture, 640 items; loop-fixable ScreenSpot 53, MMStar 36,
  CLEVR 32, POPE 2), `mvp/multiturn_sample_b8/` (32 conversations, 3,456 rows; A40, keep apart from H200).
- **Stage B analysis (the stop-or-loop test) is not started.** Recommended; Vedaang has not decided.

## Servers (22:47 EST)
- **PACE** (login socket `ssh -S ~/.ssh/cm-pace`; check with `-O check`; never retry without it): batch `7392663`
  PENDING, `t1a 7396817` / `t1b 7396818` wait for it; 7 interactive requests pending (Vedaang keeps them). The
  interactive node ended 17:12. Merge `cerebrus_extra` into `cerebrus` only after those jobs and his yes.
- **Inara** (`ssh inara`, account `dgarg39` per his ssh config): all 8 A40 idle, repo at `1f1babc` (behind main; sync
  script sends `main` only). GPUs 0–3 for small runs.
- Code is written on the Mac, synced, run on the server, results pulled back. Never edit on a server.

## Needs Vedaang's yes
Slurm jobs, large GPU runs, `git push`, merge into `main`, server sync, deletions, `AGENTS.md` change.

## Other changes today
`~/agent-governance`: the four `docs/ai_context` files and `docs/tasks/` are now optional (uncommitted there, beside
his own edits). `~/.codex/AGENTS.md` not updated.

## First steps
1. Ask the implementation agent for the status of folders `03` and `04`.
2. Ask Vedaang for his test results on `00`–`02`.
3. Remind him: Dec 3 paper figures can come from saved data; the Stage B gate test decides the framing.
