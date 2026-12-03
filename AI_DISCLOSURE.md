# AI disclosure

We (Vedaang Chopra, Jiaqi Gao, Shreyas Gupta) used AI assistants throughout this project, from November to December 2026.
This file says which tools we used, what they did, and how we checked their work.
The report says the same in its appendix "AI tools used".

## Tools

| Tool | Provider | Used as |
|---|---|---|
| Claude (Claude Code CLI, Claude Opus and Sonnet models; Claude Slides) | Anthropic | Coding agent, analysis, writing, figures, slide deck |
| ChatGPT | OpenAI | Questions, explanations, drafting and editing text |
| Codex | OpenAI | Coding assistant |

## What the tools did

- **Code.** Wrote and refactored code under our direction: experiment runners, token-compression methods, the loop
  controller and training scripts, analysis and table scripts, tests and notebooks. Ported third-party code keeps a
  provenance line (see `README.md`).
- **Debugging.** Helped find and fix bugs, and wrote correctness checks (for example the loop-control and
  readout-equivalence checks, and the exit-gate leakage and KV-depth checks).
- **Analysis.** Ran CPU analysis scripts on our saved results, computed paired bootstrap intervals, and drew figures
  with `make_figures.py` and `docs/presentation/make_slide_figures.py`.
- **Writing.** Drafted documentation, parts of the report, the slide deck and the speaker notes from our saved
  results; simplified wording and checked claims against the data.
- **Literature.** Helped find and summarise related papers; we chose what to cite.

## What the tools did not do

- They did not produce any result by themselves. Every number in the report is computed by a script in this
  repository from saved experiment outputs (`scripts/paper_tables.py`, `notebooks/paper_results.ipynb`,
  `scripts/halt_gate_summary.py`), and the code ZIP rebuilds them from a fresh unzip.
- They did not choose the research question, the preregistered success rule, or what to report. GPU runs were
  launched only with our approval.

## How we checked the work

- We reviewed, ran and tested the code. Feature checks run in notebooks on the GPU host; CPU logic has pytest tests.
- Numbers in the report were checked against the saved CSV and per-question files. When an AI-written claim did not
  match the data, we corrected the text (for example a "best pruner" claim and a wrong caption were fixed this way).
- Negative and unfinished results are reported as such; nothing was dropped because it did not work.

We are responsible for all content: code, results and text.
