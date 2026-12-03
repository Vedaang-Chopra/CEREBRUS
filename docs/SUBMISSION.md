# Dec 3 submission: the one checklist

Deadline Dec 3, 23:59 ET. Canvas → Assignments → Final Project Submission: **report PDF + code ZIP in one
submission, by one teammate**; re-upload both if resubmitting; check both files and the time show.
Updated Dec 2, 2026 (late evening EST).

**Submission-ready** = every box below ticked, the ZIP rebuilt from the final commit and its CPU path run from a fresh
unzip, and the PDF compiled with the official `neurips_2026.sty` showing a working video link on page 1.

## Deliverables

| # | Deliverable | Where | State |
|---|---|---|---|
| 1 | Report LaTeX + PDF (NeurIPS 2026 style, `preprint` option) | `docs/report/AdaLoop_VLM__…/main.tex`, `main.pdf` | Done except video link and author confirmation |
| 2 | Figures and tables from saved outputs | `…/make_figures.py` → `…/figures/` (PDF) and `figures/png/`; captions + sources `figures/CAPTIONS.md`; tables `execution_results/tables/final_dec02/` | Done |
| 3 | Notebook-driven repo | `notebooks/paper_results.ipynb` (CPU, all paper tables + figures), `notebooks/README.md` (research sequence + claim map) | Done |
| 4 | Reproducible results | `scripts/paper_tables.py`, `scripts/qualitative_examples.py`, rows in `execution_results/paper_rows/` | Done |
| 5 | Code ZIP | `scripts/make_submission_zip.sh` → `execution_results/submission/adaloop_vlm_code.zip` | Rebuild after the final commit |
| 6 | Presentation materials | `docs/PRESENTATION.md`, deck `docs/presentation/slides.pdf` + `slides_notes.pdf`, `figures/png/` | Done; video by teammates |
| 7 | Compliance audit | table below | Done (open items marked) |

## Checklist

Research and numbers
- [x] Headline grid rebuilt from per-item rows on 928 common items (RESULTS §0)
- [x] Paired bootstrap CIs; CI per cell; capability breakdown
- [x] Preregistration verdict: not met under all three readings (paper Table 2)
- [x] Corrections: vision FLOPs 458 → 479.1; noise scope; latency as medians; H200/A40 hosts
- [x] Seed stand-in: run-to-run spread table (greedy decoding); 3 seeds for heads and router
- [x] Qualitative examples (paper Table 4) and error analysis
- [x] GPU-hours per experiment (paper compute table; 113.4 GPU-h, about 49 estimated)
- [x] Exit gate reported as a first negative result with its caveats (paper §5.4, Appendix F; RESULTS §8f)
- [x] Independent claim-by-claim QA of the paper: ~130 numbers checked, no numeric mismatch with the CSVs; 8 wording or
      scope fixes applied (router transfer claim, depth-SFT text vs `val_history.jsonl`, ±6 → binomial SE, stopped
      runs disclosed, in-sample "best fixed" labelled, hypotheses marked, abstract trimmed, LoRA cited)
- [x] Backbone described from its model card and the Inkling 2 Mini technical article (block layout, gated message,
      1:2:6:2:1 pass mix, post-training at R = 3); architecture figure updated

Report (course rules)
- [x] Official NeurIPS 2026 style file (downloaded from neurips.cc, unmodified)
- [x] Main text 8–10 pages (ends on page 10; references and appendix after)
- [x] Abstract, intro with 3 bulleted contributions, related work by theme, method with equations, experiments
      (data, baselines, implementation details, main results with CIs, ablations, qualitative, error analysis),
      limitations, conclusion
- [x] Reproducibility: hyperparameters (appendix Table 9), compute (Table 10), seeds, software versions, model and
      dataset revisions, preprocessing
- [x] "AI tools used" appendix
- [ ] **Video link.** Removed from page 1 on Dec 3 at Vedaang's request; the abstract now ends with the GitHub link
      (`\codeurl` in `main.tex`). The course rule asks for the video link on page 1: decide where it goes before upload.
- [ ] **GitHub link** `https://github.com/Vedaang-Chopra/Edge-Glass` (the `origin` remote): push approved Dec 3 (Vedaang runs
      `git push origin main`; the hook needs a human);
      push (with approval) and check the page is public before submitting
- [ ] **Author list and order** confirmed against Canvas (currently: Vedaang Chopra, Jiaqi Gao, Shreyas Gupta)
- [x] AI disclosure: `AI_DISCLOSURE.md` (Claude, ChatGPT, Codex) and the paper appendix "AI tools used"
- [ ] Teammates read the AI-tools statement and confirm it matches what each of them used

Repository and ZIP
- [x] README with three entry points, exact CPU and GPU commands, versions, revisions, seeds, hardware, attribution
- [x] Third-party code listed with licenses (DivPrune CC BY-NC 4.0; VisionZip, ReDiPrune, TRIM Apache-2.0; lmms-eval)
- [x] CPU tests (`tests/adaloop/test_setb_tables.py`, 3 pass)
- [x] Notebook executed in a clean venv (all checks ✓)
- [x] LICENSE: MIT for our own code (`LICENSE`, Dec 3); ported files keep their licenses (README)
- [x] ZIP built from the last commit (716 files, 5.9 MB), unzipped in a fresh folder: `paper_tables.py` reproduces
      54.0/58.2/62.3/61.5/62.1 and all prereg checks False; qualitative script, figures, LaTeX build, notebook (9 ✓, 0
      errors) and 3 tests pass. **Rebuild once more after inserting the video link.**
- [ ] Optional: push to GitHub and add the link on page 1 (ask Vedaang)

Video (teammates)
- [ ] ≤ 10 min, every member appears and speaks, follows `docs/PRESENTATION.md` §8
- [ ] Uploaded (YouTube unlisted or MediaSpace), plays in a signed-out window

## Compliance audit against the course guidelines

| Requirement | Status | Evidence |
|---|---|---|
| Baseline we are honestly better or not better than, with its source | Met | Full image at R3 from the same model and items; paper Table 2 |
| Ablations that isolate why | Met | Compressors at matched k; QAFE one-factor ablations; standard-SFT control; router feature ablations |
| Code that reruns the headline number | Met (CPU from saved rows; GPU commands listed) | README, notebook |
| Multiple seeds / standard deviations | Partly: greedy decoding has no sampling seed; run-to-run spread reported; 3 seeds for trained heads/router; depth SFT one seed (stated) | paper Table 1, §4 |
| Total compute, GPU type, seeds, versions, preprocessing | Met | appendix D |
| Checkpoints | Not needed for the headline (frozen model, no training); depth-SFT LoRA checkpoints are on Inara only (not uploaded) | README |
| Video link on page 1, accessible | **Open** | — |
| AI tools section | Met (teammates to confirm) | appendix E |
| One ZIP + PDF in one Canvas submission | Open (at upload) | — |

## Known limits we state openly

Dev split only (no sealed test); 32 items per dataset; in-sample oracles; one backbone; mixed A40/H200 hosts; latency
from 2 items per dataset and no k = .75; small fine-tuning runs; exit gate: two short, untuned runs. The training job on Inara
(`scripts/halt_sft.py`, sanity stage) keeps running; the submission does not depend on it. Its results may be added
only after validation on items disjoint from training, with τ chosen on a separate set.
