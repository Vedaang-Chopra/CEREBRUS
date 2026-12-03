# AdaLoop-VLM — class report, editable LaTeX

**Working draft based on CEREBRUS main, 2749a2a / November 30, 2026.** This is the report source archive, NOT the separate reproducibility-code ZIP required by Canvas.

## Overleaf (recommended)

1. In Overleaf, choose New Project > Upload Project and upload `AdaLoop_VLM_LaTeX.zip`.
2. Download the official NeurIPS 2026 author kit from https://neurips.cc/Conferences/2026/CallForPapers (Paper template) or https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip . Extract `neurips_2026.sty` and upload it to the top level of the Overleaf project, beside `main.tex`. Alternatively create a project with the official template and upload `main.tex` and the `figures/` folder. Do not modify the official style. The source uses the preprint option to display authors without implying conference acceptance.
3. Set `main.tex` as main document and pdfLaTeX as compiler. Recompile. The supplied PDF is a locally compiled fallback layout preview, not verified against the official style. Its main text is nine pages; recheck that official compilation gives 8–10 main-text pages excluding references/appendix, particularly after integrating final results. Page breaks organize this draft; adjust those if necessary rather than changing the official margins or font sizes.
4. Replace `\vidlink` in `main.tex` with `\url{YOUR_VIDEO_URL}` and confirm the link is visible on page 1 and opens for course staff. Confirm course name, author names and author order against Canvas.
5. Incorporate Vedaang's final experiment only after receiving its results and verified method. Confirm the interpretation of the 2% accuracy margin, headline result and corresponding exact reproduction commands with the team.
6. Review all figures and numerical tables against the original exported CSVs, add benchmark citations/full bibliographic metadata as appropriate, and download the final PDF.

## Local compilation

With a LaTeX distribution installed and the official style file in this directory:

```
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The source can compile without the official style for layout preview only. It prints a warning and a visible preview label. For rebuilding the summary-based figures (not running model experiments), install `numpy` and `matplotlib`, then execute:

```
python make_figures.py
```

## Contents and provenance

- `main.tex`: complete editable report draft, figures, tables, bibliography and appendix.
- `figures/`: seven vector PDF plots recreated from numerical summaries in `docs/RESULTS.md`, sections 1–10. Architecture diagram is LaTeX-native.
- `make_figures.py`: figure recreation code using the documented summary values, not raw evaluation rows.
- Original source: the supplied CEREBRUS_Methodology.zip (`docs/RESULTS.md`, `docs/STATUS.md`, phase DETAILS and configs). The final post-training experiment and raw CSV files were not supplied. All reported November 30 results are exploratory dev-only, not confirmatory.

## Canvas submission

Submit the final report PDF and a separate ZIP of the actual CEREBRUS experiment code with a top-level README containing exact setup/reproduction commands and the headline number. This source ZIP is not a substitute for either of those final files.
