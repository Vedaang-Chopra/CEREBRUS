# AdaLoop-VLM

Code for the CSE 8803 final project "AdaLoop-VLM: Joint Visual Compression and Recurrent Reasoning in a Looped
Vision-Language Model". We study a frozen looped VLM (`thinkingmachines/TML-d24-varloop-research`): a shared 12-layer
core runs R = 1–5 times. We measure how the visual-token budget k ("look less") and the loop count R ("think more")
trade accuracy for compute (vision FLOPs, total FLOPs, batch-1 latency), and we test training-free and trained
policies that choose k or R per question.

## Three entry points

| I want to … | Start here | Time |
|---|---|---|
| **1. Understand the research** | The paper: [`docs/report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/main.pdf`](docs/report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/main.pdf). Plain-language summary with diagrams: [`docs/PRESENTATION.md`](docs/PRESENTATION.md) §1–§7 | 15 min |
| **2. Reproduce the research** | CPU, from saved results: [`notebooks/paper_results.ipynb`](notebooks/paper_results.ipynb) (below). GPU reruns: section "Reproduce from the model". Notebook map: [`notebooks/README.md`](notebooks/README.md) | 5 min CPU |
| **3. Prepare the presentation** | [`docs/PRESENTATION.md`](docs/PRESENTATION.md) (slide plan, verified numbers) and the figures in [`docs/report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/figures/png/`](docs/report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/figures/png/) with captions in `figures/CAPTIONS.md` | — |

## Headline numbers

All on the same 928 dev items (Set B: 29 rule-graded datasets × 32 items), macro accuracy, 95% paired bootstrap CIs.

| Claim | Number | File |
|---|---|---|
| Baseline: full image, R = 3 | 62.3% at 479.1 vision / 4,241 total GFLOPs per item | `macro_setB_cells.csv` |
| Loops help: full image R3 − R1 | +8.3 points [5.8, 10.9] | `paired_differences.csv` |
| No gain after R3: R5 − R3 | −0.2 points [−1.7, 1.3] | `paired_differences.csv` |
| Preregistered rule (≤ 2 points loss, lower vision FLOPs) | **not met**: best cell lowres k = .75 R5 is −2.2 [−4.6, 0.0] at −28% vision FLOPs and +27% total FLOPs | `prereg_verdict.csv` |
| Resize beats post-encoder pruning at low budget | lowres − DivPrune at k = .25, R1: +5.7 points [3.1, 8.3] | `paired_differences.csv` |

Files are in `execution_results/tables/final_dec02/`. All results are exploratory (dev split; the test protocol was not
frozen). Full report of every experiment: `docs/RESULTS.md` (§0 is authoritative).

## Reproduce the headline numbers (CPU, no GPU)

The ZIP includes the saved per-item rows (`execution_results/paper_rows/paper_rows_dec02.parquet`, 88,970 rows: one
row per item × method × k × R × rerun, with prediction, correctness, visual-token count, FLOPs and latency), the
question/answer text of the 1,024 Set-B items (`item_text.parquet`, used only for qualitative examples), and the
saved tables of the other experiments (`execution_results/inara_pull/`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install "pandas>=2.2" pyarrow pyyaml numpy matplotlib jupyter pytest
export PYTHONPATH=$PWD
jupyter nbconvert --to notebook --execute notebooks/paper_results.ipynb --output paper_results.ipynb  # all steps, ~1 min
# or step by step:
python scripts/paper_tables.py                 # headline tables → execution_results/tables/final_dec02/
python scripts/qualitative_examples.py         # paper Table 4
python docs/report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/make_figures.py                     # all paper figures (PDF + PNG)
python -m pytest -q tests/adaloop/test_setb_tables.py
```

Expected: full image R1–R5 = `54.0 58.2 62.3 61.5 62.1`; every `pass_*` column of `prereg_verdict.csv` is `False`;
the notebook's asserts all print `✓`. To rebuild the PDF: `cd docs/report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models && latexmk -pdf main.tex`.

## Reproduce from the model (GPU)

Hardware used: Inara, 8× NVIDIA A40 (46 GB), driver 575.57.08 (one model copy in BF16 needs 2 A40s), and PACE-ICE
H200 GPUs for the `grid_main`/`grid_extra` grids (one copy per H200; Slurm scripts in `scripts/pace/`). The reported
experiments used about 113 GPU-hours; per-experiment times: `execution_results/tables/final_dec02/gpu_hours.csv`.

```bash
conda env create -f environment.yml && conda activate adaloop
bash scripts/setup_env.sh                       # builds causal-conv1d against the installed torch
export HF_HOME=/path/to/hf_cache                # model ~ 26.4B params; datasets from the HF Hub
python scripts/mvp.py splits                    # dev / ctrl_train / sealed test splits (configs/splits/)
python scripts/mvp.py extra-splits --grow       # 30 extra datasets
scripts/run_notebook.sh notebooks/00_dataset_prep/02_set_b.ipynb     # Set B (32 dev items per dataset)
```

| Saved source (`configs/paper_analysis.yaml`) | Command |
|---|---|
| `grid_main` (GQA, TextVQA k × R grid) | `python scripts/mvp.py grid` |
| `grid_extra` (other datasets, full image + DivPrune grid) | `python scripts/mvp.py extra-grid --datasets <names> --dev 32` (see `scripts/pace/c1_cauldron.sbatch`) |
| `set_compare` (8 compressors, R1) | `scripts/run_notebook.sh notebooks/02_pruning_effects/execution/06_set_compare.ipynb` |
| `exp_loop_depth`, `exp_noise`, `exp_compress_k075`, `evidence`, `qafe_d1`, `exp_latency` | `python scripts/run_queue.py configs/queue_overnight.yaml --group <0/1>` (one process per GPU pair; resumes from saved rows) |
| QAFE ablations, evidence v2 | `python scripts/run_queue.py configs/queue_qafe_ablations.yaml`, `configs/queue_evidence_v2.yaml` |
| Linear stop adaptors (CPU on saved grid) | `python scripts/stop_gate.py --steps 4` |
| Upfront router (CPU on saved grid) | `python scripts/router.py features && python scripts/router.py run` |
| Depth SFT (LoRA) | `python scripts/depth_sft.py train --variant {standard,uniform,progressive} --stage pilot_v2`, then `eval --model <variant>` (config `configs/depth_sft.yaml`) |
| Exit gate (LoRA + gate; negative result, paper §5.4) | `python scripts/halt_sft.py train --stage sanity --gpus 0,1` |

Then rebuild the per-item rows file and the tables:

```bash
python -c "import yaml; from adaloop.analysis.paper_rows import load_paper_rows; \
load_paper_rows(yaml.safe_load(open('configs/paper_analysis.yaml')), '.').astype({'pred': 'string'}) \
.to_parquet('execution_results/paper_rows/paper_rows_dec02.parquet', index=False)"
PYTHONPATH=. python scripts/paper_tables.py
```

## Versions, revisions, seeds

| Item | Value |
|---|---|
| Model | `thinkingmachines/TML-d24-varloop-research` @ `422ff4f8301c1e26ffbc3ec999a16f4bb450e78c`, BF16, 768 px long side |
| Software | Python 3.13, torch 2.14.1+cu126, transformers 5.24.0.dev0 (git `2f1bc5e321b9a736200a590d6e7743ccdeb60772`), peft 0.22.0 |
| Datasets | `lmms-lab-encoder/GQA` @ `a6e72d6e…`, `lmms-lab-encoder/textvqa` @ `9c0699cd…`, `HuggingFaceM4/the_cauldron` @ `847a98a7…`; others in `configs/mvp.yaml`, `configs/extra_datasets.yaml` |
| Splits | Item ids in `configs/splits/` (dev; `ctrl_train` for trained controllers; sealed GQA/TextVQA test untouched) |
| Decoding | Greedy; batch 8 for grids, batch 1 for latency |
| Seeds | Experiment seed 42; random token selection seeds per item (split seed + CRC32 of item id); bootstrap seed 0, 10,000 draws; trained adaptors and router: 3 seeds |

## Layout

```
adaloop/   main package: api.py (notebook entry) → orchestration/ → core/ (model, selectors, cost, eval) → analysis/
qafe/      question-aware foveated encoding (global thumbnail + local crop)
utils/     GPU selection, config loading
configs/   every path, size and hyperparameter (YAML)
scripts/   command-line entry points (above)
notebooks/ one notebook per feature; they run the features and show checks
tests/     CPU pytest for pure logic
docs/      RESULTS.md (all results), IMPLEMENTATION.md (design), decisions.md (dated decisions)
```

## Attribution

- Backbone weights: Thinking Machines Lab, `TML-d24-varloop-research` (Apache-2.0; the variable-loop research
  counterpart of Inkling 2 Mini, https://huggingface.co/thinkingmachines/TML-d24-varloop-research); not included.
  Architecture facts in the paper (block layout, gated message, 1:2:6:2:1 pass mix, post-training at R = 3) come from
  its model card and the Inkling 2 Mini technical article (local copies in `docs/reference/literature/model_cards/`).
- Code adapted from other repositories carries a provenance line (`Ported from <repo>:<path> @ <commit>`) at the top
  of the file. Third-party sources and their licenses:

  | Our file | Upstream | License |
  |---|---|---|
  | `adaloop/core/tokens/methods/divprune.py` | vbdi/divprune @ 799e2d9 | CC BY-NC 4.0 (non-commercial; course use) |
  | `adaloop/core/tokens/methods/visionzip.py` | dvlab-research/VisionZip @ 8f86b55 | Apache-2.0 |
  | `adaloop/core/tokens/methods/rediprune.py` | UA-CVML/ReDiPrune @ ba04aa4 | Apache-2.0 |
  | `adaloop/core/tokens/methods/cls_iqr.py` | FreedomIntelligence/TRIM @ f203223 | Apache-2.0 |
  | `adaloop/core/eval/{scorers,vqa_normalize}.py` (GQA/TextVQA scoring) | EvolvingLMMs-Lab/lmms-eval | see upstream |
  | `adaloop/core/eval/{summary,extract}.py`, `core/model/inference.py`, `orchestration/evaluate.py` | Jiaqi-Gao/adaloop-vlm @ e870bff (team member's earlier code) | — |

  Each selector was adapted to this host model's token layout (post-merger features, our budget rule), so results
  are host-model variants, not exact reproductions of the papers. CRISP-Lite, text-mean, uniform, random and lowres
  are our own code.
- Our own code is under the MIT License (`LICENSE`). Files ported from other projects keep their original licenses
  (table above); `divprune.py` is CC BY-NC 4.0, so that file is for non-commercial use only.
- AI tools (Claude, ChatGPT, Codex) were used to write code and documents: see `AI_DISCLOSURE.md` and the report
  appendix "AI tools used".
