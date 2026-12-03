# AdaLoop-VLM: look less or think more?

Code, data and paper for the CSE 8803 final project "AdaLoop-VLM: Joint Visual Compression and Recurrent Reasoning
in Vision-Language Models" (Vedaang Chopra, Jiaqi Gao, Shreyas Gupta).

A vision-language model pays twice for every question: once to **look** (encode the image) and once to **think**
(run the language model). We take one frozen looped model, `thinkingmachines/TML-d24-varloop-research`, whose
middle 12 layers can run R = 1–5 times, and turn two dials:

```
look dial  k : keep 25 / 50 / 75 / 100 % of the visual tokens (resize the image, or prune tokens with 7 methods)
think dial R : run the shared core 1 … 5 times
```

On 928 questions from 29 datasets we measure accuracy, FLOPs and real latency, and we test policies that pick k or R
per question.

| | Result |
|---|---|
| ✅ Think more | R1 → R3: **+8.3 points** [5.8, 10.9]. No gain after R3 (R5 − R3 = −0.2). |
| ✅ Look less | Resizing beats the best pruners by **+5.7 points** [3.1, 8.3] at 25% tokens, and is the only way to save encoder FLOPs. |
| ❌ Both together | Our preregistered goal (≤ 2 points loss with fewer vision FLOPs) is **not met**: the closest setting is −2.2 [−4.6, 0.0] and costs +27% total FLOPs. |
| ❌ Adapt per question | Oracles show room (+7.8 points), but every usable policy (stop rules, stop heads, router, learned exit gate, depth fine-tuning) ties a fixed setting at the same compute. |

- **Paper:** [`main.pdf`](docs/report/AdaLoop_VLM__Joint_Visual_Compression_and_Recurrent_Reasoning_in_Vision_Language_Models/main.pdf)
- **Slides:** [Claude Slides deck](https://claude.ai/artifact/NBLFyWjyvvxCiaCB8XVi7g); plain-language guide in [`docs/PRESENTATION.md`](docs/PRESENTATION.md)
- **All results in detail:** [`docs/RESULTS.md`](docs/RESULTS.md)

## Quick start: reproduce the paper on a laptop (CPU, about 5 minutes)

The repo ships the saved per-question results of every GPU run (`execution_results/`, about 24 MB). One notebook
rebuilds every table, figure and number in the paper from them. No GPU, no model download, no dataset download.

```bash
git clone https://github.com/Vedaang-Chopra/Edge-Glass.git
cd Edge-Glass
python -m venv .venv && source .venv/bin/activate        # Python 3.10 or newer
pip install -r requirements-cpu.txt
export PYTHONPATH=$PWD

jupyter lab notebooks/paper_results.ipynb                  # run it step by step
# or run it all in one go:
jupyter nbconvert --to notebook --execute notebooks/paper_results.ipynb --output paper_results.ipynb
```

The notebook checks itself: each step ends with `assert` lines and prints `✓ …`. If every step prints `✓`, you have
reproduced the paper.

| Step in `paper_results.ipynb` | Rebuilds | Paper |
|---|---|---|
| 2–4 | Accuracy and FLOPs for every method, k and R | Fig. 3–5, Table 3 |
| 5 | Paired differences with 95% bootstrap CIs | Fig. 1, the [CI] numbers in the text |
| 6 | Preregistered rule: met or not | Table 1 |
| 7–8 | Run-to-run noise; batch-1 latency | Table 7, Fig. 6c |
| 9–10 | Gains by capability; example answers | Fig. 10, Table 8 |
| 11 | All paper figures (`make_figures.py`) | every figure |
| 12 | Learned exit gate (`scripts/halt_gate_summary.py`) | §5.4, Table 9 |
| 13 | Map from each claim to its CSV | — |

Outputs go to `execution_results/tables/`. Expected headline: full image R1–R5 = `54.0 58.2 62.3 61.5 62.1`.

Other ways to check:

```bash
python scripts/paper_tables.py                 # headline tables only
python scripts/halt_gate_summary.py            # exit-gate tables only
python -m pytest -q tests/adaloop/test_setb_tables.py
cd docs/report/AdaLoop_VLM__*/ && latexmk -pdf main.tex   # rebuild the PDF (needs LaTeX)
```

## Explore the research notebooks

`notebooks/` follows the research in order: build the data → loops → compression → adaptive policies → question-aware
encoding. Each folder has main notebooks (read saved results, CPU) and an `execution/` folder (runs the model, GPU).
The map, with what each notebook shows and where its result is in `docs/RESULTS.md`, is in
[`notebooks/README.md`](notebooks/README.md).

Note: most main notebooks read the full outputs of the GPU host (paths in `configs/results.yaml`), which are too large
for git. `paper_results.ipynb` needs only what is shipped here.

## Reproduce from the model (GPU)

Hardware used: 8× NVIDIA A40 (46 GB; one BF16 model copy needs 2 A40s) and PACE-ICE H200s for the large grids
(Slurm scripts in `scripts/pace/`). The reported experiments used about 113 GPU-hours
(`execution_results/tables/final_dec02/gpu_hours.csv`).

**1. Environment and data**

```bash
conda env create -f environment.yml && conda activate adaloop
bash scripts/setup_env.sh                       # builds causal-conv1d against the installed torch
export HF_HOME=/path/to/hf_cache                # model is 26.4B parameters; datasets come from the HF Hub
python scripts/mvp.py splits                    # dev / ctrl_train / sealed test splits (configs/splits/)
python scripts/mvp.py extra-splits --grow       # 30 extra datasets
scripts/run_notebook.sh notebooks/00_dataset_prep/02_set_b.ipynb     # Set B: 32 dev questions per dataset
```

Before any grid, run the two checks in `notebooks/01_looping/01_load_model.ipynb`: logits differ between R = 1 and
R = 3, and reading pass r out of an R = 5 run equals a fresh run at R = r.

**2. Experiments** (each saves per-question rows to `execution_results/`; source names from `configs/paper_analysis.yaml`)

| Experiment | Command |
|---|---|
| `grid_main` (GQA, TextVQA k × R grid) | `python scripts/mvp.py grid` |
| `grid_extra` (other datasets, full image + DivPrune grid) | `python scripts/mvp.py extra-grid --datasets <names> --dev 32` (see `scripts/pace/c1_cauldron.sbatch`) |
| `set_compare` (8 compressors, R1) | `scripts/run_notebook.sh notebooks/02_pruning_effects/execution/06_set_compare.ipynb` |
| `exp_loop_depth`, `exp_noise`, `exp_compress_k075`, `evidence`, `qafe_d1`, `exp_latency` | `python scripts/run_queue.py configs/queue_overnight.yaml --group <0/1>` (one process per GPU pair; resumes from saved rows) |
| QAFE ablations, evidence v2 | `python scripts/run_queue.py configs/queue_qafe_ablations.yaml`, `configs/queue_evidence_v2.yaml` |
| Linear stop heads (CPU on saved grid) | `python scripts/stop_gate.py --steps 4` |
| Upfront router (CPU on saved grid) | `python scripts/router.py features && python scripts/router.py run` |
| Depth fine-tuning (LoRA) | `python scripts/depth_sft.py train --variant {standard,uniform,progressive} --stage pilot_v2`, then `eval --model <variant>` (`configs/depth_sft.yaml`) |
| Learned exit gate (LoRA + gate) | `python scripts/halt_sft.py train --stage sanity --gpus 0,1` (`configs/halt_sft.yaml`) |

**3. Rebuild the per-question rows and the tables**

```bash
python -c "import yaml; from adaloop.analysis.paper_rows import load_paper_rows; \
load_paper_rows(yaml.safe_load(open('configs/paper_analysis.yaml')), '.').astype({'pred': 'string'}) \
.to_parquet('execution_results/paper_rows/paper_rows_dec02.parquet', index=False)"
python scripts/paper_tables.py
```

Then run `notebooks/paper_results.ipynb` as in the quick start.

## Versions, revisions, seeds

| Item | Value |
|---|---|
| Model | `thinkingmachines/TML-d24-varloop-research` @ `422ff4f8301c1e26ffbc3ec999a16f4bb450e78c`, BF16, 768 px long side |
| Software | Python 3.13, torch 2.14.1+cu126, transformers 5.24.0.dev0 (git `2f1bc5e321b9a736200a590d6e7743ccdeb60772`), peft 0.22.0 |
| Datasets | `lmms-lab-encoder/GQA` @ `a6e72d6e…`, `lmms-lab-encoder/textvqa` @ `9c0699cd…`, `HuggingFaceM4/the_cauldron` @ `847a98a7…`; others in `configs/mvp.yaml`, `configs/extra_datasets.yaml` |
| Splits | Item ids in `configs/splits/` (dev; `ctrl_train` for trained controllers; sealed GQA/TextVQA test untouched) |
| Decoding | Greedy; batch 8 for grids, batch 1 for latency |
| Seeds | Experiment seed 42; random token selection seeds per item (split seed + CRC32 of item id); bootstrap seed 0, 10,000 draws; trained adaptors and router: 3 seeds |

All results are exploratory: they use the dev split, and the sealed test split was never run.

## Layout

```
adaloop/            main package: api.py (notebook entry) → orchestration/ → core/ (model, selectors, cost, eval) → analysis/
qafe/               question-aware foveated encoding (global thumbnail + local crop)
utils/              GPU selection, config loading
configs/            every path, size and hyperparameter (YAML)
scripts/            command-line entry points (above)
notebooks/          the research, one notebook per feature; paper_results.ipynb reproduces the paper
execution_results/  saved per-question results and tables needed by paper_results.ipynb (GPU outputs are not shipped)
tests/              CPU pytest for pure logic
docs/               report/ (paper), RESULTS.md (all results), PRESENTATION.md, IMPLEMENTATION.md (design), decisions.md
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
