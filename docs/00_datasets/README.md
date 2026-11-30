# Phase 00: Datasets
This phase asks whether the evaluation items, splits, and answer verifiers are ready for reliable comparisons.
Notebooks: `notebooks/00_dataset_prep/` · DEC3 stages: S1, S3; C supports S8–S10 · IMPLEMENTATION steps: 3.1–3.4

## 1. Why this phase
The project vision described in `docs/STATUS.md` depends on comparable answers across tasks, not only GQA and TextVQA. This phase builds fixed small and broad evaluation sets and assigns verifiers before looping and pruning results are interpreted. Set C is a separate training-data question and remains unapproved.

## 2. How it is built
| Step | Notebook | Code (`adaloop.api` names / module) | Config | Output (`execution_results/...`) |
|---|---|---|---|---|
| Build Set A: two dev items per dataset | `notebooks/00_dataset_prep/01_set_a.ipynb` | `setup_notebook`, `load_config`, `set_items`, `set_rows`, `save_set` | `configs/sets.yaml` | `execution_results/sets/A.jsonl` |
| Build Set B: up to 32 dev items per dataset; confirm A IDs are prefixes | `notebooks/00_dataset_prep/02_set_b.ipynb` | `set_ids`, `set_items`, `set_rows`, `read_set`, `save_set` | `configs/sets.yaml` | `execution_results/sets/B.jsonl` |
| Review proposed Set C counts; do not build pending approval | `notebooks/00_dataset_prep/03_set_c.ipynb` | `load_manifest` | `configs/sets.yaml` | No data written |
| Check rule verifiers and optional local judge | `notebooks/00_dataset_prep/04_verifiers.ipynb` | `check_set_verifiers`, `check_judge_verifiers` | `configs/sets.yaml` | Notebook output |
| Inventory datasets, graders, and saved-grid coverage | `notebooks/00_dataset_prep/05_datasets.ipynb` | `dataset_table` | `configs/mvp.yaml` | Notebook output |
| Grow configured dev pools; inspect capability catalogue and Set B128 | `notebooks/00_dataset_prep/05_datasets.ipynb` | `capability_table`, `build_extra_splits`, `set_items`, `save_set` | `configs/extra_datasets.yaml`, `configs/capabilities.yaml`, `configs/sets.yaml` | `execution_results/sets/B128.jsonl`; grown manifests under `configs/splits/` |

Set A and B are evaluation samples. Set C is a draft of 2,176 items derived from `dev` IDs; using it for training could leak evaluation items. Wait for Vedaang's decision. Rule verifiers are used for headline grades. Judge-graded VisionThink and BabyVision items are excluded from training because the judge failed validation. ChartQA uses `correct_clean` for training. See [DETAILS.md](DETAILS.md) for evaluation, task catalog, and grader spot-check.

## 3. Status (Nov 29, 2026)
| Item | State | Evidence |
|---|---|---|
| Set A | Done (verified) | Nov 29 handoff; `execution_results/sets/A.jsonl` |
| Set B | Done (verified) | Nov 29 handoff; 32 dev items per dataset; `execution_results/sets/B.jsonl` |
| Set C | Blocked (Vedaang approval) | Draft uses dev IDs; `docs/STATUS.md` §Next |
| Dataset verifiers and inventory | Done (verified) | `notebooks/README.md`; `docs/session_state.md` |
| Grader spot-check | Done (not verified) | `DETAILS.md`, grader spot-check section; small hand-read sample; images unavailable |
| Dev pool growth, capability catalogue, Set B128 | Built, smoke pending | `scripts/mvp.py extra-splits --grow`; `notebooks/00_dataset_prep/05_datasets.ipynb` |

## 4. Results
Set A and B are evaluation samples; Set C remains unapproved because its dev IDs risk leakage. The grader spot-check did not validate gold labels because images were unavailable. ChartQA cleaning materially changes scores, with known limitations.

See [dataset results and caveats](../RESULTS.md#datasets) and [DETAILS.md](DETAILS.md) for the inventory, scoring protocol, and spot-check evidence.

## 5. Missing and next
- Vedaang decides whether to redesign Set C from training IDs or use the existing GQA/TextVQA `lora_train` data.
- Re-filter Cauldron items before any post-trained adapter uses them; manifests mark `s8_check` pending.
- Keep judge-graded rows out of training until a judge passes hand-label validation.

## 6. Notes in this folder
| File | What it holds | Current or history |
|---|---|---|
| `DETAILS.md` | Dataset/task catalog, answer extraction, scoring, grader policy, and spot-check evidence | Merged reference |
