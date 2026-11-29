> Status (rewritten Nov 29, 2026): current | This is a dated dataset/grader inventory, not a live wiring plan. Set A/B are built; Set C awaits approval because its dev IDs risk leakage. See `docs/00_datasets/README.md` for current phase status.

# Task catalog and verifiers (inventory snapshot, Nov 27, 2026)

This table records the Nov 27 inventory. Its have/wired/to-wire labels and counts (**have 32, wired 4, to wire 14, dropped 1**) are historical snapshot values, not a statement of current implementation status. Current phase status is in `README.md`; Set A/B and Set C state is in `docs/STATUS.md`.
Graders are names of `grade()` in `adaloop/core/eval/extra_scorers.py` unless noted, as of commit `763f0bd`.
Do not treat candidate rows or the wiring order below as approved current work. Verify code and data before using this inventory to plan implementation.

**Overlap** = the eval-image hash check against GQA / TextVQA: applied / needed / n.a.
**Size** = files we take, from Hub file listings (MB = 10^6 bytes). **Licence** = Hub tag or card; "not stated" if neither
gives one. A repackaged repo's tag is not a check of the original dataset's terms.

## 1. Single-turn, single-image (have)

Every row: 1 turn; extra sets run with the grid cap, `max_new_tokens` 64.

| dataset | task type | mode | answer type | verifier | HF id, licence, size | overlap | status |
|---|---|---|---|---|---|---|---|
| GQA | plain QA, spatial | single | short word | `score_gqa` (`scorers.py`) | `lmms-lab-encoder/GQA`, MIT, testdev 68 MB | n.a. (eval set) | have |
| TextVQA | scene text | single | short text | `score_textvqa` (`scorers.py`) | `lmms-lab-encoder/textvqa`, not stated, validation 920 MB | n.a. (eval set) | have |
| visionthink | mixed VQA | single | open | judge | `Senqiao/VisionThink-Smart-Train`, Apache-2.0, 672 MB (1 shard) | applied | have |
| docvqa | documents | single | short text | anls | `lmms-lab-encoder/DocVQA`, Apache-2.0, 1,056 MB | applied | have |
| chartqa | charts | single | number / text | relaxed | `lmms-lab-encoder/ChartQA`, not stated, 73 MB | applied | have |
| mathvista | math | single | letter / number / free | mc, exact_num, judge (non-numeric free) | `AI4Math/MathVista`, CC-BY-SA-4.0, 142 MB | applied | have |
| mmstar | mixed reasoning | single | letter | mc | `Lin-Chen/MMStar`, not stated, 42 MB | applied | have |
| clevr | synthetic reasoning | single | word / number | exact | `kevinnejad/clevr_val` (community copy), not stated, 18 MB (1 shard) | applied | have |
| realworldqa | spatial, real world | single | letter / word | mc | `lmms-lab-encoder/RealWorldQA`, CC-BY-4.0, 678 MB | applied | have |
| mathvision | math | single | letter / number | mc, exact_num | `MathLLMs/MathVision`, MIT, 7 MB | applied | have |
| mmmu_pro | college reasoning | single | letter | mc | `MMMU/MMMU_Pro`, Apache-2.0, 336 MB (1 shard) | applied | have |
| pope | object hallucination | single | yes / no | yesno | `lmms-lab-encoder/POPE`, not stated, 85 MB (1 shard) | applied | have |
| ocrbench | OCR | single | text / formula | ocr, ocr_math | `echo840/OCRBench`, not stated, 68 MB | applied | have |
| screenspot | GUI pointing | single | point | point | `HongxinLi/ScreenSpot_v2`, not stated, 184 MB (1 shard) | applied | have |
| babyvision | visual puzzles | single | letter / blank | mc, judge (blank) | `UnipatAI/BabyVision`, MIT, 51 MB | applied | have |

## 2. Cauldron variety pack, single-turn (have, dev 32 items each)

All rows: `HuggingFaceM4/the_cauldron`, one shard of the named subset. Licence: the card says each sub-dataset keeps its
own (not listed per subset); only the prompts are CC-BY-4.0. Eval overlap **applied**; every manifest also has
`s8_check: pending` (post-training store not checked), so re-filter before any post-trained adapter uses them. One turn,
one image, cap 64. Graders are assigned in `adaloop/data/cauldron_rows.py`.

| subset | task type | answer type | verifier | size (MB) | status |
|---|---|---|---|---|---|
| raven | puzzles | letter | mc | 427 | have |
| geomverse | geometry | number | clean_num | 161 | have |
| intergps | geometry | letter | mc | 25 | have |
| tabmwp | table math | number | clean_num | 307 | have |
| iconqa | diagrams / icons | letter | mc | 327 | have |
| finqa | financial tables | number / yes-no | clean_num | 124 | have |
| tat_qa | financial tables + text | number / name | clean_num | 71 | have |
| hitab | tables | number / name | clean_num | 158 | have |
| robut_wtq | tables | number / name | clean_num | 415 | have |
| ai2d | science diagrams | letter | mc | 438 | have |
| tqa | textbook QA | letter | mc | 378 | have |
| scienceqa | science | letter | mc | 283 | have |
| figureqa | charts | yes / no | yesno | 403 | have |
| mapqa | maps | short name | exact | 395 | have |
| vsr | spatial relations | yes / no | yesno | 108 | have |
| aokvqa | knowledge VQA | letter | mc | 446 | have |
| screen2words | screen summary | free text | judge (no training until the judge passes) | 333 | have |
| clevr_math | math | number | clean_num | n/a | **dropped**: no image bytes (still listed in the yaml) |

## 3. Multi-turn and multi-image (wired)

| dataset | task type | mode | answer type | verifier | HF id, licence, size | overlap | status | turns per episode, max_new_tokens |
|---|---|---|---|---|---|---|---|---|
| Multi-turn GQA | plain QA over one image | multi-turn | short word | `score_gqa` | `lmms-lab-encoder/GQA`, MIT, same 68 MB | n.a. (lora_train / ctrl_train pools, image-disjoint from dev and test; not held out for a LoRA) | wired (`configs/multiturn.yaml`) | 6 turns, 64 per turn |
| MuirBench | multi-image understanding | multi-image | letter | mc | `MUIRBENCH/MUIRBENCH`, CC-BY-4.0, 25 MB (smallest shard) | applied (at load) | wired (`configs/multiimage.yaml`) | 1 turn, 2-4 images, 64 |
| nlvr2 | image-pair statements | multi-image | yes / no | yesno | `HuggingFaceM4/the_cauldron`, per sub-dataset, 602 MB | applied (at load; s8 pending) | wired (`configs/multiimage_cauldron.yaml`) | 1 turn, 2 images, 64 |
| multihiertt | multi-page tables | multi-image | number / name | clean_num | same repo, per sub-dataset, 452 MB | applied (at load; s8 pending) | wired | 1 turn, 3-4 images, 64 |

## 4. Candidates (to wire)

"Hub" = id, licence tag, file sizes, schema or sample rows read on the Hub. "Card" = stated by the card only. No
candidate repo showed a gate flag; download access was not tested. `max_new_tokens` values here are estimates.

### 4a. Data and grading

| dataset | task type | mode | answer type | verifier | status |
|---|---|---|---|---|---|
| V* Bench (zoom loop) | small-object search | single / agentic zoom | letter | mc | to wire (code in progress) |
| AndroidControl* | mobile GUI actions | agentic | action + coordinates | point for clicks (needs gold box); **action match missing** | to wire (code in progress) |
| OmniACT | desktop / web actions | agentic (per-screen steps) | PyAutoGUI script | **action match missing** (repo ships `eval.py`) | to wire |
| Multimodal-Mind2Web | web actions | agentic | element + CLICK / TYPE / SELECT | **element / action match missing** | to wire |
| CLEVR-Dialog | coreference, counting | multi-turn | word / number | exact | to wire |
| VisDial | image dialog | multi-turn | free short answer | exact (weak); **rank among 100 missing** | to wire |
| WebLINX | dialog web navigation | multi-turn + agentic | action string incl. `say(...)` | **action match missing**; `say` needs judge | to wire |
| GTA | tool use on images | agentic | tool calls + final answer | **tool-call match and whitelist / blacklist grader missing**; subjective: judge | to wire |
| m&m's | tool planning | agentic (plan) | tool plan | **plan match missing** | to wire (low) |
| AITZ | Android actions | agentic | action | **action match missing**; gold action fields not verified | to wire (later) |
| GUI-Odyssey | cross-app Android | agentic, long | action + coordinates | point; **action match missing** | to wire (too large) |
| MMDU | multi-image dialog | multi-turn, multi-image | long free text | judge | to wire (low) |
| MM-MT-Bench | open instructions | multi-turn | long free text | judge | to wire (low) |
| ConvBench | open reasoning | multi-turn | long free text | judge | to wire (low) |

### 4b. Source, cost, episode shape

| dataset | HF id, licence | size of what we need | overlap | turns or steps per episode, max_new_tokens | checked |
|---|---|---|---|---|---|
| V* Bench | `craigwu/vstar_bench`, not stated (no README) | about 380 MB, whole repo | needed | 1 question; zoom steps are our choice; 64 | Hub (letter labels in `test_questions.jsonl`) |
| AndroidControl* | `UI-MOPD/AndroidControl-Star`, Apache-2.0 | `steps.jsonl` 2.5 MB + PNGs, about 2 GB (extrapolated from 546 files = 278 MB); a subset of episodes is possible | needed | about 5.5 steps (4,260 steps / 781 trajectories, card); 64 | Hub files + sample rows; counts and boxes from card |
| OmniACT | `Writer/omniact`, MIT | `data.zip` 259 MB + `annotation.zip` 145 MB + JSON 8 MB | needed | 1 screen per item, script may hold several commands; 128 | Hub files; format from card (viewer fails) |
| Multimodal-Mind2Web | `osunlp/Multimodal-Mind2Web`, OpenRAIL | one `test_task` shard, 230-310 MB (all shards of that split about 1.3 GB) | needed | about 7.6 steps (1,339 actions / 177 tasks); 64 | Hub files; fields from card |
| CLEVR-Dialog | **no HF dataset found**; GitHub `satwikkottur/clevr-dialog` (code BSD-3, data licence not stated) | dialogs on Google Drive, size not stated; CLEVR val images are in `kevinnejad/clevr_val` (18 MB per shard) | needed | 10 rounds; 64 | GitHub page only |
| VisDial | `HuggingFaceM4/VisDial` (licence not stated; images inside) or `jxu124/visdial` (CC-BY-4.0; text + images zip) | validation 333 MB (2,064 dialogs) | **needed** (COCO images; pHash against GQA / TextVQA) | 10 rounds; 64 | Hub schema: **neither copy has the 100 candidate answers** |
| WebLINX | `McGill-NLP/WebLINX`, CC-BY-NC-SA-4.0; screenshots in `McGill-NLP/WebLINX-full` (no licence tag seen) | chat JSON 1-11 MB per split + per-demo folders (size not checked) | needed | turns per demo not checked; 128 | Hub files + schema |
| GTA | `Jize1/GTA`, Apache-2.0 | `dataset.json` 1.4 MB + images about 20 MB | needed | 229 queries; recorded ReAct chain, step count not checked; 256 | Hub files; `gt_answer` rules from card |
| m&m's | `zixianma/mnms`, MIT; card says not for training | JSON about 11 MB; media inputs live on GitHub | needed if images are used | 882 filtered executable plans; steps vary, not checked; 256 | Hub sample rows are text requests |
| AITZ | `leosltl/Android-in-the-Zoo-mirror` (unofficial mirror), "other" (upstream CoAT) | one zip, 2.65 GB | needed | about 7 steps (18,643 pairs / about 2,500 instructions, card); 64 | Hub file; contents from card |
| GUI-Odyssey | `hflqf88888/GUIOdyssey` (newer), CC-BY-4.0; `OpenGVLab/GUI-Odyssey` (older) | screenshots in 10.7 GB split-zip parts (older: 84 GB): **does not fit 10 GB** | needed | step count per episode not checked; 64 | Hub files; actions from card |
| MMDU | `laolao77/MMDU`, CC-BY-NC-4.0 | `benchmark.json` 4 MB + pics 149 MB | needed | 110 dialogs, 1,600+ questions (about 15 turns); 512+ | Hub files; counts from card |
| MM-MT-Bench | `mistralai/MM-MT-Bench`, not stated | 37 MB, 92 conversations | needed | turns not checked; 512+ | Hub schema |
| ConvBench | `liushuo12345/ConvBench` (not confirmed as the authors' copy), CC-BY-4.0 | `ConvBench.xlsx` 1.2 MB + images (about 44 MB as parquet) | needed | turns not checked; 512+ | Hub files; questions not inspected |

## 5. Live environments (out of scope before Dec 3)

SWE-bench Multimodal, OSWorld, VisualWebArena, AndroidWorld: graded by running an environment. Not looked up on the Hub.

## 6. Historical wiring proposal (Nov 27, not current marching orders)

Verifiable first, small downloads first; about 10 GB free scratch on the server, so delete raw files after each build.

1. No new grader, no new repo: run multi-turn GQA, then MuirBench (25 MB), multihiertt, nlvr2.
2. V* (380 MB, `mc` exists).
3. AndroidControl*: a few hundred episodes first (`point` for clicks, then the action-match grader).
4. With that action grader: OmniACT (0.4 GB), then one Mind2Web `test_task` shard (0.3 GB).
5. CLEVR-Dialog (`exact` exists): first check the Drive file size and that its image names match `clevr_val`.
6. VisDial validation (0.33 GB), only if exact match on human answers is acceptable after the 10-wrong spot check.
7. GTA (small, new graders), then WebLINX (a few demos).
8. Later or never before Dec 3: AITZ, GUI-Odyssey, MMDU / MM-MT-Bench / ConvBench (after the judge passes validation), m&m's.

This proposed order is retained as research context, not an approved current work plan. Current priorities and decisions are in `docs/STATUS.md`. Any new dataset still needs a spot-check (10 wrong answers next to gold) before its labels are used.
