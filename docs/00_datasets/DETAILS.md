# Phase 00: Datasets - technical details

Contents: task catalog and verifiers; evaluation protocol; grader spot-check and ChartQA cleaning evidence.

> Status: dated inventory reference; current phase status is in `README.md`.

## Task catalog and verifiers (inventory snapshot, Nov 27, 2026)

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
> Status: scoring protocol reference; judge labels remain excluded from headline grades pending validation.

## Evaluation: answer extraction and scoring

For the paper: "extraction (last ANSWER: line) + standard metric; GQA official exact match (LLaVA normalization);
TextVQA VQA accuracy (EvalAI); format failures scored 0 and reported separately."

- Extraction (`core/eval/extract.py`): thinking is dropped; the answer is the rest of the last line starting with
  `ANSWER:` (any case). No such line, or a line cut by the token limit: no answer, score 0. No LLM judge.
- GQA, `correct` (headline): `prediction.strip().rstrip('.').lower() == answer`, the gold answer as given.
- GQA, `correct_lmms`: the lmms-eval rule (ignores case and ASCII punctuation on both sides).
- TextVQA: VQA accuracy over the 10 human answers after the EvalAI normalization; `correct_lmms` equals `correct`.
- Rows keep `raw_output`, `pred`, `format_ok` (a marker line exists), `parse_ok` (an answer was read),
  `answer_len_ok` (answer of at most `answer_max_chars`; answers are never truncated).
- Thinking budget: `forced` rows had the answer message opened for them after `think_budget` tokens, so their
  `format_ok` is True by construction. Report the forced rate next to the format rate.

## Inference protocol and common practice (checked Nov 26, 2026)
- Ours: greedy (`do_sample=False`), BF16, batch 1, 2-GPU model split per copy, parallel copies for speed.
- lmms-eval GQA task: temperature 0, do_sample false, num_beams 1, max_new_tokens 16; README examples use `--batch_size 1`.
- LLaVA `model_vqa_loader.py`: DataLoader batch_size 1 (asserted), textvqa.sh temperature 0, num_beams 1, fp16.
- InternVL `eval/vqa/evaluate_vqa.py`: temperature 0, num_beams 1, batch 1 asserted ("Only batch size 1 is supported"), bf16.
- VLMEvalKit: one sample per call; greedy or near-greedy (Qwen2-VL wrapper: temp 0.01, top_k 1).
- Batch nondeterminism: Thinking Machines, "Defeating Nondeterminism in LLM Inference" (2025): kernels are run-to-run deterministic but not batch-invariant; batch-invariant kernels remove it (vLLM `VLLM_BATCH_INVARIANT=1`, at a throughput cost). Our measurement: 13/128 batched short answers differ from batch 1 (nb07, Nov 26).
- Paper statement: headline numbers are greedy, batch 1, BF16 (as LLaVA / InternVL / VLMEvalKit); batching changed 13/128 outputs (cite Thinking Machines for the cause); batch-1 latency is per-sample latency, not throughput; the 2-GPU split is a hardware caveat.
- Not verified: pruning papers' latency protocol (FastV, SparseVLM, DivPrune, CDPruner, VisionZip READMEs give no batch size); check their appendices before comparing latency numbers.

## Grader policy (Nov 27, 2026; retained decision record)
Source: `decisions.md` (Nov 27), `task_catalog.md`, `grader_spotcheck.md`.
- Rule verifiers per dataset (exact, VQA accuracy, relaxed, ANLS, mc letter, yes/no, OCR contains, point-in-box). No LLM judge for headline numbers.
- ChartQA: use `correct_clean` (cleans %, units, digit spaces); rows also keep `correct`.
- Judge-graded items (visionthink, BabyVision) stay out of training. The LLM judge failed validation (94.9% < 95%).
- Grids and probes run at batch 8, left-padded to the batch max. The noise re-run reshuffles batches (seeded) so it measures batch-shape noise.
- One model copy per GPU (two copies on one H200 ran at about 1/3 of single-copy throughput).
- Headline single-item protocol and batched grid protocol are distinct: headline measurements use batch 1; grids use batch 8 (decisions.md, Nov 26 and Nov 27). Do not compare batch-1 latency with batch-8 throughput as if they were the same measure.
> Status: evidence record; images were unavailable, so this sample did not validate gold labels.

## Grader spot-check and ChartQA cleaning evidence (2026-11-27)

Rows: `execution_results/mvp/extra_b8_padded/<set>/grid_partial.parquet` (32 dev items per set) and `multiimage_b1` (MuirBench).
Sample: wrong answers at k=1, R=3, the first 10 by item id (all if fewer), read by hand.

**Limit of this check:** the images were not available. "Wrong" means the answer differs in substance from the gold. Gold
labels were not checked against the image (only a few geometry / physics items could be solved from the text).

## ChartQA: standard vs format-cleaned

`correct` (grader `relaxed`) is unchanged. `correct_clean` (grader `relaxed_clean`) adds a cleaning step before the same
5% rule: unit and scale words, currency signs, `%`, comma or space thousands separators, brackets of a list gold.
Regenerate: `python scripts/mvp.py regrade --dir execution_results/mvp/extra_b8_padded/chartqa` -> `grid_regraded.parquet`.

Accuracy, 32 items, standard -> cleaned:

| R | k=0.25 | k=0.5 | k=1 |
|---|---|---|---|
| 1 | .125 -> .375 | .250 -> .688 | .313 -> .844 |
| 2 | .156 -> .406 | .250 -> .625 | .344 -> .844 |
| 3 | .156 -> .406 | .250 -> .625 | .313 -> .781 |
| 4 | .156 -> .438 | .250 -> .625 | .313 -> .781 |
| 5 | .188 -> .469 | .250 -> .656 | .313 -> .750 |

At k=1 the standard score is flat in R (.31 to .34); the cleaned one falls from .84 to .75 (32 items, not tested for noise).

Limits of `relaxed_clean`:
- Numbers are never rescaled. A scale word on one side only is ignored (the gold is in the chart's unit), so a wrong scale
  word cannot be seen: `16 166 billion VND` and `16 166 million VND` are both accepted for gold `16166` (item 1781).
- The 5% rule applies after cleaning: `100%` is accepted for gold `101`, `1,150 million` for `1115.7`.
- A list in another order stays wrong (`Cape Verde, United Kingdom`), as does `just the right amount` for
  `Just the right number`.

## Per set (k=1, R=3)

| Set (grader) | wrong / 32 | read | wrong | format | unclear | Labels |
|---|---|---|---|---|---|---|
| chartqa (relaxed) | 22 | 10 | 3 | 7 | 0 | `correct` not safe; use `correct_clean` |
| docvqa (anls) | 2 | 2 | 1 | 0 | 1 | safe |
| mmstar (mc) | 9 | 9 | 7 | 0 | 2 | safe, some gold noise |
| clevr (exact) | 6 | 6 | 6 | 0 | 0 | safe |
| mathvista (exact_num, mc) | 14 | 10 | 9 | 0 | 1 | safe |
| realworldqa (mc) | 11 | 10 | 9 | 0 | 1 | safe |
| visionthink (judge) | 4 | 4 | 3 | 0 | 1 | **not safe** |
| mathvision (mc, exact_num) | 23 | 10 | 9 | 0 | 1 | safe |
| mmmu_pro (mc) | 16 | 10 | 7 | 0 | 3 | safe except 2 items |
| pope (yesno) | 9 | 9 | 9 | 0 | 0 | safe |
| ocrbench (ocr, ocr_math) | 8 | 8 | 8 | 0 | 0 | safe, lenient |
| screenspot (point) | 15 | 10 | 10 | 0 | 0 | safe as strict hit / miss |
| babyvision (judge, mc) | 26 | 10 | 10 | 0 | 0 | **not safe** (judge rows) |
| muirbench (mc) | 6 | 6 | 6 | 0 | 0 | safe |

"Safe" = no grader or format defect found that would change labels often. It is a small sample, not a validation.

## Examples and notes

**chartqa.** Format: `61.2%` / `61.2` (1143), `0.5%` / `0.5` (1303), `3.6 billion` / `3.6` (1398), `16 166 million VND` /
`16166` (1781), `100%` / `101` (1235). Wrong: `118` / `109`, `47 151` / `233851`, `667 million U.S. dollars` / `1115.7`.
Over all 22 wrong at this cell, cleaning accepts 15.

**docvqa.** 50266 unclear: `U.S. POSTAGE 4c U.S. POSTAGE` contains two of the gold answers but repeats text. 56467 wrong:
`Shan Munro (613)992-8304` / `Dr. Ian Munro`.

**mmstar.** Unclear: 151 asks "mountainous or coastal" and the gold is a third option (`basin`); 938 "wearing a hat?" gold
"Can't be determined", pred "No". The others are a different option than the gold.

**clevr.** All counts, yes/no, size or colour differ from the gold (`5` / `6`). No format issue.

**mathvista.** Unclear: 240, age gap estimated from a photo (`10` / `1`). Wrong, checked from the text: 528 (gold 55 deg),
246 (`1.4` / `13`). Risk in 247: the gold `6.36` is in 10^3 s, which the question does not say; a correct `6355 s` would be
rejected (this prediction, `8.00 x 10^3 s`, is wrong anyway).

**realworldqa.** Unclear: 106, "pedestrians within 10 meters" (`1` / `0`). Others wrong, e.g. `Both` / `Right` (729).

**visionthink (judge-graded; the judge is unvalidated).** 1052 unclear: gold is the letter `A`, pred `husband`, and the
question and options are inside the image. Judge errors seen among accepted rows: 203 accepts `8/10` (option D) for gold `C`
(= `6/10`). 1401 accepts `guidebook` and `travel guide` for the genre `Travel` (debatable).

**mathvision.** 1211 unclear: the question refers to `<image2>`; it was not checked that the item's single image holds it.
183 checked by geometry: the gold (120 deg) is right.

**mmmu_pro.** Two items have letters as option texts, so letter and text collide: `test_Accounting_99`
(options `B`, `A`, ...; pred `B`) and `test_Materials_150` (options `b, d, a, c, e`; gold `A` = text `b`; pred `b`, read as
letter B). Exclude or hand-grade both. Agriculture_13 unclear (the gold itself is debatable).

**pope.** Every miss is a plain yes/no flip. Gold comes from object annotations and was not checked against the images.

**ocrbench.** Real misreads: `280` / `2800`, `BiPetrol...` / `BHPETROL...`, formula with `76N` for `7.6N`. 673 also hit the
answer cap (thinking text leaked into the raw output). The official containment rule is lenient on the accept side
(`mediumy` passes for `medium`, `Fear range` for `Fear`) and strict on LaTeX spelling.

**screenspot.** All misses are coordinates outside the box (no format miss). Near = within 5% of image width and height.

| item | pred | outside by (x, y) | class |
|---|---|---|---|
| 105 | (221, 889) | .000, .000 (0.02% in x) | near |
| 164 | (443, 93) | 0, .029 | near |
| 169 | (0.512, 0.681) | 0, .023 | near |
| 199 | 0.875, 0.588 | .055, .308 | far |
| 227 | (584, 102) | 0, .036 | near |
| 249 | (910, 831) | 0, .066 | far |
| 329 | (516, 313) | 0, .052 | far |
| 350 | (0.905, 0.356) | .135, .007 | far |
| 351 | (0.704, 0.331) | .006, .026 | near |
| 37 | (648, 31) | 0, .004 | near |

All 15 misses at this cell: 10 near, 5 far (far: 199, 249, 329, 350, 399). **Worth checking:** misses lie mostly *above*
the box (at R=3: 10 of 15 at k=1, 22 of 25 at k=0.5, 27 of 31 at k=0.25). This could be model behaviour under pruning or a
vertical offset in the coordinate frame (resize / padding); not investigated.

**babyvision (judge rows unvalidated).** The 10 read differ from the gold (counts, orderings, option letters). Judge error
among accepted rows: 5013_45 accepts both `3, 2` and `4, 2` for `Third Row Second Column`. Accuracy at this cell is 6/32,
so the set carries little signal at this size.

**muirbench.** All six are another option letter than the gold.

## Not done
No other grader was changed. Accepted answers were read only for the judge rows and ocrbench, so false accepts elsewhere
are not covered.

## Dev pool growth (Nov 30)

The configured 32-item Cauldron and 64-item extra-dataset pools were limits in `configs/extra_datasets.yaml`; they do not
show that the source data ends there. `grow_dev` sets a larger target for selected datasets. Growth keeps the existing
`ctrl_train` and `dev` IDs unchanged and in order, then appends eligible dev IDs. Set builders take the first N dev IDs,
so Set A and Set B remain prefixes and retain their existing membership.

The growth path excludes images already used by any split of that dataset, GQA/TextVQA evaluation-image hashes, and the
post-training store. It records the old manifest hash, eligible pool size, source files, and a shortfall when fewer rows
are available than requested. Extra source shards are appended after the original files so old IDs still resolve.
Cauldron manifests use `s8_check: pending` when the post-training store is missing; re-filter before post-training use.

`configs/sets.yaml` sets B128 to the first 128 dev IDs for the core dataset list. It writes
`execution_results/sets/B128.jsonl`. The CPU dataset notebook reports pool sizes, capabilities, prefixes, split
disjointness, and shortfalls. Build grown manifests with `python scripts/mvp.py extra-splits --grow`; select datasets with
`--datasets name1,name2`.

| Capability | Datasets |
|---|---|
| general | cauldron_aokvqa, mmstar, realworldqa, visionthink (judge; excluded from headline) |
| spatial | cauldron_vsr |
| math | mathvista, mathvision, cauldron_geomverse, cauldron_intergps, mmmu_pro |
| compositional_counting | gqa, clevr, cauldron_raven, cauldron_iconqa |
| ocr_scene_text | textvqa, ocrbench |
| docs_charts_tables | docvqa, chartqa, cauldron_figureqa, cauldron_tabmwp, cauldron_finqa, cauldron_tat_qa, cauldron_hitab, cauldron_robut_wtq, cauldron_mapqa, cauldron_ai2d, cauldron_tqa, cauldron_scienceqa |
| fine_grained | babyvision; V* (`agentic_vstar` source) |
| grounding | screenspot |
| multi_image | muirbench, cauldron_nlvr2, multihiertt |
| multi_turn | multiturn_gqa |
| agentic | androidcontrol, vstar |
| hallucination | pope |
| judge_only | cauldron_screen2words (excluded from headline) |
