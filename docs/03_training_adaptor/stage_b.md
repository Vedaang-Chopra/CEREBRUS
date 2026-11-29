# Stage B capture: A40 dataset for "can the state tell when another loop helps?"
> Status (Nov 29, 2026): current design note, rewritten Nov 29 | CPU-tested; no GPU capture result reported. See `README.md`.

Plan: `gate_signal_review.md` §6. Script `scripts/stage_b_capture.py`, settings `configs/stage_b.yaml`, logic
`adaloop/orchestration/stage_b.py`. Built and tested on CPU only. No GPU capture result is reported.

## What is captured

Tasks ScreenSpot, MMStar, CLEVR, POPE (control). Per task: up to 128 `ctrl_train` items chosen by the t1 code and
`configs/gate_train.yaml` (`single_image_items`), plus the first 32 `dev` items of the manifest. k = 1, batch 1,
R = 1..5. A test row, or an image in both splits, is refused.

One file per item, `execution_results/stage_b/<task>/items/<split>_<item_id>.pt` (read with `api.load_stage_b_item`).
Item level: `task`, `item_id`, `split`, `image_id`, `question`, `answers`, `grader`, `choices`, `n_input`, `n_vis`,
`grid_hw`, `gold_targets`, `gold_target_ids`, `gpu_type`, `git_hash`, `config_hash`, `settings_hash`, `server`.
`passes[p]`, p = 1..5:

| Key | Shape | Meaning |
|---|---|---|
| `pred`, `correct`, `raw_output`, `token_ids` | | answer and grade of the run at R = p |
| `features` | dict | `pass_features` (`h_last`, top-32 first-token log-probs and ids, `tail_mass`, `entropy`, `top1_prob`, `kl_prev`, `delta_norm`, `vis_attn_mass`) and the FLOP counts |
| `states` | (12, 2304) fp16 | last-prompt-token output of layers 6-17 |
| `head_out` | (24, 128) fp16 | layer 17, last token: input of `o_proj` split by head |
| `head_img_mass` | (24,) | per head, summed attention of the last prompt token on the image patches |
| `head_img_entropy` | (24,) | per head, `-sum q ln q` (nats) with `q = a / mass` over the image patches only; NaN if mass is 0 |
| `gold_first_logp` | float or None | log-prob of the gold answer's first token, from the logits that produced the answer (softcap applied) |
| `gold_logp` | list of (n,) | per gold target, log-prob of each target token, teacher forced; `<\|end_message\|>` last |
| `gold_nll` | float or None | `-sum(gold_logp)`, the smallest over the targets (includes the end token) |

`head_out` is taken before `o_proj`'s own sigmoid gate and output linear.

### Gold target strings

Target = `" " + gold` then `<|end_message|>`. The prompt ends in `ANSWER:` and every saved Phase 2 reply of these four
tasks starts with a space (160/160 rows per task). If a reply is exactly the gold string but its token ids differ from
the target's, the item fails, so a tokenization mistake cannot pass silently.

| Task | Grader | Target |
|---|---|---|
| MMStar | mc | the option letter (`answers[0]`) |
| CLEVR | exact | the gold word or number, as written |
| POPE | yesno | `yes` / `no` |
| ScreenSpot | point | **none** |

Several gold answers: each is scored; `gold_nll` is the smallest, `gold_first_logp` the largest. (These four tasks have
one each.)

**ScreenSpot has no target.** Its gold is a box (fractions x1, y1, x2, y2) and any point inside is correct. The prompt
asks for `(x, y)` in integers 0-1000, but the model sometimes writes fractions (`(0.299, 0.056)`). A box-centre string
would be an invented target whose NLL mostly measures format and distance from the centre. So `gold_first_logp`,
`gold_logp` and `gold_nll` are empty there. Open decision for the owner.

## Caveats

- **Batch 1 against batch 8.** Batch size changes outputs: about 6% of ScreenSpot grades flip (`grounding.md`,
  labels). The grid and t1 single-image rows are batch 8. Labels and features here come from this run only.
- **Pass p is a separate run at R = p**, as in the grid and t1. The layer-17 state of pass p was measured bit-identical
  to pass p of an R = 5 run on real weights (`decisions.md`, S3b). Layers 6-16 were compared on a tiny CPU model only;
  attention and answers were not compared on real weights.
- **Gold NLL is a second forward** at R = p, without a KV cache, over prompt + gold tokens. On the tiny model it equals
  the cached generation to 1e-4; on BF16 weights expect small differences between `gold_first_logp` and
  `gold_logp[0][0]`. Check them in the sample (command below).
- **Two logit scales.** `features` are exactly what `pass_features` saves in the grid and t1, and those come from the
  `lm_head` output **before** the model's softcap (`30 * tanh(x / 30)`): `record_first_logits` hooks `lm_head`. So
  `top_logp`, `entropy`, `top1_prob`, `tail_mass` and `kl_prev` are sharper than the model's real distribution (the
  ranking of tokens is the same). `gold_first_logp` and `gold_logp` apply the softcap. Do not compare a `gold_*` value
  with `features["top_logp"]`. The review's T5 from t1's top log-probs is on the unsoftcapped scale.
- **Numeric answers** start with a bare space token (`" 2"` is two tokens). For CLEVR counting items the first-token
  features (`top_logp`, `entropy`, `kl_prev`, `gold_first_logp`) describe the space, not the digit. t1's first-token
  log-prob has the same limit. Use `gold_logp` / `gold_nll`.
- Leakage: `gold_*` and `correct` are labels, never gate inputs.

## Commands (Inara, from the repo root)

Commit first, then from the Mac: `./scripts/sync_inara.sh`. On Inara:

```bash
cd /coc/scratch/vchopra/cerberus_v2
export HF_HOME=...   # the cache the learning_env server uses
export ADALOOP_SERVER=inara PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=/coc/scratch/vchopra/learning_env/learning_env/bin/python
nvidia-smi --query-gpu=index,name,memory.free --format=csv

# 1. sample: 2 ctrl_train + 2 dev items per task (16 items, about 6 MB) -> execution_results/stage_b_sample
$PY -u scripts/stage_b_capture.py --limit 2

# 2. full, two shells; each process claims one free pair of GPUs 0-3
$PY -u scripts/stage_b_capture.py --tasks screenspot,pope 2>&1 | tee -a execution_results/logs/stage_b_a.log
$PY -u scripts/stage_b_capture.py --tasks mmstar,clevr    2>&1 | tee -a execution_results/logs/stage_b_b.log
```

(`mkdir -p execution_results/logs` first.) A rerun of the same command resumes. A different `--limit`, item list,
config or GPU type in an existing folder is refused.

Check the sample before the full run:

```bash
$PY - <<'EOF'
from pathlib import Path
from adaloop import api
for path in sorted(Path("execution_results/stage_b_sample").glob("*/items/*.pt")):
    item = api.load_stage_b_item(path)
    p = item["passes"][3]
    forced = max(v[0].item() for v in p["gold_logp"]) if p["gold_logp"] else None
    print(item["task"], item["split"], item["answers"][:1], p["pred"], p["correct"], p["gold_first_logp"], forced,
          p["gold_nll"], round(p["head_img_mass"].mean().item(), 4), round(p["features"]["vis_attn_mass"], 4))
EOF
```

Expect: `gold_first_logp` close to `forced`; the two mass columns equal; NLL low where the answer is right.
Once t1 has landed, the `ctrl_train` ids in `stage_b/<task>/items.json` should equal `chosen` in
`mvp/gate_train_t1/<task>/items.json`.

## GPU placement on Inara

- `claim_gpu_group` (`utils/gpus.py`): takes a pair of `gpu_groups` ([0,1] or [2,3] from `mvp.yaml`) and holds a file
  lock in `execution_results/gpu_locks`, so two Stage B processes cannot take the same pair. Processes that do not use
  that lock folder (a notebook) are only seen through free memory.
- `min_free_gib: 38` (`mvp.yaml`): both GPUs of the pair need 38 GiB free at start. Checked once.
- `gpu_memory_fraction` is not set on Inara (only the PACE overlay sets it). Do not export `ADALOOP_SERVER=pace` there:
  it changes `gpu_groups` to `[[0]]`. The script prints both values at start.

## Disk and time

| | Value | Basis |
|---|---|---|
| per item | 0.35 MB | measured: `torch.save` of a record with the real shapes (hidden 2304, 24 heads x 128, 12 layers) filled with random values; tensors alone are 0.33 MB |
| full set | at most 640 items, 0.22 GB | computed |
| time per item | about 8-10 s | generation measured on A40, the rest **extrapolated** |
| two processes (2 x 320 items) | about 25-30 min of capture each | extrapolated |
| one process (640 items) | about 1.5-2 h | extrapolated |

Add model load and first-run data work to the wall time.

Basis. Measured on Inara A40, batch 1, 768 px, k = 1, 32 GQA / TextVQA items per cell
(`execution_results/inara_pull/full_baseline/grid_timing/grid_timing.csv`): latency at R = 1..5 = 0.45, 0.72, 0.99, 1.27,
1.54 s, so 5.0 s for the five generations; their prefill parts sum to 2.5 s. Extrapolated: the five teacher-forced
forwards cost about the prefill again (2.5 s); hooks and saving under 0.5 s; ScreenSpot writes 7-11 tokens instead of
about 2 (more decode, about 9-10 s) and has no NLL forwards. Those benchmarks' prompts (about 350-420 tokens) are close
to these tasks' (median 217-592 tokens in the Phase 2 rows). First run only: the ScreenSpot and POPE files download and
every image is hashed; if `execution_results/mvp/eval_image_hashes.json` is missing, all GQA and TextVQA images are
hashed too (10-15 min in the t1 job's estimate). The script prints seconds per item: read it off the sample.
