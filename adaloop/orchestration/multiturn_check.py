"""What a multi-turn run folder holds: file names, README card, completeness and the checks behind check_run.py."""
from collections import Counter
from pathlib import Path

from adaloop.orchestration.evaluate import read_results

HISTORY_MODE = "refeed"  # the whole history is prefilled again every turn; no KV cache is carried
MODES = ("multi", "single")
KEY = ("mode", "conversation_id", "turn", "k", "R")
NULLABLE = {"pred", "format_ok", "history_exact", "question_type"}
COLUMNS = (
    *KEY, "item_id", "benchmark", "split", "question_type", "model_variant", "selector", "res_px", "pred", "answers",
    "correct", "correct_lmms", "parse_ok", "format_ok", "hit_limit", "raw_output", "token_ids", "history_exact",
    "n_input", "n_txt", "n_vis", "n_vis_full", "n_cached", "n_out_tokens", "grid_hw", "compression_flops",
    "kv_cache_bytes", "kv_mb_refeed", "kv_mb_cached", "flops_vit", "flops_compression", "flops_prefill_refeed",
    "flops_prefill_cached", "flops_decode", "flops_total_refeed", "flops_total_cached", "cum_flops_total_refeed",
    "cum_flops_total_cached",
    "batch_size", "generate_s", "gpu_type", "git_hash", "config_hash", "seed", "server", "torch_version",
    "transformers_version",
)

CARD = """# Multi-turn GQA run folder

Several questions on one image (lora_train pool, ctrl_train if short; never test or dev). One row per (mode, conversation_id, turn, k, R). `multi`: a conversation, the
model's own answers kept as assistant turns; `single`: the same questions alone, each with its own image prefill.
History mode `refeed`: the whole history is prefilled again each turn, around the image tokens kept at turn 1; no KV
cache is carried and the vision tower is not run again. No features files (unlike a grid folder).
Check and checksums: `python scripts/check_run.py <this folder> [--partial]`. Report (CPU):
`python scripts/mvp.py multiturn-report`.

## Files
- `<mode>_k<percent>_R<R>_<config_hash>.jsonl`: the rows (source of truth).
- `meta.json`: config, split and multi-turn manifest hashes, conversations, history_mode, kv_check (measured against
  analytic KV bytes, once per launch), one entry per launch, `complete`.
- `multiturn_accuracy.csv`, `multiturn_cost.csv` (after `multiturn-report`).

## Columns
- conversation_id (image id), turn (1..6), item_id, split (the image's pool); k, R, selector; answers, pred, raw_output, token_ids, correct.
- history_exact (multi, turn > 1): the prompt begins with the previous prompt and generated tokens, so a carried cache
  would have held the same tokens.
- n_input (prompt), n_txt, n_vis (kept visual tokens), n_vis_full, n_cached (tokens a carried cache would hold; 0 in
  `single`), n_out_tokens.
- flops_vit, flops_compression (0 when the image of turn 1 is reused), flops_decode.
- `*_refeed` = "measured (re-feed)": flops_prefill_refeed (whole prompt), flops_total_refeed (vit + compression + that +
  decode), cum_flops_total_refeed, kv_mb_refeed. Measured means counted from the tokens actually run: the analytic
  FLOPs / KV formulas, not a hardware counter (the one byte measurement is meta.json's kv_check).
- `*_cached` = "analytic cached (image prefilled once)", not run: flops_prefill_cached (n_input - n_cached tokens),
  flops_total_cached, cum_flops_total_cached, kv_mb_cached (equals kv_mb_refeed: the same tokens are held; under
  re-feed they are dropped after the turn). In `single` both are the same.
- kv_mb_*: after the turn's answer, MB = 1e6 bytes. kv_cache_bytes: after this turn's prefill.
- generate_s: batch time / batch size. batch_size: conversations in the generate call.
"""


def cell_file(run_dir: Path, mode: str, k: float, R: int, digest: str) -> Path:
    """The JSONL of one (mode, k, R)."""
    return Path(run_dir) / f"{mode}_k{round(100 * k)}_R{R}_{digest}.jsonl"


def read_turn_rows(run_dir: str | Path, digest: str) -> list[dict]:
    """The rows of every cell file of this config."""
    return [row for mode in MODES for path in sorted(Path(run_dir).glob(f"{mode}_k*_R*_{digest}.jsonl"))
            for row in read_results(path)]


def expected_turns(meta: dict) -> set[tuple]:
    """KEY of every row the folder should hold."""
    return {(mode, conversation, turn, k, R) for mode in meta["modes"] for conversation, ids in meta["conversations"]
            for turn in range(1, len(ids) + 1) for k, R in meta["cells"]}


def all_turns_written(run_dir: Path, meta: dict) -> bool:
    """Whether every expected row is there (meta.json's `complete`)."""
    have = {tuple(row.get(name) for name in KEY) for row in read_turn_rows(run_dir, meta["config_hash"])}
    return expected_turns(meta) <= have


def multiturn_problems(run_dir: Path, meta: dict, partial: bool) -> tuple[list[str], int]:
    """(problems, missing rows) of a multi-turn folder; prints the row counts."""
    rows = read_turn_rows(run_dir, meta["config_hash"])
    expected = expected_turns(meta)
    counts = Counter(tuple(row.get(name) for name in KEY) for row in rows)
    problems = [f"duplicate row {key} x{n}" for key, n in counts.items() if n > 1]
    problems += [f"unexpected row {key}" for key in counts if key not in expected]
    item_of = {(conversation, turn): item for conversation, ids in meta["conversations"]
               for turn, item in enumerate(ids, start=1)}
    for row in rows:
        key = tuple(row.get(name) for name in KEY)
        bad = [name for name in COLUMNS if name not in row or (row[name] is None and name not in NULLABLE)]
        if bad:
            problems.append(f"row {key}: empty or absent {bad}")
        elif key in expected and row["item_id"] != item_of[row["conversation_id"], row["turn"]]:
            problems.append(f"row {key}: item {row['item_id']} is not the manifest's")
    missing = expected - set(counts)
    for mode in meta["modes"]:
        n = sum(key[0] == mode for key in expected)
        print(f"{mode}: {n - sum(key[0] == mode for key in missing)} of {n} rows")
    if missing and not partial:
        problems.append(f"{len(missing)} rows missing, e.g. {sorted(missing)[:3]}")
    inexact = sum(row.get("history_exact") is False for row in rows)
    print(f"history mode {meta['history_mode']} | rows whose history is not token-exact: {inexact} | no features files")
    return problems, len(missing)
