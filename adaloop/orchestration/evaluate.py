"""Evaluate items at a fixed loop count, resumable, one JSONL row per item.

Adapted from Jiaqi-Gao/adaloop-vlm:adaloop/eval/runner.py @ e870bff.
Rows use the field names of `grid.parquet` (docs/DEC3_MVP.md §5) so later stages can reuse them.
"""
import json
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from adaloop.core.cost.flops import cost_params, kv_cache_bytes
from adaloop.core.eval import extra_scorers
from adaloop.core.eval.extract import THINKING, answer_is_open, extract_answer, has_answer_format, prefill_answer_text
from adaloop.core.eval.scorers import score, score_lmms
from adaloop.core.eval.summary import summarize_rows
from adaloop.core.model.budget import generate_answers
from adaloop.core.model.loops import set_loops
from adaloop.orchestration.batching import item_chunks
from adaloop.orchestration.compress import compress
from adaloop.orchestration.inputs import item_inputs, item_prompt
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import GenerationResult, LoadedVLM
from utils.hashing import config_hash, git_hash


def read_answer(gen: GenerationResult, cfg: dict) -> str | None:
    """The graded answer of one generation under the config's prefill and answer format."""
    prefill = cfg.get("answer_prefill")
    return extract_answer(_full_reply(gen, prefill), gen.hit_limit, prefilled=answer_is_open(prefill),
                          answer_format=cfg.get("answer_format"))


def _full_reply(gen: GenerationResult, prefill: str | None) -> str:
    """The raw output, led by what the prefill already wrote of the reply and the model therefore does not repeat.

    That is the answer text after `<|content_text|>` (e.g. "ANSWER:"), or the thinking marker when the prefill
    opened the thinking (so it is never searched).
    """
    lead = THINKING if (prefill or "").endswith(THINKING) else prefill_answer_text(prefill)
    return lead + gen.raw_text


def result_row(item: Item, cfg: dict, R: int, gen: GenerationResult, batch_size: int, info: dict) -> dict:
    """Score one generation and lay it out as a result row (`info` from `compress`)."""
    pred = read_answer(gen, cfg)
    answer_format, max_chars = cfg.get("answer_format"), cfg.get("answer_max_chars")
    format_ok = None  # None: the config sets no format / no length limit
    if answer_format:
        prefill = cfg.get("answer_prefill")
        format_ok = has_answer_format(_full_reply(gen, prefill), answer_format, answer_is_open(prefill))
    grader = item.meta.get("grader")  # set on controller-training items (data/extra_train.py)
    graded = {}
    if grader is None:
        correct, correct_lmms = score(item.benchmark, pred, item.answers), score_lmms(item.benchmark, pred, item.answers)
    else:  # None for "judge": filled later
        choices = item.meta.get("choices")
        correct = correct_lmms = extra_scorers.grade(grader, pred, list(item.answers), choices)
        graded = {"question": item.question, "grader": grader, "choices": choices}
    return {
        **graded,
        "item_id": item.item_id,
        "benchmark": item.benchmark,
        "split": item.split,
        "question_type": item.question_type,
        "model_variant": "base",
        "k": info["k"],
        "R": R,
        "res_px": info["res_px"],  # smaller than the config's for `lowres`
        "selector": info["method"],
        "n_vis_full": info["n_vis_full"],  # visual tokens before compression; `n_vis` is what the model got
        # post-ViT methods run the vision tower before generate, so latency = vit_s + compression_s + generate_s
        "vit_s": info["vit_s"],  # None: the vision tower runs inside generate (none, lowres)
        "compression_s": info["compression_s"],
        "compression_flops": info["compression_flops"],
        "fallback": info["fallback"],
        "pred": pred,
        "answers": list(item.answers),
        "correct": correct,  # primary
        "correct_lmms": correct_lmms,
        "parse_ok": pred is not None,
        "format_ok": format_ok,
        "answer_len_ok": None if max_chars is None else pred is not None and len(pred) <= max_chars,
        "hit_limit": gen.hit_limit,
        "n_vis": gen.n_visual_tokens,
        "grid_hw": list(info["grid_hw"]),  # units the vision tower ran on (smaller for lowres)
        "n_input": gen.n_input_tokens,
        "n_out_tokens": len(gen.token_ids),  # all generated tokens of both phases: the decode cost
        "n_think_tokens": gen.n_think_tokens,
        "n_answer_tokens": gen.n_answer_tokens,
        "forced": gen.forced,
        "n_reprefill_tokens": gen.n_reprefill_tokens,  # prompt run again for a forced answer (extra cost)
        "ttft_s": gen.ttft_s,
        "generate_s": gen.generate_s,
        "peak_mem_gb": gen.peak_mem_gb,
        "batch_size": batch_size,  # > 1: generate_s is batch time / batch_size; ttft_s, peak_mem_gb are None
        "raw_output": gen.raw_text,
    }


def evaluate_item(vlm: LoadedVLM, item: Item, cfg: dict, R: int) -> dict:
    """Answer one item at loop count R under `cfg["compressor"]` and `cfg["k"]`; return its result row."""
    set_loops(vlm, R)
    inputs, info = compress(vlm, item_inputs(vlm, item, cfg), item, cfg.get("k", 1.0), cfg)
    gen = generate_answers(vlm, [inputs], cfg)[0]
    return result_row(item, cfg, R, gen, batch_size=1, info=info)


def _evaluate_batch(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, R: int) -> list[dict]:
    """Like `evaluate_item` for several items generated as one batch."""
    set_loops(vlm, R)
    prepared = [compress(vlm, item_inputs(vlm, item, cfg), item, cfg.get("k", 1.0), cfg) for item in items]
    gens = generate_answers(vlm, [inputs for inputs, _ in prepared], cfg, batched=True)
    return [result_row(item, cfg, R, gen, batch_size=len(items), info=info)
            for item, gen, (_, info) in zip(items, gens, prepared)]


def _run_chunk(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, R: int, batch_size: int) -> list[dict]:
    """Rows of one chunk on one model copy: the batch-1 reference path (also a chunk of one), or one batch."""
    if len(items) == 1:
        return [evaluate_item(vlm, items[0], cfg, R)]
    return _evaluate_batch(vlm, items, cfg, R)


def check_distinct_copies(vlms: Sequence[LoadedVLM]) -> None:
    """Threads need their own model (loop count is model state) and processor (tokenizers are not shareable)."""
    for name in ("model", "processor"):
        if len({id(getattr(v, name)) for v in vlms}) != len(vlms):
            raise ValueError(f"every copy needs its own {name}; pass the list from load_models")


def run_chunks(vlms: Sequence[LoadedVLM], items: Sequence[Item], cfg: dict, R: int,
               batch_size: int = 1) -> Iterator[tuple[int, list[dict]]]:
    """Yield (copy index, rows) per chunk of `item_chunks` (at most `batch_size` items each).

    Without `batch_grouping: equal_length` the chunks are consecutive items, so rows come in item order.

    One copy runs in the calling thread. Several copies take the chunks round-robin, one thread each, so
    the chunks (and so the batch padding) are the same as with one copy. An error in a chunk is raised when
    its turn comes: earlier chunks were already yielded, later ones are dropped.
    """
    chunks = item_chunks(vlms[0], items, cfg, batch_size)
    if len(vlms) == 1:
        for chunk in chunks:
            yield 0, _run_chunk(vlms[0], chunk, cfg, R, batch_size)
        return

    check_distinct_copies(vlms)
    pools = [ThreadPoolExecutor(max_workers=1) for _ in vlms]  # a copy is only ever used by its own thread
    try:
        waiting: deque = deque()  # (copy index, future), oldest chunk first
        for n, chunk in enumerate(chunks):
            j = n % len(vlms)
            waiting.append((j, pools[j].submit(_run_chunk, vlms[j], chunk, cfg, R, batch_size)))
            # at most 2 chunks per copy are in flight, which bounds the finished work a killed process loses
            if len(waiting) >= 2 * len(vlms):
                j, future = waiting.popleft()
                yield j, future.result()
        while waiting:
            j, future = waiting.popleft()
            yield j, future.result()
    finally:
        for pool in pools:  # queued chunks are cancelled; a running one is waited for
            pool.shutdown(wait=True, cancel_futures=True)


def _read_rows(path: Path) -> list[dict]:
    """Rows already written to a JSONL file (a half-written last line is dropped)."""
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"dropping unreadable line in {path}: {line[:80]}")
    return rows


def run_evaluation(
    vlm: LoadedVLM | None,
    items: Sequence[Item],
    cfg: dict,
    R: int,
    out_path: str | Path,
    resume: bool = True,
    batch_size: int = 1,
    vlms: Sequence[LoadedVLM] | None = None,
) -> dict:
    """Evaluate `items` at loop count R, appending rows to `out_path`; return the summary.

    With `resume`, items whose `item_id` is already in the file are skipped; rows from a different
    config hash are an error. The summary is also written next to the JSONL as `.summary.json`.
    `batch_size` 1 is the reference path; larger values batch the generation of the pending items, for
    accuracy runs only (no per-item time to first token or memory).
    Every row gets the analytic `kv_cache_bytes` (also rows already on disk; not part of the config hash).

    `vlms` (from `load_models`) splits the pending chunks over several copies, one thread each; `vlm` must
    then be None or vlms[0]. Outputs, hash and resume are the same as with one copy; rows record `copy` and
    `n_copies`, and with n_copies > 1 their times include contention between the copies. This thread writes
    the rows (the finished file is in item order). After an error, rows before the failed chunk are on disk; finished later chunks
    are dropped and rerun on resume (a killed process loses at most 2 chunks per copy).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if vlms and vlm is not None and vlm is not vlms[0]:
        raise ValueError("with vlms, pass vlm=None or vlms[0]")
    copies = list(vlms) if vlms else [vlm]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # the batch size actually used is hashed (padding can shift numerics); plain batch-1 configs keep their hash
    hashed = {**cfg, "batch_size": batch_size} if batch_size > 1 or "batch_size" in cfg else cfg
    run_meta = {"config_hash": config_hash(hashed), "git_hash": git_hash(), "seed": cfg["splits"]["seed"],
                "gpu_type": torch.cuda.get_device_name(0)}

    rows = _read_rows(out_path) if out_path.exists() else []
    if rows and not resume:
        raise FileExistsError(f"{out_path} exists; pass resume=True to continue it")
    stale = {r["config_hash"] for r in rows} - {run_meta["config_hash"]}
    if stale:
        raise ValueError(f"{out_path} has rows from other configs {stale}; use a new output path")
    done = {r["item_id"] for r in rows}
    params = cost_params(copies[0].model)
    rows = [{**r, "kv_cache_bytes": kv_cache_bytes(params, r["n_input"], r["R"])} for r in rows]

    with out_path.open("w") as handle:  # rewrite clean rows, then append new ones
        for row in rows:
            handle.write(json.dumps(row) + "\n")
        pending = [(n, item) for n, item in enumerate(items) if item.item_id not in done]
        order = {item.item_id: n for n, item in enumerate(items)}
        for copy, results in run_chunks(copies, [item for _, item in pending], cfg, R, batch_size):
            for result in results:
                row = {**result, "kv_cache_bytes": kv_cache_bytes(params, result["n_input"], R),
                       "copy": copy, "n_copies": len(copies), **run_meta}
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                rows.append(row)
                n = len(rows) - 1
                if n == 0 or (n + 1) % 10 == 0:
                    acc = 100.0 * sum(r["correct"] for r in rows) / len(rows)
                    print(f"[{n + 1}/{len(items)}] R={R} | acc: {acc:.1f}")

    if cfg.get("batch_grouping") == "equal_length" and batch_size > 1:  # grouped chunks finish out of item order
        rows.sort(key=lambda row: order.get(row["item_id"], -1))
        out_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    summary = {**summarize_rows(rows), "R": R, **run_meta}
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def read_results(path: str | Path) -> list[dict]:
    """Load the rows of a results JSONL file."""
    return _read_rows(Path(path))
