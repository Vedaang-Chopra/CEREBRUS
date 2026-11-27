"""Multi-turn GQA run: per (k, R) cell, conversations (`multi`) and the same questions one at a time (`single`).

A batch is `grid_batch.size` consecutive conversations; turn t of all of them is one generate call, in both modes, so
turn 1 of `multi` and of `single` are the same call. `multi` compresses the image at turn 1 and re-feeds the history
with those kept tokens every later turn (core/model/conversation.py); `single` prepares and compresses per question.
One JSONL per (mode, k, R); a conversation's rows are written together, and one without all its turns is run again.
Needs `answer_prefill` (no thinking). No controller features.
"""
import json
import time
from collections.abc import Sequence
from pathlib import Path

import torch
import transformers

from adaloop.core.cost.flops import cost_params, kv_cache_bytes, kv_mb
from adaloop.core.cost.turns import turn_flops
from adaloop.core.model.budget import generate_answers
from adaloop.core.model.conversation import history_answer, prepare_conversation, with_kept_vision
from adaloop.core.model.inference import END_SAMPLING, token_id
from adaloop.core.model.kv_measure import measure_kv_bytes
from adaloop.core.model.loops import set_loops
from adaloop.data.splits import load_manifest
from adaloop.orchestration.compress import compress
from adaloop.orchestration.evaluate import read_results, result_row
from adaloop.orchestration.grid import cell_subset
from adaloop.orchestration.inputs import item_inputs, item_prompt
from adaloop.orchestration.multiturn_check import CARD, HISTORY_MODE, MODES, all_turns_written, cell_file
from adaloop.orchestration.run_meta import read_meta, record_launch
from adaloop.schemas.cost import CostParams
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import GenerationResult, LoadedVLM
from utils.hashing import config_hash, git_hash
from utils.images import resize_long_side
from utils.servers import server_name

# taken from `result_row`; the rest of a row is added by `_turn_row`
KEPT = ("item_id", "benchmark", "split", "question_type", "model_variant", "selector", "k", "R", "res_px", "pred",
        "answers", "correct", "correct_lmms", "parse_ok", "format_ok", "hit_limit", "raw_output", "n_vis",
        "n_vis_full", "grid_hw", "compression_flops", "n_input", "n_out_tokens", "batch_size", "generate_s")


def _check_config(cfg: dict) -> None:
    if cfg.get("answer_prefill") is None:
        raise ValueError("multi-turn re-feeds one answer message per turn: set answer_prefill (no thinking)")
    if cfg["compressor"] not in ("divprune", "random"):  # the image is compressed once, before later questions exist
        raise ValueError(f"multi-turn needs a compressor that ignores the question, got {cfg['compressor']!r}")


def _turn_inputs(vlm: LoadedVLM, item: Item, cfg: dict, k: float, history: list, first: tuple | None) -> tuple:
    """(model inputs, compression info) of one turn; `first` is turn 1's result, reused when there is a history."""
    if not history:
        return compress(vlm, item_inputs(vlm, item, cfg), item, k, cfg)
    packed, info = first
    full = prepare_conversation(vlm, history, item_prompt(item, cfg), resize_long_side(item.image, cfg["res_px"]),
                                cfg["answer_prefill"], cfg["prompts"]["system"], cfg["reasoning_effort"])
    return with_kept_vision(full, packed, vlm.model.config.image_token_id), info


def _history_exact(vlm: LoadedVLM, ids: torch.Tensor, previous: tuple) -> bool:
    """Whether the new prompt begins with the previous prompt, the generated tokens and the turn's end markers."""
    prompt, generated = previous
    end, end_sampling = token_id(vlm, "<|end_message|>"), token_id(vlm, END_SAMPLING)
    expected = prompt.tolist() + generated.tolist()
    if expected[-1] != end:  # the answer hit its limit: the template closes the message
        expected.append(end)
    expected.append(end_sampling)
    return ids.tolist()[: len(expected)] == expected


def _turn_row(item: Item, cfg: dict, R: int, gen: GenerationResult, info: dict, params: CostParams,
              earlier: list[dict], with_history: bool, batch_n: int) -> dict:
    """One result row; `earlier` are this conversation's rows of the earlier turns."""
    scored = result_row(item, cfg, R, gen, batch_size=batch_n, info=info)
    row = {name: scored[name] for name in KEPT}
    row["token_ids"] = gen.token_ids.tolist()
    n_cached = earlier[-1]["n_input"] + earlier[-1]["n_out_tokens"] - 1 if with_history and earlier else 0
    row.update(turn_flops(params, row, n_cached, new_image=not (with_history and earlier)))
    row["n_txt"] = row["n_input"] - row["n_vis"]
    row["n_cached"] = n_cached
    row["kv_cache_bytes"] = kv_cache_bytes(params, row["n_input"], R)  # after this turn's prefill
    # after its answer. A carried cache holds n_cached + the new tokens = the same re-fed ones, so the two are equal
    row["kv_mb_refeed"] = kv_mb(params, row)
    row["kv_mb_cached"] = kv_mb(params, {**row, "n_input": n_cached + (row["n_input"] - n_cached)})
    for name in ("flops_total_refeed", "flops_total_cached"):
        row[f"cum_{name}"] = row[name] + (earlier[-1][f"cum_{name}"] if earlier else 0)
    return row


def run_conversations(vlm: LoadedVLM, conversations: Sequence[Sequence[Item]], cfg: dict, k: float, R: int,
                      mode: str, params: CostParams) -> list[list[dict]]:
    """The rows of one batch of conversations in one cell, per conversation in turn order."""
    with_history = mode == "multi"
    n = len(conversations)
    histories: list[list] = [[] for _ in range(n)]
    firsts: list = [None] * n
    previous: list = [None] * n  # (prompt ids, generated ids) of the last turn
    rows: list[list[dict]] = [[] for _ in range(n)]
    for turn in range(len(conversations[0])):
        items = [conversation[turn] for conversation in conversations]
        prepared = [_turn_inputs(vlm, item, cfg, k, histories[i], firsts[i]) for i, item in enumerate(items)]
        set_loops(vlm, R)
        gens = generate_answers(vlm, [inputs for inputs, _ in prepared], cfg, batched=n > 1)
        for i, (item, gen, (inputs, info)) in enumerate(zip(items, gens, prepared)):
            row = _turn_row(item, cfg, R, gen, info, params, rows[i], with_history, n)
            ids = inputs["input_ids"][0]
            exact = _history_exact(vlm, ids, previous[i]) if with_history and turn else None
            row.update(mode=mode, conversation_id=item.image_id, turn=turn + 1, history_exact=exact)
            rows[i].append(row)
            if with_history:
                firsts[i] = firsts[i] or (inputs, info)
                histories[i].append((item_prompt(item, cfg), history_answer(gen.raw_text, cfg["answer_prefill"])))
                previous[i] = (ids, gen.token_ids)
    return rows


def _run_cell(vlm: LoadedVLM, conversations: Sequence[Sequence[Item]], cfg: dict, out_dir: Path, mode: str, k: float,
              R: int, params: CostParams, meta: dict) -> int:
    """Bring one (mode, k, R) file up to date; return the number of answers generated."""
    path = cell_file(out_dir, mode, k, R, meta["config_hash"])
    n_turns, size = len(conversations[0]), cfg["grid_batch"]["size"]
    old = read_results(path) if path.exists() else []
    turns: dict[str, set] = {}
    for row in old:
        turns.setdefault(row["conversation_id"], set()).add(row["turn"])
    done = {conversation for conversation, have in turns.items() if len(have) == n_turns}
    generated = 0
    with path.open("w") as handle:  # rewrite the finished conversations only
        handle.writelines(json.dumps(row) + "\n" for row in old if row["conversation_id"] in done)
        handle.flush()
        for start in range(0, len(conversations), size):  # batches from the whole list, so resume keeps them
            batch = conversations[start : start + size]
            if all(conversation[0].image_id in done for conversation in batch):
                continue
            began = time.perf_counter()
            results = run_conversations(vlm, batch, cfg, k, R, mode, params)
            generated += len(batch) * n_turns
            handle.writelines(json.dumps({**row, **meta}) + "\n" for rows in results
                              for row in rows if row["conversation_id"] not in done)
            handle.flush()
            accuracy = 100.0 * sum(row["correct"] for rows in results for row in rows) / (len(batch) * n_turns)
            print(f"{mode} k={k} R={R} | conversations {start + len(batch)}/{len(conversations)} | "
                  f"batch acc {accuracy:.1f} | {time.perf_counter() - began:.1f} s")
    return generated


def multiturn_kv_check(vlm: LoadedVLM, item: Item, cfg: dict) -> dict:
    """Measured against analytic KV bytes after one turn-1 prefill, at the largest k and R of the run."""
    k, R = max(cfg["multiturn"]["ks"]), max(cfg["multiturn"]["Rs"])
    inputs, _ = compress(vlm, item_inputs(vlm, item, cfg), item, k, cfg)
    n_input = inputs["input_ids"].shape[1]
    measured, conv = measure_kv_bytes(vlm, inputs, R)
    analytic = kv_cache_bytes(cost_params(vlm.model), n_input, R)
    print(f"KV cache at k={k} R={R}, {n_input} tokens: measured {measured / 1e6:.2f} MB, analytic "
          f"{analytic / 1e6:.2f} MB, convolution states {conv / 1e6:.2f} MB")
    return {"item_id": item.item_id, "k": k, "R": R, "n_input": n_input, "kv_bytes_measured": measured,
            "kv_bytes_analytic": analytic, "conv_state_bytes": conv}


def run_multiturn(vlm: LoadedVLM, conversations: Sequence[Sequence[Item]], cfg: dict, root: str | Path,
                  out_dir: str | Path, launch: dict) -> int:
    """Every mode x `multiturn.ks` x `multiturn.Rs` over `conversations`, resumable, recorded in meta.json.

    `cfg` is `grid_config` of configs/multiturn.yaml. Returns the number of answers generated by this call.
    """
    _check_config(cfg)
    settings = cfg["multiturn"]
    ks, Rs = settings["ks"], settings["Rs"]
    cell_subset(cfg, ks, Rs)  # the cells must be grid cells
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"gpu_type": torch.cuda.get_device_name(0), "git_hash": git_hash(), "config_hash": config_hash(cfg),
            "seed": cfg["splits"]["seed"], "server": server_name(), "torch_version": str(torch.__version__),
            "transformers_version": transformers.__version__}
    items = [item for conversation in conversations for item in conversation]
    # meta.json names every conversation any launch of this folder was meant to hold
    known = dict(read_meta(out_dir).get("conversations", [])) if (out_dir / "meta.json").is_file() else {}
    known.update({c[0].image_id: [item.item_id for item in c] for c in conversations})
    extra = {"kind": "multiturn", "history_mode": HISTORY_MODE, "modes": list(MODES),
             "multiturn": settings, "multiturn_manifest": load_manifest(Path(root) / settings["manifest"])["hash"],
             "conversations": [[image, ids] for image, ids in known.items()],
             "kv_check": multiturn_kv_check(vlm, items[0], cfg)}
    params = cost_params(vlm.model)
    with record_launch(out_dir, cfg, root, items, [], launch, ks=ks, Rs=Rs, card=CARD, extra=extra,
                       written=all_turns_written):
        return sum(_run_cell(vlm, conversations, cfg, out_dir, mode, k, R, params, meta)
                   for k in ks for R in Rs for mode in MODES)
