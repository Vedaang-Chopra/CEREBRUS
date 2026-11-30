"""Run deployable and oracle visual-evidence conditions, one JSONL per dataset."""
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import torch

from adaloop.core.cost.flops import cost_params, row_flops
from adaloop.core.inspect.boxes import box_coverage
from adaloop.core.inspect.grounding import region_scores
from adaloop.core.model.budget import generate_answers
from adaloop.core.model.loops import set_loops
from adaloop.core.tokens.evidence_select import evidence_recall, gold_box_select, resume_state
from adaloop.core.tokens.keypatch import keypatch_select, sink_patches
from adaloop.core.tokens.prune import prune_inputs
from adaloop.core.tokens.selectors import n_keep_for
from adaloop.orchestration.compress import compress, encode_vision
from adaloop.orchestration.evaluate import result_row
from adaloop.orchestration.inputs import item_inputs
from adaloop.orchestration.keypatch import attention_map
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.images import resize_long_side
from utils.hashing import config_hash


def _jsonl_rows(path: Path) -> list[dict]:
    """Read complete JSONL rows and trim an interrupted final append before resume."""
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        end = data.rfind(b"\n") + 1
        print(f"trimming incomplete final evidence row: {path}")
        path.write_bytes(data[:end])
        data = data[:end]
    return [json.loads(line) for line in data.decode("utf-8").splitlines()]


def _condition_config(cfg: dict, method: str, k: float) -> dict:
    """Return an isolated evaluation config for one selector."""
    return {**cfg, "compressor": method, "k": k}


def _add_cost(row: dict, params, flops_selector: int, oracle: bool) -> dict:
    """Attach analytic cost columns and condition metadata to one scored row."""
    parts = row_flops(params, row)
    selector_extra = max(0, flops_selector - int(parts.get("flops_compression", 0)))
    return {**row, **parts, "condition": row["selector"], "oracle": oracle,
            "flops_selector": flops_selector, "flops_total": parts["flops_total"] + selector_extra}


def _boxes(item: Item) -> list[tuple[float, float, float, float]]:
    """Normalize boxes in item metadata or recover ScreenSpot's box-valued answer."""
    meta = item.meta
    if meta.get("box") is not None:
        coords = tuple(map(float, meta["box"]))
        if len(coords) == 4:
            return [(coords[0], coords[1], coords[2], coords[3])]
    boxes = meta.get("boxes", [])
    if boxes and meta.get("size"):
        width, height = meta["size"]
        normalized = []
        for box in boxes:
            if len(box) != 4:
                raise ValueError(f"{item.benchmark} {item.item_id}: expected four box coordinates")
            x, y, box_w, box_h = map(float, box)
            normalized.append((x / width, y / height, (x + box_w) / width, (y + box_h) / height))
        return normalized
    if boxes:
        normalized = []
        for box in boxes:
            if len(box) != 4:
                raise ValueError(f"{item.benchmark} {item.item_id}: expected four box coordinates")
            x1, y1, x2, y2 = map(float, box)
            normalized.append((x1, y1, x2, y2))
        return normalized
    if item.benchmark == "screenspot" and len(item.answers) >= 4:
        try:
            x1, y1, x2, y2 = map(float, item.answers[:4])
            return [(x1, y1, x2, y2)]
        except ValueError:
            return []
    return []


def _kept_indices(vlm: LoadedVLM, packed, vision, info: dict) -> torch.Tensor:
    """Map the packed selector output back to the original patch order."""
    if "mm_encoder_outputs" not in packed:
        return torch.arange(int((packed["input_ids"] == vlm.model.config.image_token_id).sum()))
    selected = packed["mm_encoder_outputs"]["image"].pooler_output[0]
    matches = (selected[:, None, :] == vision.tokens[None, :, :]).all(dim=-1)
    if not torch.all(matches.sum(dim=1) == 1):
        raise RuntimeError(f"{info['method']} packed features do not map uniquely to source patches")
    return matches.to(torch.int64).argmax(dim=1).cpu()


def _row_for_condition(vlm: LoadedVLM, item: Item, cfg: dict, settings: dict, inputs, vision,
                       params, condition: str, attention: torch.Tensor, full_gen) -> dict:
    """Run and score a single named condition for one item."""
    R, k = settings["R"], settings["k"]
    if condition == "full":
        method, budget, oracle = "none", 1.0, False
    elif condition in ("gold_box", "keymap"):
        method, budget, oracle = "none", 1.0, True
    else:
        method, budget, oracle = condition, k, False
    run_cfg = _condition_config(cfg, method, budget)
    base_inputs, base_info = compress(vlm, inputs, item, budget, run_cfg, vision=vision)
    full_cfg = _condition_config(cfg, "none", 1.0)
    _, full_info = compress(vlm, inputs, item, 1.0, full_cfg, vision=vision)
    kept = None
    selector_flops = int(base_info.get("compression_flops", 0))
    if condition == "keymap":
        scores = attention.float()
        n_keep = n_keep_for(len(scores), k)
        # Sinks = patches that are high under unrelated questions (as in keypatch_item), not this map's own top.
        probes, probe_flops = [], 0
        for question in settings["sink_questions"]:
            other = replace(item, question=question)
            packed, probe_info = compress(vlm, item_inputs(vlm, other, cfg), other, 1.0, full_cfg, vision=vision)
            probe_map, probe_gen = attention_map(vlm, packed, cfg, settings["layer"], R)
            probes.append(probe_map.float())
            probe_row = row_flops(params, result_row(other, cfg, R, probe_gen, 1, probe_info))
            probe_flops += int(probe_row["flops_total"] - probe_row["flops_vit"])
        sinks = sink_patches(probes, settings["sink_top_frac"])
        if int((~sinks).sum()) < n_keep:
            sinks = torch.zeros_like(sinks)
        kept = keypatch_select(scores, sinks, n_keep)
        selector_flops += probe_flops
        base_inputs = prune_inputs(vlm, inputs, vision.outputs, kept.to(vision.tokens.device))
        base_info = {**full_info, "method": condition, "k": k, "n_vis": n_keep}
        gen = generate_answers(vlm, [base_inputs], cfg)[0]
        row = result_row(item, cfg, R, gen, 1, base_info)
        selector_row = result_row(item, cfg, R, full_gen, 1, full_info)
        selector_flops += int(row_flops(params, selector_row)["flops_total"] - row_flops(params, selector_row)["flops_vit"])
    elif condition == "gold_box":
        boxes = _boxes(item)
        if not boxes:
            return {"item_id": item.item_id, "benchmark": item.benchmark, "split": item.split,
                    "condition": condition, "oracle": True, "gold_box": "unavailable"}
        width, height = resize_long_side(item.image, cfg["res_px"]).size
        resized = inputs["image_grid_thw"][0, 1:].tolist()
        gh, gw = map(int, resized)
        unit = int(vlm.model.config.vision_config.patch_size * vlm.model.config.vision_config.spatial_merge_size)
        kept = gold_box_select((gh, gw), boxes, n_keep_for(gh * gw, k), (width, height), unit,
                               seed=settings.get("seed", 0))
        base_inputs = prune_inputs(vlm, inputs, vision.outputs, kept.to(vision.tokens.device))
        base_info = {**base_info, "method": condition, "k": k, "n_vis": len(kept), "compression_flops": 0}
        selector_flops = max(1, gh * gw * len(boxes))
        row = result_row(item, cfg, R, generate_answers(vlm, [base_inputs], cfg)[0], 1, base_info)
    elif condition == "full":
        row = result_row(item, cfg, R, full_gen, 1, base_info)
    else:
        row = result_row(item, cfg, R, generate_answers(vlm, [base_inputs], cfg)[0], 1, base_info)
    if condition not in ("keymap", "gold_box"):
        kept = _kept_indices(vlm, base_inputs, vision, base_info)
    if kept is None:
        raise RuntimeError(f"{condition}: selector did not return retained indices")
    boxes = _boxes(item)
    recall = float("nan")
    air = lift = float("nan")
    pointing = float("nan")
    if boxes and kept is not None and len(base_info.get("grid_hw", [])) == 2:
        grid_h, grid_w = map(int, base_info["grid_hw"])
        unit = int(vlm.model.config.vision_config.patch_size * vlm.model.config.vision_config.spatial_merge_size)
        coverage = box_coverage(boxes, resize_long_side(item.image, base_info["res_px"]).size, unit).flatten()
        if len(coverage) == grid_h * grid_w:
            recall = evidence_recall(coverage, kept)
        full_coverage = box_coverage(boxes, resize_long_side(item.image, cfg["res_px"]).size, unit).flatten()
        if len(full_coverage) == len(attention):
            air, lift = region_scores(attention.cpu(), full_coverage > 0)
            pointing = float(full_coverage[int(attention.argmax())] > 0)
    selector_flops = max(1, selector_flops)
    enriched = _add_cost(row, params, selector_flops, oracle)
    return {**enriched, "condition": condition, "oracle": oracle, "evidence_recall": recall,
            "attention_mass_in_box": air, "attention_lift": lift, "attention_pointing": pointing,
            "full_correct": None, "n_vis": row.get("n_vis", base_info.get("n_vis")),
            "kept_indices": kept.tolist(), "attention": attention.cpu().tolist() if condition == "full" else None,
            "boxes": boxes,
            "grid_hw": list(base_info["grid_hw"]),
            "attention_grid_hw": inputs["image_grid_thw"][0, 1:].tolist()}


@torch.no_grad()
def run_evidence(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, settings: dict,
                 out_dir: str | Path) -> list[str]:
    """Run all configured evidence conditions, resuming completed item-condition rows."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = cost_params(vlm.model)
    failed = []
    conditions = ["full", *[condition for condition in settings["conditions"] if condition != "full"]]
    run_tag = config_hash({"cfg": config_hash(cfg), "evidence": settings})
    for dataset in dict.fromkeys(item.benchmark for item in items):
        path = out_dir / f"{dataset}.jsonl"
        saved = _jsonl_rows(path) if path.exists() else []
        stale = {row.get("run_tag") for row in saved} - {run_tag}
        if stale:
            raise ValueError(f"{path} has rows from other evidence configs {stale}; use a new output path")
        done, saved_full = resume_state(saved)
        failed_path = out_dir / f"{dataset}.failed.jsonl"
        with path.open("a") as handle:
            for item in (x for x in items if x.benchmark == dataset):
                active_condition = "item_setup"
                try:
                    set_loops(vlm, settings["R"])
                    inputs = item_inputs(vlm, item, cfg)
                    vision = encode_vision(vlm, inputs)
                    full_indices = torch.arange(len(vision.tokens), device=vision.tokens.device)
                    full_inputs = prune_inputs(vlm, inputs, vision.outputs, full_indices)
                    attention, full_gen = attention_map(vlm, full_inputs, cfg, settings["layer"], settings["R"])
                    item_rows = {}
                    for condition in conditions:
                        active_condition = condition
                        if condition == "gold_box" and item.benchmark in ("gqa", "docvqa"):
                            continue
                        if (str(item.item_id), condition) in done:
                            continue
                        row = _row_for_condition(vlm, item, cfg, settings, inputs, vision, params, condition,
                                                 attention, full_gen)
                        row.update({"item_id": item.item_id, "dataset": dataset, "split": item.split,
                                    "method": condition, "k": 1.0 if condition == "full" else settings["k"],
                                    "R": settings["R"], "run_tag": run_tag})
                        image_dir = out_dir / "images"
                        image_dir.mkdir(exist_ok=True)
                        image_name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{dataset}_{item.item_id}") + ".png"
                        image_path = image_dir / image_name
                        if not image_path.exists():
                            item.image.save(image_path)
                        row["image_path"] = str(image_path)
                        item_rows[condition] = row
                    full_correct = item_rows.get("full", {}).get("correct", saved_full.get(str(item.item_id)))
                    for condition, row in item_rows.items():
                        row["full_correct"] = full_correct
                        handle.write(json.dumps(row, allow_nan=True) + "\n")
                        handle.flush()
                        done.add((str(item.item_id), condition))
                except Exception as error:
                    failed.append(f"{dataset}_{item.item_id}")
                    print(f"{dataset}_{item.item_id}: FAILED | {type(error).__name__}: {error}")
                    with failed_path.open("a") as failures:
                        failures.write(json.dumps({"item_id": str(item.item_id), "condition": active_condition,
                                                  "error_type": type(error).__name__, "message": str(error)}) + "\n")
    return failed
