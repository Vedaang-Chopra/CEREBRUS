"""Loop capture of items per task (configs/loop_inspect_tasks.json), each through the loader and input path that
produced its rows, and the summary set; both go into the `run_loop_inspect` folder (`scripts/loop_capture.py`).

Task items are listed in meta["tasks"], not meta["inspect"]: nb13 reads the latter and takes single-image items only.
"""
import json
import time
import traceback
from pathlib import Path

import torch

from adaloop.core.inspect.hooks import shared_layers
from adaloop.core.tokens.prune import extract_visual_tokens
from adaloop.data.post.eval_hashes import all_eval_hashes
from adaloop.data.extra_train import load_extra_train
from adaloop.data.multiimage import load_multiimage
from adaloop.orchestration.grid import grid_config
from adaloop.orchestration.loop_inspect import _item_name, _slim, capture_item, capture_passes, load_record_items
from adaloop.orchestration.multiimage import compress_per_image, multiimage_inputs
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash, git_hash
from utils.images import resize_long_side
from utils.io import load_config


def load_task_item(record: dict, cfg: dict, root: Path) -> tuple[Item, dict]:
    """(item, its config) of one task record. `source`: grid (GQA / TextVQA), extra or multiimage."""
    source = record["source"]
    if record["split"] not in (("probe",) if source == "multiimage" else ("dev", "ctrl_train")):
        raise ValueError(f"loop inspection does not take split {record['split']!r}")
    if source == "grid":
        return load_record_items([record], cfg, root)[0], cfg
    own = grid_config(load_config(root / record["config"]))
    if config_hash(own) != config_hash(cfg):
        raise ValueError(f"{record['config']} has config hash {config_hash(own)}, the grid's is {config_hash(cfg)}")
    if source == "extra":
        items = load_extra_train(own, record["benchmark"], root=root)
    else:
        settings = own["multiimage"]
        dedupe = load_config(root / settings["dedupe_config"])["dedupe"]
        hashes = all_eval_hashes(own, root / own["out_dir"] / settings["hash_cache"])
        items = load_multiimage(own, hashes, dedupe)
    found = [i for i in items if (i.item_id, i.split) == (record["item_id"], record["split"])]
    if not found:
        raise ValueError(f"item {record['item_id']} is not in the {record['task']} {record['split']} items")
    return found[0], own


def capture_multiimage(vlm: LoadedVLM, item: Item, record: dict, cfg: dict, settings: dict, layers: list[int]) -> dict:
    """`capture_item` of a multi-image item: per-image compression; `grid_hw` is one [h, w] per image, in order."""
    inputs = multiimage_inputs(vlm, item, cfg)
    vision = extract_visual_tokens(vlm, inputs)[1]
    packed, infos = compress_per_image(vlm, inputs, vision, item, settings["k"], cfg)
    out = capture_passes(vlm, packed, cfg, layers, settings["top_k"])
    grids = [[int(v) for v in info["grid_hw"]] for info in infos]
    if out["n_vis"] != sum(h * w for h, w in grids):
        raise RuntimeError(f"{out['n_vis']} image tokens do not fill the {grids} patch grids")
    return {**out, **{key: record[key] for key in ("benchmark", "split", "item_id", "pattern", "grid_pred")},
            "question": item.question, "answers": list(item.answers), "grid_hw": grids, "k": settings["k"]}


def _write_meta(vlm: LoadedVLM, cfg: dict, layers: list[int], out_dir: Path, **update) -> None:
    """Add `update` to meta.json; what is already there is kept (a missing meta.json is made)."""
    path = out_dir / "meta.json"
    new = {"config_hash": config_hash(cfg), "git_hash": git_hash(), "model_id": cfg["model_id"],
           "hidden_size": vlm.model.config.text_config.hidden_size, "shared_layers": shared_layers(vlm),
           "saved_layers": layers, "inspect": [], "n_summary": 0}
    old = json.loads(path.read_text()) if path.exists() else {}
    if old and old["config_hash"] != new["config_hash"]:
        raise ValueError(f"{out_dir} was written under config hash {old['config_hash']}")
    path.write_text(json.dumps({**new, **old, **update}, indent=1))


def run_loop_tasks(vlm: LoadedVLM, records: list[dict], cfg: dict, settings: dict, root: str | Path,
                   out_dir: str | Path, all_layers: bool | None = None) -> list[str]:
    """Capture every task record into `out_dir`/items; return the failed task names.

    An existing item file is never rewritten (it is only listed under its task). A failing task is printed and
    skipped. meta.json is updated after each item, so a stopped run still loads.
    """
    root, out_dir = Path(root), Path(out_dir)
    (out_dir / "items").mkdir(parents=True, exist_ok=True)
    every = settings["all_layers"] if all_layers is None else all_layers
    layers = shared_layers(vlm) if every else shared_layers(vlm)[-1:]
    meta_path = out_dir / "meta.json"
    tasks = json.loads(meta_path.read_text()).get("tasks", {}) if meta_path.exists() else {}
    failed, start = [], time.perf_counter()
    for n, record in enumerate(records, 1):
        tag = f"[{n}/{len(records)}] {record['task']}"
        name = _item_name(record)
        path = out_dir / "items" / f"{name}.pt"
        entry = {key: record[key] for key in ("task", "label", "pattern")}
        if path.exists():
            print(f"{tag}: {name} already saved")
        else:
            try:  # one task must not stop the others
                item, own = load_task_item(record, cfg, root)
                capture_one = capture_multiimage if record["source"] == "multiimage" else capture_item
                capture = {**capture_one(vlm, item, record, own, settings, layers), **entry}
                images = item.meta["images"] if record["source"] == "multiimage" else [item.image]
                for i, image in enumerate(images):  # <name>.jpg, then <name>_1.jpg, ... for further images
                    file = out_dir / "items" / (f"{name}.jpg" if i == 0 else f"{name}_{i}.jpg")
                    resize_long_side(image, own["res_px"]).convert("RGB").save(file, quality=90)
                torch.save(capture, path)
            except Exception as error:
                failed.append(record["task"])
                traceback.print_exc()
                print(f"{tag}: FAILED, skipped | {type(error).__name__}: {error}")
                continue
            agree = sum(capture["preds"][int(R) - 1] == pred for R, pred in capture["grid_pred"].items())
            print(f"{tag} {record['label']} {record['pattern']}: {name} | preds {capture['preds']} | = rows "
                  f"{agree}/{len(capture['grid_pred'])} | {time.perf_counter() - start:.0f}s")
        tasks[name] = entry
        _write_meta(vlm, cfg, layers, out_dir, tasks=tasks)
    return failed


def run_loop_summary(vlm: LoadedVLM, records: list[dict], cfg: dict, settings: dict, root: str | Path,
                     out_dir: str | Path) -> int:
    """Add the summary captures of `records` that summary.pt does not hold yet; return how many were added."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.pt"
    summary = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else []
    have = {_item_name(c) for c in summary}
    todo = [r for r in records if _item_name(r) not in have]
    if not todo:
        print(f"summary: all {len(records)} items already in {path}")
        return 0
    last = shared_layers(vlm)[-1:]
    for n, (item, record) in enumerate(zip(load_record_items(todo, cfg, root), todo), 1):
        summary.append(_slim(capture_item(vlm, item, record, cfg, settings, last)))
        torch.save(summary, path)
        _write_meta(vlm, cfg, last, out_dir, n_summary=len(summary))
        print(f"summary [{n}/{len(todo)}] {_item_name(record)}")
    return len(todo)
