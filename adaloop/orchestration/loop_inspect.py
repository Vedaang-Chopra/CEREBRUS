"""Capture what the shared block does on each pass, save it, and load it again for the plots."""
import json
import time
from pathlib import Path

import pandas as pd
import torch

from adaloop.core.inspect.hooks import record_loop_layers, shared_layers
from adaloop.core.inspect.metrics import attention_summary, position_change, readout
from adaloop.core.inspect.samples import blank_images
from adaloop.core.inspect.select import check_splits, select_inspect, select_summary
from adaloop.core.model.hooks import record_first_logits
from adaloop.core.model.loops import MAX_LOOPS
from adaloop.data.local_images import cached_image
from adaloop.orchestration.cells import ChunkInputs, generate_cell
from adaloop.orchestration.evaluate import read_answer
from adaloop.orchestration.full_run import LOADERS
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash, git_hash
from utils.images import resize_long_side


def loop_items(settings: dict, cfg: dict, root: str | Path, grid: str | Path | None = None) -> dict:
    """{"inspect": [records], "summary": [records]} from a grid parquet, an item list (.json), or `items_file`."""
    root = Path(root)
    path = root / settings["items_file"] if grid is None else Path(grid)
    if not path.exists():
        raise ValueError(f"no item list or grid table at {path}")
    if path.suffix == ".parquet":
        table = pd.read_parquet(path)
        hashes = set(table["config_hash"])
        if hashes != {config_hash(cfg)}:
            raise ValueError(f"grid {path} has config hash {hashes}, this config is {config_hash(cfg)}")
        manifests = {name: root / cfg["benchmarks"][name]["manifest"] for name in cfg["grid"]["benchmarks"]}
        records = {"inspect": select_inspect(table, settings),
                   "summary": select_summary(table, manifests, settings)}
    else:
        records = json.loads(path.read_text())
    check_splits(records["inspect"] + records["summary"])
    return records


def load_record_items(records: list[dict], cfg: dict, root: str | Path) -> list[Item]:
    """The dataset items of `records`, in their order (images decoded only when read)."""
    found = {}
    for benchmark, split in sorted({(r["benchmark"], r["split"]) for r in records}):
        for item in LOADERS[benchmark](cfg, split, root=root, lazy=True):
            found[benchmark, split, item.item_id] = item
    missing = [r["item_id"] for r in records if (r["benchmark"], r["split"], r["item_id"]) not in found]
    if missing:
        raise ValueError(f"items not in their split: {missing}")
    return [found[r["benchmark"], r["split"], r["item_id"]] for r in records]


def capture_passes(vlm: LoadedVLM, inputs: dict, cfg: dict, layers: list[int], top_k: int) -> dict:
    """One item's passes from its (compressed) model inputs: a run at every R = 1..5, batch 1.

    The R = 5 run gives the states and attention of all five passes. The run at R = p gives pass p's answer and
    first-answer-token logits (the model's own readout, coda included); `pass_rel_diff[p]` is the relative distance
    between pass p of the long run and the last pass of the R = p run at the last layer (0 when passes are equal).
    """
    visual = inputs["input_ids"][0] == vlm.model.config.image_token_id  # (T,)
    last = shared_layers(vlm)[-1]
    short, preds, logits = [], [], []
    for R in range(1, MAX_LOOPS + 1):
        watched = layers if R == MAX_LOOPS else [last]
        with record_loop_layers(vlm, watched, visual) as record, record_first_logits(vlm) as first:
            gen = generate_cell(vlm, [inputs], cfg, R)[0]
        for i in watched:
            counts = {name: len(values) for name, values in record[i].items()}
            if set(counts.values()) != {R}:
                raise RuntimeError(f"expected {R} passes at layer {i}, got {counts}")
        short.append(record[last]["h_last"][-1])
        preds.append(read_answer(gen, cfg))
        logits.append(first[0])

    stored = {}
    for i in layers:
        h_last = torch.stack(record[i]["h_last"])  # (R, D)
        attention = attention_summary(torch.stack(record[i]["attn"]))
        change = position_change(torch.stack(record[i]["h_vis"]))
        stored[i] = {"h_last": h_last.half(), "attn_heads": torch.stack(record[i]["attn"]).half(),
                     "attn": attention["attn"].half(), "vis_mass": attention["vis_mass"],
                     "attn_entropy": attention["attn_entropy"],
                     "change": change["change"].half(), "change_rel": change["change_rel"].half()}
    long_last = torch.stack(record[last]["h_last"])
    diff = [((long_last[p] - h).norm() / h.norm().clamp(min=1e-12)).item() for p, h in enumerate(short)]
    out = readout(torch.stack(logits), top_k)
    tokens = [[vlm.processor.tokenizer.decode([int(t)]) for t in row] for row in out["top_ids"]]
    return {"layers": stored, "last_layer": last, "preds": preds, "readout": {**out, "top_tokens": tokens},
            "pass_rel_diff": diff, "n_vis": int(visual.sum()), "n_tokens": len(visual)}


def capture_item(vlm: LoadedVLM, item: Item, record: dict, cfg: dict, settings: dict, layers: list[int]) -> dict:
    """`capture_passes` of one benchmark item under the grid's inputs at keep fraction `k`, with its metadata."""
    inputs, info = ChunkInputs(vlm, [item], cfg).compressed(0, cfg["compressor"], settings["k"])
    out = capture_passes(vlm, inputs, cfg, layers, settings["top_k"])
    grid_hw = [int(v) for v in info["grid_hw"]]
    if out["n_vis"] != grid_hw[0] * grid_hw[1]:
        raise RuntimeError(f"{out['n_vis']} image tokens do not fill the {grid_hw} patch grid")
    return {**out, **{key: record[key] for key in ("benchmark", "split", "item_id", "pattern", "grid_pred")},
            "question": item.question, "answers": list(item.answers), "grid_hw": grid_hw, "k": settings["k"]}


def _slim(capture: dict) -> dict:
    """The summary form: attention maps, per-patch change and readout numbers of the last shared layer only."""
    last = capture["layers"][capture["last_layer"]]
    kept = ("attn", "vis_mass", "attn_entropy", "change", "change_rel")
    return {**capture, "layers": {capture["last_layer"]: {name: last[name] for name in kept}}}


def _item_name(record: dict) -> str:
    return f"{record['benchmark']}_{record['split']}_{record['item_id']}"


def run_loop_inspect(vlm: LoadedVLM, records: dict, cfg: dict, settings: dict, root: str | Path,
                     out_dir: str | Path, all_layers: bool | None = None) -> Path:
    """Capture the inspection items (one .pt and .jpg each) and the summary items (summary.pt) into `out_dir`."""
    out_dir = Path(out_dir)
    (out_dir / "items").mkdir(parents=True, exist_ok=True)
    every = settings["all_layers"] if all_layers is None else all_layers
    layers = shared_layers(vlm) if every else shared_layers(vlm)[-1:]
    text = vlm.model.config.text_config
    items = load_record_items(records["inspect"] + records["summary"], cfg, root)
    n_inspect, total, start = len(records["inspect"]), len(items), time.perf_counter()
    summary, names = [], []
    for n, (item, record) in enumerate(zip(items, records["inspect"] + records["summary"])):
        inspect = n < n_inspect
        capture = capture_item(vlm, item, record, cfg, settings, layers if inspect else layers[-1:])
        if inspect:
            name = _item_name(record)
            names.append(name)
            torch.save(capture, out_dir / "items" / f"{name}.pt")
            resize_long_side(item.image, cfg["res_px"]).save(out_dir / "items" / f"{name}.jpg", quality=90)
        else:
            summary.append(_slim(capture))
            torch.save(summary, out_dir / "summary.pt")
        agree = sum(capture["preds"][int(R) - 1] == pred for R, pred in capture["grid_pred"].items())
        print(f"[{n + 1}/{total}] {_item_name(record)} {'inspect' if inspect else 'summary'} | preds "
              f"{capture['preds']} | = grid {agree}/{len(capture['grid_pred'])} | max pass diff "
              f"{max(capture['pass_rel_diff']):.1e} | {time.perf_counter() - start:.0f}s")
    meta = {"config_hash": config_hash(cfg), "git_hash": git_hash(), "model_id": cfg["model_id"],
            "hidden_size": text.hidden_size, "shared_layers": shared_layers(vlm), "saved_layers": layers,
            "inspect": names, "n_summary": len(summary)}
    path = out_dir / "meta.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if "tasks" in old:  # the items of `scripts/loop_capture.py` stay listed
        meta["tasks"] = old["tasks"]
    path.write_text(json.dumps(meta, indent=1))
    return out_dir


def load_loop_inspect(out_dir: str | Path) -> dict:
    """{"meta", "items": {name: capture}, "images": {name: path}, "summary": [captures]} of a saved run (no GPU).

    "tasks" / "task_images": the same for the per-task items of `scripts/loop_capture.py`.
    """
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())

    def read(path: Path):
        return torch.load(path, map_location="cpu", weights_only=True)

    def saved(names) -> list[str]:  # meta.json may list items whose files are not copied here yet
        return [n for n in names if (out_dir / "items" / f"{n}.pt").exists()]

    summary = out_dir / "summary.pt"
    inspect, tasks = saved(meta["inspect"]), saved(meta.get("tasks", {}))
    return {"meta": meta, "items": {n: read(out_dir / "items" / f"{n}.pt") for n in inspect},
            "images": {n: out_dir / "items" / f"{n}.jpg" for n in inspect},
            "summary": read(summary) if meta["n_summary"] and summary.exists() else [],
            "tasks": {n: read(out_dir / "items" / f"{n}.pt") for n in tasks},
            "task_images": {n: out_dir / "items" / f"{n}.jpg" for n in tasks}}


def sample_images(capture: dict, cfg: dict) -> tuple[list, bool]:
    """(images, found) of a summary capture, resized like the model's input: from the local dataset cache only;
    grey canvases of the patch grids (found = False) when the image is not cached."""
    hf_split = cfg["benchmarks"].get(capture["benchmark"], {}).get("hf_split")
    image = cached_image(capture["benchmark"], hf_split, str(capture["item_id"]), cfg)
    if image is None:
        return blank_images(capture["grid_hw"]), False
    return [resize_long_side(image, cfg["res_px"])], True
