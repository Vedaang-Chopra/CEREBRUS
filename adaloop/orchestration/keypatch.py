"""H4 key patches: top 25% of patches by the model's own full-resolution attention against DivPrune 25%, batch 1.

Per item three answers at R passes: `full` (all tokens; its run also gives the map), `keymap` and `divprune`. The sink
rule is in `core/tokens/keypatch.py` and configs/validation1.yaml. Nothing here changes the compression path: the
chosen indices go through `prune_inputs`, as every selector's do.
"""
import json
import time
import traceback
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from adaloop.core.inspect.hooks import record_loop_layers
from adaloop.core.tokens.keypatch import keypatch_select, sink_patches
from adaloop.core.tokens.prune import prune_inputs
from adaloop.core.tokens.selectors import n_keep_for
from adaloop.data.extra_train import load_extra_train
from adaloop.data.splits import load_manifest
from adaloop.data.textvqa import load_textvqa
from adaloop.orchestration.cells import generate_cell
from adaloop.orchestration.compress import compress, encode_vision
from adaloop.orchestration.evaluate import read_results, result_row
from adaloop.orchestration.extra_grid import check_one_gpu
from adaloop.orchestration.inputs import item_inputs
from adaloop.orchestration.noise_check import first_run_rows
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash, git_hash
from utils.servers import server_name

METHODS = ("full", "keymap", "divprune")


def keypatch_item_list(cfg: dict, settings: dict, root: str | Path) -> dict[str, list[str]]:
    """{set: item ids} from the saved first-run rows: dev items correct at k = 1, R, in manifest order (CPU)."""
    own, out = settings["keypatch"], {}
    for name in own["sets"]:
        rows = first_run_rows(cfg, settings, root, name)
        cell = rows[(rows.k == 1.0) & (rows.R == own["R"]) & (rows.split == "dev")]
        right = set(cell.item_id[cell.correct >= own["correct_min"]])
        bcfg = cfg["benchmarks"].get(name) or cfg["extra_benchmarks"]["sets"][name]
        dev = load_manifest(Path(root) / bcfg["manifest"])["splits"]["dev"]
        out[name] = [item_id for item_id in dev if item_id in right][: own["n_per_set"]]
    return out


def keypatch_items(cfg: dict, settings: dict, root: str | Path, listed: dict[str, list[str]]) -> list[Item]:
    """The listed items from their loaders; a set that fails to load is printed and skipped."""
    items = []
    for name, ids in listed.items():
        try:
            found = (load_textvqa(cfg, "dev", root=root, lazy=True) if name == "textvqa"
                     else load_extra_train(cfg, name, root=root))
            by_id = {item.item_id: item for item in found if item.split == "dev"}
            items += [by_id[item_id] for item_id in ids]
        except Exception as error:  # one set's data must not stop the others
            traceback.print_exc()
            print(f"{name}: items FAILED, skipped | {type(error).__name__}: {error}")
            continue
        print(f"{name}: {len(ids)} items")
    return items


def attention_map(vlm: LoadedVLM, inputs: dict, cfg: dict, layer: int, R: int) -> tuple[torch.Tensor, object]:
    """((N,) head-mean attention of the last prompt token on the patches at the last pass, the generation)."""
    visual = inputs["input_ids"][0] == vlm.model.config.image_token_id  # (T,)
    with record_loop_layers(vlm, [layer], visual) as record:
        gen = generate_cell(vlm, [inputs], cfg, R)[0]
    passes = record[layer]["attn"]  # R x (heads, N)
    if len(passes) != R:
        raise RuntimeError(f"layer {layer}: {len(passes)} passes recorded at R = {R}")
    return passes[-1].mean(dim=0), gen


@torch.no_grad()
def keypatch_item(vlm: LoadedVLM, item: Item, cfg: dict, settings: dict) -> tuple[list[dict], dict]:
    """(one row per method, the maps and the kept indices) of one item."""
    own = settings["keypatch"]
    R, k, layer = own["R"], own["k"], own["layer"]
    inputs = item_inputs(vlm, item, cfg)
    vision = encode_vision(vlm, inputs)

    ### Step-1:- Full resolution: the answer and the map
    full, info = compress(vlm, inputs, item, 1.0, cfg, vision=vision)
    scores, gen = attention_map(vlm, full, cfg, layer, R)
    rows = [result_row(item, cfg, R, gen, batch_size=1, info=info)]
    N = info["n_vis"]

    ### Step-2:- The same image under unrelated questions: what is high every time is a sink
    probes = []
    for question in own["sink_questions"]:
        other = replace(item, question=question)
        packed, _ = compress(vlm, item_inputs(vlm, other, cfg), other, 1.0, cfg, vision=vision)
        probes.append(attention_map(vlm, packed, cfg, layer, R)[0])
    sinks = sink_patches(probes, own["sink_top_frac"])
    if len(scores) != N or len(sinks) != N:
        raise RuntimeError(f"map of {len(scores)} patches for {N} image tokens")

    ### Step-3:- Ask again with the kept patches, then with DivPrune at the same count
    n_keep = n_keep_for(N, k)
    indices = keypatch_select(scores, sinks, n_keep)
    kept = prune_inputs(vlm, inputs, vision.outputs, indices.to(vision.tokens.device))
    key_info = {**info, "method": "keymap", "k": k, "n_vis": n_keep}
    rows.append(result_row(item, cfg, R, generate_cell(vlm, [kept], cfg, R)[0], batch_size=1, info=key_info))
    divprune, div_info = compress(vlm, inputs, item, k, cfg, vision=vision)
    rows.append(result_row(item, cfg, R, generate_cell(vlm, [divprune], cfg, R)[0], batch_size=1, info=div_info))
    rows = [{**row, "method": method, "n_sinks": int(sinks.sum())} for method, row in zip(METHODS, rows)]
    maps = {"scores": scores, "probe_maps": torch.stack(probes), "sinks": sinks, "indices": indices,  # maps in float32
            "grid_hw": list(info["grid_hw"])}
    return rows, maps


def run_keypatch(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, settings: dict, out_dir: str | Path) -> list[str]:
    """Rows into <out_dir>/rows_<hash>.jsonl and maps into <out_dir>/maps; resumable. Returns the failed items.

    A folder started on another GPU type or with other `keypatch` settings is refused.
    """
    if cfg["compressor"] != "divprune":
        raise ValueError("the comparison is against DivPrune: compressor must be divprune")
    out_dir = Path(out_dir)
    (out_dir / "maps").mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    check_one_gpu(out_dir, gpu)
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text())["keypatch"] != settings["keypatch"]:
        raise ValueError(f"{out_dir} was written with other keypatch settings; move it away first")
    meta_path.write_text(json.dumps({"gpu_type": gpu, "git_hash": git_hash(), "server": server_name(),
                                     "config_hash": config_hash(cfg), "keypatch": settings["keypatch"]}, indent=1))
    path = out_dir / f"rows_{config_hash(cfg)}.jsonl"
    old = read_results(path) if path.exists() else []
    count: dict[tuple, int] = {}
    for row in old:
        count[row["benchmark"], row["item_id"]] = count.get((row["benchmark"], row["item_id"]), 0) + 1
    done = {key for key, n in count.items() if n == len(METHODS)}
    failed, start = [], time.perf_counter()
    with path.open("w") as handle:  # rewrite the whole items: a half-written one is run again
        handle.writelines(json.dumps(row) + "\n" for row in old if (row["benchmark"], row["item_id"]) in done)
        handle.flush()
        for number, item in enumerate(items, 1):
            if (item.benchmark, item.item_id) in done:
                continue
            name = f"{item.benchmark}_{item.item_id}"
            try:  # one item must not stop the run
                rows, maps = keypatch_item(vlm, item, cfg, settings)
            except Exception as error:
                failed.append(name)
                traceback.print_exc()
                print(f"[{number}/{len(items)}] {name}: FAILED, skipped | {type(error).__name__}: {error}")
                continue
            torch.save(maps, out_dir / "maps" / f"{name}.pt")
            handle.writelines(json.dumps({**row, "gpu_type": gpu, "config_hash": config_hash(cfg)}) + "\n"
                              for row in rows)
            handle.flush()
            right = " ".join(f"{row['method']}={row['correct']:.1f}" for row in rows)
            print(f"[{number}/{len(items)}] {name} | {right} | sinks {rows[0]['n_sinks']} | "
                  f"{time.perf_counter() - start:.0f}s")
    return failed


def keypatch_report(out_dir: str | Path, cfg: dict) -> pd.DataFrame:
    """Per set: accuracy of the three methods and the items only one of keymap / divprune gets right (CPU)."""
    path = Path(out_dir) / f"rows_{config_hash(cfg)}.jsonl"
    if not path.is_file():
        raise ValueError(f"no rows at {path}")
    rows = pd.DataFrame(read_results(path))
    table = []
    for name, group in rows.groupby("benchmark"):
        wide = group.pivot(index="item_id", columns="method", values="correct").dropna()
        table.append({"set": name, "n": len(wide), **{m: 100.0 * wide[m].mean() for m in METHODS},
                      "only_keymap": int((wide.keymap > wide.divprune).sum()),
                      "only_divprune": int((wide.divprune > wide.keymap).sum())})
    return pd.DataFrame(table)
