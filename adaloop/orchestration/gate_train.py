"""t1: grid-style rows and pass features (k = 1, R = 1..5) of the gate's training items, one folder per source.

Single-image sources go through `run_grid`. MuirBench and AndroidControl have several images or turns: `capture_cells`
reads the same features as `features.run_items_cells` does, at batch 1, and the rows carry the grid's columns. Every
folder holds grid.parquet and features/base/<hash>/<benchmark>_<item_id>.pt, the layout of the grid folders.
"""
import json
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import torch
import transformers
from torch.nn import functional as F

from adaloop.core.controller.features import pass_features
from adaloop.core.cost.flops import cost_params, flops_features
from adaloop.core.model.hooks import record_attention_mass, record_first_logits, record_pass_states
from adaloop.core.tokens.prune import extract_visual_tokens
from adaloop.data.extra_train import load_extra_train
from adaloop.data.gate_train import new_androidcontrol_steps, new_extra_items, new_muirbench_items
from adaloop.data.post.eval_hashes import all_eval_hashes
from adaloop.orchestration.agentic import _row as agentic_row
from adaloop.orchestration.agentic import agentic_hash, call_inputs
from adaloop.orchestration.agentic_calls import android_calls
from adaloop.orchestration.cells import generate_cell
from adaloop.orchestration.evaluate import read_results
from adaloop.orchestration.extra_grid import check_one_gpu
from adaloop.orchestration.features import save_features
from adaloop.orchestration.grid import COLUMNS, GRADED_COLUMNS, grid_config, merge_grid, run_grid
from adaloop.orchestration.multiimage import _row as multiimage_row
from adaloop.orchestration.multiimage import compress_per_image, multiimage_inputs
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash, git_hash
from utils.io import load_config
from utils.servers import server_name

CALL_SETS = ("muirbench", "androidcontrol")


def gate_train_sets(settings: dict) -> list[str]:
    """Every source, the ones with a single image first."""
    return [*settings["new_sets"], *settings["manifest_sets"], *CALL_SETS]


def capture_cells(vlm: LoadedVLM, inputs: dict, cfg: dict, Rs: Sequence[int],
                  first_logits: dict | None = None) -> dict:
    """{R: (generation, pass features)} of one prompt at batch 1; the features are those of `run_items_cells`.

    `first_logits`, if given, is filled with {R: logits (V,) of the first answer token}.
    """
    params, text = cost_params(vlm.model), vlm.model.config.text_config
    mask = inputs["input_ids"][0] == vlm.model.config.image_token_id  # (T,)
    cost = flops_features(params, len(mask), int(mask.sum()), text.num_attention_heads, text.hidden_size)
    out, previous = {}, None
    for R in sorted(Rs):
        with record_pass_states(vlm, batch=True) as states, record_attention_mass(vlm, mask[None]) as masses, \
                record_first_logits(vlm, batch=True) as logits:
            gen = generate_cell(vlm, [inputs], cfg, R)[0]
        if len(states) != R or len(masses) != R:
            raise RuntimeError(f"expected {R} pass states, got {len(states)} states and {len(masses)} masses")
        prev = previous[1] if previous and previous[0] == R - 1 else None
        features = {**pass_features([state[0] for state in states], masses[-1][0].item(), logits[0][0], prev),
                    **cost, "n_tokens": len(mask), "n_vis": int(mask.sum())}
        out[R] = (gen, features)
        previous = (R, logits[0][0])
        if first_logits is not None:
            first_logits[R] = logits[0][0]
    return out


def grid_row(base: dict, item: Item, gen, grader: str, choices, meta: dict) -> dict:
    """A row of the multi-image / agentic runners in the grid's columns (token counts summed over the images)."""
    n_vis, n_full = sum(base["n_vis"]), sum(base["n_vis_full"])
    ms = 1000.0 * gen.ttft_s if gen.ttft_s is not None else None
    row = {
        **base, **meta, "item_id": item.item_id, "benchmark": item.benchmark, "split": item.split,
        "question_type": item.question_type, "model_variant": "base", "correct": float(base["correct"]),
        "correct_lmms": float(base["correct"]), "parse_ok": base["pred"] is not None, "n_vis": n_vis,
        "n_vis_full": n_full, "n_txt": base["n_input"] - n_vis, "flops_compression": base["compression_flops"],
        "t_prefill_ms": ms, "t_decode_ms": None if ms is None else 1000.0 * gen.generate_s - ms,
        "rerun_id": 0, "n_copies": 1, "forced": gen.forced, "n_reprefill_tokens": gen.n_reprefill_tokens,
        "n_think_tokens": gen.n_think_tokens, "n_answer_tokens": gen.n_answer_tokens,
        "question": item.question, "grader": grader, "choices": choices, "answers": list(item.answers),
    }
    return {name: row.get(name) for name in (*COLUMNS, *GRADED_COLUMNS)}


def _meta(vlm: LoadedVLM, cfg: dict, digest: str) -> dict:
    return {"gpu_type": torch.cuda.get_device_name(0), "git_hash": git_hash(), "config_hash": digest,
            "seed": cfg["splits"]["seed"], "server": server_name(), "torch_version": str(torch.__version__),
            "transformers_version": transformers.__version__, "res_px": cfg["res_px"]}


def run_call_items(vlm: LoadedVLM, entries: Sequence[tuple[Item, Callable, Callable]], cfg: dict, digest: str,
                   folder: str | Path, k: float, Rs: Sequence[int]) -> int:
    """Rows, features and grid.parquet of conversation items; resumable. Returns the answers generated.

    An entry is (item, inputs(vlm) -> processor inputs, row(R, gen, infos, n_input) -> the runner's own row).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"grid_base_shard0of1_copy0_{digest}.jsonl"
    old = read_results(path) if path.exists() else []
    count: dict[str, int] = {}
    for row in old:
        count[row["item_id"]] = count.get(row["item_id"], 0) + 1
    done = {item_id for item_id, number in count.items() if number == len(Rs)}
    rows = [row for row in old if row["item_id"] in done]
    meta, generated = _meta(vlm, cfg, digest), 0
    with path.open("w") as handle:  # rewrite the whole items: a half-written one is run again
        handle.writelines(json.dumps(row) + "\n" for row in rows)
        handle.flush()
        for number, (item, build, make_row) in enumerate(entries, 1):
            if item.item_id in done:
                continue
            inputs = build(vlm)
            vision = extract_visual_tokens(vlm, inputs)[1]
            packed, infos = compress_per_image(vlm, inputs, vision, item, k, cfg)
            n_input = packed["input_ids"].shape[1]
            features, new = {}, []
            for R, (gen, found) in capture_cells(vlm, packed, cfg, Rs).items():
                features[k, R] = found
                base = make_row(R, gen, infos, n_input)
                new.append(grid_row(base, item, gen, item.meta.get("grader", "action"), item.meta.get("choices"), meta))
            save_features(features, folder / "features" / "base" / digest, f"{item.benchmark}_{item.item_id}")
            handle.writelines(json.dumps(row) + "\n" for row in new)
            handle.flush()
            rows += new
            generated += len(new)
            print(f"[{number}/{len(entries)}] {item.benchmark} {item.item_id}")
    pd.DataFrame(rows, columns=[*COLUMNS, *GRADED_COLUMNS]).to_parquet(folder / "grid.parquet", index=False)
    return generated


def _have_cells(folder: Path, digest: str, k: float, Rs: Sequence[int]) -> set[str]:
    """Items of a finished-grid folder that have every R at k (read only; no folder: none)."""
    cells: dict[str, set] = {}
    for path in folder.glob(f"grid_*_{digest}.jsonl"):
        for row in read_results(path):
            if row["rerun_id"] == 0 and row["k"] == k:
                cells.setdefault(row["item_id"], set()).add(row["R"])
    return {item_id for item_id, have in cells.items() if set(Rs) <= have}


def _plan(folder: Path, chosen: list[str], reused: set[str], info: dict) -> list[str]:
    """items.json: written once (the items chosen, those another folder already holds, those run here); return the
    latter. A rerun that chooses other items is refused."""
    path = folder / "items.json"
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["chosen"] != chosen:
            raise ValueError(f"{path}: this launch chooses other items than the first one did")
        return stored["run"]
    folder.mkdir(parents=True, exist_ok=True)
    run = [item_id for item_id in chosen if item_id not in reused]
    path.write_text(json.dumps({**info, "chosen": chosen, "reused": [i for i in chosen if i in reused], "run": run},
                               indent=1))
    return run


def single_image_config(cfg: dict, settings: dict, root: str | Path) -> dict:
    """The config the single-image sources run under; refused if its hash is not the grid's."""
    own = grid_config(load_config(Path(root) / settings["extra_config"]))
    if config_hash(own) != config_hash(cfg):
        raise ValueError(f"{settings['extra_config']}: config hash {config_hash(own)}, the grid's is {config_hash(cfg)}")
    return own


def single_image_items(own: dict, name: str, settings: dict, root: str | Path) -> tuple[list[Item], str]:
    """(the gate's training items of one single-image source, how they were chosen). `own`: `single_image_config`."""
    root, n, split = Path(root), settings["n_items"], settings["split"]
    if name in settings["manifest_sets"]:
        found = [item for item in load_extra_train(own, name, root=root)
                 if item.split == split and item.meta["grader"] not in settings["skip_graders"]]
        items = found[:n]
        return items, f"first {len(items)} of the {len(found)} rule-graded ctrl_train questions of the committed manifest"
    extra = own["extra_benchmarks"]
    dedupe = load_config(root / extra["dedupe_config"])["dedupe"]
    hashes = all_eval_hashes(own, root / own["out_dir"] / extra["hash_cache"])
    items = new_extra_items(own, name, split, n, hashes, dedupe, root)
    return items, "further questions of the dev files, on other images"


def _single_image(vlm: LoadedVLM, name: str, cfg: dict, settings: dict, root: Path, folder: Path) -> int:
    """A single-image source through `run_grid`, batches cut from the items run here."""
    own = single_image_config(cfg, settings, root)
    k, Rs = settings["k"], settings["Rs"]
    items, source = single_image_items(own, name, settings, root)
    reused: set[str] = set()
    if name in settings["manifest_sets"]:
        reused = _have_cells(root / own["out_dir"] / settings["existing"] / name, config_hash(own), k, Rs)
    run = set(_plan(folder, [item.item_id for item in items], reused, {"set": name, "source": source}))
    items = [item for item in items if item.item_id in run]
    print(f"{name}: {len(items)} items to run here ({source}); the rest are already in {settings['existing']}")
    if not items:
        return 0
    run_cfg = {**own, "gpu_memory_fraction": cfg.get("gpu_memory_fraction")}
    generated, _ = run_grid([vlm], items, run_cfg, folder, ks=[k], Rs=Rs)
    merge_grid(folder, run_cfg, params=cost_params(vlm.model))
    return generated


def _muirbench(vlm: LoadedVLM, cfg: dict, settings: dict, root: Path, folder: Path) -> int:
    multi = grid_config(load_config(root / settings["multiimage_config"]))
    dedupe = load_config(root / multi["multiimage"]["dedupe_config"])["dedupe"]
    hashes = all_eval_hashes(multi, root / multi["out_dir"] / multi["multiimage"]["hash_cache"])
    items = new_muirbench_items(multi, settings["split"], settings["n_items"], hashes, dedupe)
    _plan(folder, [item.item_id for item in items], set(),
          {"set": "muirbench", "source": "questions after the probe's in the seeded order, no probe image"})
    params, k = cost_params(vlm.model), settings["k"]
    entries = [(item, lambda vlm, item=item: multiimage_inputs(vlm, item, multi),
                lambda R, gen, infos, n_input, item=item: multiimage_row(item, multi, k, R, gen, infos, params, n_input))
               for item in items]
    return run_call_items(vlm, entries, multi, config_hash(multi), folder, k, settings["Rs"])


def _androidcontrol(vlm: LoadedVLM, cfg: dict, settings: dict, root: Path, folder: Path) -> int:
    """Steps of further episodes; rows carry the agentic run's hash (its prompts differ from the grid's)."""
    own = load_config(root / settings["androidcontrol_config"])
    dedupe = load_config(root / own["agentic"]["dedupe_config"])["dedupe"]
    hashes = all_eval_hashes(own, root / own["out_dir"] / own["agentic"]["hash_cache"])
    episodes, chosen = new_androidcontrol_steps(own, settings["split"], settings["n_items"],
                                                settings["androidcontrol_episodes"], hashes, dedupe)
    _plan(folder, chosen, set(), {"set": "androidcontrol", "source": "steps of the episodes after the probe's"})
    calls = {call.item.item_id: call for episode in episodes for call in android_calls(episode, own)}
    params, k = cost_params(vlm.model), settings["k"]
    entries = [(calls[i].item, lambda vlm, call=calls[i]: call_inputs(vlm, call, own),
                lambda R, gen, infos, n_input, call=calls[i]: agentic_row(call, own, k, R, gen, infos, params, n_input))
               for i in chosen]
    return run_call_items(vlm, entries, own, agentic_hash(own), folder, k, settings["Rs"])


def run_gate_train(vlm: LoadedVLM, cfg: dict, settings: dict, root: str | Path, out_dir: str | Path,
                   sets: list[str] | None = None) -> list[str]:
    """Run every source into <out_dir>/<set>; resumable. Returns the sources that failed or were refused."""
    root, out_dir, failed = Path(root), Path(out_dir), []
    for name in sets or gate_train_sets(settings):
        folder = out_dir / name
        print(f"[STAGE] gate training data: {name} -> {folder}")
        try:  # one source must not stop the others
            gpu = torch.cuda.get_device_name(0)
            check_one_gpu(folder, gpu)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "meta.json").write_text(json.dumps(
                {"gpu_type": gpu, "git_hash": git_hash(), "server": server_name(), "kind": "gate_train", "set": name,
                 "k": settings["k"], "Rs": settings["Rs"]}, indent=1))
            run = {"muirbench": _muirbench, "androidcontrol": _androidcontrol}.get(name)
            generated = (run(vlm, cfg, settings, root, folder) if run
                         else _single_image(vlm, name, cfg, settings, root, folder))
        except Exception as error:
            failed.append(name)
            traceback.print_exc()
            print(f"{name}: FAILED or skipped | {type(error).__name__}: {error}")
            continue
        print(f"{name}: {generated} answers generated")
    return failed
