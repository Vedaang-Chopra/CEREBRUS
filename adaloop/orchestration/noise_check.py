"""H1 noise check: the first-run dev items once more as rerun_id = 1 in reshuffled batches, into their own folders.

The first-run rows are only read. The second run goes through `run_grid`'s noise re-run (`reshuffled_chunks`), so each
item gets new batch-mates. MuirBench runs at batch 1: its repeat has no batches to reshuffle.
"""
import traceback
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch

from adaloop.data.extra_train import load_extra_train
from adaloop.data.gqa import load_gqa
from adaloop.data.multiimage import load_multiimage
from adaloop.data.post.eval_hashes import all_eval_hashes
from adaloop.orchestration.evaluate import read_results
from adaloop.orchestration.extra_grid import check_one_gpu, extra_dir
from adaloop.orchestration.grid import grid_config, grid_dir, run_grid
from adaloop.orchestration.multiimage import run_multiimage
from adaloop.orchestration.run_meta import record_launch
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash
from utils.io import load_config

MULTIIMAGE = "muirbench"


def noise_sets(settings: dict) -> list[str]:
    """Every set of the check, the grid control and MuirBench included."""
    own = settings["noise"]
    return [*own["extra_sets"], own["grid_benchmark"], MULTIIMAGE]


def _run_grid_set(vlm: LoadedVLM, name: str, cfg: dict, settings: dict, root: Path, folder: Path) -> int:
    """One grid or extra set: `items` give the first run's batches, the first `n_items` dev items are run again."""
    own = settings["noise"]
    sets = {}
    if name == own["grid_benchmark"]:
        items = load_gqa(cfg, "dev", root=root, lazy=True)  # the grid's first batches are the dev items of GQA
    else:
        extra_cfg = grid_config(load_config(root / own["extra_config"]))
        if config_hash(extra_cfg) != config_hash(cfg):
            raise ValueError(f"{own['extra_config']}: config hash {config_hash(extra_cfg)}, grid {config_hash(cfg)}")
        sets = {name: extra_cfg["extra_benchmarks"]["sets"][name]}
        items = load_extra_train(extra_cfg, name, root=root)  # all of them: the first run cut its batches from these
        cfg = {**extra_cfg, "gpu_memory_fraction": cfg.get("gpu_memory_fraction")}
    again = [item for item in items if item.split == "dev"][: own["n_items"]]
    run_cfg = {**cfg, "extra_benchmarks": {**cfg.get("extra_benchmarks", {}), "sets": sets}}
    gpu = torch.cuda.get_device_name(0)
    check_one_gpu(folder, gpu)
    launch = {"command": "validation1 noise", "set": name}
    with record_launch(folder, run_cfg, root, [], again, launch, ks=[own["k"]], Rs=own["Rs"],
                       extra={"gpu_type": gpu}):
        generated, _ = run_grid([vlm], items, run_cfg, folder, rerun_id=1, only=again, ks=[own["k"]], Rs=own["Rs"])
    return generated


def _run_multiimage_set(vlm: LoadedVLM, cfg: dict, settings: dict, root: Path, folder: Path) -> int:
    """MuirBench again at batch 1, rows marked rerun_id = 1; the items must be the first run's."""
    own = settings["noise"]
    multi = grid_config(load_config(root / own["multiimage_config"]))
    multi = {**multi, "gpu_memory_fraction": cfg.get("gpu_memory_fraction")}
    dedupe = load_config(root / multi["multiimage"]["dedupe_config"])["dedupe"]
    hashes = all_eval_hashes(multi, root / multi["out_dir"] / multi["multiimage"]["hash_cache"])
    items = load_multiimage(multi, hashes, dedupe)[: own["n_items"]]
    first = {row["item_id"] for row in first_run_rows(cfg, settings, root, MULTIIMAGE).to_dict("records")}
    if first != {item.item_id for item in items}:
        raise ValueError(f"MuirBench: loaded items are not the first run's {len(first)} items")
    return run_multiimage(vlm, items, multi, folder, ks=[own["k"]], Rs=own["Rs"], rerun_id=1)


def run_noise_check(vlm: LoadedVLM, cfg: dict, settings: dict, root: str | Path, out_dir: str | Path,
                    sets: list[str] | None = None) -> list[str]:
    """Run every set into <out_dir>/<set>; resumable. Returns the sets that failed or were refused."""
    root, out_dir, failed = Path(root), Path(out_dir), []
    for name in sets or noise_sets(settings):
        folder = out_dir / name
        print(f"[STAGE] noise check: {name} -> {folder}")
        try:  # one set must not stop the others
            if name == MULTIIMAGE:
                generated = _run_multiimage_set(vlm, cfg, settings, root, folder)
            else:
                generated = _run_grid_set(vlm, name, cfg, settings, root, folder)
        except Exception as error:
            failed.append(name)
            traceback.print_exc()
            print(f"{name}: FAILED or skipped | {type(error).__name__}: {error}")
            continue
        print(f"{name}: {generated} answers generated")
    return failed


def _rows(folder: Path, pattern: str, keep: Callable[[dict], bool] = lambda row: True) -> list[dict]:
    return [row for path in sorted(folder.glob(pattern)) for row in read_results(path) if keep(row)]


def first_run_rows(cfg: dict, settings: dict, root: str | Path, name: str) -> pd.DataFrame:
    """The saved rows (rerun_id 0) of one set under the grid's hash, from the first root that has them."""
    own, digest = settings["noise"], config_hash(cfg)
    grid_set = name in cfg["benchmarks"]
    roots = own["grid_roots"] if grid_set else own["extra_roots"]
    for base in (Path(root) / r for r in roots):
        if name == MULTIIMAGE:
            rows = _rows(base / cfg["out_dir"] / "multiimage_b1", f"rows_{digest}.jsonl")
        elif grid_set:
            rows = _rows(grid_dir(cfg, base), f"grid_*_{digest}.jsonl",
                         lambda row: row["benchmark"] == name and row["rerun_id"] == 0)
        else:
            rows = _rows(extra_dir(cfg, base) / name, f"grid_*_{digest}.jsonl", lambda row: row["rerun_id"] == 0)
        if rows:
            return pd.DataFrame(rows)
    raise ValueError(f"{name}: no first-run rows of config {digest} under {roots}")


def noise_report(cfg: dict, settings: dict, root: str | Path, out_dir: str | Path) -> pd.DataFrame:
    """Per set: the R1 -> R3 gain of both runs against the items whose score flips between the runs at one cell.

    `gain_items` = items right at R = 3 minus items right at R = 1 (first run); `flips_R1` / `flips_R3`: items scored
    differently by the two runs at that R; `flips_max`: the largest over all R; `answers_R3`: answers that changed.
    Items without a score (judge) are left out. CPU only.
    """
    own, table = settings["noise"], []
    for name in noise_sets(settings):
        folder = Path(out_dir) / name
        pattern = f"rows_{config_hash(cfg)}.jsonl" if name == MULTIIMAGE else f"grid_*_{config_hash(cfg)}.jsonl"
        second = pd.DataFrame(_rows(folder, pattern))
        if second.empty:
            print(f"{name}: no second-run rows yet in {folder}")
            continue
        try:
            first = first_run_rows(cfg, settings, root, name)
        except ValueError as error:
            print(f"{error}")
            continue
        columns = ["item_id", "R", "pred", "correct", *(["gpu_type"] if "gpu_type" in second else [])]
        pairs = first[first.k == own["k"]][columns].merge(
            second[second.k == own["k"]][columns], on=["item_id", "R"], suffixes=("_a", "_b"))
        pairs = pairs.dropna(subset=["correct_a", "correct_b"])
        full = pairs.groupby("item_id").R.nunique()
        pairs = pairs[pairs.item_id.isin(full[full == len(own["Rs"])].index)]
        if pairs.empty:
            print(f"{name}: no item has both runs at every R yet")
            continue
        flip = (pairs.correct_a - pairs.correct_b).abs() > 1e-9
        flips = flip.groupby(pairs.R).sum()
        r1, r3 = pairs[pairs.R == 1], pairs[pairs.R == 3]
        gpus = ["/".join(sorted(set(pairs[c]))) if c in pairs else "?" for c in ("gpu_type_a", "gpu_type_b")]
        table.append({
            "set": name, "n": len(r1), "acc_R1": 100 * r1.correct_a.mean(), "acc_R3": 100 * r3.correct_a.mean(),
            "gain": 100 * (r3.correct_a.mean() - r1.correct_a.mean()),
            "gain_rerun": 100 * (r3.correct_b.mean() - r1.correct_b.mean()),
            "gain_items": r3.correct_a.sum() - r1.correct_a.sum(),
            "flips_R1": int(flips.get(1, 0)), "flips_R3": int(flips.get(3, 0)), "flips_max": int(flips.max()),
            "answers_R3": int((r3.pred_a.fillna("") != r3.pred_b.fillna("")).sum()),
            "gpu_first": gpus[0], "gpu_second": gpus[1],
        })
    return pd.DataFrame(table)
