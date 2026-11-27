"""The same items run on two GPU types: do predictions, scores and pass states agree, cell by cell?"""
import json
from pathlib import Path

import pandas as pd
from torch.nn import functional as F

from adaloop.orchestration.evaluate import read_results
from adaloop.orchestration.features import load_features
from adaloop.orchestration.full_run import LOADERS
from adaloop.schemas.items import Item


def cross_gpu_items(cfg: dict, root: str | Path) -> list[Item]:
    """The first `cross_gpu.n_per_benchmark` dev items of each grid benchmark: the same list on every machine."""
    n = cfg["extra_benchmarks"]["cross_gpu"]["n_per_benchmark"]
    return [item for name in cfg["grid"]["benchmarks"] for item in LOADERS[name](cfg, "dev", limit=n, root=root)]


def _run(folder: Path) -> tuple[dict, dict]:
    """(meta, {(benchmark, item_id, k, R): main-run row}) of one run folder."""
    path = folder / "meta.json"
    if not path.is_file():
        raise ValueError(f"no run in {folder}: run `cross-gpu-check --tag <tag>` there first")
    meta = json.loads(path.read_text())
    rows = {(row["benchmark"], row["item_id"], row["k"], row["R"]): row
            for file in sorted(folder.glob(f"grid_*_{meta['config_hash']}.jsonl")) for row in read_results(file)
            if row["rerun_id"] == 0}
    return meta, rows


def compare_gpu_runs(folder_a: str | Path, folder_b: str | Path) -> pd.DataFrame:
    """One row per (k, R): n items, share (%) with equal `pred`, with equal `correct`, mean and min h_last cosine.

    Both folders must hold the same rows of one config.
    """
    folders = (Path(folder_a), Path(folder_b))
    (meta_a, a), (meta_b, b) = (_run(folder) for folder in folders)
    if meta_a["config_hash"] != meta_b["config_hash"]:
        raise ValueError(f"different configs: {meta_a['config_hash']} and {meta_b['config_hash']}")
    if set(a) != set(b) or not a:
        raise ValueError(f"the runs do not hold the same rows ({len(a)} and {len(b)}): finish both")
    print(f"{folders[0].name}: {meta_a.get('gpu_type')} | {folders[1].name}: {meta_b.get('gpu_type')}")

    cosines: dict[tuple, list] = {}
    for benchmark, item_id in sorted({key[:2] for key in a}):
        fa, fb = (load_features(folder / "features" / meta_a["variant"] / meta_a["config_hash"]
                                / f"{benchmark}_{item_id}.pt") for folder in folders)
        for cell in fa:
            cos = F.cosine_similarity(fa[cell]["h_last"].float(), fb[cell]["h_last"].float(), dim=0).item()
            cosines.setdefault(cell, []).append(cos)

    out = []
    for k, R in sorted({key[2:] for key in a}):
        keys = [key for key in a if key[2:] == (k, R)]
        cos = cosines[k, R]
        out.append({"k": k, "R": R, "n": len(keys),
                    "pred_agree": 100.0 * sum(a[key]["pred"] == b[key]["pred"] for key in keys) / len(keys),
                    "correct_agree": 100.0 * sum(a[key]["correct"] == b[key]["correct"] for key in keys) / len(keys),
                    "h_cos_mean": sum(cos) / len(cos), "h_cos_min": min(cos)})
    return pd.DataFrame(out)
