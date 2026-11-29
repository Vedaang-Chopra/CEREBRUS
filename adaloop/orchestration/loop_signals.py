"""Load a grid folder into LoopData: outcomes and saved pass states at one keep fraction. No model, no GPU."""
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from adaloop.core.controller.pool import check_graded
from adaloop.orchestration.features import load_features
from adaloop.orchestration.results import result_path
from adaloop.schemas.signals import SCALARS, LoopData

ITEM = ["benchmark", "item_id"]


def load_loop_signals(cfg: dict, sig: dict, root: str | Path, folder: str | None = None,
                      benchmarks: Sequence[str] | None = None) -> LoopData:
    """The main-run items of saved result `folder` (default `sig["folder"]`) at k = `sig["k"]`.

    benchmarks: keep only these (None: all in the folder). Refuses test rows and incomplete (item, R) grids.
    """
    name = folder or sig["folder"]
    path = result_path(name, root) if name == sig["folder"] else Path(root) / cfg["out_dir"] / name
    rows = pd.read_parquet(path / "grid.parquet")
    rows = rows[(rows["model_variant"] == sig["variant"]) & (rows["rerun_id"] == 0) & (rows["k"] == sig["k"])]
    if benchmarks:
        absent = set(benchmarks) - set(rows["benchmark"])
        if absent:
            raise ValueError(f"no rows of {sorted(absent)} in {path}")
        rows = rows[rows["benchmark"].isin(benchmarks)]
    if rows.empty:
        raise ValueError(f"no main-run rows of {sig['variant']!r} at k={sig['k']} in {path}")
    if "test" in set(rows["split"]):
        raise ValueError(f"{path} holds test rows: the test split stays sealed")
    check_graded(rows, str(path))

    wide = rows.pivot(index=ITEM, columns="R", values=["correct", "pred"])
    correct, pred = wide["correct"], wide["pred"]
    Rs = list(correct.columns)
    if correct.isna().any().any() or Rs != list(range(1, len(Rs) + 1)):
        raise ValueError(f"{path}: every item needs every R = 1..{max(Rs)} at k={sig['k']}")
    first = rows.drop_duplicates(ITEM).set_index(ITEM).loc[correct.index]

    h, scalars = [], []
    for n, ((benchmark, item_id), digest) in enumerate(zip(correct.index, first["config_hash"]), start=1):
        saved = load_features(path / "features" / sig["variant"] / digest / f"{benchmark}_{item_id}.pt")
        passes = [saved[sig["k"], R] for R in Rs]
        h.append(np.stack([f["h_last"].float().numpy() for f in passes]))
        scalars.append([[f[name] for name in SCALARS] for f in passes])
        if n % 500 == 0:
            print(f"[{n}/{len(correct)}] features read")
    items = first[["split"]].reset_index()
    data = LoopData(items=items, correct=correct.astype(float) > 0.5, pred=pred, h=np.stack(h),
                    scalars=np.array(scalars, dtype=np.float64), tag=path.name)
    counts = items.groupby(["benchmark", "split"]).size().to_dict()
    print(f"{len(items)} items x {len(Rs)} passes, h {data.h.shape} from {path.name} | {counts}")
    return data
