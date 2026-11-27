"""Extra grid folders pooled into controller training (`ctrl["pool"]`, configs/controller.yaml). No GPU, no weights.

Their ctrl_train items join ctrl_train (ctrl_val is carved from them like from the main grid, by image); their dev items
are renamed `extra_dev` and only ever reported apart.
"""
from pathlib import Path

import pandas as pd

from adaloop.core.controller.fit_split import carve_val
from adaloop.core.controller.pool import EXTRA_DEV, check_graded, pooled
from adaloop.orchestration.features import load_features
from adaloop.orchestration.item_images import FILE as IMAGES_FILE
from adaloop.orchestration.item_images import read_item_images

ITEM = ["benchmark", "item_id"]


def pool_folders(cfg: dict, ctrl: dict, root: str | Path) -> list[Path]:
    """The folders of `pool.folders` (paths or globs under mvp.yaml's out_dir), sorted."""
    base = Path(root) / cfg["out_dir"]
    out: list[Path] = []
    for pattern in ctrl.get("pool", {}).get("folders") or []:
        found = sorted(path for path in base.glob(pattern) if path.is_dir())
        if not found:
            raise ValueError(f"pool.folders: nothing matches {pattern!r} under {base}")
        out += [path for path in found if path not in out]
    return out


def _folder_rows(folder: Path, ctrl: dict, main: pd.DataFrame, seen: set) -> tuple[pd.DataFrame, dict]:
    """(main-run rows of one extra folder with `fit_split`, their pass features), checked against the main grid."""
    path = folder / "grid.parquet"
    if not path.is_file():
        raise ValueError(f"no {path}: the folder's grid is not finished (or not merged)")
    rows = pd.read_parquet(path)
    rows = rows[(rows["model_variant"] == ctrl["variant"]) & (rows["rerun_id"] == 0)].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"no main-run rows of variant {ctrl['variant']!r} in {path}")
    splits = ctrl["splits"]
    other = set(rows["split"]) - {splits["train"], splits["dev"]}
    if other:
        raise ValueError(f"{path}: extra folders hold {splits['train']} and {splits['dev']} only, found {sorted(other)}")
    repeated = seen & set(rows["benchmark"])
    if repeated:
        raise ValueError(f"{folder}: benchmark {sorted(repeated)} is already in the main grid or another pooled "
                         "folder (two tags of one dataset?)")
    check_graded(rows, str(path))
    if set(rows["config_hash"]) != set(main["config_hash"]):
        raise ValueError(f"{path}: config_hash {set(rows['config_hash'])} differs from the main grid's "
                         f"{set(main['config_hash'])}")
    if set(zip(rows["k"], rows["R"])) != set(zip(main["k"], main["R"])):
        raise ValueError(f"{path}: its (k, R) cells differ from the main grid's")

    ### Step-1:- ctrl_val by image, as for the main grid; dev gets its own name
    images_path = folder / IMAGES_FILE
    if not images_path.is_file():
        raise ValueError(f"no {images_path}: write it with `api.save_item_images(api.load_extra_train(...), folder)`")
    held = ctrl["ctrl_val"]
    fit = carve_val(rows, read_item_images(images_path), splits["train"], splits["val"], held["image_frac"],
                    held["seed"])
    rows = rows.assign(fit_split=fit.where(rows["split"] != splits["dev"], EXTRA_DEV))

    features = {}
    first = rows.drop_duplicates(ITEM)
    for benchmark, item_id, digest in zip(first["benchmark"], first["item_id"], first["config_hash"]):
        saved = folder / "features" / ctrl["variant"] / digest / f"{benchmark}_{item_id}.pt"
        features[benchmark, item_id] = load_features(saved)
    return rows, features


def load_pool(cfg: dict, ctrl: dict, root: str | Path, main: pd.DataFrame) -> tuple[pd.DataFrame | None, dict]:
    """(rows of all extra folders, their features); (None, {}) when `pool.folders` is empty.

    `main`: the main grid's rows from `load_controller_inputs`. The rows are never part of `main`: only training reads
    them (and the `extra_dev` report).
    """
    if not pooled(ctrl):
        return None, {}
    if "val" not in ctrl["splits"]:
        raise ValueError("pooling needs `splits.val` (ctrl_val)")
    parts, features, seen = [], {}, set(main["benchmark"])
    for folder in pool_folders(cfg, ctrl, root):
        rows, found = _folder_rows(folder, ctrl, main, seen)
        seen |= set(rows["benchmark"])
        parts.append(rows)
        features.update(found)
    table = pd.concat(parts, ignore_index=True)
    sizes = table.drop_duplicates(ITEM).groupby(["benchmark", "fit_split"]).size().unstack(fill_value=0)
    print(f"pooled {len(parts)} extra folders, items per split:\n{sizes.to_string()}")
    return table, features
