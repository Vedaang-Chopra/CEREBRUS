"""The saved grids with pass features as stop-gate arrays: main grid + dev-only extra sets. No GPU, no weights."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adaloop.core.controller.fit_split import carve_val
from adaloop.core.controller.inputs import tree_data
from adaloop.core.controller.pool import check_graded
from adaloop.core.controller.stop_gate import first_branch, split_by_group
from adaloop.core.eval.regrade import add_correct_clean
from adaloop.orchestration.features import load_features
from adaloop.orchestration.tree import build_tree
from adaloop.schemas.cost import CostParams

ITEM = ["benchmark", "item_id"]
PARTS = ("train", "val", "report", "judge")


def _read_folder(folder: Path, gate: dict, variant: str) -> tuple[pd.DataFrame, dict]:
    """(main-run grid rows of one folder, features); refuses test rows before anything else looks at them."""
    file = folder / ("grid.parquet" if (folder / "grid.parquet").is_file() else "grid_partial.parquet")
    rows = pd.read_parquet(file, filters=[("split", "!=", "test")])
    rows = rows[(rows["model_variant"] == variant) & (rows["rerun_id"] == 0)].reset_index(drop=True)
    if set(rows["config_hash"]) != {gate["config_hash"]}:
        raise ValueError(f"{file}: config_hash {set(rows['config_hash'])}, expected {gate['config_hash']}")
    features = {}
    for benchmark, item_id in rows[ITEM].drop_duplicates().itertuples(index=False):
        path = folder / "features" / variant / gate["config_hash"] / f"{benchmark}_{item_id}.pt"
        features[benchmark, item_id] = load_features(path)
    return rows, features


def _main_parts(rows: pd.DataFrame, ctrl: dict, root: Path) -> tuple[pd.DataFrame, str]:
    """(rows with `group` = image id and `part`) of the main grid: ctrl_train, its held-out images, dev."""
    held, splits = ctrl["ctrl_val"], ctrl["splits"]
    images = json.loads((root / held["item_images"]).read_text())
    fit = carve_val(rows, images, splits["train"], splits["val"], held["image_frac"], held["seed"])
    part = fit.map({splits["train"]: "train", splits["val"]: "val", splits["dev"]: "report"})
    group = [images[b][i] for b, i in zip(rows["benchmark"], rows["item_id"])]
    return rows.assign(part=part, group=group), "image id"


def _extra_groups(rows: pd.DataFrame, name: str, gate: dict, root: Path) -> tuple[list[str], str]:
    """The image group of every row of a dev-only set, and how it is known.

    The rows do not name their image. When the manifest's dev split has one image per question, the item is the image;
    CLEVR ids contain the image name; otherwise items with the same vision grid size are kept together, which may join
    different images but can never separate two questions of one image.
    """
    manifest = json.loads((root / gate["manifest"].format(name=name)).read_text())
    if len(manifest["splits"]["dev"]) == len(manifest["images"]["dev"]):
        return list(rows["item_id"]), "one question per image"
    if name == "clevr":
        return [i.rsplit("_", 1)[0] for i in rows["item_id"]], "image name in item id"
    return ["x".join(map(str, hw)) for hw in rows["grid_hw"]], "grid size (superset of image)"


def _extra_parts(rows: pd.DataFrame, name: str, gate: dict, root: Path) -> tuple[pd.DataFrame, str]:
    """(rows with `group` and `part`) of one dev-only set; judge-graded sets are never trained on."""
    if set(rows["split"]) != {"dev"}:
        raise ValueError(f"{name}: expected dev items only, found {sorted(set(rows['split']))}")
    group, rule = _extra_groups(rows, name, gate, root)
    rows = rows.assign(group=group)
    if name in gate["judge_sets"]:
        return rows.assign(part="judge"), rule
    first = rows.drop_duplicates("item_id").set_index("item_id")
    fracs = {p: gate["extra_split"][p] for p in ("train", "val", "report")}
    part = split_by_group(first["group"], fracs, gate["extra_split"]["seed"])
    return rows.assign(part=rows["item_id"].map(part)), rule


def load_gate_grids(cfg: dict, ctrl: dict, gate: dict, root: str | Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """(grid rows of every source with `part` and `group`, features, one summary row per task)."""
    root, base = Path(root), Path(root) / cfg["out_dir"]
    folders = [base / gate["main_folder"], *sorted(p for p in (base / gate["extra_folders"]).iterdir() if p.is_dir())]
    tables, features, summary = [], {}, []
    for folder in folders:
        rows, found = _read_folder(folder, gate, ctrl["variant"])
        if folder.name == gate["main_folder"]:
            rows, rule = _main_parts(rows, ctrl, root)
        else:
            if folder.name in gate["clean_sets"]:
                rows = add_correct_clean(rows)
                rows["correct"] = rows["correct_clean"]
            rows, rule = _extra_parts(rows, folder.name, gate, root)
        check_graded(rows, str(folder))
        tables.append(rows)
        features.update(found)
        items = rows.drop_duplicates(ITEM)
        for task, part in items.groupby("benchmark"):
            counts = part["part"].value_counts()
            summary.append({"task": task, "source": folder.name, "items": len(part), "groups": part["group"].nunique(),
                            "group_rule": rule, **{p: int(counts.get(p, 0)) for p in PARTS},
                            "grader": "relaxed_clean" if folder.name in gate["clean_sets"] else
                            ("llm judge" if folder.name in gate["judge_sets"] else "stored")})
    return pd.concat(tables, ignore_index=True), features, pd.DataFrame(summary)


def _answers(rows: pd.DataFrame, keys: pd.DataFrame, k: float) -> tuple[np.ndarray, np.ndarray]:
    """((N, R) answer string equals the previous pass's, (N, R) decode FLOPs of the earlier passes) at keep k."""
    part = rows[rows["k"] == k].set_index(ITEM + ["R"])
    order = pd.MultiIndex.from_frame(keys[ITEM])
    pred = part["pred"].unstack("R").reindex(order).to_numpy(dtype=object)
    decode = part["flops_decode"].unstack("R").reindex(order).to_numpy(dtype=float)
    same = np.zeros(pred.shape, dtype=bool)
    same[:, 1:] = (pred[:, 1:] == pred[:, :-1]) & pd.notna(pred[:, 1:])
    return same, np.cumsum(decode, axis=1) - decode


def build_gate_data(grid: pd.DataFrame, features: dict, params: CostParams, ctrl: dict, ks: list[float]) -> dict:
    """{k: (TreeData of branch 0 at keep k, same-answer (N, R), earlier decode FLOPs (N, R))}.

    Same item order for every k. cost_ref is the item's (k = 1, R = 3) run; costs charge ctrl["features"].
    keys: benchmark, item_id, split (= part), model_variant, group.
    """
    rows = grid.assign(fit_split=grid["part"])
    tree = build_tree(rows, features, params, ctrl, k0s=ks)
    groups = grid.drop_duplicates(ITEM).set_index(ITEM)["group"]
    out = {}
    for k in ks:
        data = first_branch(tree_data(tree, features, k, ctrl["look"]["k"], list(PARTS)))
        data.keys["group"] = groups.loc[pd.MultiIndex.from_frame(data.keys[ITEM])].to_numpy()
        out[k] = (data, *_answers(grid, data.keys, k))
    return out
