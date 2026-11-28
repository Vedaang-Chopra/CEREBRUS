"""The saved grids with pass features as stop-gate arrays: main grid, extra sets, gate_train sources. No GPU."""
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


def _read_rows(folder: Path, name: str, gate: dict, variant: str) -> pd.DataFrame:
    """Main-run grid rows of one folder with its name; test rows are refused before anything looks at them."""
    file = folder / ("grid.parquet" if (folder / "grid.parquet").is_file() else "grid_partial.parquet")
    rows = pd.read_parquet(file, filters=[("split", "!=", "test")])
    rows = rows[(rows["model_variant"] == variant) & (rows["rerun_id"] == 0)].reset_index(drop=True)
    expected = gate["other_hash"].get(name, gate["config_hash"])
    if set(rows["config_hash"]) != {expected}:
        raise ValueError(f"{file}: config_hash {set(rows['config_hash'])}, expected {expected}")
    return rows.assign(folder=str(folder))


def _load_features(rows: pd.DataFrame, variant: str) -> dict:
    """{(benchmark, item_id): pass features} of every item of `rows`, from the folder its rows came from."""
    items = rows.drop_duplicates(ITEM)
    return {(b, i): load_features(Path(folder) / "features" / variant / digest / f"{b}_{i}.pt")
            for b, i, folder, digest in items[[*ITEM, "folder", "config_hash"]].itertuples(index=False)}


def _train_rows(folder: Path, name: str, held: pd.DataFrame | None, gate: dict, variant: str) -> pd.DataFrame | None:
    """The rows one gate_train source adds to `held` (the extra folder's rows of the same set, or None).

    items.json lists the items run into this folder and those it reuses from the extra folder; both must be there.
    An item the extra folder already holds is read from there (it has every k).
    """
    plan = folder / "items.json"
    if not plan.is_file():
        print(f"{folder}: no items.json, source left out (its job did not get that far)")
        return None
    info = json.loads(plan.read_text())
    have = set() if held is None else set(held.loc[held["split"] == "ctrl_train", "item_id"])
    if set(info["reused"]) - have:
        raise ValueError(f"{folder}: {len(set(info['reused']) - have)} reused items are not ctrl_train rows of the "
                         "extra folder: pull its full grid.parquet and features")
    if not info["run"]:
        return None
    if not (folder / "grid.parquet").is_file():
        raise ValueError(f"{folder}: no grid.parquet, the source is not finished")
    rows = _read_rows(folder, name, gate, variant)
    if set(info["run"]) - set(rows["item_id"]):
        raise ValueError(f"{folder}: {len(set(info['run']) - set(rows['item_id']))} planned items have no rows")
    if set(rows["split"]) != {"ctrl_train"}:
        raise ValueError(f"{folder}: expected ctrl_train rows only, found {sorted(set(rows['split']))}")
    return rows[~rows["item_id"].isin(have)]


def _main_parts(rows: pd.DataFrame, ctrl: dict, root: Path) -> tuple[pd.DataFrame, str]:
    """(rows with `group` = image id and `part`) of the main grid: ctrl_train, its held-out images, dev."""
    held, splits = ctrl["ctrl_val"], ctrl["splits"]
    images = json.loads((root / held["item_images"]).read_text())
    fit = carve_val(rows, images, splits["train"], splits["val"], held["image_frac"], held["seed"])
    part = fit.map({splits["train"]: "train", splits["val"]: "val", splits["dev"]: "report"})
    group = [images[b][i] for b, i in zip(rows["benchmark"], rows["item_id"])]
    return rows.assign(part=part, group=group), "image id"


def _extra_groups(rows: pd.DataFrame, name: str, split: str, gate: dict, root: Path) -> tuple[list[str], str]:
    """The image group of every row (all of manifest split `split`) of one set, and how it is known.

    The rows do not name their image. When the manifest's split has one image per question, the item is the image;
    CLEVR ids contain the image name, AndroidControl ids the episode; otherwise items with the same vision grid size
    are kept together, which may join different images but can never separate two questions of one image.
    """
    ids = list(rows["item_id"])
    if name == "androidcontrol":
        return [i.rsplit("_", 1)[0] for i in ids], "episode in item id"
    if name == "muirbench":
        return ids, "one image set per question"
    path = root / gate["manifest"].format(name=name)
    manifest = json.loads(path.read_text()) if path.is_file() else {"splits": {}, "images": {}}
    listed = manifest["splits"].get(split, [])
    if set(ids) <= set(listed) and len(listed) == len(manifest["images"].get(split, [])):
        return ids, "one question per image"
    if name == "clevr":
        return [i.rsplit("_", 1)[0] for i in ids], "image name in item id"
    return ["x".join(map(str, hw)) for hw in rows["grid_hw"]], "grid size (superset of image)"


def _extra_parts(rows: pd.DataFrame, name: str, ctrl: dict, gate: dict, root: Path) -> tuple[pd.DataFrame, str]:
    """(rows with `group` and `part`, group rules) of one set. Judge-graded items are never trained on."""
    if set(rows["split"]) - {"dev", "ctrl_train"}:
        raise ValueError(f"{name}: expected dev and ctrl_train rows, found {sorted(set(rows['split']))}")
    judged = (rows["split"] == "ctrl_train") & ((rows["grader"] == "judge") | (name in gate["judge_sets"]))
    rows = rows[~judged]
    parts, rules = [], []
    for split, part in rows.groupby("split"):
        group, rule = _extra_groups(part, name, split, gate, root)
        parts.append(part.assign(group=group))
        rules.append(rule)
    rows = pd.concat(parts)
    items = rows.drop_duplicates("item_id").set_index("item_id")
    train = items[items["split"] == "ctrl_train"]
    if name in gate["judge_sets"]:
        part = pd.Series("judge", index=items.index)
    elif len(train):  # ctrl_train -> train and val by image; dev (other images) is all report
        held = ctrl["ctrl_val"]
        carved = split_by_group(train["group"], {"train": 1 - held["image_frac"], "val": held["image_frac"]},
                                held["seed"])
        part = pd.Series("report", index=items.index)
        part[carved.index] = carved
    else:
        fracs = {p: gate["extra_split"][p] for p in ("train", "val", "report")}
        part = split_by_group(items["group"], fracs, gate["extra_split"]["seed"])
    return rows.assign(part=rows["item_id"].map(part)), " / ".join(dict.fromkeys(rules))


def load_gate_grids(cfg: dict, ctrl: dict, gate: dict, root: str | Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """(grid rows of every source with `part` and `group`, features, one summary row per task).

    Sources: the main grid, the extra folders, and the gate_train folders (if there), which add training items.
    """
    root, base, variant = Path(root), Path(root) / cfg["out_dir"], ctrl["variant"]
    sets: dict[str, list[pd.DataFrame]] = {}
    for folder in sorted(p for p in (base / gate["extra_folders"]).iterdir() if p.is_dir()):
        sets[folder.name] = [_read_rows(folder, folder.name, gate, variant)]
    if (base / gate["train_folder"]).is_dir():
        for folder in sorted(p for p in (base / gate["train_folder"]).iterdir() if p.is_dir()):
            held = sets[folder.name][0] if folder.name in sets else None
            rows = _train_rows(folder, folder.name, held, gate, variant)
            if rows is not None:
                sets.setdefault(folder.name, []).append(rows)

    main = _read_rows(base / gate["main_folder"], gate["main_folder"], gate, variant)
    main, rule = _main_parts(main, ctrl, root)
    tables, rules = [main], {task: rule for task in main["benchmark"].unique()}
    for name, found in sets.items():
        rows = pd.concat(found, ignore_index=True)
        if name in gate["clean_sets"]:
            rows = add_correct_clean(rows)
            rows["correct"] = rows["correct_clean"]
        rows, rule = _extra_parts(rows, name, ctrl, gate, root)
        tables.append(rows)
        rules.update({task: rule for task in rows["benchmark"].unique()})
    grid = pd.concat(tables, ignore_index=True)
    check_graded(grid, "the stop-gate grids")
    return grid, _load_features(grid, variant), _summary(grid, rules, gate)


def _summary(grid: pd.DataFrame, rules: dict, gate: dict) -> pd.DataFrame:
    """One row per task: its folders, items per part, items with the low-k cells and how it is graded."""
    rows = []
    for task, part in grid.groupby("benchmark", sort=False):
        items = part.drop_duplicates("item_id")
        counts = items["part"].value_counts()
        folders = sorted({"/".join(Path(f).parts[-2:]) if Path(f).name != gate["main_folder"] else Path(f).name
                          for f in items["folder"]})
        rows.append({"task": task, "source": " + ".join(folders), "items": len(items),
                     "groups": items["group"].nunique(), "group_rule": rules[task],
                     **{p: int(counts.get(p, 0)) for p in PARTS},
                     "items_low_k": int(part.loc[part["k"] < 1.0, "item_id"].nunique()),
                     "grader": "relaxed_clean" if task in gate["clean_sets"] else
                     ("llm judge" if task in gate["judge_sets"] else "stored")})
    return pd.DataFrame(rows).sort_values("task", key=lambda t: t.where(~t.isin(gate["main_tasks"]), ""))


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

    The items of k are those with every R at k (and at k = 1, which sets cost_ref): sources run at k = 1 only are in
    k = 1 alone. cost_ref is the item's (k = 1, R = 3) run; costs charge ctrl["features"].
    keys: benchmark, item_id, split (= part), model_variant, group.
    """
    rows = grid.assign(fit_split=grid["part"])
    groups = grid.drop_duplicates(ITEM).set_index(ITEM)["group"]
    R_max = rows["R"].max()
    out = {}
    for k in ks:
        cells = rows[rows["k"] == k].groupby(ITEM)["R"].nunique()
        part = rows[pd.MultiIndex.from_frame(rows[ITEM]).isin(cells[cells == R_max].index)]
        tree = build_tree(part, features, params, ctrl, k0s=[k])
        data = first_branch(tree_data(tree, features, k, ctrl["look"]["k"], list(PARTS)))
        data.keys["group"] = groups.loc[pd.MultiIndex.from_frame(data.keys[ITEM])].to_numpy()
        out[k] = (data, *_answers(part, data.keys, k))
    return out
