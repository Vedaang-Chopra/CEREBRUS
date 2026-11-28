"""Saved grounding captures -> one row per (item, pass, layer, position, sink handling), and the label check."""
import json
from pathlib import Path

import pandas as pd
import torch

from adaloop.core.eval.extra_scorers import grade
from adaloop.core.inspect.grounding import align_score, region_scores, sink_positions

POSITIONS = ("prompt", "answer")  # last prompt token; mean over the steps that predict a number / answer token


def load_captures(folder: str | Path) -> list[dict]:
    """The saved items of `loop_grounding`, sorted by task and item; test items are refused."""
    paths = sorted(Path(folder, "items").glob("*.pt"))
    if not paths:
        raise ValueError(f"no captures under {folder}/items")
    items = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    if any(item["split"] == "test" for item in items):
        raise ValueError(f"{folder} holds test items: the test split stays sealed")
    return sorted(items, key=lambda i: (i["task"], i["item_id"]))


def cluster_id(item: dict, settings: dict) -> str:
    """The episode for step tasks (id `<episode>_<step>`), else the item."""
    own = item["item_id"].rsplit("_", 1)[0] if item["task"] in settings["episode_tasks"] else item["item_id"]
    return f"{item['task']}:{own}"


def position_map(run: dict, layer: int, position: str) -> torch.Tensor:
    """(n_vis,) head-mean attention of one pass at one layer index, scaled to sum 1 over the image."""
    steps = [0] if position == "prompt" else [n for n, role in enumerate(run["predicts_role"]) if role]
    if not steps:
        return torch.full((run["attn_mean"].shape[-1],), float("nan"))
    maps = run["attn_mean"][layer, steps].float()  # (S, n_vis)
    return (maps / maps.sum(dim=1, keepdim=True)).mean(dim=0)


def sink_masks(items: list[dict], settings: dict, layer: int, position: str, mult: float,
               item_frac: float) -> list[torch.Tensor | None]:
    """Per item its sink positions from the other items on the same grid; None when there are too few of them."""
    maps = [torch.stack([position_map(run, layer, position) for run in item["passes"].values()]) for item in items]
    out = []
    for item in items:
        others = [m for other, m in zip(items, maps) if other["grid_hw"] == item["grid_hw"]
                  and cluster_id(other, settings) != cluster_id(item, settings)]
        if len(others) < settings["sinks"]["min_others"]:
            out.append(None)
            continue
        stacked = torch.cat(others)
        out.append(sink_positions(stacked[torch.isfinite(stacked).all(dim=1)], mult, item_frac))
    return out


def item_rows(items: list[dict], settings: dict, layer: int, position: str, mult: float,
              item_frac: float) -> list[dict]:
    """AIR / lift / align of every item and pass at one layer and position, with and without the sinks."""
    rows = []
    for item, sinks in zip(items, sink_masks(items, settings, item_layer(items, layer), position, mult, item_frac)):
        gold = item["box_mask"] > settings["gold_min_coverage"]
        n = item["layers"].index(layer)
        base = {"task": item["task"], "item_id": item["item_id"], "cluster": cluster_id(item, settings),
                "split": item["split"], "layer": layer, "position": position, "gold_frac": float(gold.float().mean()),
                "sink_rule": sinks is not None, "n_sinks": 0 if sinks is None else int(sinks.sum()),
                "gold_removed": 0 if sinks is None else int((gold & sinks).sum()), "n_gold": int(gold.sum())}
        for p, run in item["passes"].items():
            attn = position_map(run, n, position)
            align = (align_score(run["h"][n, 0].float(), run["z_gold"][n].float(), run["z_rest"][n].float())
                     if position == "prompt" else float("nan"))
            for handling, mask in (("removed", sinks), ("kept", None)):
                air, lift = region_scores(attn, gold, mask)
                rows.append({**base, "pass": p, "sinks": handling, "air": air, "lift": lift, "align": align,
                             "correct": int(run["correct"] > 0.5), "pred": run["pred"]})
    return rows


def item_layer(items: list[dict], layer: int) -> int:
    """Index of `layer` in the saved maps (the same for every item)."""
    found = {item["layers"].index(layer) for item in items}
    assert len(found) == 1, f"items saved layer {layer} at different places"
    return found.pop()


def item_table(items: list[dict], settings: dict) -> pd.DataFrame:
    """Every layer and position at the configured sink rule."""
    sinks = settings["sinks"]
    return pd.DataFrame([row for layer in settings["layers"] for position in POSITIONS
                         for row in item_rows(items, settings, layer, position, sinks["mult"], sinks["item_frac"])])


### Label check: are the capture's answers the ones of the saved rows?

def reference_rows(settings: dict, root: Path) -> dict[tuple, dict]:
    """{(task, item_id, R): saved row at k = 1} from each task's own run."""
    out = {}
    for task, own in settings["references"].items():
        path = root / own["rows"]
        if path.suffix == ".parquet":
            records = pd.read_parquet(path).to_dict("records")
        else:  # line by line: pandas would read the item id "9342_0" as the number 93420
            records = [json.loads(line) for line in path.read_text().splitlines()]
        for row in records:
            if row.get("split") == "test":
                raise ValueError(f"{path} holds test rows: the test split stays sealed")
            if row["k"] == 1 and row.get("mode") == own.get("mode") and row.get("rerun_id", 0) == 0:
                out[task, str(row["item_id"]), int(row["R"])] = row
    return out


def label_table(items: list[dict], reference: dict) -> pd.DataFrame:
    """One row per (item, pass): the capture's answer and grade next to the saved row's."""
    rows = []
    for item in items:
        for p, run in item["passes"].items():
            ref = reference.get((item["task"], item["item_id"], p))
            if ref is None:
                raise ValueError(f"{item['task']} {item['item_id']} R={p}: no saved row")
            rows.append({"task": item["task"], "item_id": item["item_id"], "pass": p, "pred": run["pred"],
                         "pred_ref": ref["pred"], "correct": int(run["correct"] > 0.5),
                         "correct_ref": int(ref["correct"] > 0.5),
                         "same_tokens": list(run["token_ids"]) == list(ref["token_ids"]),
                         "ref_batch": int(ref.get("batch_size", 1))})
    return pd.DataFrame(rows)


def task_label_table(folder: Path, settings: dict, root: Path) -> pd.DataFrame:
    """The never / always right items (`h3_tasks`): their "= rows k/5", with the grade where an extra set has it."""
    rows = []
    for path in sorted(folder.glob("items/*.pt")):
        capture = torch.load(path, map_location="cpu", weights_only=True)
        task, saved = capture["benchmark"], {}
        if task in ("screenspot", "docvqa", "chartqa"):  # the sets that disagree; graded with their own grader
            table = pd.read_parquet((root / settings["references"]["screenspot"]["rows"]).parents[1] / task
                                    / "grid_partial.parquet")
            part = table[(table["k"] == 1) & (table["item_id"] == capture["item_id"])]
            saved = {int(r["R"]): r for r in part.to_dict("records")}
        for R, ref_pred in capture["grid_pred"].items():
            pred, ref = capture["preds"][int(R) - 1], saved.get(int(R))
            row = {"task": task, "item_id": capture["item_id"], "pass": int(R), "pred": pred, "pred_ref": ref_pred,
                   "same_pred": pred == ref_pred}
            if ref is not None:
                choices = None if ref["choices"] is None else list(ref["choices"])
                row["correct"] = int(grade(ref["grader"], pred, list(ref["answers"]), choices) > 0.5)
                row["correct_ref"] = int(ref["correct"] > 0.5)
            rows.append(row)
    return pd.DataFrame(rows)


def label_summary(labels: pd.DataFrame) -> pd.DataFrame:
    """Per task and pass (and "all" passes): answers that differ and grades that flip against the saved rows."""
    rows = []
    for task, part in labels.groupby("task"):
        for p, at in [*part.groupby("pass"), ("all", part)]:
            rows.append({"task": task, "pass": p, "n": len(at), "ref_batch": int(at["ref_batch"].max()),
                         "pred_differs": int((at["pred"].fillna("") != at["pred_ref"].fillna("")).sum()),
                         "tokens_differ": int((~at["same_tokens"]).sum()),
                         "right_here_wrong_saved": int(((at["correct"] == 1) & (at["correct_ref"] == 0)).sum()),
                         "wrong_here_right_saved": int(((at["correct"] == 0) & (at["correct_ref"] == 1)).sum()),
                         "acc": 100 * at["correct"].mean(), "acc_saved": 100 * at["correct_ref"].mean()})
    return pd.DataFrame(rows)
