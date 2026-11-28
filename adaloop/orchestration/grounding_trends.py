"""Grounding tables across passes: change on needs-loop items, and stop rules at equal mean passes."""
import numpy as np
import pandas as pd

from adaloop.core.controller.grounding_stop import cross_fit_stops, fixed_mix
from adaloop.core.signals.patterns import stop_when_stable
from adaloop.orchestration.grounding_scores import METRICS, SLICE, boot_rows, per_task

### Step-3:- Does grounding rise more on items a later pass fixes?

def needs_loop(correct: pd.DataFrame) -> pd.Series:
    """True per item that is wrong at some pass and right at a later one. `correct`: (items, passes) of 0 / 1."""
    values = correct.to_numpy().astype(bool)
    was_wrong = np.maximum.accumulate(~values, axis=1)  # wrong at this pass or earlier
    return pd.Series((values[:, 1:] & was_wrong[:, :-1]).any(axis=1), index=correct.index)


def _group_rows(part: pd.DataFrame, settings: dict) -> list[dict]:
    """Mean per item change of each group, then needs_loop minus others."""
    delta = part["delta"].to_numpy()
    masks = {"needs_loop": part["needs"].to_numpy(), "others": ~part["needs"].to_numpy(),
             "always_right": (part["n_right"] == part["n_passes"]).to_numpy(),
             "never_right": (part["n_right"] == 0).to_numpy()}
    rows = []
    for group, mask in masks.items():
        use = part[mask]
        row = {"group": group, "n": len(use)}
        if len(use):
            value = use["delta"].to_numpy()
            row["mean_change"], row["n_up"] = value.mean(), int((value > 0).sum())
            row["lo"], row["hi"] = boot_rows(lambda i: value[i].mean(), use, settings)
        rows.append(row)

    task = part["task"].to_numpy()

    def gap(i: np.ndarray, tasks_apart: bool) -> float:
        groups = [i[task[i] == t] for t in np.unique(task)] if tasks_apart else [i]
        gaps = [delta[g][masks["needs_loop"][g]].mean() - delta[g][masks["others"][g]].mean()
                for g in groups if masks["needs_loop"][g].any() and masks["others"][g].any()]
        return float(np.mean(gaps)) if gaps else float("nan")

    every = np.arange(len(part))
    names = {"needs_minus_others": False}
    if part["task"].nunique() > 1:
        names["needs_minus_others_within_task"] = True
    for name, apart in names.items():
        low, high = boot_rows(lambda i: gap(i, apart), part, settings)
        rows.append({"group": name, "n": len(part), "mean_change": gap(every, apart), "lo": low, "hi": high})
    return rows


def change_table(table: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Per item change of each metric between two passes, by group (needs_loop from the capture's own grades)."""
    rows = []
    for key, part in table.groupby(SLICE):
        wide = part.pivot(index=["task", "cluster", "item_id"], columns="pass", values=["correct", *METRICS])
        info = pd.DataFrame({"needs": needs_loop(wide["correct"]), "n_right": wide["correct"].sum(axis=1),
                             "n_passes": wide["correct"].shape[1]})
        for metric in METRICS:
            for first, last in settings["change_passes"]:
                delta = (wide[metric][last] - wide[metric][first]).astype(float)
                data = info.assign(delta=delta).dropna(subset=["delta"]).reset_index()
                if data.empty:
                    continue
                for task, at in per_task(data):
                    rows += [{**dict(zip(SLICE, key)), "metric": metric, "from_pass": first, "to_pass": last,
                              "task": task, **row} for row in _group_rows(at.reset_index(drop=True), settings)]
    return pd.DataFrame(rows)


### Step-4:- Stop rules compared at equal mean passes

def _task_stops(part: pd.DataFrame, settings: dict) -> dict:
    """{(rule, target): (per item correct, stopping pass, equal cost fixed mix)} of one task."""
    wide = part.pivot(index=["cluster", "item_id"], columns="pass", values=["correct", "pred", *METRICS])
    correct = wide["correct"].to_numpy().astype(float)  # (N, P)
    clusters = wide.index.get_level_values("cluster").to_numpy()
    pred = wide["pred"].copy()
    for p in pred.columns:  # no parsed answer never counts as a repeat
        pred[p] = pred[p].where(pred[p].notna(), f"<none {p}>")
    repeat = stop_when_stable(pred).to_numpy().astype(int)
    stops = {("repeat", "-"): repeat}
    for metric in settings["stop"]["metrics"]:
        values = wide[metric].to_numpy().astype(float)
        for target in settings["stop"]["targets"]:
            wanted = repeat if target == "repeat" else float(target)
            stops[metric, str(target)] = cross_fit_stops(values, clusters, wanted)
    base = {"task": part["task"].iloc[0], "cluster": clusters}
    out = {}
    for key, stop in stops.items():
        got = correct[np.arange(len(correct)), stop - 1]
        out[key] = pd.DataFrame({**base, "correct": got, "passes": stop, "mix": fixed_mix(correct, stop.mean())})
    for R in range(1, correct.shape[1] + 1):
        out["fixed", str(R)] = pd.DataFrame({**base, "correct": correct[:, R - 1], "passes": R,
                                             "mix": correct[:, R - 1]})
    return out


def _stop_row(use: pd.DataFrame, settings: dict) -> dict:
    gain = 100 * (use["correct"] - use["mix"]).to_numpy()
    acc = 100 * use["correct"].to_numpy()
    row = {"n": len(use), "accuracy": acc.mean(), "mean_passes": use["passes"].mean(),
           "fixed_mix_accuracy": 100 * use["mix"].mean(), "gain": gain.mean()}
    row["accuracy_lo"], row["accuracy_hi"] = boot_rows(lambda i: acc[i].mean(), use, settings)
    row["gain_lo"], row["gain_hi"] = boot_rows(lambda i: gain[i].mean(), use, settings)
    return row


def stop_table(table: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Accuracy and passes per rule; `gain` is against the fixed-R mix of equal mean passes (points).

    "<metric> minus repeat": the difference of the two rules' gains, i.e. the comparison at equal cost. POOLED joins
    the per task results (thresholds stay per task).
    """
    primary = table[(table["layer"] == settings["layers"][0]) & (table["position"] == "prompt")]
    rows = []
    for handling, part in primary.groupby("sinks"):
        done = {task: _task_stops(at, settings) for task, at in part.groupby("task")}
        keys = list(next(iter(done.values())))
        done["POOLED"] = {k: pd.concat([d[k] for d in list(done.values())], ignore_index=True) for k in keys}
        for task, rules in done.items():
            for (rule, target), use in rules.items():
                rows.append({"sinks": handling, "task": task, "rule": rule, "target": target,
                             **_stop_row(use, settings)})
            repeat = rules["repeat", "-"]
            for metric in settings["stop"]["metrics"]:
                use = rules[metric, "repeat"]
                diff = 100 * ((use["correct"] - use["mix"]) - (repeat["correct"] - repeat["mix"])).to_numpy()
                low, high = boot_rows(lambda i: diff[i].mean(), use, settings)
                rows.append({"sinks": handling, "task": task, "rule": f"{metric} minus repeat", "target": "repeat",
                             "n": len(diff), "gain": diff.mean(), "gain_lo": low, "gain_hi": high,
                             "mean_passes": use["passes"].mean() - repeat["passes"].mean()})
    return pd.DataFrame(rows)
