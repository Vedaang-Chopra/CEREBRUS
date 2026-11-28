"""Grounding tables that describe one pass at a time: distributions, AUROC, sink sensitivity, counter examples."""
import numpy as np
import pandas as pd

from adaloop.core.eval.cluster_boot import cluster_bootstrap
from adaloop.core.signals.probe import auroc
from adaloop.orchestration.grounding_data import item_rows

METRICS = ("air", "lift", "align")
SLICE = ["layer", "position", "sinks"]


def boot_rows(stat, part: pd.DataFrame, settings: dict) -> tuple[float, float]:
    """Interval of `stat(row indices of part)`, resampling clusters inside each task."""
    return cluster_bootstrap(stat, part["task"].to_numpy(), part["cluster"].to_numpy(),
                             settings["n_boot"], settings["seed"])


def per_task(part: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Each task's rows, then all of them as POOLED."""
    return [*part.groupby("task"), ("POOLED", part)]


### Step-1:- Distributions of AIR and lift

def distribution_table(table: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Mean and median of AIR and lift per task and pooled, per pass, with intervals."""
    rows = []
    for key, part in table.groupby(SLICE + ["pass"]):
        for task, at in per_task(part):
            for metric in ("air", "lift"):
                use = at.dropna(subset=[metric])
                value = use[metric].to_numpy()
                row = {**dict(zip(SLICE + ["pass"], key)), "task": task, "metric": metric, "n": len(value)}
                if len(value):
                    row["mean"], row["median"] = value.mean(), np.median(value)
                    row["mean_lo"], row["mean_hi"] = boot_rows(lambda i: value[i].mean(), use, settings)
                    row["median_lo"], row["median_hi"] = boot_rows(lambda i: np.median(value[i]), use, settings)
                rows.append(row)
    return pd.DataFrame(rows)


### Step-2:- AUROC for "correct at pass p"

def _auroc_row(use: pd.DataFrame, metric: str, within: bool, settings: dict) -> dict:
    """One AUROC with its interval, and its gap to the box size alone (a bigger box is also easier to hit).

    `within`: the mean of the per task AUROCs over tasks with enough of each class.
    """
    need = settings["min_class"]
    if within:
        counts = use.groupby("task")["correct"].agg(["sum", "count"])
        kept = counts[(counts["sum"] >= need) & (counts["count"] - counts["sum"] >= need)].index
        use = use[use["task"].isin(kept)]
    score, size = use[metric].to_numpy(), use["gold_frac"].to_numpy()
    y, task = use["correct"].to_numpy() == 1, use["task"].to_numpy()
    row = {"n": len(y), "n_pos": int(y.sum()), "n_tasks": use["task"].nunique()}
    if min(y.sum(), (~y).sum()) < need:
        return row

    def stat(i: np.ndarray, values_of: np.ndarray) -> float:
        if not within:
            return auroc(values_of[i], y[i])
        values = [auroc(values_of[i][task[i] == t], y[i][task[i] == t]) for t in np.unique(task)]
        values = [v for v in values if not np.isnan(v)]
        return float(np.mean(values)) if values else float("nan")

    every = np.arange(len(y))
    row["auroc"] = stat(every, score)
    row["lo"], row["hi"] = boot_rows(lambda i: stat(i, score), use, settings)
    row["auroc_size"] = stat(every, size)
    row["minus_size"] = row["auroc"] - row["auroc_size"]
    row["minus_size_lo"], row["minus_size_hi"] = boot_rows(lambda i: stat(i, score) - stat(i, size), use, settings)
    return row


def auroc_table(table: pd.DataFrame, settings: dict, labels: str = "capture") -> pd.DataFrame:
    """Per task, POOLED (tasks mixed) and WITHIN_TASK (mean of task AUROCs), per pass and metric."""
    rows = []
    for key, part in table.groupby(SLICE + ["pass"]):
        for metric in METRICS:
            use = part.dropna(subset=[metric])
            if use.empty:
                continue
            groups = [(task, at, False) for task, at in per_task(use)] + [("WITHIN_TASK", use, True)]
            for task, at, within in groups:
                rows.append({**dict(zip(SLICE + ["pass"], key)), "task": task, "metric": metric, "labels": labels,
                             **_auroc_row(at, metric, within, settings)})
    return pd.DataFrame(rows)


def sensitivity_table(items: list[dict], settings: dict, dropped: set) -> pd.DataFrame:
    """Primary layer, prompt token: lift AUROC under other sink thresholds (the configured one first)."""
    sinks = settings["sinks"]
    out = []
    for mult, frac in [[sinks["mult"], sinks["item_frac"]], *sinks["sensitivity"]]:
        table = pd.DataFrame(item_rows(items, settings, settings["layers"][0], "prompt", mult, frac))
        table = table[(table["sinks"] == "removed") & ~(table["task"] + ":" + table["item_id"]).isin(dropped)]
        scores = auroc_table(table.assign(air=np.nan, align=np.nan), settings)
        n_sinks = table.drop_duplicates(["task", "item_id"]).groupby("task")["n_sinks"].mean()
        out.append(scores.assign(mult=mult, item_frac=frac, mean_sinks=scores["task"].map(n_sinks)))
    return pd.concat(out)


def sink_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per task, layer and position: how often the rule applied, patches removed and gold patches lost."""
    first = table.drop_duplicates(["task", "item_id", "layer", "position"])
    return first.groupby(["task", "layer", "position"], as_index=False).agg(
        n_items=("item_id", "size"), items_with_rule=("sink_rule", "sum"), mean_sinks=("n_sinks", "mean"),
        items_gold_hit=("gold_removed", lambda x: int((x > 0).sum())),
        items_all_gold_removed=("gold_removed", lambda x: int((x == first.loc[x.index, "n_gold"]).sum())))


### Step-5:- Counter examples

def negatives_table(table: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """2 x 2 counts of high / low grounding (lift) against right / wrong, per task and pass."""
    primary = table[(table["layer"] == settings["layers"][0]) & (table["position"] == "prompt")]
    rows = []
    for (handling, p), part in primary.dropna(subset=["lift"]).groupby(["sinks", "pass"]):
        highs = {f"lift > {settings['high_lift']:g}": part["lift"] > settings["high_lift"],
                 "lift > task median": part["lift"] > part.groupby("task")["lift"].transform("median")}
        for name, high in highs.items():
            for task, at in per_task(part):
                h, right = high.loc[at.index], at["correct"] == 1
                rows.append({"sinks": handling, "pass": p, "high_means": name, "task": task, "n": len(at),
                             "high_right": int((h & right).sum()), "high_wrong": int((h & ~right).sum()),
                             "low_right": int((~h & right).sum()), "low_wrong": int((~h & ~right).sum())})
    return pd.DataFrame(rows)
