"""Multi-turn report from saved rows (CPU): accuracy, FLOPs and KV cache per turn, conversation against single turns."""
from pathlib import Path

import pandas as pd

from adaloop.orchestration.multiturn_check import MODES, read_turn_rows
from utils.hashing import config_hash

REFEED, CACHED = "measured (re-feed)", "analytic cached (image prefilled once)"


def load_turns(run_dir: str | Path, cfg: dict) -> pd.DataFrame:
    """Rows of this config in a multi-turn folder, only conversations with all turns in both modes of a cell."""
    rows = pd.DataFrame(read_turn_rows(run_dir, config_hash(cfg)))
    if rows.empty:
        raise ValueError(f"no rows of config {config_hash(cfg)} in {run_dir}")
    per_conversation = rows.groupby(["k", "R", "conversation_id"]).turn.transform("size")
    full = per_conversation == len(MODES) * rows.turn.max()
    if not full.all():
        print(f"left out {int((~full).sum())} rows of conversations not finished in both modes")
    if not full.any():
        raise ValueError(f"no conversation of {run_dir} is finished in both modes")
    return rows[full].reset_index(drop=True)


def multiturn_accuracy(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per k, R, turn: accuracy (%) of both modes and their difference in points."""
    table = rows.groupby(["k", "R", "turn", "mode"]).correct.mean().unstack("mode") * 100
    table.columns = [f"acc_{mode}" for mode in table.columns]
    table["multi_minus_single"] = table["acc_multi"] - table["acc_single"]
    table.insert(0, "n", rows[rows["mode"] == "multi"].groupby(["k", "R", "turn"]).size())
    return table.reset_index()


def multiturn_cost(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per k, R, turn: mean GFLOPs (turn and cumulative), KV MB, and how many times more single turns cost.

    `multi` is given twice, as "measured (re-feed)" (what ran) and "analytic cached (image prefilled once)" (accounting
    for a carried cache); `single` is what ran. saving = cumulative single / cumulative multi.
    """
    keys = ["k", "R", "turn"]
    multi = rows[rows["mode"] == "multi"]
    single = rows[rows["mode"] == "single"].groupby(keys)
    means = multi.groupby(keys)
    table = pd.DataFrame({"n_input": means.n_input.mean()})
    for label, kind in ((REFEED, "refeed"), (CACHED, "cached")):
        table[f"multi GFLOPs {label}"] = means[f"flops_total_{kind}"].mean() / 1e9
        table[f"multi cumulative GFLOPs {label}"] = means[f"cum_flops_total_{kind}"].mean() / 1e9
        table[f"multi KV MB {label}"] = means[f"kv_mb_{kind}"].mean()
    table["single GFLOPs"] = single.flops_total_refeed.mean() / 1e9
    table["single cumulative GFLOPs"] = single.cum_flops_total_refeed.mean() / 1e9
    table["single KV MB"] = single.kv_mb_refeed.mean()
    for label in (REFEED, CACHED):
        table[f"saving {label}"] = table["single cumulative GFLOPs"] / table[f"multi cumulative GFLOPs {label}"]
    exact = multi[multi.history_exact.notna()]
    table["history_exact_pct"] = 100 * exact.history_exact.astype(float).groupby([exact[key] for key in keys]).mean()
    return table.reset_index()


def multiturn_report(run_dir: str | Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(accuracy, cost) tables of a run folder, also saved there as CSV."""
    rows = load_turns(run_dir, cfg)
    accuracy, cost = multiturn_accuracy(rows), multiturn_cost(rows)
    accuracy.to_csv(Path(run_dir) / "multiturn_accuracy.csv", index=False)
    cost.to_csv(Path(run_dir) / "multiturn_cost.csv", index=False)
    return accuracy, cost
