"""Summaries for the saved-grid loop-cost notebook."""
from pathlib import Path

import pandas as pd


FLOPS_COLUMNS = ["k", "R", "n_input", "flops_prefill", "flops_total"]
TIMING_COLUMNS = [
    "selector", "k", "R", "latency_n", "latency_s", "compression_s",
    "t_vit_ms", "t_prefill_ms", "t_decode_ms",
]


def _require_columns(table: pd.DataFrame, columns: list[str], name: str) -> None:
    """Refuse a saved table that lacks the fields this analysis needs."""
    missing = [column for column in columns if column not in table]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def summarize_loop_flops(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean saved analytic FLOPs per (k, R) from Set-B grid rows."""
    _require_columns(rows, FLOPS_COLUMNS, "Set-B rows")
    if rows.empty:
        raise ValueError("Set-B rows are empty")
    table = rows.copy()
    for column in FLOPS_COLUMNS:
        table[column] = pd.to_numeric(table[column], errors="raise")
    if not table["k"].between(0, 1).all():
        raise ValueError("Set-B k values must be in (0, 1]")
    if not (table["R"] >= 1).all():
        raise ValueError("Set-B R values must be >= 1")
    if not (table[["n_input", "flops_prefill", "flops_total"]] > 0).all().all():
        raise ValueError("Set-B cost-model columns must be positive")
    summary = (
        table.groupby(["k", "R"], as_index=False)
        .agg(
            n_rows=("flops_total", "size"),
            n_input=("n_input", "mean"),
            flops_prefill=("flops_prefill", "mean"),
            flops_total=("flops_total", "mean"),
        )
        .sort_values(["k", "R"])
        .reset_index(drop=True)
    )
    summary["gflops_total"] = summary["flops_total"] / 1e9
    return summary


def load_loop_latency(timing_dir: str | Path, selector: str) -> pd.DataFrame:
    """Load batch-1 timing rows for one selector from grid_timing.csv."""
    path = Path(timing_dir) / "grid_timing.csv"
    table = pd.read_csv(path)
    _require_columns(table, TIMING_COLUMNS, str(path))
    table = table[table["selector"] == selector].copy()
    if table.empty:
        raise ValueError(f"{path} has no rows for selector {selector!r}")
    for column in TIMING_COLUMNS[1:]:
        table[column] = pd.to_numeric(table[column], errors="raise")
    if table.duplicated(["k", "R"]).any():
        raise ValueError(f"{path} has duplicate (k, R) rows for {selector!r}")
    if not table["k"].between(0, 1).all() or not (table["R"] >= 1).all():
        raise ValueError(f"{path} has invalid k or R values")
    if not (table[["latency_n", "latency_s", "t_vit_ms", "t_prefill_ms", "t_decode_ms"]] > 0).all().all():
        raise ValueError(f"{path} has non-positive timing values")
    table["latency_ms"] = 1000 * table["latency_s"]
    return table.sort_values(["k", "R"]).reset_index(drop=True)



