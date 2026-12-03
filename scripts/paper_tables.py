"""Rebuild the paper's headline tables from saved per-item rows (CPU, seconds). Usage: python scripts/paper_tables.py"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from adaloop.analysis.setb_tables import (capability_gains, latency_table, macro_cells, macro_ci, paired_macro_diff,
                                         prereg_verdict, rerun_spread, setb_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/paper_analysis.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())["headline"]
    seed, n_boot = 0, 10000
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)

    all_rows = pd.read_parquet(cfg["rows"])
    rows = setb_rows(all_rows, tuple(cfg["setb_ids"]))
    print(f"Set-B rows: {len(rows)} | datasets: {rows['dataset'].nunique()} | items: {len(rows[['dataset', 'item_id']].drop_duplicates())}")

    cells = macro_ci(rows, macro_cells(rows, cfg["min_datasets"]), n_boot, seed)
    cells.round(2).to_csv(out / "macro_setB_cells.csv", index=False)
    grid = cells.pivot_table(index=["method", "k"], columns="R", values="acc").round(1)
    print(grid.to_string())

    diffs = pd.DataFrame([paired_macro_diff(rows, tuple(a), tuple(b), n_boot, seed) for a, b in cfg["comparisons"]])
    diffs.round(2).to_csv(out / "paired_differences.csv", index=False)
    print(diffs.round(2).to_string(index=False))

    base = tuple(cfg["baseline"])
    cand = pd.DataFrame([paired_macro_diff(rows, tuple(c), base, n_boot, seed) for c in cfg["prereg_candidates"]])
    verdict = prereg_verdict(cand, cells, base, cfg["prereg_margin_pts"])
    verdict.round(2).to_csv(out / "prereg_verdict.csv", index=False)
    print(verdict.round(2).to_string(index=False))
    spread = rerun_spread(all_rows, "none", 1.0)
    spread.round(2).to_csv(out / "rerun_spread.csv", index=False)
    print(spread.round(2).to_string(index=False))
    gains = pd.concat([capability_gains(rows, tuple(a), tuple(b), n_boot, seed).assign(comparison=name)
                       for name, (a, b) in cfg["capability_comparisons"].items()])
    gains.round(2).to_csv(out / "capability_gains.csv", index=False)
    print(gains.round(2).to_string(index=False))
    latency_table(all_rows, "exp_latency").round(3).to_csv(out / "latency_b1.csv", index=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
