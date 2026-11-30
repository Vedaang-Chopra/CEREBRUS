"""S14 headroom gate: oracle - best fixed - noise oracle, with the noise taken as the larger of two measurements.

Best fixed is the hull mix of the headline (`hull_mix`); the single best cell (nb08's T2) is printed next to it.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from adaloop.core.controller.baselines import hull_mix
from adaloop.core.cost.flops import REF_R
from adaloop.core.eval.bootstrap import diff_of_means_ci
from adaloop.core.eval.oracle import noise_oracle_gain, oracle_choices
from adaloop.orchestration.analysis import headroom_table

from adaloop.orchestration.results import result_path


def load_batch_rows(cfg: dict, root: str | Path, variant: str, name: str = "grid_main") -> tuple | None:
    """(batch-1 rows, grid-batch rows) of `scripts/mvp.py grid-check`; None with a printed line if they are not there."""
    size = cfg["grid_batch"]["size"]
    folder = result_path(name, root) / f"b1_vs_b{size}"
    paths = [folder / f"b{n}" / "grid.parquet" for n in (1, size)]
    if not all(path.is_file() for path in paths):
        print(f"NOTE batch noise not available (`mvp.py grid-check` rows missing under {folder}): re-run noise only")
        return None
    return tuple(rows[(rows["model_variant"] == variant) & (rows["rerun_id"] == 0) & (rows["split"] == "dev")]
                 for rows in map(pd.read_parquet, paths))


def batch_noise(b1: pd.DataFrame, bn: pd.DataFrame, benchmark: str | None, frac: float) -> dict:
    """Noise oracle between batch 1 and the grid batch, on the items and cells Step-2b ran, per item in points.

    `at_cap`: under mean FLOPs <= frac x cost_ref (None if these few cells cannot fit it); `uncapped`: free choice.
    Limit: Step-2b has two cells (k = 25% and 100% at R = 3) on dev items, so the oracle has far fewer lucky picks
    than over the 15 cells of the grid; this number can understate the batch noise of the grid oracle.
    `benchmark` None: the items of all benchmarks together.
    """
    from adaloop.orchestration.cell_policies import cell_arrays, grid_cells

    on = ["benchmark", "item_id", "k", "R"]
    first = b1 if benchmark is None else b1[b1["benchmark"] == benchmark]
    pair = first.merge(bn[on + ["correct"]], on=on, suffixes=("", "_bn"), validate="one_to_one")
    if pair.empty or (1.0, REF_R) not in grid_cells(pair):
        raise ValueError(f"{benchmark}: Step-2b rows of the two batch sizes do not match, or lack k=1 R={REF_R}")
    cells = grid_cells(pair)
    _, values, costs, cost_ref = cell_arrays(pair, "dev", cells)
    _, again, _, _ = cell_arrays(pair.drop(columns="correct").rename(columns={"correct_bn": "correct"}), "dev", cells)
    out = {"n": len(values), "cells": len(cells)}
    for name, cap in (("at_cap", frac * cost_ref.mean()), ("uncapped", np.inf)):
        gain = noise_oracle_gain(values, costs, again, costs, cap)
        out[name] = None if gain is None else 100.0 * gain
    return out


def rerun_noise(rows: pd.DataFrame, variant: str, benchmark: str | None, frac: float) -> np.ndarray | None:
    """Per re-run item the noise-oracle gain in points, over all cells (as `headroom_table` computes it).

    `benchmark` None: the re-run items of all benchmarks together.
    """
    part = rows[rows["model_variant"] == variant]
    if benchmark is not None:
        part = part[part["benchmark"] == benchmark]
    from adaloop.orchestration.cell_policies import cell_arrays, grid_cells

    again = part[part["rerun_id"] == 1]
    if again.empty:
        return None
    first = part[part["rerun_id"] == 0].merge(again[["benchmark", "item_id"]].drop_duplicates(), on=["benchmark", "item_id"])
    cells = grid_cells(first)
    # re-run items come from several splits: they are pooled under one name for the arrays
    (_, values, costs, cost_ref), (_, values_again, costs_again, _) = (
        cell_arrays(run.assign(split="dev"), "dev", cells) for run in (first, again))
    gain = noise_oracle_gain(values, costs, values_again, costs_again, frac * cost_ref.mean())
    return None if gain is None else 100.0 * gain


def noise_pending(rows: pd.DataFrame, variant: str, benchmark: str | None) -> bool:
    """True while the benchmark (None: any benchmark of the grid) has no re-run rows, so its noise is unknown."""
    part = rows[rows["model_variant"] == variant]
    if benchmark is not None:
        part = part[part["benchmark"] == benchmark]
    return bool(set(part["benchmark"]) - set(part.loc[part["rerun_id"] == 1, "benchmark"]))


def _collapse_flag(flags: pd.Series, k0: float, lam: float) -> bool | float:
    """Collapse flag for a controller point, or NaN when no diagnostic row was saved."""
    return bool(flags.loc[(k0, lam)]) if (k0, lam) in flags.index else np.nan


def headroom_gate(cfg: dict, root: str | Path, variant: str = "base", name: str = "grid_main",
                  file: str = "grid.parquet") -> pd.DataFrame:
    """Per benchmark at `headroom.headline_frac`: headroom = oracle - best_fixed - max(re-run noise, batch noise).

    Dev numbers (`cfg["headroom"]`). `best_fixed` is the hull mix built per benchmark with the headline's data rules:
    accuracy from ctrl_train, costs of the report items, at mean FLOPs = the cap (above its most accurate cell it costs
    less). `headroom`, its CI and `met` use it. `best_fixed_cell`, `headroom_cell`, ... are the same with the single best
    cell <= cap, as in nb08 (T2). Both noise numbers are listed; the batch noise is the at-cap value, or the uncapped
    one when the two Step-2b cells cannot fit the cap (`noise_source` says which was used).
    Without re-run rows `noise_source` is "noise pending": noise_used and headroom are NaN and `met` is None.
    """
    settings = cfg["headroom"]
    frac, split = settings["headline_frac"], settings["report_split"]
    grid = pd.read_parquet(result_path(name, root) / file)  # main and re-run rows
    rows = grid[grid["split"] != "test"]  # this gate is a dev measurement
    table = headroom_table(rows, cfg, variant)
    table = table[np.isclose(table["cap_frac"], frac)]
    batch = load_batch_rows(cfg, root, variant, name)
    main = rows[(rows["model_variant"] == variant) & (rows["rerun_id"] == 0)]
    out = []
    for row in table.itertuples():
        from adaloop.orchestration.cell_policies import cell_arrays, grid_cells

        bench = main[main["benchmark"] == row.benchmark]
        cells = grid_cells(bench)
        _, select_values, _, _ = cell_arrays(bench, settings["select_split"], cells)
        _, values, costs, cost_ref = cell_arrays(bench, split, cells)
        cap = frac * cost_ref.mean()
        ### Step-1:- Noise: the larger of the two measurements
        pending = noise_pending(rows, variant, row.benchmark)
        gain = rerun_noise(rows, variant, row.benchmark, frac)
        record = {"benchmark": row.benchmark, "cap_frac": frac, "oracle": row.oracle, "best_fixed": np.nan,
                  "best_fixed_cell": row.best_fixed, "noise_rerun": row.noise_oracle, "noise_batch_at_cap": np.nan,
                  "noise_batch_uncapped": np.nan, "n_batch": 0, "noise_used": row.noise_oracle,
                  "noise_source": "noise pending" if pending else "none" if gain is None else "re-run"}
        if batch is not None:
            noise = batch_noise(*batch, row.benchmark, frac)
            record["n_batch"] = noise["n"]
            for key in ("at_cap", "uncapped"):
                if noise[key] is not None:
                    record[f"noise_batch_{key}"] = noise[key].mean()
            key = "at_cap" if noise["at_cap"] is not None else "uncapped"
            # while the re-run is pending the batch noise is listed but not used: the noise is the larger of the two
            if not pending and (gain is None or noise[key].mean() > gain.mean()):
                gain = noise[key]
                record.update(noise_used=gain.mean(), noise_source=f"batch ({key})")
        ### Step-2:- Headroom over the hull mix and over the single cell
        picks = oracle_choices(values, costs, cap)
        weights = hull_mix(select_values, costs, cap)
        fixed = {"": None if weights is None else values @ weights,
                 "_cell": None if np.isnan(row.best_fixed) else values[:, cells.index((row.best_k, row.best_R))]}
        if weights is not None:
            record["best_fixed"] = 100.0 * fixed[""].mean()
        for suffix, scores in fixed.items():
            head = low = high = np.nan
            if scores is not None and picks is not None and gain is not None:
                gap = 100.0 * (values[np.arange(len(values)), picks] - scores)
                head, low, high = diff_of_means_ci(gap, gain, settings["n_boot"], cfg["splits"]["seed"])
            record.update({f"headroom{suffix}": head, f"headroom{suffix}_low": low, f"headroom{suffix}_high": high,
                           f"met{suffix}": None if pending else bool(head >= settings["min_pts"])})
        record["split"] = f"{split} (optimistic: not the test split)"
        out.append(record)
    return pd.DataFrame(out)


def headroom_by_lambda(policy: pd.DataFrame, collapse: pd.DataFrame, cfg: dict, ctrl: dict,
                       root: str | Path) -> pd.DataFrame:
    """For every controller point (k0, lambda) on dev, what there was to gain at the cost it spent (points).

    best_fixed: the hull mix of fixed cells (hull from the train split) at the point's mean cost; above the dearest
    cell it stays there. oracle: per-item best cell with mean cost <= the point's (a look path costs more than the cell
    that answers it, so this also bounds the tree). noise: the larger of the re-run and batch noise oracle at that
    cost, as in `headroom_gate`. headroom = oracle - best_fixed - noise; gain = controller - best_fixed. Items of the
    benchmarks are pooled, like the headline (equal counts). `policy`: policy_eval rows; `collapse`: `collapse_table`.
    While any benchmark lacks re-run rows: noise_status "noise pending", noise and headroom NaN.
    """
    from adaloop.orchestration.cell_policies import cell_arrays, grid_cells

    split, variant = ctrl["splits"]["dev"], ctrl["variant"]
    result_name = ctrl.get("result_name", "grid_main")
    grid = pd.read_parquet(result_path(result_name, root) / ctrl.get("grid_file", "grid.parquet"))
    rows = grid[grid["split"] != "test"]
    main = rows[(rows["model_variant"] == variant) & (rows["rerun_id"] == 0)]
    cells = grid_cells(main)
    _, select_values, _, _ = cell_arrays(main, ctrl["splits"]["train"], cells)
    _, values, costs, cost_ref = cell_arrays(main, split, cells)
    batch = load_batch_rows(cfg, root, variant, result_name)
    pending = noise_pending(rows, variant, None)
    flags = collapse[collapse["who"] == "controller"].set_index(["k0", "lam"])["collapsed"]
    part = policy[(policy["method"] == "controller") & (policy["split"] == split)]
    out = []
    for (k0, lam), point in part.groupby(["k0", "lam"]):
        frac = point["flops_total"].mean() / point["cost_ref"].mean()
        cap = frac * cost_ref.mean()
        weights = hull_mix(select_values, costs, min(cap, costs.mean(axis=0).max()))
        picks = oracle_choices(values, costs, cap)
        noises = [rerun_noise(rows, variant, None, frac)]
        if batch is not None:
            found = batch_noise(*batch, None, frac)
            noises.append(found["at_cap"] if found["at_cap"] is not None else found["uncapped"])
        noise = np.nan if pending else max((gain.mean() for gain in noises if gain is not None), default=np.nan)
        best = np.nan if weights is None else 100.0 * (values @ weights).mean()
        oracle = np.nan if picks is None else 100.0 * values[np.arange(len(values)), picks].mean()
        accuracy = 100.0 * point["correct"].mean()
        out.append({"k0": k0, "lam": lam, "cost_frac": frac, "controller": accuracy, "best_fixed": best,
                    "oracle": oracle, "noise": noise, "noise_status": "noise pending" if pending else "measured", "headroom": oracle - best - noise, "gain": accuracy - best,
                    "collapsed": _collapse_flag(flags, k0, lam)})
    return pd.DataFrame(out)

