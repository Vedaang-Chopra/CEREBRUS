"""CPU checks for the headline-table helpers on a tiny synthetic rows table."""
import pandas as pd

from adaloop.analysis.setb_tables import macro_cells, paired_macro_diff, prereg_verdict, rerun_spread, setb_rows


def _rows() -> pd.DataFrame:
    rows = []
    for ds in ("a", "b"):
        for i in range(4):
            for method, k, R, correct, vit in (("none", 1.0, 3, 1, 10e9), ("lowres", 0.5, 3, i % 2, 4e9),
                                               ("divprune", 0.5, 1, 0, None)):
                rows.append({"dataset": ds, "item_id": str(i), "split": "dev", "rerun_id": 0, "method": method,
                             "k": k, "R": R, "correct": correct, "pred": "x", "flops_vit": vit, "flops_total": 20e9})
    rows.append({"dataset": "a", "item_id": "9", "split": "dev", "rerun_id": 0, "method": "none", "k": 1.0, "R": 3,
                 "correct": 1, "pred": "x", "flops_vit": 10e9, "flops_total": 20e9})  # not a Set-B item
    return pd.DataFrame(rows)


def test_setb_restricts_items_and_fills_vision_flops():
    rows = setb_rows(_rows(), ("lowres", 0.5, 3))
    assert len(rows[["dataset", "item_id"]].drop_duplicates()) == 8, "only the reference cell's items are kept"
    cells = macro_cells(rows, min_datasets=2).set_index("method")
    assert cells.loc["divprune", "gflops_vit"] == 10.0, "post-encoder vision cost = full-image cost"
    assert cells.loc["lowres", "acc"] == 50.0 and cells.loc["none", "acc"] == 100.0


def test_paired_diff_and_verdict():
    rows = setb_rows(_rows(), ("lowres", 0.5, 3))
    d = paired_macro_diff(rows, ("lowres", 0.5, 3), ("none", 1.0, 3), n_boot=200, seed=0)
    assert d["diff_pts"] == -50.0 and d["ci_low"] <= -50.0 <= d["ci_high"] and d["n_pairs"] == 8
    verdict = prereg_verdict(pd.DataFrame([d]), macro_cells(rows, 2), ("none", 1.0, 3), margin_pts=2.0)
    assert not verdict[["pass_abs_point", "pass_rel_point", "pass_abs_ci_bound"]].any(axis=None)


def test_rerun_spread_counts_flips():
    rows = _rows()
    rerun = rows[rows["method"] == "none"].assign(rerun_id=1, correct=0)
    spread = rerun_spread(pd.concat([rows, rerun]), "none", 1.0)
    assert spread.loc[0, "correct_flip_pct"] == 100.0 and spread.loc[0, "answer_flip_pct"] == 0.0
