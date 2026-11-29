"""Loop-cost summaries from saved analytic and timing rows."""
from pathlib import Path

import pandas as pd

from adaloop.analysis.loop_cost import load_loop_latency, summarize_loop_flops


def _rows() -> pd.DataFrame:
    return pd.DataFrame([
        {"k": k, "R": R, "n_input": n_input, "flops_prefill": 100 * R * n_input,
         "flops_total": 120 * R * n_input}
        for k, n_input in [(0.25, 200), (1.0, 400)]
        for R in [1, 3]
        for _ in range(2)
    ])


def _timing(path: Path) -> None:
    pd.DataFrame([
        {"selector": "divprune", "k": k, "R": R, "latency_n": 4, "latency_s": R * k,
         "compression_s": 0.01, "t_vit_ms": 10, "t_prefill_ms": 20 * R, "t_decode_ms": 30}
        for k in [0.25, 1.0]
        for R in [1, 3]
    ]).to_csv(path / "grid_timing.csv", index=False)


def test_summarize_loop_flops_groups_saved_rows() -> None:
    summary = summarize_loop_flops(_rows())

    assert len(summary) == 4
    assert set(summary) == {"k", "R", "n_rows", "n_input", "flops_prefill", "flops_total", "gflops_total"}
    assert summary.loc[(summary["k"] == 0.25) & (summary["R"] == 3), "n_rows"].item() == 2
    assert summary["gflops_total"].gt(0).all()
    print("PASS loop_cost: saved cost-model rows are summarized per (k, R)")


def test_load_loop_latency_from_grid_timing(tmp_path: Path) -> None:
    _timing(tmp_path)

    timing = load_loop_latency(tmp_path, "divprune")

    assert len(timing) == 4 and timing["latency_ms"].eq(timing["latency_s"] * 1000).all()
    assert timing["selector"].eq("divprune").all()
    print("PASS loop_cost: batch-1 timing uses grid_timing.csv for the requested selector")


def test_load_loop_latency_rejects_unknown_selector(tmp_path: Path) -> None:
    _timing(tmp_path)

    try:
        load_loop_latency(tmp_path, "none")
    except ValueError as error:
        assert "no rows for selector" in str(error)
    else:
        raise AssertionError("expected an unknown selector to fail")
    print("PASS loop_cost: missing timing selectors are named")
