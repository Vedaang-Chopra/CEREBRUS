import pandas as pd

import adaloop.orchestration.headroom_gate as module


def test_headroom_gate_reads_configured_result_folder(tmp_path, monkeypatch):
    configured = tmp_path / "execution_results" / "custom_grid"
    configured.mkdir(parents=True)
    pd.DataFrame(columns=["split", "model_variant", "rerun_id", "benchmark", "k", "R", "correct",
                          "flops_total", "item_id"]).to_parquet(configured / "grid.parquet")
    calls = []

    def resolve(name, root):
        calls.append((name, root))
        return configured

    monkeypatch.setattr(module, "result_path", resolve)
    monkeypatch.setattr(module, "headroom_table", lambda *args: pd.DataFrame(
        columns=["cap_frac", "benchmark", "oracle", "best_fixed", "best_fixed_cell", "noise_oracle", "best_k", "best_R"]
    ))
    cfg = {"grid_batch": {"size": 8},
           "headroom": {"headline_frac": 0.5, "report_split": "dev", "select_split": "ctrl_train", "n_boot": 10},
           "splits": {"seed": 0}}

    result = module.headroom_gate(cfg, tmp_path, name="custom_grid")

    assert result.empty
    assert calls == [("custom_grid", tmp_path), ("custom_grid", tmp_path)]


def test_missing_collapse_point_returns_nan():
    flags = pd.Series([True], index=pd.MultiIndex.from_tuples([(0.5, 0.1)]))
    assert module._collapse_flag(flags, 0.5, 0.1) is True
    assert pd.isna(module._collapse_flag(flags, 1.0, 0.2))