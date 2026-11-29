"""Saved-result candidate resolution."""
from pathlib import Path

import pandas as pd
import pytest

from adaloop import api

REAL_GRID = Path("/Users/vedaangchopra/all_data/complete_technical_work/all_projects_implemented/cerebrus/") \
    / "execution_results/pace_pull/cerebrus/mvp/grid_b8_padded/grid.parquet"


def _settings(root: Path) -> None:
    config = root / "configs"
    config.mkdir()
    (config / "results.yaml").write_text(
        "grid_main:\n"
        "  - newest/grid\n"
        "  - old/grid\n"
        "grid_extra:\n"
        "  - newest/extra\n"
        "  - old/extra\n"
    )


def test_result_path_uses_newest_existing_candidate(tmp_path: Path) -> None:
    _settings(tmp_path)
    older = tmp_path / "execution_results" / "old" / "grid"
    older.mkdir(parents=True)
    assert api.result_path("grid_main", tmp_path) == older

    newer = tmp_path / "execution_results" / "newest" / "grid"
    newer.mkdir(parents=True)
    assert api.result_path("grid_main", tmp_path) == newer


def test_result_path_subfolder_falls_back_per_dataset(tmp_path: Path) -> None:
    _settings(tmp_path)
    newer = tmp_path / "execution_results" / "newest" / "extra" / "docvqa"
    older = tmp_path / "execution_results" / "old" / "extra" / "chartqa"
    newer.mkdir(parents=True)
    (older / "grid_regraded.parquet").parent.mkdir(parents=True)
    (older / "grid_regraded.parquet").touch()

    assert api.result_path("grid_extra", tmp_path, "docvqa") == newer
    assert api.result_path("grid_extra", tmp_path, "chartqa") == older


def test_result_path_names_checked_candidates(tmp_path: Path) -> None:
    _settings(tmp_path)
    with pytest.raises(ValueError, match="newest/grid.*old/grid"):
        api.result_path("grid_main", tmp_path)
    with pytest.raises(ValueError, match="unknown saved result"):
        api.result_path("missing", tmp_path)


def test_load_grid_excludes_reruns_by_default(tmp_path: Path) -> None:
    path = tmp_path / "grid.parquet"
    rows = pd.DataFrame({"split": ["dev", "dev", "dev"], "rerun_id": [0, 1, 0], "item_id": ["a", "a", "b"]})
    rows.to_parquet(path, index=False)

    main = api.load_grid(path)
    assert main["rerun_id"].eq(0).all() and main["item_id"].tolist() == ["a", "b"]
    assert len(api.load_grid(path, include_reruns=True)) == len(rows)


def test_real_main_grid_row_count_when_available() -> None:
    if not REAL_GRID.is_file():
        pytest.skip("saved PACE grid is not available in the main checkout")
    assert len(api.load_grid(REAL_GRID)) == 19_200


def test_controller_settings_uses_saved_grid_only_for_default_padded_run() -> None:
    root = Path(__file__).resolve().parents[2]
    cfg = api.load_config(root / "configs" / "mvp.yaml")
    ctrl = api.load_config(root / "configs" / "controller.yaml")

    _, default = api.controller_settings(cfg, ctrl, grid_padded=True)
    assert default["result_name"] == "grid_main"
    synthetic_cfg, synthetic = api.controller_settings(cfg, ctrl, grid_padded=True, synthetic=True)
    assert synthetic_cfg["out_dir"] == ctrl["synthetic"]["out_dir"] and "result_name" not in synthetic
    _, partial = api.controller_settings(cfg, ctrl, grid_padded=True, grid_file="grid_partial.parquet")
    assert "result_name" not in partial
    _, unpadded = api.controller_settings(cfg, ctrl, grid_padded=False)
    assert "result_name" not in unpadded
