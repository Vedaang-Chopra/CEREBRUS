"""Set-B shared-grid loading from fake saved results."""
import json
from pathlib import Path

import pandas as pd

from adaloop import api
from adaloop.data.splits import manifest_hash


def _manifest(root: Path, name: str, item_ids: list[str]) -> None:
    splits = {"dev": item_ids}
    data = {"splits": splits, "images": {"dev": item_ids}, "hash": manifest_hash(splits)}
    (root / "configs" / "splits" / name).write_text(json.dumps(data))


def _row(dataset: str, item_id: str, k: float, R: int, correct: float | None = 1.0) -> dict:
    return {"benchmark": dataset, "item_id": item_id, "split": "dev", "model_variant": "base", "rerun_id": 0,
            "k": k, "R": R, "correct": correct, "grader": "judge" if correct is None else "exact",
            "flops_total": 100, "batch_size": 8, "gpu_type": "fake", "config_hash": "abc"}


def _settings(root: Path) -> None:
    (root / "configs" / "results.yaml").write_text(
        "grid_main:\n  - newest/main\ngrid_extra:\n  - newest/extra\n  - old/extra\n"
    )
    (root / "configs" / "sets.yaml").write_text(
        "n_b: 2\nmanifest_dir: configs/splits\nmain_manifests:\n  - mvp_gqa.json\n  - mvp_textvqa.json\n"
        "extra_manifest_glob: extra_*.json\nmain_result: grid_main\nextra_result: grid_extra\n"
    )


def test_load_b_grid_selects_one_source_and_names_coverage(tmp_path: Path) -> None:
    (tmp_path / "configs" / "splits").mkdir(parents=True)
    _settings(tmp_path)
    _manifest(tmp_path, "mvp_gqa.json", ["g1", "g2"])
    _manifest(tmp_path, "mvp_textvqa.json", ["t1", "t2"])
    _manifest(tmp_path, "extra_chartqa.json", ["c1", "c2"])
    _manifest(tmp_path, "extra_missing.json", ["m1", "m2"])

    main = tmp_path / "execution_results" / "newest" / "main"
    main.mkdir(parents=True)
    gqa = [_row("gqa", item_id, k, R) for item_id in ["g1", "g2"] for k, R in [(1.0, 1), (0.5, 2)]]
    textvqa = [_row("textvqa", "t1", 1.0, 1), _row("textvqa", "t1", 0.5, 2), _row("textvqa", "t2", 1.0, 1)]
    pd.DataFrame([*gqa, *textvqa]).to_parquet(main / "grid.parquet", index=False)
    (main / "rows.jsonl").write_text(json.dumps(_row("gqa", "g1", 1.0, 1, 0.0)) + "\n")

    chart = tmp_path / "execution_results" / "newest" / "extra" / "chartqa"
    chart.mkdir(parents=True)
    pd.DataFrame([_row("chartqa", "c1", 1.0, 1)]).to_parquet(chart / "grid.parquet", index=False)
    chart_rows = [_row("chartqa", item_id, k, R, None) for item_id in ["c1", "c2"] for k, R in [(1.0, 1), (0.5, 2)]]
    (chart / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in chart_rows))

    old_chart = tmp_path / "execution_results" / "old" / "extra" / "chartqa"
    old_chart.mkdir(parents=True)
    regraded = pd.DataFrame([{**row, "correct_clean": 1.0} for row in chart_rows])
    regraded.to_parquet(old_chart / "grid_regraded.parquet", index=False)

    table = api.load_b_grid(tmp_path)
    coverage = table.attrs["coverage"].set_index("dataset")

    assert len(table) == 11 and not table.duplicated(["dataset", "item_id", "k", "R"]).any()
    assert table[table["dataset"] == "gqa"]["correct"].eq(1.0).all()
    assert table[table["dataset"] == "chartqa"]["correct"].isna().all()
    assert table[table["dataset"] == "chartqa"]["correct_clean"].eq(1.0).all()
    assert coverage.loc["gqa", "source"] == "grid.parquet"
    assert coverage.loc["chartqa", "source"] == "jsonl"
    assert coverage.loc["textvqa", "missing_cells"] == [{"item_id": "t2", "k": 0.5, "R": 2}]
    assert coverage.loc["missing", "missing_dataset"]
    print("✓ PASS b_grid: one source per dataset; missing data and ChartQA regrade are named")


def test_load_b_grid_limits_manifest_items(tmp_path: Path) -> None:
    (tmp_path / "configs" / "splits").mkdir(parents=True)
    _settings(tmp_path)
    _manifest(tmp_path, "mvp_gqa.json", ["g1", "g2"])
    _manifest(tmp_path, "mvp_textvqa.json", ["t1", "t2"])
    main = tmp_path / "execution_results" / "newest" / "main"
    main.mkdir(parents=True)
    rows = [_row(dataset, item_id, 1.0, 1)
            for dataset, item_ids in {"gqa": ["g1", "g2"], "textvqa": ["t1", "t2"]}.items() for item_id in item_ids]
    pd.DataFrame(rows).to_parquet(main / "grid.parquet", index=False)

    table = api.load_b_grid(tmp_path, n_items=1)

    assert set(table["item_id"]) == {"g1", "t1"}
    assert table.attrs["coverage"]["items_requested"].eq(1).all()
    print("✓ PASS b_grid: n_items uses the first manifest dev ids")


def test_real_b_grid_summary_when_available() -> None:
    root = Path(__file__).resolve().parents[2]
    candidates = api.load_config(root / "configs" / "results.yaml")["grid_main"]
    if not any((root / "execution_results" / candidate).exists() for candidate in candidates):
        return
    table = api.load_b_grid(root)
    coverage = table.attrs["coverage"]
    print(f"REAL B GRID rows={len(table)} datasets={table['dataset'].nunique()} nan_correct={table['correct'].isna().sum()}")
    print("REAL B GRID items=" + repr(table.groupby("dataset")["item_id"].nunique().to_dict()))
    print("REAL B GRID cells=" + repr(table.groupby("dataset").apply(lambda part: part[["k", "R"]].drop_duplicates().shape[0]).to_dict()))
    assert set(["dataset", "item_id", "k", "R", "correct_clean"]).issubset(table)
    assert len(coverage) == 32
