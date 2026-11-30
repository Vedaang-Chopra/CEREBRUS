import json

from adaloop.analysis.paper_rows import load_paper_rows


def test_load_paper_rows_deduplicates_and_uses_correct_clean(tmp_path, monkeypatch):
    folder = tmp_path / "saved"
    folder.mkdir()
    rows = [
        {"dataset": "chartqa", "item_id": "item-1", "split": "dev", "method": "none", "k": 1.0,
         "R": 3, "correct": 0, "correct_clean": 1, "rerun_id": 0},
        {"dataset": "chartqa", "item_id": "item-1", "split": "dev", "method": "none", "k": 1.0,
         "R": 3, "correct": 1, "correct_clean": 1, "rerun_id": 0},
        {"dataset": "visionthink", "item_id": "item-2", "split": "dev", "method": "none", "k": 1.0,
         "R": 3, "correct": 1, "grader": "judge", "rerun_id": 0},
    ]
    (folder / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    monkeypatch.setattr("adaloop.analysis.paper_rows.result_path", lambda name, root: folder)
    result = load_paper_rows({"sources": ["grid_main"]}, tmp_path)
    assert len(result) == 1
    assert result.iloc[0]["correct"] == 1
    assert result.iloc[0]["source"] == "grid_main"
