import json

import pandas as pd

import qafe.analysis.d1_tables as tables


def test_paired_common_uses_shared_items_ignoring_matched_flag(tmp_path, monkeypatch):
    output = tmp_path / "saved"
    output.mkdir()
    rows = []
    conditions = ("full", "lowres", "divprune")
    for item in ("1", "2", "3"):
        for condition in conditions:
            if condition == "lowres" and item == "3":
                continue
            rows.append({"item_id": item, "dataset": "chartqa", "split": "dev", "condition": condition,
                         "oracle": False, "budget": 32, "share": 0.5, "crop_scale": 1.0, "R": 3,
                         "n_vis": 32 if condition == "full" else 16, "N_b": 32, "matched": condition != "lowres",
                         "budget_role": "matched", "correct": int(item != "2"),
                         "pred": "14.1 million" if item == "1" else "wrong",
                         "answers": ["14.1"] if item == "1" else ["gold"], "flops_vit": 1.0,
                         "flops_selector": 1.0, "flops_prefill": 1.0, "flops_decode": 1.0, "flops_total": 4.0})
    (output / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    monkeypatch.setattr(tables, "paired_bootstrap_ci", lambda a, b, n, seed: (float((a - b).mean()), -0.5, 0.5))

    result = tables.qafe_tables({"output_dir": "saved", "n_boot": 20, "seed": 0}, tmp_path)

    common = result["paired_common"].set_index("condition")
    assert common.loc["full", "n"] == 2
    assert common.loc["lowres", "n"] == 2
    assert common.loc["full", "mean_n_vis"] == 32
    differences = result["paired_common_differences"]
    assert set(differences["contrast"]) == {"full-lowres", "divprune-lowres"}
    assert differences["ci_low"].eq(-0.5).all()
    assert differences["n"].eq(2).all()
    assert result["rows"].query("item_id == '1'")["correct"].eq(1).all()
    assert result["accuracy"].query("condition == 'full'").iloc[0]["accuracy"] == 1 / 3
