"""Load saved experiment rows into a common, audit-counted paper table."""
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from adaloop.orchestration.results import result_path
from adaloop.core.eval.extra_scorers import grade

STANDARD = ["item_id", "dataset", "split", "method", "k", "R", "correct", "pred", "n_vis", "flops_vit",
            "flops_prefill", "flops_decode", "flops_compression", "flops_total", "latency_s"]
EXTRA = ["source", "capability", "rerun_id", "batch_size", "grader", "judge"]
JUDGE_DATASETS = {"visionthink", "babyvision_blanks", "screen2words"}


def _read_source(folder: Path) -> pd.DataFrame:
    frames = []
    paths = sorted([*folder.rglob("*.parquet"), *folder.rglob("*.jsonl")], key=lambda path: path.stat().st_mtime)
    for path in paths:
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_json(path, lines=True)
        frame["_source_mtime"] = path.stat().st_mtime
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def _capabilities(root: Path) -> dict[str, str]:
    path = root / "configs" / "capabilities.yaml"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    groups = config.get("capabilities", {})
    return {str(dataset): str(capability) for capability, datasets in groups.items()
            for item in datasets for dataset in ([item["dataset"]] if isinstance(item, dict) else [item])}


def load_paper_rows(cfg: dict[str, Any], root: str | Path) -> pd.DataFrame:
    """Read all configured saved sources, normalize columns, and print every source/filter count."""
    base = Path(root)
    settings = cfg if "sources" in cfg else yaml.safe_load((base / "configs" / "paper_analysis.yaml").read_text())
    capabilities = _capabilities(base)
    tables = []
    for name in settings["sources"]:
        try:
            folder = result_path(name, base)
        except ValueError as exc:
            print(f"source={name} rows=0 missing={exc}")
            continue
        rows = _read_source(folder)
        if "benchmark" in rows and "dataset" not in rows:
            rows = rows.rename(columns={"benchmark": "dataset"})
        if "selector" in rows and "method" not in rows:  # grid and run rows name the method `selector`
            rows = rows.rename(columns={"selector": "method"})
        if "compressor" in rows and "method" not in rows:
            rows = rows.rename(columns={"compressor": "method"})
        if "condition" in rows and "method" not in rows:
            rows = rows.rename(columns={"condition": "method"})
        if "budget" in rows and "k" not in rows:
            rows = rows.rename(columns={"budget": "k"})
        if "method" not in rows:
            rows["method"] = settings.get("source_methods", {}).get(name, pd.NA)
        elif name in settings.get("source_methods", {}):
            rows["method"] = rows["method"].fillna(settings["source_methods"][name])
        if name in {"grid_main", "grid_extra"} and "k" in rows:
            rows.loc[rows["k"] == 1, "method"] = "none"
        if "correct_clean" in rows and "dataset" in rows:
            use_clean = rows["dataset"].eq("chartqa") & rows["correct_clean"].notna()
            rows.loc[use_clean, "correct"] = rows.loc[use_clean, "correct_clean"]
        if "dataset" in rows and {"pred", "answers"}.issubset(rows.columns):
            needs_clean = rows["dataset"].eq("chartqa") & (
                rows.get("correct_clean", pd.Series(pd.NA, index=rows.index)).isna())
            count = int(needs_clean.sum())
            if count:
                rows.loc[needs_clean, "correct_clean"] = rows.loc[needs_clean].apply(
                    lambda row: grade("relaxed_clean", row["pred"] if isinstance(row["pred"], str) else "",  # no prediction = wrong
                                      list(row["answers"])), axis=1)
                rows.loc[needs_clean, "correct"] = rows.loc[needs_clean, "correct_clean"]
            print(f"chartqa relaxed_clean regraded={count}")
        rows["source"] = name
        if "dataset" in rows:
            rows["capability"] = rows["dataset"].map(capabilities)
        print(f"source={name} rows={len(rows)} path={folder}")
        for column, default in (("split", "dev"), ("rerun_id", 0), ("batch_size", pd.NA),
                                ("grader", pd.NA), ("judge", False)):
            if column not in rows:
                rows[column] = default
        before = len(rows)
        if "split" in rows:
            rows = rows[rows["split"] != "test"]
        print(f"filter=test rows_removed={before - len(rows)}")
        before = len(rows)
        judge_values = rows.get("judge", pd.Series(False, index=rows.index)).fillna(False).astype(str).str.lower()
        judge_mask = judge_values.isin({"true", "1", "yes", "judge"})
        graders = rows.get("grader", pd.Series("", index=rows.index)).fillna("").astype(str).str.lower()
        judge_mask |= graders.str.contains("judge", regex=False)
        judge_mask |= rows.get("dataset", pd.Series("", index=rows.index)).isin(JUDGE_DATASETS)
        rows = rows[~judge_mask]
        print(f"filter=judge_graded rows_removed={before - len(rows)}")
        tables.append(rows)
    table = pd.concat(tables, ignore_index=True, sort=False) if tables else pd.DataFrame()
    aliases = {"benchmark": "dataset", "correctness": "correct",
               "n_visual_tokens": "n_vis", "flops_vision": "flops_vit", "total_s": "latency_s"}
    table = table.rename(columns={old: new for old, new in aliases.items() if new not in table and old in table})
    for column in STANDARD + EXTRA:
        if column not in table:
            table[column] = pd.NA
    key = ["dataset", "item_id", "method", "k", "R", "rerun_id"]
    # sources store ids as int or str, and k / R as int or float: normalise before matching rows across sources
    table["item_id"] = table["item_id"].astype(str)
    table[["k", "R"]] = table[["k", "R"]].astype(float)
    table["rerun_id"] = table["rerun_id"].fillna(0).astype(int)
    table["_order"] = range(len(table))
    before = len(table)
    table = table.sort_values([*key, "_source_mtime", "_order"]).drop_duplicates(key, keep="last")
    print(f"dedupe rows_removed={before - len(table)} key={key}")
    return table.drop(columns=["_order", "_source_mtime"], errors="ignore").reset_index(drop=True)[STANDARD + EXTRA]
