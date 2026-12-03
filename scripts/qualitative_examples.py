"""Pick 2 qualitative examples per type from the saved Set-B rows (CPU, seconds). Usage: python scripts/qualitative_examples.py

Question text and gold answers come from execution_results/paper_rows/item_text.parquet, built from
Inara execution_results/sets/B.jsonl (fields benchmark, item_id, question, answers; answers saved as a JSON string).
Selection rule (fixed, deterministic): dev, rerun_id 0, the 928 Set-B items, then per type, in the listed order, the two items
with the shortest question (ties: dataset, item_id) that no earlier type already used.
"""
import json
from pathlib import Path

import pandas as pd

from adaloop.analysis.setb_tables import setb_rows

ROWS = Path("execution_results/paper_rows/paper_rows_dec02.parquet")
TEXT = Path("execution_results/paper_rows/item_text.parquet")
OUT = Path("execution_results/tables/final_dec02/qualitative_examples.csv")
OCR_DATASETS = ["textvqa", "docvqa", "ocrbench", "chartqa"]
MAX_CHARS = 160
PER_TYPE = 2

# (method, k, R) cells used by the selection; column name = pred_<method>_<R> or pred_<method>_k<k>_R<R>
CELLS = {
    "pred_none_R1": ("none", 1.0, 1),
    "pred_none_R3": ("none", 1.0, 3),
    "pred_none_R5": ("none", 1.0, 5),
    "pred_lowres_k0.25_R1": ("lowres", 0.25, 1),
    "pred_divprune_k0.25_R1": ("divprune", 0.25, 1),
}


def clip(text: object) -> str:
    """Cut long text at MAX_CHARS."""
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS - 3] + "..."


def wide_items(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per item with correct_* and pred_* columns for the cells in CELLS."""
    wide = None
    for name, (method, k, R) in CELLS.items():
        cell = rows[(rows["method"] == method) & (rows["k"] == k) & (rows["R"] == R)]
        cell = cell.set_index(["dataset", "item_id"])[["correct", "pred"]]
        cell.columns = [name.replace("pred_", "correct_"), name]
        wide = cell if wide is None else wide.join(cell, how="outer")
    return wide.reset_index()


def main() -> None:
    rows = setb_rows(pd.read_parquet(ROWS), ("lowres", 0.75, 3))
    items = wide_items(rows)
    text = pd.read_parquet(TEXT)
    items = items.merge(text, on=["dataset", "item_id"], how="left")
    assert items["question"].notna().all(), "item_text.parquet misses some Set-B items"
    items["q_len"] = items["question"].str.len()
    items["gold"] = items["answers"].map(lambda a: " | ".join(dict.fromkeys(json.loads(a))))
    print(f"Set-B items: {len(items)}")

    c = lambda name: items[name] == 1  # correct in that cell
    w = lambda name: items[name] == 0  # wrong in that cell
    ocr = items["dataset"].isin(OCR_DATASETS)
    types = {
        "loop_fix (full image wrong R1, right R3)": w("correct_none_R1") & c("correct_none_R3"),
        "loop_break (full image right R3, wrong R5)": c("correct_none_R3") & w("correct_none_R5"),
        "compression_win (lowres right, DivPrune wrong, k=.25 R1, OCR/doc)":
            c("correct_lowres_k0.25_R1") & w("correct_divprune_k0.25_R1") & ocr,
        "compression_common_failure (full R1 right, lowres and DivPrune wrong, k=.25)":
            c("correct_none_R1") & w("correct_lowres_k0.25_R1") & w("correct_divprune_k0.25_R1"),
    }
    picked, used = [], set()
    for name, mask in types.items():
        pool = items[mask].sort_values(["q_len", "dataset", "item_id"])
        pool = pool[[key not in used for key in zip(pool["dataset"], pool["item_id"])]]
        print(f"{name}: {len(pool)} candidates")
        picked.append(pool.head(PER_TYPE).assign(type=name))
        used.update(zip(picked[-1]["dataset"], picked[-1]["item_id"]))
    out = pd.concat(picked)
    out["question"] = out["question"].map(clip)
    out["gold"] = out["gold"].map(clip)
    for col in CELLS:
        out[col] = out[col].map(clip)
    out = out[["type", "dataset", "item_id", "question", "gold", *CELLS]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
