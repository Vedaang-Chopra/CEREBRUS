"""Run and summarize set-A loop evaluations."""
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from adaloop.orchestration.evaluate import evaluate_item
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM


def run_set_loops(vlm: LoadedVLM, items: Sequence[Item], cfgs: Mapping[str, dict], Rs: Sequence[int],
                  k: float) -> list[dict[str, Any]]:
    """Evaluate every item at each configured loop count using its dataset config."""
    if not Rs or any(R < 1 for R in Rs):
        raise ValueError(f"Rs must contain positive loop counts, got {list(Rs)}")
    rows = []
    total = len(items) * len(Rs)
    for item in items:
        if item.benchmark not in cfgs:
            raise ValueError(f"missing evaluation config for dataset {item.benchmark}")
        cfg = {**cfgs[item.benchmark], "k": k}
        for R in Rs:
            row = evaluate_item(vlm, item, cfg, R)
            rows.append(row)
            print(f"[{len(rows)}/{total}] {item.benchmark}/{item.item_id} R={R} | score={row['correct']}")
    return rows


def loop_score_table(rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Return dataset-level mean correct score at each R and transitions from first to last R."""
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    scored = frame.dropna(subset=["correct"])
    scores = scored.pivot_table(index="benchmark", columns="R", values="correct", aggfunc="mean")
    scores.columns = [f"R={R}" for R in scores.columns]
    datasets = frame["benchmark"].drop_duplicates()
    scores = scores.reindex(datasets)
    scores["ungraded"] = frame["correct"].isna().groupby(frame["benchmark"]).sum().reindex(datasets, fill_value=0)
    if scored.empty:
        return scores
    first_r, last_r = scored["R"].min(), scored["R"].max()
    paired = scored.pivot_table(index=["benchmark", "item_id"], columns="R", values="correct", aggfunc="first")
    paired = paired.dropna(subset=[first_r, last_r])
    transitions = {}
    for benchmark, group in paired.groupby(level="benchmark"):
        before, after = group[first_r] > 0, group[last_r] > 0
        transitions[benchmark] = {"gain": int((~before & after).sum()),
                                  "lose": int((before & ~after).sum()),
                                  "flip": int((before != after).sum())}
    return scores.join(pd.DataFrame.from_dict(transitions, orient="index"))


def save_set_loop_rows(rows: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Write evaluation rows as JSONL and return the output path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, default=str) + "\n" for row in rows))
    return path
