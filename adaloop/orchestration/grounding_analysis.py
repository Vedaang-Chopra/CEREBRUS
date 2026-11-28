"""H3: does attention in the gold box at pass p tell whether the answer is right, and can it stop the loop?

Reads saved captures only (no model); writes CSV tables. Settings: configs/grounding_analysis.yaml.
"""
from pathlib import Path

import pandas as pd

from adaloop.orchestration.grounding_data import (
    item_table,
    label_summary,
    label_table,
    load_captures,
    reference_rows,
    task_label_table,
)
from adaloop.orchestration.grounding_scores import (
    auroc_table,
    distribution_table,
    negatives_table,
    sensitivity_table,
    sink_summary,
)
from adaloop.orchestration.grounding_trends import change_table, stop_table

TABLES = ("items", "labels", "label_summary", "task_labels", "sink_summary", "distribution", "auroc", "sensitivity",
          "change", "stop_rule", "negatives")


### Run

def run_grounding_analysis(settings: dict, root: str | Path) -> dict[str, pd.DataFrame]:
    """Compute every table from the saved captures and write them as CSV into `out`."""
    root = Path(root)
    out_dir = root / settings["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_captures(root / settings["captures"])
    tables = {}

    def save(name: str, table: pd.DataFrame) -> None:
        tables[name] = table
        table.to_csv(out_dir / f"{name}.csv", index=False, float_format="%.4f")
        print(f"{name}: {len(table)} rows")

    labels = label_table(items, reference_rows(settings, root))
    save("labels", labels)
    save("label_summary", label_summary(labels))
    save("task_labels", task_label_table(root / settings["task_captures"], settings, root))

    every = item_table(items, settings)
    large = every["gold_frac"] > settings["max_gold_frac"]
    dropped = set(every[large]["task"] + ":" + every[large]["item_id"])
    save("items", every.assign(used=~large))
    table = every[~large].reset_index(drop=True)
    print(f"{len(items)} items, left out for a box over {settings['max_gold_frac']} of the image: {sorted(dropped)}")
    save("sink_summary", sink_summary(table))
    save("distribution", distribution_table(table, settings))

    # second label set: only item-passes whose grade is the same in the saved rows (stable under the batch regime)
    stable = labels[labels["correct"] == labels["correct_ref"]][["task", "item_id", "pass"]]
    primary = table[(table["layer"] == settings["layers"][0]) & (table["position"] == "prompt")]
    save("auroc", pd.concat([auroc_table(table, settings),
                             auroc_table(primary.merge(stable), settings, labels="stable_only")]))
    save("sensitivity", sensitivity_table(items, settings, dropped))
    save("change", change_table(table, settings))
    save("stop_rule", stop_table(table, settings))
    save("negatives", negatives_table(table, settings))
    print(f"tables in {out_dir}")
    return tables


def load_grounding_tables(settings: dict, root: str | Path) -> dict[str, pd.DataFrame]:
    """The saved CSV tables of `run_grounding_analysis`."""
    out_dir = Path(root) / settings["out"]
    return {name: pd.read_csv(out_dir / f"{name}.csv", dtype={"item_id": str}) for name in TABLES}
