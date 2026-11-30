"""Dataset capability catalogue for grouped evaluation analysis."""

import pandas as pd


def capability_table(cfg: dict) -> pd.DataFrame:
    """Return one capability row per configured dataset."""
    rows = []
    core = set(cfg.get("core", []))
    for capability, datasets in cfg["capabilities"].items():
        for dataset in datasets:
            if isinstance(dataset, dict):
                name = dataset["dataset"]
            else:
                name = dataset
            rows.append({"dataset": name, "capability": capability, "core": name in core,
                         "target_n": cfg.get("target_n", 128) if name in core else None})
    return pd.DataFrame(rows, columns=["dataset", "capability", "core", "target_n"])
