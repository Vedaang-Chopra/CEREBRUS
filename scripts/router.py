"""CPU-only compute-router feature construction and experiments."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np

from adaloop.core.controller.router_features import load_router_features
from adaloop.data.extra_train import load_extra_train
from adaloop.data.gqa import load_gqa
from adaloop.data.textvqa import load_textvqa
from adaloop.orchestration.baselines import upfront_15way_rows
from adaloop.orchestration.cell_policies import best_fixed_cell_rows, best_fixed_rows, grid_cells, oracle_rows
from adaloop.orchestration.results import result_path
from adaloop.orchestration.router import lambda_table, router_compare, router_rows
from adaloop.orchestration.tree import controller_settings, load_controller_inputs
from adaloop.orchestration.upfront import load_upfront
from utils.io import load_config


def load_session(sample: bool = False) -> tuple:
    """Load settings and the existing grid with the image-disjoint validation split."""
    cfg = load_config(ROOT / "configs/mvp.yaml")
    ctrl = load_config(ROOT / "configs/controller.yaml")
    rcfg = load_config(ROOT / "configs/router.yaml")
    cfg, ctrl = controller_settings(cfg, ctrl, rcfg["grid_padded"], rcfg["grid_file"])
    grid, _ = load_controller_inputs(cfg, ctrl, ROOT)
    if sample:
        keys = (grid.drop_duplicates(["benchmark", "item_id"])
                .groupby(["benchmark", "fit_split"], group_keys=False).head(2)[["benchmark", "item_id"]])
        grid = grid.merge(keys, on=["benchmark", "item_id"], how="inner")
        rcfg = {**rcfg, "out_dir": str(Path(rcfg["out_dir"]) / "sample"), "hidden": [0],
                "epochs": 2, "patience": 2, "lambdas": rcfg["lambdas"][:2], "seeds": rcfg["seeds"][:1],
                "transfer": False}
    loaders = {"gqa": load_gqa, "textvqa": load_textvqa}
    items = [item for benchmark, split in grid[["benchmark", "split"]].drop_duplicates().itertuples(index=False, name=None)
             for item in loaders[benchmark](cfg, split, root=ROOT, lazy=True)]
    return cfg, ctrl, rcfg, grid, items


def build_features(session: tuple) -> dict:
    """Build or read the main grid's cached CPU feature blocks."""
    cfg, ctrl, rcfg, grid, items = session
    features = load_router_features(grid, items, cfg["model_id"], ROOT / rcfg["out_dir"] / "features.npz", rcfg)
    folder = result_path(ctrl["result_name"], ROOT) if "result_name" in ctrl else ROOT / cfg["out_dir"]
    upfront = load_upfront(grid, folder / "upfront")
    if upfront is not None:
        for key, value in upfront.items():
            features[key]["upfront"] = np.concatenate([value["visual_mean"].float().numpy(),
                                                       value["question_mean"].float().numpy()])
    return features


def run_methods(session: tuple, features: dict) -> tuple[pd.DataFrame, dict]:
    """Run learned, rule-based, fixed and oracle policies."""
    cfg, ctrl, rcfg, grid, _ = session
    outputs, arch = [], {}
    for method, blocks in rcfg["methods"].items():
        part = router_rows(grid, features, blocks, method, rcfg, ctrl)
        arch[method] = part.attrs.pop("architecture")
        outputs.append(part)
    for method in ("task_rule", "type_rule"):
        part = router_rows(grid, features, [], method, rcfg, ctrl)
        part.attrs.clear()
        outputs.append(part)
    fit_grid = grid.assign(split=grid["fit_split"])
    for function in (best_fixed_rows, best_fixed_cell_rows, oracle_rows):
        outputs.append(function(fit_grid, ctrl))
    folder = result_path(ctrl["result_name"], ROOT) if "result_name" in ctrl else ROOT / cfg["out_dir"]
    upfront = load_upfront(grid, folder / "upfront")
    if upfront is not None:
        settings = {**ctrl, "lambdas": rcfg["lambdas"], "seeds": rcfg["seeds"],
                    "splits": {**ctrl["splits"], "eval": [ctrl["splits"]["val"], *ctrl["splits"]["eval"]]}}
        outputs.append(upfront_15way_rows(grid, upfront, settings))
    else:
        print("SKIPPED upfront_15way: upfront features are incomplete")
    return pd.concat(outputs, ignore_index=True), arch


def run_transfer(session: tuple) -> pd.DataFrame:
    """Evaluate main-trained task-free routing and global fixed choices on available extra tasks."""
    cfg, ctrl, rcfg, main, items = session
    if not rcfg["transfer"]:
        print("SKIPPED transfer: disabled in router.yaml")
        return pd.DataFrame(columns=["transfer", "method", "cap_frac", "accuracy", "diff_pts", "note"])
    folders = sorted(ROOT.glob(rcfg["transfer_grid_glob"]))
    if not folders:
        print("SKIPPED transfer: no extra grids found")
        return pd.DataFrame(columns=["transfer", "method", "cap_frac", "accuracy", "diff_pts", "note"])
    extra_cfg = load_config(ROOT / "configs/extra_datasets.yaml")
    reports = []
    for path in folders:
        extra = pd.read_parquet(path)
        if "test" in set(extra["split"]):
            raise ValueError(f"test split is not allowed: {path}")
        if "ctrl_train" not in set(extra["split"]):
            print(f"SKIPPED transfer {path.parent.name}: no ctrl_train rows")
            continue
        extra = extra[(extra.split == "dev") & (extra.model_variant == ctrl["variant"]) & (extra.rerun_id == 0)]
        if extra.empty or grid_cells(extra) != grid_cells(main):
            print(f"SKIPPED transfer {path.parent.name}: missing dev or incomplete cell set")
            continue
        extra = extra.assign(split="transfer_dev", fit_split="transfer_dev")
        combined = pd.concat([main, extra], ignore_index=True)
        extra_items = load_extra_train(extra_cfg, path.parent.name, root=ROOT)
        features = load_router_features(combined, [*items, *extra_items], cfg["model_id"],
                                        ROOT / rcfg["out_dir"] / f"transfer_{path.parent.name}.npz", rcfg)
        transfer_ctrl = {**ctrl, "splits": {**ctrl["splits"], "dev": "transfer_dev", "eval": ["transfer_dev"]}}
        model = router_rows(combined, features, rcfg["methods"]["router_no_task"], "router_no_task", rcfg, transfer_ctrl)
        rule = router_rows(combined, features, [], "task_rule", rcfg, transfer_ctrl)
        fit = combined.assign(split=combined.fit_split)
        fixed = best_fixed_rows(fit, transfer_ctrl)
        oracle = oracle_rows(fit, transfer_ctrl)
        for part in (model, rule, fixed, oracle):
            part.attrs.clear()
        report = router_compare(pd.concat([model, rule, fixed, oracle], ignore_index=True), transfer_ctrl, rcfg)
        reports.append(report.assign(transfer=path.parent.name))
    return pd.concat(reports, ignore_index=True) if reports else pd.DataFrame(
        columns=["transfer", "method", "cap_frac", "accuracy", "diff_pts", "note"])


def save_results(session: tuple, rows: pd.DataFrame, arch: dict, transfer: pd.DataFrame) -> None:
    """Save the experiment tables and print the matched-cost comparisons."""
    _, ctrl, rcfg, _, _ = session
    out = ROOT / rcfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "router_rows.parquet", index=False)
    comparison = router_compare(rows, ctrl, rcfg)
    comparison.to_csv(out / "compare.csv", index=False)
    lambda_table(rows).to_csv(out / "lambda_table.csv", index=False)
    (out / "arch.json").write_text(json.dumps(arch, indent=2))
    transfer.to_csv(out / "transfer.csv", index=False)
    for row in comparison.itertuples(index=False):
        print(f"{row.method} cap={row.cap_frac:g}: accuracy={row.accuracy:.2f} diff={row.diff_pts:.2f} {row.note}")


def main() -> None:
    """Execute feature caching or the full CPU experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["features", "run"])
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    session = load_session(args.sample)
    features = build_features(session)
    print(f"router features: {len(features)} items")
    if args.command == "run":
        rows, arch = run_methods(session, features)
        transfer = run_transfer(session)
        save_results(session, rows, arch, transfer)


if __name__ == "__main__":
    main()
