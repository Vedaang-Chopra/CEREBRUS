"""S11-S14 for notebooks/03_training_adaptor/02_stop_loop_look: trees, controller training, baselines, headline tables.

CPU only, no model weights. Run from the repo root:
  python notebooks/03_training_adaptor/execution/04_controller_run.py [--grid-b8] [--grid-file F] [--synthetic]
The flags must match GRID_PADDED, GRID_FILE and SYNTHETIC of the notebook (defaults match).
Writes under <out_dir of mvp.yaml>/controller/ (see configs/controller.yaml for the other folders).
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only; before adaloop.api is imported


def main() -> None:
    """One item and one training run with checks, then every setting, the baselines and the headline."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-b8", action="store_true", help="read grid_b8 instead of the padded grid_b8_padded")
    parser.add_argument("--grid-file", default="grid.parquet", help="grid_partial.parquet: smoke test on a quick pass")
    parser.add_argument("--synthetic", action="store_true", help="made-up grid under the synthetic out_dir")
    args = parser.parse_args()
    import numpy as np

    from adaloop import api

    _, cfg = api.setup_notebook("configs/mvp.yaml")
    ctrl = api.load_config(ROOT / "configs/controller.yaml")
    if args.synthetic:
        api.write_synthetic_grid(cfg, ctrl, ROOT)  # same file layout, other out_dir
    cfg, ctrl = api.controller_settings(cfg, ctrl, not args.grid_b8, args.grid_file, args.synthetic)
    params = api.SYNTHETIC_PARAMS if args.synthetic else api.cost_params_from_config(cfg["model_id"])
    K0, LOOK_K = ctrl["k0"], ctrl["look"]["k"]
    LAMBDAS, SEEDS = ctrl["lambdas"], ctrl["seeds"]
    OUT = api.controller_dir(cfg, ctrl, ROOT)
    pool = ctrl["pool"]["folders"]

    ### Step-1:- Sample first: splits, one item's tree and features, one short training run
    grid, features = api.load_controller_inputs(cfg, ctrl, ROOT)
    pool_rows, _ = api.load_pool(cfg, ctrl, ROOT, grid)  # None unless pool.folders is set
    images = api.load_item_images(cfg, ctrl, ROOT)
    seen = grid.assign(image=[images[b][i] for b, i in zip(grid.benchmark, grid.item_id)])
    side = {name: set(zip(part.benchmark, part.image)) for name, part in seen.groupby("fit_split")}
    assert not side["ctrl_val"] & side["ctrl_train"]
    print("✓ PASS S12 splits: ctrl_val shares no image with ctrl_train")
    first = grid.iloc[0]
    one = grid[(grid.benchmark == first.benchmark) & (grid.item_id == first.item_id)]
    sample_tree = api.build_tree(one, features, params, ctrl)
    leaf = sample_tree[(sample_tree.k0 == K0[0]) & (sample_tree.path == "X@3")].iloc[0]
    cell = one[(one.k == K0[0]) & (one.R == 3)].iloc[0]
    assert leaf.correct == cell.correct and leaf.flops_cell == cell.flops_total
    print("✓ PASS S11 tree: the leaf X@3 is the grid cell (k0, R=3)")
    print("[STAGE] trees of all items")
    tree, features = api.run_tree(cfg, ctrl, ROOT, params)
    R_max = int(grid.R.max())
    assert len(tree) == len(features) * len(K0) * (R_max + (R_max - 1) * R_max)
    assert (tree.flops_total >= tree.flops_cell).all() and "test" not in set(tree.split)
    print(f"✓ PASS S11 tree: {len(tree)} leaves, costs include the cell, no test rows")
    train = api.tree_data(tree, features, K0[0], LOOK_K, ctrl["splits"]["train"])
    val = api.tree_data(tree, features, K0[0], LOOK_K, ctrl["splits"]["val"])
    dev = api.tree_data(tree, features, K0[0], LOOK_K, ctrl["splits"]["dev"])
    policy, norm, _ = api.train_policy(train, val, LAMBDAS[1], SEEDS[0], {**ctrl, "epochs": 2})
    exits = api.greedy_exits(policy, dev, norm, ctrl)
    print(api.policy_rows(dev, exits, "controller", LAMBDAS[1], SEEDS[0], True, True).head().to_string())
    n_dev = len(dev.keys)

    ### Step-2:- Controller and heuristic: every k0, lambda and seed
    print("[STAGE] controller and heuristic")
    rows = api.run_policies(cfg, ctrl, ROOT, params)  # writes tree.parquet, policy_eval.parquet, weights
    sizes = rows[rows.split == "dev"].groupby(["method", "k0", "lam", "seed"]).size()
    assert (sizes == n_dev).all() and len(sizes) == len(K0) * len(LAMBDAS) * (len(SEEDS) + 1)
    print(f"✓ PASS S12 controller: {len(sizes)} settings, each with one row per dev item ({n_dev})")
    ARCH = api.chosen_arch(OUT)
    collapse = api.collapse_table(rows, tree, features, ctrl)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    collapse.to_csv(OUT / "tables" / "T5_collapse.csv", index=False)

    ### Step-3:- Baselines, all written into policy_eval.parquet
    best = api.best_fixed_rows(grid, ctrl)
    single = api.best_fixed_cell_rows(grid, ctrl)
    oracle = api.oracle_rows(grid, ctrl)
    print("[STAGE] early_exit_only")
    early = api.early_exit_rows(grid, features, params, {**ctrl, **ARCH}, weights_dir=OUT / "weights", extra=pool_rows)
    main_only = []
    if pool:
        print("[STAGE] controller_main_only (data ablation)")
        main_only = [api.main_only_rows(tree, features, {**ctrl, **ARCH}, weights_dir=OUT / "weights")]
    print("[STAGE] controller_no_h")
    no_h = api.no_h_rows(tree, features, {**ctrl, **ARCH}, weights_dir=OUT / "weights")
    assert len(no_h) == (rows.method == "controller").sum()
    upfront = api.load_upfront(grid, api.upfront_dir(cfg, ROOT, ctrl["grid_name"]))  # None: files not made yet
    upfront_parts = []
    if upfront is not None:
        print("[STAGE] tokens_only and upfront_15way")
        pool_upfront = api.load_pool_upfront(pool_rows) if pool else None
        upfront_parts = [api.tokens_only_rows(grid, upfront, ctrl, pool_upfront),
                         api.upfront_15way_rows(grid, upfront, ctrl, pool_upfront)]
    else:
        print("SKIPPED tokens_only and upfront_15way: no upfront features (python scripts/mvp.py upfront)")
    random = api.random_rows(tree, rows[rows.method == "controller"], ctrl["baselines"]["random_seed"])
    rows = api.save_baseline_rows(OUT / "policy_eval.parquet",
                                  [best, single, oracle, early, no_h, random, *upfront_parts, *main_only])

    ### Step-4:- Headline, headroom gate, headroom per lambda
    print("[STAGE] curves, bootstrap")
    api.run_headline(rows, ctrl, OUT)
    gate = api.headroom_gate(cfg, ROOT, ctrl["variant"], ctrl["grid_name"], ctrl.get("grid_file", "grid.parquet"))
    gate.to_csv(OUT / "tables" / "T2_headroom_gate.csv", index=False)
    by_lambda = api.headroom_by_lambda(rows, collapse, cfg, ctrl, ROOT)
    by_lambda.to_csv(OUT / "tables" / "T6_headroom_by_lambda.csv", index=False)
    assert len(by_lambda) == len(K0) * len(LAMBDAS) and (np.asarray(by_lambda.oracle.dropna()) >= 0).all()
    print(f"✓ saved {OUT}")


if __name__ == "__main__":
    main()
