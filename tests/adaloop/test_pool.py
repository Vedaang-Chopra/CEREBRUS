"""S12: controller training pooled over extra grid folders, on made-up grids. CPU only.

Run: `python tests/adaloop/test_pool.py` from the repo root.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from adaloop import api
from adaloop.core.controller.chooser import chooser_loss
from adaloop.core.controller.inputs import fit_normalizer, tree_data
from adaloop.core.controller.objectives import expected_reward_loss, supervised_loss
from adaloop.core.controller.pool import item_weights
from adaloop.core.controller.synthetic import synthetic_grid, synthetic_upfront
from adaloop.core.controller.tree import action_mask
from adaloop.orchestration.features import save_features

EXTRA = {"docvqa": 16, "clevr": 8}  # items per split: unequal on purpose
P = api.SYNTHETIC_PARAMS


def add_extra(tmp: Path, ctrl: dict) -> None:
    """One finished extra grid folder per dataset of EXTRA under <tmp>/extra_b8_padded/."""
    for n, (name, n_items) in enumerate(EXTRA.items()):
        folder = tmp / "extra_b8_padded" / name
        grid, features = synthetic_grid(n_items=n_items, seed=3 + n, benchmarks=(name,))
        folder.mkdir(parents=True)
        grid.to_parquet(folder / "grid.parquet", index=False)
        for (benchmark, item_id), feats in features.items():
            save_features(feats, folder / "features" / ctrl["variant"] / "synthetic", f"{benchmark}_{item_id}")


def add_extra_upfront(tmp: Path) -> None:
    """The upfront features `mvp.py upfront --extra` would write."""
    for n, (name, n_items) in enumerate(EXTRA.items()):
        _, features = synthetic_grid(n_items=n_items, seed=3 + n, benchmarks=(name,))
        for (benchmark, item_id), record in synthetic_upfront(features).items():
            save_features(record, tmp / "extra_b8_padded" / name / "upfront", f"{benchmark}_{item_id}")


def _setup(tmp: Path) -> tuple[dict, dict]:
    """(cfg, ctrl) of a synthetic main grid plus one extra folder per dataset, trained very briefly."""
    cfg = api.load_config(ROOT / "configs/mvp.yaml")
    ctrl = api.load_config(ROOT / "configs/controller.yaml")
    ctrl = {**ctrl, "synthetic": {**ctrl["synthetic"], "out_dir": str(tmp), "n_items": 8}}
    cfg = api.write_synthetic_grid({**cfg, "batch_grouping": None}, ctrl, ROOT)
    add_extra(tmp, ctrl)
    ctrl = {**ctrl, "epochs": 2, "seeds": [0], "lambdas": [0.0, 0.8], "capacity": ctrl["capacity"][-2:],
            "k0": [0.5], "pool": {**ctrl["pool"], "folders": ["extra_b8_padded/*"]}}
    return cfg, ctrl


def _raises(call, text: str) -> None:
    try:
        call()
    except ValueError as error:
        assert text in str(error), error
        return
    raise AssertionError(f"expected a ValueError with {text!r}")


def test_load_and_tree(cfg: dict, ctrl: dict) -> None:
    alone = {**ctrl, "pool": {**ctrl["pool"], "folders": []}}
    main_tree, _ = api.run_tree(cfg, alone, ROOT, P)
    grid, _ = api.load_controller_inputs(cfg, alone, ROOT)
    assert api.load_pool(cfg, alone, ROOT, grid) == (None, {})
    tree, features = api.run_tree(cfg, ctrl, ROOT, P)
    assert api.controller_dir(cfg, alone, ROOT) != api.controller_dir(cfg, ctrl, ROOT)
    assert tree.iloc[: len(main_tree)].equals(main_tree)  # the main trees are untouched
    added = tree.iloc[len(main_tree):]
    assert set(added["benchmark"]) == set(EXTRA) and set(added["split"]) == {"ctrl_train", "extra_dev"}
    assert set(tree[tree["split"] == "dev"]["benchmark"]) == {"gqa", "textvqa"}
    rows, _ = api.load_pool(cfg, ctrl, ROOT, grid)
    assert (rows.loc[rows["split"] == "ctrl_train", "fit_split"] == "ctrl_train").all()  # nothing held out
    assert set(tree[tree["split"] == "ctrl_val"]["benchmark"]) == {"gqa", "textvqa"}
    assert (rows.loc[rows["split"] == "dev", "fit_split"] == "extra_dev").all()
    print(f"✓ PASS pool: {len(added)} extra leaves in ctrl_train / extra_dev, ctrl_val stays main; main trees unchanged")


def test_weights(cfg: dict, ctrl: dict) -> None:
    tree, features = api.run_tree(cfg, ctrl, ROOT, P)
    data = tree_data(tree, features, 0.5, 1.0, "ctrl_train")
    main = {"gqa", "textvqa"}
    weights = item_weights(data.keys, ctrl, main)
    totals = pd.Series(weights).groupby(data.keys["benchmark"]).sum() / len(weights)
    assert np.allclose(totals[["gqa", "textvqa"]].sum(), 0.5) and np.allclose(totals[["docvqa", "clevr"]], 0.25)
    assert len(set(weights[data.keys["benchmark"].isin(main)])) == 1 and np.isclose(weights.mean(), 1.0)
    tilted = item_weights(data.keys, {**ctrl, "pool_weights": {"main": 0.8, "extra": 0.2}}, main)
    assert np.isclose(tilted[data.keys["benchmark"].isin(main)].sum() / len(tilted), 0.8)
    assert item_weights(data.keys[data.keys["benchmark"].isin(main)], ctrl, main) is None  # nothing pooled in it
    ### the weighted normalizer: ones give the plain one; 2 on an item = that item twice
    plain = fit_normalizer(data, ctrl["features"])
    ones = fit_normalizer(data, ctrl["features"], np.ones(len(data.keys)))
    assert all(np.allclose(plain[k], ones[k], atol=1e-4) for k in plain)
    ### losses: ones change nothing; weight 0 on the second half = the first half counted twice
    mask = torch.from_numpy(action_mask(*data.correct.shape[1:]))
    torch.manual_seed(0)
    logits, rewards = torch.randn(4, *mask.shape), torch.rand(4, *mask.shape[:2])
    half = torch.tensor([2.0, 2.0, 0.0, 0.0])
    for loss in (lambda x, r, w: supervised_loss(x, r, mask, w),
                 lambda x, r, w: expected_reward_loss(x, r, mask, 0.01, "reach", w),
                 lambda x, r, w: expected_reward_loss(x, r, mask, 0.01, "uniform", w),
                 lambda x, r, w: chooser_loss(x[:, 0, 0], r[:, 0, :3], 0.01, w)):
        assert torch.isclose(loss(logits, rewards, torch.ones(4)), loss(logits, rewards, None))
        assert torch.isclose(loss(logits, rewards, half), loss(logits[:2], rewards[:2], None))
    print("✓ PASS pool: main and extra shares in the losses and the standardization")


def test_policies_apart(cfg: dict, ctrl: dict) -> None:
    rows = api.run_policies(cfg, ctrl, ROOT, P)
    out = api.controller_dir(cfg, ctrl, ROOT)
    extra = pd.read_parquet(out / "policy_eval_extra.parquet")
    assert set(rows["benchmark"]) == {"gqa", "textvqa"} and set(rows["split"]) == {"dev"}
    assert set(extra["benchmark"]) == set(EXTRA) and set(extra["split"]) == {"extra_dev"}
    assert set(extra["method"]) == {"controller", "heuristic"}
    table = pd.read_csv(out / "tables" / "T7_extra_dev.csv")
    assert set(table["benchmark"]) == set(EXTRA) and table["accuracy"].between(0, 100).all()
    ### extra dev chooses nothing: flipping its labels leaves the main results as they are
    path = Path(cfg["out_dir"]) / "extra_b8_padded" / "clevr" / "grid.parquet"
    original = pd.read_parquet(path)
    flipped = original.assign(correct=original["correct"].where(original["split"] != "dev", 1.0 - original["correct"]))
    flipped.to_parquet(path, index=False)
    assert api.run_policies(cfg, ctrl, ROOT, P).equals(rows)
    original.to_parquet(path, index=False)
    print("✓ PASS pool: headline rows hold the main benchmarks only; extra dev is apart and changes nothing")


def test_baselines_and_labels(cfg: dict, ctrl: dict) -> None:
    rows = api.run_policies(cfg, ctrl, ROOT, P)
    out = api.controller_dir(cfg, ctrl, ROOT)
    grid, _ = api.load_controller_inputs(cfg, ctrl, ROOT)
    pool_rows, _ = api.load_pool(cfg, ctrl, ROOT, grid)
    tree, features = api.run_tree(cfg, ctrl, ROOT, P)
    upfront = api.load_upfront(grid, api.upfront_dir(cfg, ROOT, ctrl["grid_name"]))
    _raises(lambda: api.early_exit_rows(grid, features, P, ctrl), "load_pool")
    early = api.early_exit_rows(grid, features, P, ctrl, extra=pool_rows)
    ### the data ablation is exactly the controller of an unpooled run with the same settings
    alone = {**ctrl, "pool": {**ctrl["pool"], "folders": []}}
    main_only = api.main_only_rows(tree, features, ctrl)
    main_tree, main_features = api.run_tree(cfg, alone, ROOT, P)
    expected = api.run_controller(main_tree, main_features, alone, method="controller_main_only")
    assert main_only.equals(expected)
    ### upfront baselines: main-only (and labelled) until the extra features exist, pooled after
    assert api.load_pool_upfront(pool_rows) is None
    before = api.tokens_only_rows(grid, upfront, ctrl)
    assert set(before["train_data"]) == {"main-only"} and "train_data" not in api.tokens_only_rows(grid, upfront, alone)
    parts = [api.best_fixed_rows(grid, ctrl), early, main_only, before]
    both = api.save_baseline_rows(out / "policy_eval.parquet", parts)
    labelled = api.run_headline(both, ctrl, out)
    t1 = labelled["T1_headline"].set_index("method")["train_data"]
    assert t1["tokens_only"] == "main-only" and t1["upfront_15way"] == "not run" and t1["controller"] == "pooled"
    assert t1["controller_main_only"] == "main-only" and t1["best_fixed"] == "main-only"
    assert all("train_data" in labelled[name] for name in ("T3_comparisons", "T3_by_cap", "F10_iso_cost"))
    add_extra_upfront(Path(cfg["out_dir"]))
    found = api.load_pool_upfront(pool_rows)
    for call in (api.tokens_only_rows, api.upfront_15way_rows):
        after = call(grid, upfront, ctrl, found)
        assert set(after["train_data"]) == {"pooled"} and set(after["benchmark"]) == {"gqa", "textvqa"}
        assert set(after["split"]) == {"dev"}
    assert set(early["benchmark"]) == {"gqa", "textvqa"} and set(rows["method"]) == {"controller", "heuristic"}
    print("✓ PASS pool: every learned baseline gets the pool; main-only ablation and training-data labels")


def test_refusals(cfg: dict, ctrl: dict) -> None:
    grid, _ = api.load_controller_inputs(cfg, ctrl, ROOT)
    folder = Path(cfg["out_dir"]) / "extra_b8_padded" / "docvqa"
    original = pd.read_parquet(folder / "grid.parquet")
    for bad, text in ((original.assign(correct=original["correct"].where(original.index != 3)), "without a grade"),
                      (original.assign(benchmark="gqa"), "already"),
                      (original.assign(config_hash="other"), "config_hash"),
                      (original.assign(split="test"), "only")):
        bad.to_parquet(folder / "grid.parquet", index=False)
        _raises(lambda: api.load_pool(cfg, ctrl, ROOT, grid), text)
    original.to_parquet(folder / "grid.parquet", index=False)
    _raises(lambda: api.pool_folders(cfg, {"pool": {"folders": ["nothing*"]}}, ROOT), "nothing matches")
    _raises(lambda: api.build_tree(grid.assign(correct=np.nan), {}, P, ctrl), "without a grade")
    main = api.grid_dir(cfg, ROOT, ctrl["grid_name"]) / "grid.parquet"
    rows = pd.read_parquet(main)
    rows.assign(correct=rows["correct"].where(rows.index != 0)).to_parquet(main, index=False)
    _raises(lambda: api.load_controller_inputs(cfg, ctrl, ROOT), "without a grade")
    print("✓ PASS pool: ungraded rows, repeated datasets, other configs and test rows are refused")


if __name__ == "__main__":
    for test in (test_load_and_tree, test_weights, test_policies_apart, test_baselines_and_labels, test_refusals):
        with tempfile.TemporaryDirectory() as folder:
            test(*_setup(Path(folder)))
