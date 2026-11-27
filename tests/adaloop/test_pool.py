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
from adaloop.core.controller.inputs import fit_normalizer, tree_data
from adaloop.core.controller.objectives import expected_reward_loss, supervised_loss
from adaloop.core.controller.pool import item_weights
from adaloop.core.controller.synthetic import synthetic_grid
from adaloop.core.controller.tree import action_mask
from adaloop.orchestration.features import save_features

EXTRA = {"docvqa": 16, "clevr": 8}  # items per split: unequal on purpose
P = api.SYNTHETIC_PARAMS


def _image(item_id: str) -> str:
    """Two items per image."""
    split = item_id.rstrip("0123456789")
    return f"{split}_image{int(item_id[len(split):]) // 2}"


def add_extra(tmp: Path, ctrl: dict) -> None:
    """One finished extra grid folder per dataset of EXTRA under <tmp>/extra_b8_padded/."""
    for n, (name, n_items) in enumerate(EXTRA.items()):
        folder = tmp / "extra_b8_padded" / name
        grid, features = synthetic_grid(n_items=n_items, seed=3 + n, benchmarks=(name,))
        folder.mkdir(parents=True)
        grid.to_parquet(folder / "grid.parquet", index=False)
        for (benchmark, item_id), feats in features.items():
            save_features(feats, folder / "features" / ctrl["variant"] / "synthetic", f"{benchmark}_{item_id}")
        ids = [item_id for _, item_id in features]
        items = [api.Item(item_id=i, benchmark=name, split=i.rstrip("0123456789"), image_id=_image(i),
                          image=None, question="", answers=()) for i in ids]
        api.save_item_images(items, folder)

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
    assert set(added["benchmark"]) == set(EXTRA) and set(added["split"]) == {"ctrl_train", "ctrl_val", "extra_dev"}
    assert set(tree[tree["split"] == "dev"]["benchmark"]) == {"gqa", "textvqa"}
    rows, _ = api.load_pool(cfg, ctrl, ROOT, grid)
    image = pd.Series(list(zip(rows["benchmark"], rows["item_id"].map(_image))), index=rows.index)
    assert not set(image[rows["fit_split"] == "ctrl_val"]) & set(image[rows["fit_split"] == "ctrl_train"])
    assert (rows.loc[rows["split"] == "dev", "fit_split"] == "extra_dev").all()
    print(f"✓ PASS pool: {len(added)} extra leaves in ctrl_train / ctrl_val / extra_dev; main trees unchanged")


def test_weights(cfg: dict, ctrl: dict) -> None:
    tree, features = api.run_tree(cfg, ctrl, ROOT, P)
    data = tree_data(tree, features, 0.5, 1.0, "ctrl_train")
    assert item_weights(data.keys, ctrl) is None  # balance: none
    balanced = {**ctrl, "pool": {**ctrl["pool"], "balance": "benchmark"}}
    weights = item_weights(data.keys, balanced)
    totals = pd.Series(weights).groupby(data.keys["benchmark"]).sum()
    assert len(totals) == 4 and np.allclose(totals, totals.iloc[0]) and np.isclose(weights.mean(), 1.0)
    _raises(lambda: item_weights(data.keys, {**ctrl, "pool": {**ctrl["pool"], "balance": "x"}}), "balance")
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
                 lambda x, r, w: expected_reward_loss(x, r, mask, 0.01, "uniform", w)):
        assert torch.isclose(loss(logits, rewards, torch.ones(4)), loss(logits, rewards, None))
        assert torch.isclose(loss(logits, rewards, half), loss(logits[:2], rewards[:2], None))
    print("✓ PASS pool: equal weight per benchmark in the loss and the standardization")


def test_policies_apart(cfg: dict, ctrl: dict) -> None:
    for balance in ("none", "benchmark"):
        run = {**ctrl, "pool": {**ctrl["pool"], "balance": balance}}
        rows = api.run_policies(cfg, run, ROOT, P)
        out = api.controller_dir(cfg, run, ROOT)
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
    assert api.run_policies(cfg, run, ROOT, P).equals(rows)
    original.to_parquet(path, index=False)
    ### the early-exit baseline must train on the same items as the controller
    grid, _ = api.load_controller_inputs(cfg, run, ROOT)
    pool_rows, _ = api.load_pool(cfg, run, ROOT, grid)
    _, features = api.run_tree(cfg, run, ROOT, P)
    _raises(lambda: api.early_exit_rows(grid, features, P, run), "load_pool")
    early = api.early_exit_rows(grid, features, P, run, extra=pool_rows)
    assert set(early["benchmark"]) == {"gqa", "textvqa"}
    print("✓ PASS pool: headline rows hold the main benchmarks only; extra dev is apart and changes nothing")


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
    (folder / "item_images.json").unlink()
    _raises(lambda: api.load_pool(cfg, ctrl, ROOT, grid), "save_item_images")
    _raises(lambda: api.pool_folders(cfg, {"pool": {"folders": ["nothing*"]}}, ROOT), "nothing matches")
    _raises(lambda: api.build_tree(grid.assign(correct=np.nan), {}, P, ctrl), "without a grade")
    main = api.grid_dir(cfg, ROOT, ctrl["grid_name"]) / "grid.parquet"
    rows = pd.read_parquet(main)
    rows.assign(correct=rows["correct"].where(rows.index != 0)).to_parquet(main, index=False)
    _raises(lambda: api.load_controller_inputs(cfg, ctrl, ROOT), "without a grade")
    print("✓ PASS pool: ungraded rows, repeated datasets, other configs and test rows are refused")


if __name__ == "__main__":
    for test in (test_load_and_tree, test_weights, test_policies_apart, test_refusals):
        with tempfile.TemporaryDirectory() as folder:
            test(*_setup(Path(folder)))
