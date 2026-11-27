"""S12: train the controller and tune the heuristic per k0 (policy_eval rows).

Controller: weights on ctrl_train, epoch on ctrl_val. Heuristic: thresholds on ctrl_train + ctrl_val. dev picks
nothing here; it only picks (k0, lambda) per cost cap afterwards.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adaloop.core.controller.heuristic import HEURISTIC_FEATURES, heuristic_actions, threshold_grid
from adaloop.core.controller.inputs import fit_normalizer, policy_inputs, tree_data
from adaloop.core.controller.objectives import expected_reward_loss, leaf_rewards, supervised_loss
from adaloop.core.controller.policy import Policy
from adaloop.core.controller.pool import EXTRA_DEV, item_weights, pooled
from adaloop.core.controller.rows import leaf_costs, policy_rows
from adaloop.core.controller.tree import action_mask, charged, walk
from adaloop.orchestration.tree import check_test_allowed
from adaloop.schemas.runs import TreeData

OBJECTIVES = ("expected_reward", "supervised")


def _tensors(data: TreeData, norm: dict, ctrl: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(h, node scalars, h_index) of the trees, standardized with the training statistics."""
    h, scalars = policy_inputs(data, ctrl["features"], norm)
    return torch.from_numpy(h), torch.from_numpy(scalars), torch.from_numpy(data.h_index)


def charged_costs(ctrl: dict) -> tuple[bool, bool]:
    """(pays readouts, pays state sums) of a controller with the settings `ctrl`."""
    readout, state = charged(ctrl["features"])
    return readout and ctrl["charge_features"], state and ctrl["charge_features"]


def tree_rewards(data: TreeData, lam: float, pays: tuple[bool, bool]) -> torch.Tensor:
    """(N, B, R) reward of every leaf for a method with the charges `pays`."""
    cost = torch.from_numpy(leaf_costs(data, *pays) / data.cost_ref[:, None, None]).float()
    correct = torch.tensor(data.correct, dtype=torch.float32)  # a copy: pandas arrays are read-only
    return leaf_rewards(correct, cost, torch.ones(len(data.cost_ref)), lam)  # cost already divided by cost_ref


def greedy_exits(policy: Policy, data: TreeData, norm: dict, ctrl: dict) -> tuple[np.ndarray, np.ndarray]:
    """Exit nodes when the policy takes its most likely allowed action at every node."""
    policy.eval()
    mask = torch.from_numpy(action_mask(*data.correct.shape[1:]))
    with torch.no_grad():
        logits = policy(*_tensors(data, norm, ctrl))
    return walk(logits.masked_fill(~mask, float("-inf")).argmax(dim=-1).numpy())


def train_policy(train: TreeData, val: TreeData, lam: float, seed: int, ctrl: dict) -> tuple[Policy, dict, dict]:
    """One controller for one (k0, lam, seed): (policy at its best val epoch, normalizer, info).

    Mini-batches of whole trees; the epoch is chosen by the mean reward of the greedy policy on `val`.
    """
    if ctrl["objective"] not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {ctrl['objective']!r}")
    torch.manual_seed(seed)  # weights and dropout
    order = torch.Generator().manual_seed(seed)  # batches
    weight, val_weight = item_weights(train.keys, ctrl), item_weights(val.keys, ctrl)  # None unless balancing
    norm = fit_normalizer(train, ctrl["features"], weight)
    weight = None if weight is None else torch.from_numpy(weight)
    h, scalars, h_index = _tensors(train, norm, ctrl)
    mask = torch.from_numpy(action_mask(*train.correct.shape[1:]))
    rewards = tree_rewards(train, lam, charged_costs(ctrl))  # (N, B, R)
    val_rewards = tree_rewards(val, lam, charged_costs(ctrl)).numpy()
    policy = Policy(h.shape[-1], scalars.shape[-1], ctrl)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=ctrl["lr"], weight_decay=ctrl["weight_decay"])
    best = {"reward": -np.inf, "epoch": 0, "state": None}
    for epoch in range(1, ctrl["epochs"] + 1):
        policy.train()
        for batch in torch.randperm(len(h), generator=order).split(ctrl["batch_trees"]):
            logits = policy(h[batch], scalars[batch], h_index)
            w = None if weight is None else weight[batch]
            if ctrl["objective"] == "supervised":
                loss = supervised_loss(logits, rewards[batch], mask, w)
            else:
                loss = expected_reward_loss(logits, rewards[batch], mask, ctrl["entropy_bonus"], ctrl["node_weight"], w)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        b, q = greedy_exits(policy, val, norm, ctrl)
        reward = float(np.average(val_rewards[np.arange(len(b)), b, q], weights=val_weight))
        if reward > best["reward"] + 1e-9:
            best = {"reward": reward, "epoch": epoch,
                    "state": {name: value.clone() for name, value in policy.state_dict().items()}}
        elif epoch - best["epoch"] >= ctrl["patience"]:
            break
    policy.load_state_dict(best["state"])
    policy.eval()
    return policy, norm, {"best_epoch": best["epoch"], "val_reward": best["reward"], "epochs_run": epoch}


def _splits(tree: pd.DataFrame, features: dict, ctrl: dict, k0: float) -> dict[str, TreeData]:
    """TreeData of the train, val and evaluation splits at k0."""
    names = [ctrl["splits"]["train"], ctrl["splits"]["val"], *ctrl["splits"]["eval"]]
    check_test_allowed(names)
    if pooled(ctrl) and EXTRA_DEV in set(tree["split"]):
        names.append(EXTRA_DEV)
    return {name: tree_data(tree, features, k0, ctrl["look"]["k"], name) for name in dict.fromkeys(names)}


def main_val_reward(policy: Policy, val: TreeData, norm: dict, ctrl: dict, lam: float, benchmarks: set) -> float:
    """Mean greedy reward on the ctrl_val items of `benchmarks` only (what chooses the architecture when pooling)."""
    b, q = greedy_exits(policy, val, norm, ctrl)
    reward = tree_rewards(val, lam, charged_costs(ctrl)).numpy()[np.arange(len(b)), b, q]
    return float(reward[val.keys["benchmark"].isin(benchmarks).to_numpy()].mean())


def run_controller(tree: pd.DataFrame, features: dict, ctrl: dict, weights_dir: str | Path | None = None,
                   method: str = "controller", log: list[dict] | None = None,
                   extra: list[pd.DataFrame] | None = None) -> pd.DataFrame:
    """policy_eval rows of the learned controller: every k0 x lambda x seed on the `eval` splits.

    `log` gets one record per run: k0, lam, seed, val_reward and best_epoch.
    Pooled training (`pool.folders`): the epoch comes from the pooled ctrl_val, `val_reward` in `log` is that of the
    main benchmarks (those of the dev split) and `extra` gets the policy rows of `extra_dev`, never mixed into the result.
    """
    # the gradient of h[:, h_index] accumulates in parallel on CPU unless deterministic algorithms are on
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    rows = []
    for k0 in dict.fromkeys(tree["k0"]):
        data = _splits(tree, features, ctrl, k0)
        train, val = data[ctrl["splits"]["train"]], data[ctrl["splits"]["val"]]
        for lam in ctrl["lambdas"]:
            for seed in ctrl["seeds"]:
                start = time.perf_counter()
                policy, norm, info = train_policy(train, val, lam, seed, ctrl)
                print(f"{method} k0={k0} lam={lam} seed={seed}: epoch {info['best_epoch']}/{info['epochs_run']} | "
                      f"val reward {info['val_reward']:.4f} | {time.perf_counter() - start:.1f}s")
                if pooled(ctrl):  # the architecture is chosen on the main benchmarks, not on the pooled mean
                    main = set(data[ctrl["splits"]["dev"]].keys["benchmark"])
                    info = {**info, "val_reward_pooled": info["val_reward"],
                            "val_reward": main_val_reward(policy, val, norm, ctrl, lam, main)}
                if log is not None:
                    log.append({"k0": k0, "lam": lam, "seed": seed, **info})
                if weights_dir is not None:
                    Path(weights_dir).mkdir(parents=True, exist_ok=True)
                    torch.save({"state": policy.state_dict(), "norm": {k: torch.from_numpy(v) for k, v in norm.items()},
                                "ctrl": ctrl, **info}, Path(weights_dir) / f"{method}_k{k0}_lam{lam}_seed{seed}.pt")
                for split in ctrl["splits"]["eval"]:
                    exits = greedy_exits(policy, data[split], norm, ctrl)
                    rows.append(policy_rows(data[split], exits, method, lam, seed, *charged_costs(ctrl)))
                if extra is not None and EXTRA_DEV in data:
                    exits = greedy_exits(policy, data[EXTRA_DEV], norm, ctrl)
                    extra.append(policy_rows(data[EXTRA_DEV], exits, method, lam, seed, *charged_costs(ctrl)))
    torch.use_deterministic_algorithms(previous)
    return pd.concat(rows, ignore_index=True)


def run_heuristic(tree: pd.DataFrame, features: dict, ctrl: dict,
                  extra: list[pd.DataFrame] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(policy_eval rows, chosen thresholds) of the heuristic: per k0 and lambda, the thresholds with the best mean
    reward on the train and val items together (the search is its training; it has no epochs). It reads readout
    features and attention mass, so it pays for both. `extra`: as in `run_controller`."""
    readout, state = charged(HEURISTIC_FEATURES)
    pays = (readout and ctrl["charge_features"], state and ctrl["charge_features"])
    splits = ctrl["splits"]
    check_test_allowed(splits["eval"])
    rows, chosen = [], []
    for k0 in dict.fromkeys(tree["k0"]):
        data = _splits(tree, features, ctrl, k0)
        fit = tree_data(tree, features, k0, ctrl["look"]["k"], [splits["train"], splits["val"]])
        grid = threshold_grid(fit, ctrl["heuristic"])
        item = np.arange(len(fit.keys))
        weight = item_weights(fit.keys, ctrl)
        exits = [walk(heuristic_actions(fit, **thresholds)) for thresholds in grid]
        for lam in ctrl["lambdas"]:
            reward = tree_rewards(fit, lam, pays).numpy()
            means = [np.average(reward[item, b, q], weights=weight) for b, q in exits]
            best = grid[int(np.argmax(means))]
            chosen.append({"k0": k0, "lam": lam, **best, "train_reward": float(max(means))})
            for split in splits["eval"]:
                picks = walk(heuristic_actions(data[split], **best))
                rows.append(policy_rows(data[split], picks, "heuristic", lam, 0, *pays))
            if extra is not None and EXTRA_DEV in data:
                picks = walk(heuristic_actions(data[EXTRA_DEV], **best))
                extra.append(policy_rows(data[EXTRA_DEV], picks, "heuristic", lam, 0, *pays))
        print(f"heuristic k0={k0}: {len(grid)} threshold sets tried on {len(fit.keys)} train items")
    return pd.concat(rows, ignore_index=True), pd.DataFrame(chosen)
