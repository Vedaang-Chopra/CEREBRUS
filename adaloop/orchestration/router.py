"""CPU router training and task-conditioned cell rules."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from adaloop.core.controller.chooser import chooser_loss
from adaloop.core.controller.stop_gate import at_matched_cost, macro_bootstrap_ci
from adaloop.orchestration.cell_policies import cell_arrays, cell_rows, grid_cells
from adaloop.orchestration.choosers import _standardizer
from adaloop.orchestration.tree import check_test_allowed


class RouterMLP(nn.Module):
    """Predict a logit for each grid cell from upfront features."""

    def __init__(self, d_in: int, n_cells: int, hidden: int, dropout: float):
        super().__init__()
        self.layers = (nn.Linear(d_in, n_cells) if hidden == 0 else nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_cells)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return one logit per item and cell."""
        return self.layers(features)


def standardize_router(train: np.ndarray, *others: np.ndarray) -> tuple:
    """Standardize every split using only the training items."""
    mean, std = _standardizer(train, None)
    return tuple(np.asarray((x - mean) / std, dtype=np.float32) for x in (train, *others))


def train_router(train: tuple[np.ndarray, np.ndarray], val: tuple[np.ndarray, np.ndarray],
                 seed: int, hidden: int, cfg: dict) -> tuple[RouterMLP, float, int]:
    """Train one router and return its best validation-greedy reward and epoch."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    x, reward = (torch.as_tensor(a, dtype=torch.float32) for a in train)
    vx, vr = (torch.as_tensor(a, dtype=torch.float32) for a in val)
    model = RouterMLP(x.shape[1], reward.shape[1], hidden, cfg["dropout"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best_reward, best_epoch, best_state = -np.inf, 0, None
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for batch in torch.randperm(len(x), generator=generator).split(cfg["batch_size"]):
            loss = chooser_loss(model(x[batch]), reward[batch], cfg["entropy_bonus"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            picks = model(vx).argmax(dim=1)
            score = float(vr[torch.arange(len(vx)), picks].mean())
        if score > best_reward + 1e-9:
            best_reward, best_epoch = score, epoch
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    if best_state is None:
        raise ValueError("router training requires nonempty validation data and positive epochs")
    model.load_state_dict(best_state)
    model.eval()
    return model, best_reward, best_epoch


def task_rule_picks(train_tasks: np.ndarray, train_types: np.ndarray, rewards: np.ndarray,
                    eval_tasks: np.ndarray, eval_types: np.ndarray, min_type_items: int | None = None) -> np.ndarray:
    """Choose each task's best training cell, optionally conditioned on common question types."""
    train_tasks = np.asarray(train_tasks)
    train_types = np.asarray(train_types)
    global_pick = int(rewards.mean(axis=0).argmax())
    picks = []
    for task, kind in zip(eval_tasks, eval_types):
        task_mask = train_tasks == task
        if not task_mask.any():
            picks.append(global_pick)
            continue
        mask = task_mask
        type_mask = task_mask & (train_types == kind)
        if min_type_items is not None and type_mask.sum() >= min_type_items:
            mask = type_mask
        picks.append(int(rewards[mask].mean(axis=0).argmax()))
    return np.asarray(picks, dtype=int)


def router_data(grid: pd.DataFrame, features: dict, feature_set: list[str], ctrl: dict) -> dict:
    """Align grid arrays and feature blocks by key, with held-out image splits."""
    if "test" in set(grid["split"]) or ("fit_split" in grid and "test" in set(grid["fit_split"])):
        raise ValueError("test split is not allowed for the compute router")
    if "fit_split" in grid:
        grid = grid.assign(split=grid["fit_split"])
    splits = ctrl["splits"]
    names = list(dict.fromkeys([splits["train"], splits["val"], *splits["eval"]]))
    check_test_allowed(names)
    if "test" in names:
        raise ValueError("test split is not allowed for the compute router")
    cells = grid_cells(grid)
    data = {}
    for split in names:
        keys, values, costs, ref = cell_arrays(grid, split, cells)
        x = np.stack([np.concatenate([features[b, i][name] for name in feature_set])
                      for b, i in zip(keys.benchmark, keys.item_id)]) if feature_set else None
        types = grid[grid.split == split].drop_duplicates(["benchmark", "item_id"]).set_index(
            ["benchmark", "item_id"])["question_type"].reindex(pd.MultiIndex.from_frame(keys[["benchmark", "item_id"]]))
        data[split] = (keys, values, costs, ref, x, types.fillna("").to_numpy())
    return data


def router_rows(grid: pd.DataFrame, features: dict, feature_set: list[str], method: str,
                rcfg: dict, ctrl: dict) -> pd.DataFrame:
    """Choose architecture on validation, then emit validation and dev choices for every lambda and seed."""
    data = router_data(grid, features, feature_set, ctrl)
    splits = ctrl["splits"]
    train, val = data[splits["train"]], data[splits["val"]]
    eval_names = list(dict.fromkeys([splits["val"], *splits["eval"]]))
    cells = grid_cells(grid)
    outputs = []
    if method in ("task_rule", "type_rule"):
        for lam in rcfg["lambdas"]:
            rewards = train[1] - lam * train[2] / train[3][:, None]
            for split in eval_names:
                part = data[split]
                picks = task_rule_picks(train[0].benchmark.to_numpy(), train[5], rewards,
                                        part[0].benchmark.to_numpy(), part[5],
                                        rcfg["min_type_items"] if method == "type_rule" else None)
                outputs.append(cell_rows(part[0], cells, picks, part[1], part[2], part[3], method, k0=0.0, lam=lam))
        result = pd.concat(outputs, ignore_index=True)
        result.attrs["architecture"] = None
        return result
    xs = standardize_router(train[4], *(data[name][4] for name in eval_names))
    inputs = dict(zip(eval_names, xs[1:]))
    candidates = []
    for hidden in sorted(rcfg["hidden"]):
        runs = []
        for lam in rcfg["lambdas"]:
            tr = train[1] - lam * train[2] / train[3][:, None]
            vr = val[1] - lam * val[2] / val[3][:, None]
            for seed in rcfg["seeds"]:
                model, score, epoch = train_router((xs[0], tr), (inputs[splits["val"]], vr), seed, hidden, rcfg)
                runs.append((lam, seed, model, score, epoch))
        candidates.append((float(np.mean([run[3] for run in runs])), hidden, runs))
    score, hidden, runs = max(candidates, key=lambda c: (c[0], -c[1]))
    for lam, seed, model, _, _ in runs:
        for split in eval_names:
            part = data[split]
            with torch.no_grad():
                picks = model(torch.from_numpy(inputs[split])).argmax(dim=1).numpy()
            outputs.append(cell_rows(part[0], cells, picks, part[1], part[2], part[3], method,
                                     k0=0.0, lam=lam, seed=seed))
    result = pd.concat(outputs, ignore_index=True)
    result.attrs["architecture"] = {"hidden": hidden, "val_reward": score,
                                    "candidates": [{"hidden": h, "val_reward": s} for s, h, _ in candidates]}
    return result


def lambda_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Accuracy, total cost ratio and cell shares per method, split, lambda and seed."""
    result = []
    for (method, split, lam, seed), part in rows.dropna(subset=["lam"]).groupby(["method", "split", "lam", "seed"]):
        record = {"method": method, "split": split, "lam": lam, "seed": seed,
                  "accuracy": 100 * part.correct.mean(), "cost_frac": part.flops_total.mean() / part.cost_ref.mean()}
        record.update({f"share_{path}": count / len(part) for path, count in part.path.value_counts().items()})
        result.append(record)
    return pd.DataFrame(result).fillna(0)


def router_compare(rows: pd.DataFrame, ctrl: dict, rcfg: dict) -> pd.DataFrame:
    """Read per-seed curves at each cap and compare paired items to the fixed hull mix."""
    del rcfg
    results = []
    split = ctrl["splits"]["dev"]
    rows = rows[rows["split"] == split]
    methods = sorted(rows.loc[rows.lam.notna(), "method"].unique())
    for cap in ctrl["cap_fracs"]:
        fixed = rows[(rows.method == "best_fixed") & np.isclose(rows.cap_frac, cap)].set_index(["benchmark", "item_id"]).sort_index()
        oracle = rows[(rows.method == "oracle") & np.isclose(rows.cap_frac, cap)].set_index(["benchmark", "item_id"]).sort_index()
        for method in methods:
            curves = rows[rows.method == method]
            scores = []
            if not fixed.empty:
                for _, seed_rows in curves.groupby("seed"):
                    points, costs = [], []
                    for _, part in seed_rows.groupby("lam"):
                        aligned = part.set_index(["benchmark", "item_id"]).reindex(fixed.index)
                        if aligned.correct.isna().any():
                            raise ValueError(f"{method}: curve has missing items")
                        points.append(aligned.correct.to_numpy())
                        costs.append(aligned.flops_total.to_numpy() / fixed.cost_ref.mean())
                    score = at_matched_cost(np.asarray(points), np.asarray(costs), np.ones(len(fixed)), cap)
                    if score is not None:
                        scores.append(score)
            reachable = len(scores) == curves.seed.nunique() and bool(scores)
            record = {"method": method, "cap_frac": cap, "cost_frac": cap if reachable else np.nan,
                      "accuracy": np.nan, "diff_pts": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                      "oracle_accuracy": np.nan, "oracle_gap": np.nan,
                      "note": "" if reachable else "curve does not reach cap or fixed baseline missing"}
            if reachable:
                mean = np.mean(scores, axis=0)
                tasks = fixed.index.get_level_values("benchmark").to_numpy()
                diff, low, high = macro_bootstrap_ci(100 * (mean - fixed.correct.to_numpy()), tasks,
                                                     ctrl["bootstrap"]["n_boot"], ctrl["bootstrap"]["seed"])
                accuracy = 100 * np.mean([mean[tasks == task].mean() for task in np.unique(tasks)])
                oracle_aligned = oracle.reindex(fixed.index)
                oracle_acc = 100 * np.mean([oracle_aligned.correct.to_numpy()[tasks == task].mean() for task in np.unique(tasks)])
                record.update(accuracy=accuracy, diff_pts=diff, ci_low=low, ci_high=high,
                              oracle_accuracy=oracle_acc, oracle_gap=oracle_acc - accuracy)
                record.update({f"accuracy_{task}": 100 * mean[tasks == task].mean() for task in np.unique(tasks)})
            results.append(record)
    return pd.DataFrame(results)
