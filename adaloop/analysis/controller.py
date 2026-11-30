"""CPU-only adaptive-loop analysis from saved per-pass grid rows."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adaloop.core.controller.stop_gate import at_matched_cost
from adaloop.core.signals.probe import auroc
from adaloop.core.controller.probe_gate import ridge_scores
from adaloop.core.eval.oracle import noise_oracle_gain
from adaloop.orchestration.results import result_path

ITEM = ["benchmark", "item_id"]


def _bootstrap(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Mean and percentile interval from an item bootstrap."""
    rng = np.random.default_rng(seed)
    boot = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def _auroc_summary(scores: np.ndarray, labels: np.ndarray, cfg: dict, seed: int) -> tuple[float, float, float, int, int]:
    """Return AUROC and item-bootstrap interval when both classes meet the configured minimum."""
    finite = np.isfinite(scores)
    scores, labels = scores[finite], np.asarray(labels, dtype=bool)[finite]
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    minimum = int(cfg.get("min_class_n", 10))
    if n_pos < minimum or n_neg < minimum:
        return np.nan, np.nan, np.nan, n_pos, n_neg
    value = auroc(scores, labels)
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(labels), size=(cfg["n_boot"], len(labels)))
    draws = [auroc(scores[index], labels[index]) for index in indexes]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return value, float(low), float(high), n_pos, n_neg


def _pass_arrays(rows: pd.DataFrame, k: float, variant: str = "base") -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One row per item and matrices (items, passes) for correctness and FLOPs."""
    part = rows[(rows["k"] == k) & (rows["rerun_id"] == 0) & (rows["split"] == "dev")]
    if "model_variant" in part:
        part = part[part["model_variant"] == variant]
    cells = part.pivot(index=ITEM, columns="R", values=["correct", "flops_total"]).sort_index()
    passes = sorted(cells["correct"].columns)
    scores = cells["correct"].reindex(columns=passes).to_numpy(float)
    costs = cells["flops_total"].reindex(columns=passes).to_numpy(float)
    if scores.size == 0 or np.isnan(scores).any() or np.isnan(costs).any():
        raise ValueError(f"k={k}: saved dev rows are missing one or more R cells")
    return cells.index.to_frame(index=False), scores, costs


def _attach_saved_features(keys: pd.DataFrame, grid: pd.DataFrame, folder: Path, cfg: dict, k: float) -> pd.DataFrame:
    """Attach first-pass scalar features and answer strings from the saved per-item files and rows."""
    part = grid[(grid["k"] == k) & (grid["R"] == 1) & (grid["rerun_id"] == 0)
                & (grid["split"] == cfg.get("split", "dev"))]
    if "model_variant" in part:
        part = part[part["model_variant"] == cfg.get("variant", "base")]
    if "pred" in part:
        pred = part[[*ITEM, "pred"]].drop_duplicates(ITEM)
        keys = keys.merge(pred, on=ITEM, how="left")
        for p in sorted(grid["R"].unique()):
            answer = grid[(grid["k"] == k) & (grid["R"] == p) & (grid["rerun_id"] == 0)
                          & (grid["split"] == cfg.get("split", "dev"))][[*ITEM, "pred", "token_ids"]]
            if "model_variant" in grid:
                answer = grid[(grid["k"] == k) & (grid["R"] == p) & (grid["rerun_id"] == 0)
                              & (grid["split"] == cfg.get("split", "dev"))
                              & (grid["model_variant"] == cfg.get("variant", "base"))][[*ITEM, "pred", "token_ids"]]
            answer = answer.drop_duplicates(ITEM).rename(columns={"pred": f"pred_{p}", "token_ids": f"tokens_{p}"})
            keys = keys.merge(answer, on=ITEM, how="left")
    digests = part.groupby(ITEM)["config_hash"].first() if "config_hash" in part else pd.Series(dtype=str)
    features = []
    for benchmark, item_id in keys[ITEM].itertuples(index=False, name=None):
        digest = digests.get((benchmark, item_id))
        path = folder / "features" / cfg.get("variant", "base") / str(digest) / f"{benchmark}_{item_id}.pt"
        if digest is None or not path.is_file():
            features.append({})
            continue
        saved = torch.load(path, map_location="cpu", weights_only=True)
        row = {}
        for name in cfg.get("confidence_features", []):
            values = [saved.get((k, p), {}).get(name) for p in sorted(grid["R"].unique())]
            if values and all(value is not None for value in values):
                row[name] = np.asarray(values, dtype=float)
        hidden = [saved.get((k, p), {}).get("h_last") for p in sorted(grid["R"].unique())]
        if hidden and all(value is not None for value in hidden):
            row["h_last"] = np.stack([value.float().numpy() for value in hidden])
        features.append(row)
    return pd.concat([keys.reset_index(drop=True), pd.DataFrame(features)], axis=1)


def _fold_ids(keys: pd.DataFrame, seed: int) -> np.ndarray:
    """Deterministic two-fold assignments, shuffled separately inside each benchmark."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(keys), dtype=int)
    for _, indexes in keys.groupby("benchmark", sort=True).indices.items():
        shuffled = np.asarray(indexes)[rng.permutation(len(indexes))]
        fold[shuffled[1::2]] = 1
    return fold


def _choose_threshold(train_x: np.ndarray, correct: np.ndarray, costs: np.ndarray, pass_index: int,
                      feature: str, lam: float) -> float:
    """Choose an early-exit threshold by accuracy minus normalized compute on training items."""
    valid = np.isfinite(train_x)
    if not valid.any():
        return float("inf")
    candidates = np.unique(np.r_[train_x[valid], np.inf])
    best, chosen = -np.inf, float("inf")
    for threshold in candidates:
        stop = train_x >= threshold if feature == "top1_prob" else train_x <= threshold
        value = np.mean(np.where(stop, correct[:, pass_index] - lam * costs[:, pass_index] / costs[:, -1],
                                 correct[:, -1] - lam))
        if value > best:
            best, chosen = value, float(threshold)
    return chosen


def _crossfit_threshold_exits(keys: pd.DataFrame, correct: np.ndarray, costs: np.ndarray, feature: str,
                             seed: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Return cross-fitted stop decisions and the fold assigned to each item."""
    fold = _fold_ids(keys, seed)
    exits = np.full(len(keys), correct.shape[1] - 1, dtype=int)
    for heldout in (0, 1):
        fit, score = fold != heldout, fold == heldout
        signal = np.stack(keys.loc[:, feature].to_numpy())
        for p in range(correct.shape[1] - 1):
            threshold = _choose_threshold(signal[fit, p], correct[fit], costs[fit], p, feature, lam)
            stop = signal[score, p] >= threshold if feature == "top1_prob" else signal[score, p] <= threshold
            indexes = np.flatnonzero(score)
            exits[indexes[(exits[indexes] == correct.shape[1] - 1) & stop]] = p
    return exits, fold


def _policy_tables(keys: pd.DataFrame, correct: np.ndarray, costs: np.ndarray, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-fitted policy results and per-task accuracy/cost rows."""
    n, passes = correct.shape
    folds = _fold_ids(keys, cfg["seed"])
    policies: dict[str, np.ndarray] = {f"fixed_R{p + 1}": np.full(n, p, dtype=int) for p in range(passes)}
    policies["oracle"] = np.argmax(correct - 0.25 * costs / costs[:, -1:], axis=1)
    if "pred" in keys:
        answer_cols = [f"pred_{p}" for p in range(1, passes + 1) if f"pred_{p}" in keys]
        if len(answer_cols) == passes:
            same = np.column_stack([keys[answer_cols[p]].fillna("").to_numpy() == keys[answer_cols[p - 1]].fillna("").to_numpy()
                                    for p in range(1, passes)]) if passes > 1 else np.zeros((n, 0), bool)
            repeated = np.full(n, passes - 1, dtype=int)
            for p in range(1, passes):
                repeated[(repeated == passes - 1) & same[:, p - 1]] = p
            policies["repeat_string"] = repeated
            token_cols = [f"tokens_{p}" for p in range(1, passes + 1) if f"tokens_{p}" in keys]
            if len(token_cols) == passes and passes > 1:
                first_tokens = [keys[column].map(lambda tokens: tokens[0] if isinstance(tokens, (list, tuple)) and tokens else None)
                                for column in token_cols]
                token_same = np.column_stack([first_tokens[p].to_numpy() == first_tokens[p - 1].to_numpy()
                                              for p in range(1, passes)])
                token_exit = np.full(n, passes - 1, dtype=int)
                for p in range(1, passes):
                    token_exit[(token_exit == passes - 1) & token_same[:, p - 1]] = p
                policies["repeat_token"] = token_exit
    # Confidence policies use the first-pass signals when saved in the grid rows.
    for feature in cfg.get("confidence_features", []):
        if feature not in keys or not all(isinstance(value, np.ndarray) for value in keys[feature]):
            continue
        exit_at, _ = _crossfit_threshold_exits(keys, correct, costs, feature, cfg["seed"], cfg.get("threshold_lam", 0.25))
        policies[f"threshold_{feature}"] = exit_at
    for label, task_specific in (("best_fixed_dev", False), ("task_fixed_dev", True)):
        exit_at = np.full(n, passes - 1, dtype=int)
        for heldout in (0, 1):
            fit, score = folds != heldout, folds == heldout
            groups = keys["benchmark"].to_numpy() if task_specific else np.full(n, "pooled")
            for group in np.unique(groups[score]):
                use_fit, use_score = fit & (groups == group), score & (groups == group)
                if not use_fit.any():
                    continue
                selected = int(np.argmax(correct[use_fit].mean(axis=0)))
                exit_at[use_score] = selected
        policies[label] = exit_at
    rows, per_task = [], []
    fixed_scores = np.stack([correct[:, p] for p in range(passes)])
    fixed_costs = np.stack([costs[:, p] for p in range(passes)])
    for name, chosen in policies.items():
        item = np.arange(n)
        acc = correct[item, chosen]
        spent = costs[item, chosen]
        mean, low, high = _bootstrap(acc, cfg["n_boot"], cfg["seed"])
        target = float(spent.mean())
        if name.startswith("fixed_R"):
            matched = None
        else:
            matched = at_matched_cost(correct.T, costs.T, np.ones(n), target)
        diff, diff_low, diff_high = (np.nan, np.nan, np.nan) if matched is None else _bootstrap(acc - matched, cfg["n_boot"], cfg["seed"])
        rows.append({"policy": name, "accuracy": 100 * mean, "accuracy_low": 100 * low, "accuracy_high": 100 * high,
                     "mean_gflops": spent.mean() / 1e9, "mean_passes": (chosen + 1).mean(),
                     "diff_matched_fixed": 100 * diff, "diff_low": 100 * diff_low, "diff_high": 100 * diff_high,
                     "selection": "exploratory"})
        for task in sorted(keys["benchmark"].unique()):
            use = keys["benchmark"].to_numpy() == task
            per_task.append({"task": task, "policy": name, "n": int(use.sum()),
                             "accuracy": 100 * acc[use].mean(), "mean_gflops": spent[use].mean() / 1e9,
                             "mean_passes": (chosen[use] + 1).mean()})
    return pd.DataFrame(rows), pd.DataFrame(per_task)


def _signal_table(keys: pd.DataFrame, correct: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Cross-fitted signal AUROC for correctness now and later-fix, pooled and within task."""
    rows = []
    folds = _fold_ids(keys, cfg["seed"])
    for feature in cfg.get("confidence_features", []):
        if feature not in keys or not all(isinstance(value, np.ndarray) for value in keys[feature]):
            continue
        x = np.stack(keys[feature].to_numpy())
        for p in range(correct.shape[1] - 1):
            wrong = correct[:, p] == 0
            later_fix = wrong & (correct[:, p + 1:].max(axis=1) > 0)
            for target, label, eligible in (("correct_now", correct[:, p] > 0, np.ones(len(keys), bool)),
                                            ("later_fix", later_fix, wrong)):
                for task in ["pooled", *sorted(keys["benchmark"].unique())]:
                    use = np.ones(len(keys), bool) if task == "pooled" else keys["benchmark"].to_numpy() == task
                    subset = use & eligible
                    value, low, high, n_pos, n_neg = _auroc_summary(
                        x[subset, p], label[subset], cfg, cfg["seed"] + p)
                    rows.append({"task": task, "feature": feature, "pass": p + 1, "target": target,
                                 "auroc": value, "auroc_low": low, "auroc_high": high,
                                 "n_pos": n_pos, "n_neg": n_neg,
                                 "baseline_auroc": np.nan, "selection": "exploratory"})
    if "h_last" in keys and all(isinstance(value, np.ndarray) for value in keys["h_last"]):
        h = np.stack(keys["h_last"].to_numpy()).astype(np.float64)
        task_names = keys["benchmark"].to_numpy()
        for p in range(correct.shape[1] - 1):
            for target, label, eligible in (("correct_now", correct[:, p] > 0, np.ones(len(keys), bool)),
                                            ("later_fix", (correct[:, p] == 0) & (correct[:, p + 1:].max(axis=1) > 0),
                                             correct[:, p] == 0)):
                score = np.full(len(keys), np.nan)
                for heldout in (0, 1):
                    fit, test = (folds != heldout) & eligible, (folds == heldout) & eligible
                    if fit.sum() > 1 and len(np.unique(label[fit])) == 2:
                        w = np.ones(len(keys), dtype=float)
                        score[test] = ridge_scores(h[:, p], label.astype(float), w, fit, test, 1000.0)
                for task in ["pooled", *sorted(set(task_names))]:
                    use = np.ones(len(keys), bool) if task == "pooled" else task_names == task
                    use &= eligible & np.isfinite(score)
                    auc, low, high, n_pos, n_neg = _auroc_summary(
                        score[use], label[use], cfg, cfg["seed"] + p)
                    identity_scores = np.zeros(len(keys), dtype=float)
                    for heldout in (0, 1):
                        fit_task = (folds != heldout) & eligible
                        score_task = (folds == heldout) & eligible
                        for name in np.unique(task_names):
                            source = fit_task & (task_names == name)
                            dest = score_task & (task_names == name)
                            identity_scores[dest] = label[source].mean() if source.any() else 0.5
                    baseline = (auroc(identity_scores[use], label[use])
                                if n_pos >= int(cfg.get("min_class_n", 10))
                                and n_neg >= int(cfg.get("min_class_n", 10)) else np.nan)
                    rows.append({"task": task, "feature": "h_last", "pass": p + 1, "target": target,
                                 "auroc": auc, "auroc_low": low, "auroc_high": high,
                                 "n_pos": n_pos, "n_neg": n_neg,
                                 "baseline_auroc": baseline,
                                 "selection": "exploratory"})
    return pd.DataFrame(rows)


def controller_tables(cfg: dict, root: str | Path) -> dict[str, pd.DataFrame]:
    """Build exploratory controller policy, signal, and headroom tables from saved dev rows only."""
    folder = result_path(cfg.get("result_name", "grid_main"), root)
    grid = pd.read_parquet(folder / "grid.parquet")
    if "test" in set(grid["split"]):
        grid = grid[grid["split"] != "test"]
    dev = grid[(grid["split"] == cfg.get("split", "dev")) & (grid["rerun_id"] == 0)]
    if dev.empty:
        raise ValueError(f"no saved dev rows in {folder / 'grid.parquet'}")
    policies, tasks, signal_rows, headroom, exit_rows = [], [], [], [], []
    for k in cfg.get("ks", [1.0, 0.5]):
        available = grid[(grid["k"] == k) & (grid["split"] == cfg.get("split", "dev")) & (grid["rerun_id"] == 0)]
        if "model_variant" in available:
            available = available[available["model_variant"] == cfg.get("variant", "base")]
        if available.empty:
            print(f"NOTE k={k} omitted: no saved dev rows in {folder / 'grid.parquet'}")
            continue
        missing_passes = set(cfg.get("R_values", [1, 2, 3, 4, 5])) - set(available["R"])
        if missing_passes:
            raise ValueError(f"k={k} is missing R={sorted(missing_passes)} dev rows in {folder / 'grid.parquet'}")
        keys, correct, costs = _pass_arrays(available, k, cfg.get("variant", "base"))
        keys = _attach_saved_features(keys, grid, folder, cfg, k)
        result, task_result = _policy_tables(keys, correct, costs, cfg)
        result.insert(0, "k", k)
        task_result.insert(0, "k", k)
        policies.append(result)
        tasks.append(task_result)
        signal_rows.append(_signal_table(keys, correct, cfg).assign(k=k))
        oracle = np.argmax(correct - 0.25 * costs / costs[:, -1:], axis=1)
        exit_rows.append(pd.DataFrame([{"k": k, "share_exit_best": float((oracle == 0).mean()), "selection": "exploratory"}]))
        best_fixed = max(float(correct[:, p].mean()) for p in range(correct.shape[1]))
        oracle_accuracy = float(correct[np.arange(len(correct)), oracle].mean())
        rerun = grid[(grid["k"] == k) & (grid["rerun_id"] == 1) & (grid["split"] == cfg.get("split", "dev"))]
        if "model_variant" in rerun:
            rerun = rerun[rerun["model_variant"] == cfg.get("variant", "base")]
        noise = np.nan
        if not rerun.empty:
            main_wide = grid[(grid["k"] == k) & (grid["rerun_id"] == 0) & (grid["split"] == cfg.get("split", "dev"))]
            if "model_variant" in main_wide:
                main_wide = main_wide[main_wide["model_variant"] == cfg.get("variant", "base")]
            shared = sorted(set(map(tuple, main_wide[ITEM].to_numpy())) & set(map(tuple, rerun[ITEM].to_numpy())))
            if shared:
                def matrices(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
                    use = frame.set_index(ITEM).index.isin(shared)
                    pivot = frame[use].pivot(index=ITEM, columns="R", values=["correct", "flops_total"]).sort_index()
                    return pivot["correct"].to_numpy(float), pivot["flops_total"].to_numpy(float)
                values, run_costs = matrices(main_wide)
                values_again, run_costs_again = matrices(rerun)
                if all(np.isfinite(array).all() for array in (values, run_costs, values_again, run_costs_again)):
                    cost_ref = float(run_costs[:, min(2, run_costs.shape[1] - 1)].mean())
                    gain = noise_oracle_gain(values, run_costs, values_again, run_costs_again, cost_ref)
                    if gain is not None:
                        noise = 100.0 * float(np.mean(gain))
        headroom.append(pd.DataFrame([{"k": k, "best_fixed_accuracy": 100 * best_fixed,
                                       "oracle_accuracy": 100 * oracle_accuracy, "noise_oracle_gain": noise,
                                       "oracle_headroom": 100 * (oracle_accuracy - best_fixed),
                                       "headroom_after_noise": 100 * (oracle_accuracy - best_fixed) - noise,
                                       "selection": "exploratory"}]))
    controller_path = Path(root) / "execution_results" / "mvp" / cfg.get("policy_result", "controller") / "policy_eval.parquet"
    if controller_path.exists():
        saved = pd.read_parquet(controller_path)
        saved = saved[saved["split"].eq(cfg.get("split", "dev"))]
        if not saved.empty:
            summary = saved.groupby("method", as_index=False).agg(accuracy=("correct", "mean"), mean_gflops=("flops_total", "mean"))
            summary = summary.rename(columns={"method": "policy"}).assign(k=1.0, accuracy=lambda frame: 100 * frame["accuracy"],
                                                                            mean_passes=np.nan, diff_matched_fixed=np.nan,
                                                                            diff_low=np.nan, diff_high=np.nan,
                                                                            selection="saved controller results")
            policies.append(summary)
    return {"policies_matched": pd.concat(policies, ignore_index=True), "per_task": pd.concat(tasks, ignore_index=True),
            "signals_auroc": pd.concat(signal_rows, ignore_index=True), "headroom": pd.concat(headroom, ignore_index=True),
            "exit_best_share": pd.concat(exit_rows, ignore_index=True)}
