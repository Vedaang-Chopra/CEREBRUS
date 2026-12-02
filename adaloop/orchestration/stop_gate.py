"""Train the stop / loop gate, score it beside the simple stopping rules, and save the tables. CPU only."""
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adaloop.core.controller.look_labels import LABELS, cv_auroc, look_labels
from adaloop.core.controller.linear_adaptor import (
    fit_head, head_probs, head_quality, pick_threshold, stop_labels, stop_metrics,
)
from adaloop.core.controller.probe_gate import (
    cross_fitted_scores,
    fit_linear_stop,
    fit_thresholds,
    linear_exits,
    probe_features,
    threshold_exits,
)
from adaloop.core.controller.rows import leaf_costs
from adaloop.core.controller.stop_gate import (
    at_matched_cost,
    best_pass,
    exit_shares,
    first_repeat,
    macro_bootstrap_ci,
    oracle_exits,
    take_items,
    task_weights,
)
from adaloop.core.cost.meta import cost_params_from_config
from adaloop.orchestration.controller import charged_costs, greedy_exits, train_policy
from adaloop.orchestration.stop_gate_data import build_gate_data, load_gate_grids
from adaloop.schemas.runs import TreeData


def gate_settings(ctrl: dict, gate: dict, arch: str) -> dict:
    """controller.yaml's training settings with the gate's inputs and one of its architectures."""
    return {**ctrl, **gate["archs"][arch], "features": gate["features"], "look": {**ctrl["look"], "k": 1.0},
            "pool": {"folders": []}}


def load_stop_inputs(cfg: dict, ctrl: dict, gate: dict, root: str | Path) -> tuple[dict, pd.DataFrame]:
    """({k: (TreeData, same-answer, earlier decode FLOPs)} for every k of the gate, per-task summary)."""
    grid, features, summary = load_gate_grids(cfg, ctrl, gate, root)
    arch = next(iter(gate["archs"]))
    data = build_gate_data(grid, features, cost_params_from_config(cfg["model_id"]), gate_settings(ctrl, gate, arch),
                           gate["ks"])
    return data, summary


def train_gates(data: TreeData, ctrl: dict, gate: dict, k: float) -> tuple[dict, pd.DataFrame]:
    """({(arch, lam, seed): (policy, normalizer)}, one row per run) trained on `train`, epoch chosen on `val`.

    Every task has the same total weight in training and in the val reward.
    """
    split = data.keys["split"].to_numpy()
    train, val = take_items(data, split == "train"), take_items(data, split == "val")
    weights = (task_weights(train.keys["benchmark"]), task_weights(val.keys["benchmark"]))
    models, rows = {}, []
    for arch in gate["archs"]:
        settings = gate_settings(ctrl, gate, arch)
        for lam in settings["lambdas"]:
            for seed in settings["seeds"]:
                start = time.perf_counter()
                policy, norm, info = train_policy(train, val, lam, seed, settings, weights=weights)
                models[arch, lam, seed] = (policy, norm)
                rows.append({"k_train": k, "arch": arch, "lam": lam, "seed": seed, **info,
                             "n_train": len(train.keys), "n_val": len(val.keys)})
            print(f"gate k={k} {arch} lam={lam}: val reward {np.mean([r['val_reward'] for r in rows[-3:]]):.4f} | "
                  f"{time.perf_counter() - start:.1f}s per seed")
    return models, pd.DataFrame(rows)


def _picked(table: np.ndarray, exits: np.ndarray) -> np.ndarray:
    """(N,) the entry of an (N, R) table at every item's exit."""
    return table[np.arange(len(exits)), exits]


def score_rules(data: TreeData, same: np.ndarray, decode: np.ndarray, ctrl: dict, gate: dict) -> dict:
    """{(method, arch, lam): (correct (N,), cost (N,), exits (seeds, N))} of every rule that is not learned."""
    ref = data.cost_ref[:, None]
    correct = data.correct[:, 0]  # (N, R)
    fixed = data.flops_cell[:, 0] / ref  # a fixed setting pays no readout
    paying = leaf_costs(data, *charged_costs({**ctrl, "features": gate["features"]}))[:, 0] / ref
    n, R_max = correct.shape
    out = {}

    def add(key: tuple, exits: np.ndarray, cost: np.ndarray) -> None:
        out[key] = (_picked(correct, exits), _picked(cost, exits), exits[None])

    for r in range(R_max):
        add((f"fixed_{r + 1}", "", 0.0), np.full(n, r), fixed)
    add(("repeat_token", "", 0.0), first_repeat(data.raw["pred_changed"][:, 0] == 0), paying)
    add(("repeat_string", "", 0.0), first_repeat(same), paying + decode / ref)  # also decodes every earlier answer
    task = data.keys["benchmark"].to_numpy()
    fit = data.keys["split"].isin(["train", "val"]).to_numpy()
    for lam in ctrl["lambdas"]:
        add(("oracle", "", lam), oracle_exits(correct, fixed, lam), fixed)
        exits = np.full(n, -1)
        for name in np.unique(task):
            part = (task == name) & fit
            if part.any():
                exits[task == name] = best_pass(correct[part], fixed[part], np.ones(part.sum()), lam)
        known = exits >= 0  # judge-graded tasks have no train items: no per-task choice for them
        values = (_picked(correct, np.maximum(exits, 0)), _picked(fixed, np.maximum(exits, 0)))
        out["task_fixed", "", lam] = (*(np.where(known, v, np.nan) for v in values), exits[None])
    return out


def gate_exits(data: TreeData, models: dict, ctrl: dict, gate: dict) -> dict:
    """{(arch, lam, seed): (exit (N,), pays the readout)} of the trained policies on `data`."""
    pays = charged_costs({**ctrl, "features": gate["features"]})[0]
    return {(arch, lam, seed): (greedy_exits(policy, data, norm, gate_settings(ctrl, gate, arch))[1], pays)
            for (arch, lam, seed), (policy, norm) in models.items()}


def score_gates(data: TreeData, exits: dict, ctrl: dict) -> dict:
    """{("gate", arch, lam): (correct (N,), cost (N,), exits (seeds, N))}, correct and cost averaged over seeds."""
    ref = data.cost_ref[:, None]
    costs = {True: leaf_costs(data, ctrl["charge_features"], False)[:, 0] / ref, False: data.flops_cell[:, 0] / ref}
    runs: dict = {}
    for (arch, lam, _), found in exits.items():
        runs.setdefault(("gate", arch, lam), []).append(found)
    return {key: (np.mean([_picked(data.correct[:, 0], e) for e, _ in found], axis=0),
                  np.mean([_picked(costs[pays], e) for e, pays in found], axis=0), np.stack([e for e, _ in found]))
            for key, found in runs.items()}


def probe_gates(data: TreeData, ctrl: dict, gate: dict) -> tuple[dict, pd.DataFrame]:
    """Post-hoc low-capacity gates on `data` (train -> val): ({(arch, lam, 0): (exit, pays readout)}, run rows).

    probe_logistic reads [probe p(correct), answer-changed, pass index] and pays the readout (answer-changed);
    probe_threshold compares p(correct), read from h_last alone, with one threshold per pass and pays nothing.
    """
    settings = gate["posthoc"]["probe_gate"]
    split = data.keys["split"].to_numpy()
    train, val = split == "train", split == "val"
    weights = np.ones(len(split))
    weights[train] = task_weights(data.keys["benchmark"][train])
    weights_val = task_weights(data.keys["benchmark"][val])
    correct = data.correct[:, 0]
    groups = data.keys["benchmark"] + ":" + data.keys["group"].astype(str)
    p_hat = cross_fitted_scores(data.h, correct, train, groups, weights, settings["ridge_alpha"], settings["folds"],
                                settings["seed"])
    x = probe_features(p_hat, data.raw["pred_changed"][:, 0])
    ref = data.cost_ref[:, None]
    pays = charged_costs({**ctrl, "features": gate["features"]})[0]
    paying, free = leaf_costs(data, pays, False)[:, 0] / ref, data.flops_cell[:, 0] / ref
    exits, rows = {}, []
    for lam in ctrl["lambdas"]:
        reward, reward_free = correct - lam * paying, correct - lam * free
        model, value = fit_linear_stop(x[train], reward[train], weights[train], x[val], reward[val], weights_val,
                                       settings["lr"], settings["steps"])
        exits["probe_logistic", lam, 0] = (linear_exits(model, torch.from_numpy(x)), pays)
        rows.append({"arch": "probe_logistic", "lam": lam, "seed": 0, "val_reward": value})
        thresholds = fit_thresholds(p_hat[train], reward_free[train], weights[train])
        exits["probe_threshold", lam, 0] = (threshold_exits(p_hat, thresholds), False)
        found = _picked(reward_free[val], exits["probe_threshold", lam, 0][0][val])
        rows.append({"arch": "probe_threshold", "lam": lam, "seed": 0,
                     "val_reward": float(np.average(found, weights=weights_val))})
    runs = pd.DataFrame(rows).assign(k_train=1.0, n_train=int(train.sum()), n_val=int(val.sum()))
    return exits, runs


def groups_of(keys: pd.DataFrame, gate: dict) -> dict[str, np.ndarray]:
    """{group name: (N,) report items}: every task, and the pooled sets. Judge-graded tasks are never pooled.

    Empty groups are left out.
    """
    task, split = keys["benchmark"].to_numpy(), keys["split"].to_numpy()
    report = split == "report"
    main = np.isin(task, gate["main_tasks"])
    out = {"pooled_all": report, "pooled_main": report & main, "pooled_probe": report & ~main}
    for name in sorted(set(task)):
        out[name] = (task == name) & (split == ("judge" if name in gate["judge_sets"] else "report"))
    return {name: use for name, use in out.items() if use.any()}


def curve_table(scores: dict, keys: pd.DataFrame, ctrl: dict, gate: dict, R_max: int) -> pd.DataFrame:
    """One row per (group, method, arch, lam): macro accuracy, cost, where it stops; for the gate also its gain over
    a mix of fixed R at the gate's own cost."""
    boot, rows = gate["bootstrap"], []
    for group, use in groups_of(keys, gate).items():
        tasks = keys["benchmark"].to_numpy()[use]
        w = task_weights(pd.Series(tasks)).astype(float)
        w = w / w.sum()
        mix_scores = np.stack([scores[f"fixed_{r + 1}", "", 0.0][0][use] for r in range(R_max)])
        mix_costs = np.stack([scores[f"fixed_{r + 1}", "", 0.0][1][use] for r in range(R_max)])
        for (method, arch, lam), (correct, cost, exits) in scores.items():
            if np.isnan(correct[use]).any():
                continue
            shares = pd.DataFrame([exit_shares(e[use], R_max) for e in exits])  # one row per seed
            row = {"group": group, "method": method, "arch": arch, "lam": lam, "n": int(use.sum()),
                   "acc": 100.0 * float(correct[use] @ w), "cost": float(cost[use] @ w),
                   **shares.mean().to_dict(),
                   "fixed_seeds": int((shares["top_share"] > 100.0 * ctrl["collapse_share"]).sum()),
                   "n_seeds": len(exits)}
            if method == "gate":
                mix = at_matched_cost(mix_scores, mix_costs, w, row["cost"])
                if mix is not None:
                    gain, low, high = macro_bootstrap_ci(correct[use] - mix, tasks, boot["n_boot"], boot["seed"])
                    row.update(vs_mix=100.0 * gain, vs_mix_lo=100.0 * low, vs_mix_hi=100.0 * high)
            rows.append(row)
    return pd.DataFrame(rows)


def matched_table(scores: dict, keys: pd.DataFrame, ctrl: dict, gate: dict) -> pd.DataFrame:
    """Gate minus each rule at the RULE's mean cost (the gate's lambda curve is interpolated there), with a CI."""
    boot, rows = gate["bootstrap"], []
    names = [f"fixed_{r}" for r in gate["fixed_report"]] + ["task_fixed", "repeat_token", "repeat_string", "oracle"]
    for group, use in groups_of(keys, gate).items():
        tasks = keys["benchmark"].to_numpy()[use]
        w = task_weights(pd.Series(tasks)).astype(float)
        w = w / w.sum()
        for arch in dict.fromkeys(arch for method, arch, _ in scores if method == "gate"):
            curve = [scores["gate", arch, lam] for lam in ctrl["lambdas"]]
            gate_correct = np.stack([c[0][use] for c in curve])
            gate_cost = np.stack([c[1][use] for c in curve])
            for name in names:
                correct, cost = scores[name, "", 0.0][0][use], scores[name, "", 0.0][1][use]
                if np.isnan(correct).any():
                    continue
                target = float(cost @ w)
                row = {"group": group, "arch": arch, "rule": name, "n": int(use.sum()),
                       "rule_acc": 100.0 * float(correct @ w), "rule_cost": target,
                       "gate_min_cost": float((gate_cost @ w).min()), "gate_max_cost": float((gate_cost @ w).max())}
                at = at_matched_cost(gate_correct, gate_cost, w, target)
                if at is not None:
                    gain, low, high = macro_bootstrap_ci(at - correct, tasks, boot["n_boot"], boot["seed"])
                    row.update(gate_acc=100.0 * float(at @ w), diff=100.0 * gain, lo=100.0 * low, hi=100.0 * high)
                rows.append(row)
    return pd.DataFrame(rows)


def evaluate_gates(inputs: tuple, exits: dict, ctrl: dict, gate: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(curves, matched) of the gates' `exits` and the rules on one (TreeData, same-answer, decode FLOPs)."""
    data, same, decode = inputs
    scores = {**score_rules(data, same, decode, ctrl, gate), **score_gates(data, exits, ctrl)}
    return curve_table(scores, data.keys, ctrl, gate, data.correct.shape[2]), \
        matched_table(scores, data.keys, ctrl, gate)


def _save(out: Path, name: str, table: pd.DataFrame) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    print(f"{name}: {len(table)} rows -> {out / name}.csv")


def fit_table(data: TreeData, exits: dict, ctrl: dict) -> pd.DataFrame:
    """Each gate beside the fixed-R mix at its cost on train, val and report items: does it only fit train?"""
    scores = score_gates(data, exits, ctrl)
    fixed = data.correct[:, 0]  # (N, R)
    cost = data.flops_cell[:, 0] / data.cost_ref[:, None]
    rows = []
    for part in ("train", "val", "report"):
        use = data.keys["split"].to_numpy() == part
        w = task_weights(data.keys["benchmark"][use]).astype(float)
        w = w / w.sum()
        for (_, arch, lam), (correct, spent, _) in scores.items():
            at = at_matched_cost(fixed[use].T, cost[use].T, w, float(spent[use] @ w))
            rows.append({"arch": arch, "lam": lam, "part": part, "n": int(use.sum()),
                         "gate_acc": 100.0 * float(correct[use] @ w), "cost": float(spent[use] @ w),
                         "mix_acc": np.nan if at is None else 100.0 * float(at @ w)})
    return pd.DataFrame(rows)


def all_gates(data: TreeData, ctrl: dict, gate: dict) -> tuple[dict, dict, pd.DataFrame]:
    """Step 1's gates on one item set: (first policies, {(arch, lam, seed): exit}, run rows), post-hoc ones included."""
    models, runs = train_gates(data, ctrl, gate, 1.0)
    later = {**gate, "archs": gate["posthoc"]["archs"]}
    blind, blind_runs = train_gates(data, ctrl, later, 1.0)
    low, low_runs = probe_gates(data, ctrl, gate)
    exits = {**gate_exits(data, models, ctrl, gate), **gate_exits(data, blind, ctrl, later), **low}
    return models, exits, pd.concat([runs, blind_runs, low_runs], ignore_index=True)


def selection_table(runs: pd.DataFrame, gate: dict) -> pd.DataFrame:
    """The val choice inside each family: the architecture with the best mean val reward over lambdas and seeds."""
    families = {"first (h_last)": list(gate["archs"]), "post-hoc: no h_last": list(gate["posthoc"]["archs"]),
                "post-hoc: probe score": ["probe_logistic", "probe_threshold"]}
    rows = []
    for train_set in runs["train_set"].unique():
        for family, archs in families.items():
            part = runs[(runs["train_set"] == train_set) & runs["arch"].isin(archs)]
            value = part.groupby("arch")["val_reward"].mean()
            rows += [{"train_set": train_set, "family": family, "arch": arch, "val_reward": value[arch],
                      "chosen": arch == value.idxmax(), "post_hoc": family.startswith("post-hoc")} for arch in archs]
    return pd.DataFrame(rows)


def run_gate_at_full(data: dict, ctrl: dict, gate: dict, out: Path) -> dict:
    """Step 1: train and score the gates on the k = 1 passes; saves step1_*.csv and returns the first policies.

    Beside the gates trained on every task, ones trained on the main benchmarks alone are scored on them. The matched
    table is also computed with the early readout free: the same decisions, only their cost changes. Rows of the
    follow-ups added after the first result have post_hoc = True.
    """
    full, same, decode = data[1.0]
    main = full.keys["benchmark"].isin(gate["main_tasks"]).to_numpy()
    sets = {"all_tasks": data[1.0], "main_only": (take_items(full, main), same[main], decode[main])}
    keep = ["pooled_main", *gate["main_tasks"]]
    first, runs, curves, matched = {}, [], [], []
    for train_set, inputs in sets.items():
        models, exits, found = all_gates(inputs[0], ctrl, gate)
        first[train_set] = models
        runs.append(found.assign(train_set=train_set))
        table, pairs = evaluate_gates(inputs, exits, ctrl, gate)
        free = {key: (stops, False) for key, (stops, _) in exits.items()}
        pairs = pd.concat([pairs.assign(readout="charged"),
                           evaluate_gates(inputs, free, {**ctrl, "charge_features": False}, gate)[1].assign(
                               readout="free")])
        if train_set == "main_only":
            table, pairs = table[table["group"].isin(keep)], pairs[pairs["group"].isin(keep)]
        else:
            _save(out, "step1_fit", fit_table(inputs[0], exits, ctrl))
        curves.append(table.assign(train_set=train_set))
        matched.append(pairs.assign(train_set=train_set))
    runs = pd.concat(runs, ignore_index=True)
    later = [*gate["posthoc"]["archs"], "probe_logistic", "probe_threshold"]
    for name, table in (("step1_runs", runs), ("step1_curves", pd.concat(curves, ignore_index=True)),
                        ("step1_matched", pd.concat(matched, ignore_index=True))):
        _save(out, name, table.assign(post_hoc=table["arch"].isin(later)))
    _save(out, "step1_selection", selection_table(runs, gate))
    return first["all_tasks"]


def run_gate_at_low(data: dict, ctrl: dict, gate: dict, models_full: dict, out: Path) -> None:
    """Step 2: at k < 1, the k = 1 gate as it is and a gate trained at that k; saves step2_*.csv.

    Only the first two architectures. The k = 1 gate saw kept_frac = 1 only, so it is given 1 again (a constant input has no trained meaning).
    """
    curves, matched, runs = [], [], []
    for k in [k for k in gate["ks"] if k != 1.0]:
        sample, same, decode = data[k]
        own, own_runs = train_gates(sample, ctrl, gate, k)
        runs.append(own_runs)
        transfer = (replace(sample, kept_frac=np.ones_like(sample.kept_frac)), same, decode)
        for k_train, inputs, models in ((1.0, transfer, models_full), (k, data[k], own)):
            found = evaluate_gates(inputs, gate_exits(inputs[0], models, ctrl, gate), ctrl, gate)
            for tables, table in zip((curves, matched), found):
                tables.append(table.assign(k=k, k_train=k_train))
    for name, tables in (("step2_runs", runs), ("step2_curves", curves), ("step2_matched", matched)):
        _save(out, name, pd.concat(tables, ignore_index=True))


def run_look_labels(data: dict, gate: dict, out: Path) -> None:
    """Step 3: LOOK labels per item and their shares per task, and a probe of h_last(p) at k0 for
    vision_limited (positive) against loop_fixable; saves step3_*.csv."""
    settings, probe = gate["look_labels"], gate["look_labels"]["probe"]
    ref = data[1.0][0]
    every = pd.DataFrame(ref.correct[:, 0], index=pd.MultiIndex.from_frame(ref.keys[["benchmark", "item_id"]]))
    items, shares, probes = [], [], []
    for k0 in settings["k0"]:
        low = data[k0][0]
        keys = low.keys
        full = every.loc[pd.MultiIndex.from_frame(keys[["benchmark", "item_id"]])].to_numpy()
        label = look_labels(low.correct[:, 0], full)
        items.append(keys[["benchmark", "item_id", "group"]].assign(k0=k0, label=label))
        task = keys["benchmark"].to_numpy()
        judged = np.isin(task, gate["judge_sets"])
        parts = {name: task == name for name in sorted(set(task))}
        parts["pooled_all"] = ~judged
        for name, use in parts.items():
            counts = {key: int((label[use] == key).sum()) for key in LABELS}
            share = {f"{key}_pct": 100.0 * n / use.sum() for key, n in counts.items()}
            shares.append({"k0": k0, "task": name, "n": int(use.sum()), "judge_graded": name in gate["judge_sets"],
                           **share, **{f"{key}_n": n for key, n in counts.items()}})
        probes += _probe_rows(low, label, parts, k0, probe)
    for name, table in (("step3_items", pd.concat(items)), ("step3_shares", pd.DataFrame(shares)),
                        ("step3_probe", pd.DataFrame(probes))):
        _save(out, name, table)


def _probe_rows(low: TreeData, label: np.ndarray, parts: dict, k0: float, probe: dict) -> list[dict]:
    """AUROC rows of one k0: per task and pooled, per pass; `prior` scores an item by its task's class rate only."""
    positive = label == "vision_limited"
    use = positive | np.isin(label, ["loop_only", "both"])
    task = low.keys["benchmark"].to_numpy()
    groups = low.keys["benchmark"] + ":" + low.keys["group"].astype(str)
    rows = []
    for name, part in parts.items():
        mine = use & part
        y = positive[mine]
        base = {"k0": k0, "task": name, "n_vision_limited": int(y.sum()), "n_loop_fixable": int((~y).sum())}
        if name == "pooled_all":
            onehot = pd.get_dummies(task[mine]).to_numpy(dtype=float)
            base["prior_auroc"] = cv_auroc(onehot, y, groups[mine], {**probe, "c": 1.0})
        for p in probe["passes"]:
            X = low.h[mine, p - 1].astype(np.float64)
            rows.append({**base, "pass": p, "auroc": cv_auroc(X, y, groups[mine], probe)})
        print(f"probe k0={k0} {name}: vision_limited {base['n_vision_limited']}, "
              f"loop_fixable {base['n_loop_fixable']}")
    return rows


def load_stop_gate(cfg: dict, gate: dict, root: str | Path) -> dict[str, pd.DataFrame]:
    """{table name: DataFrame} of the saved tables under <out_dir>/stop_gate/."""
    out = Path(root) / cfg["out_dir"] / gate["out_dir"]
    tables = {path.stem: pd.read_csv(path) for path in sorted(out.glob("*.csv"))}
    if not tables:
        raise ValueError(f"no tables in {out}: run `python scripts/stop_gate.py` first")
    return tables


def run_adaptor_heads(inputs: tuple, ctrl: dict, gate: dict, out: Path) -> None:
    """Step 4: fit linear heads on training items and evaluate them on all report tasks."""
    data, same, decode = inputs
    h = data.h[:, data.h_index[0]]
    correct = data.correct[:, 0]
    cost = data.flops_cell[:, 0] / data.cost_ref[:, None]
    split = data.keys["split"].to_numpy()
    tasks = data.keys["benchmark"].to_numpy()
    curves, matched, fits, stops, quality, logs, thresholds = [], [], [], [], [], [], []
    for train_set in gate["adaptor"]["train_sets"]:
        eligible = np.isin(tasks, gate["main_tasks"]) if train_set == "main_only" else ~np.isin(tasks, gate["judge_sets"])
        train, val = (split == "train") & eligible, (split == "val") & eligible
        if not train.any() or not val.any():
            raise ValueError(f"{train_set}: both train and val items are required")
        weights = {part: task_weights(pd.Series(tasks[mask])) for part, mask in (("train", train), ("val", val))}
        exits = {}
        for seed in ctrl["seeds"]:
            for arch in ("adaptor_A_correct", "adaptor_B_stop"):
                models = {}
                for lam in ctrl["lambdas"]:
                    label = correct if arch == "adaptor_A_correct" else stop_labels(correct, cost, lam)
                    key = None if arch == "adaptor_A_correct" else lam
                    if key not in models:
                        count = correct.shape[1] if key is None else correct.shape[1] - 1
                        x = h[train, :count].reshape(-1, h.shape[-1])
                        xv = h[val, :count].reshape(-1, h.shape[-1])
                        model, mean, std, history = fit_head(x, label[train, :count].ravel(),
                            np.repeat(weights["train"], count), xv, label[val, :count].ravel(),
                            np.repeat(weights["val"], count), {**gate["adaptor"], "seed": seed})
                        models[key] = head_probs(model, mean, std, h)
                        logs.extend({"train_set": train_set, "arch": arch, "lam": key, "seed": seed, **row}
                                    for row in history)
                    p = models[key]
                    tau = pick_threshold(p[val], (correct - lam * cost)[val], weights["val"])
                    exits[arch, lam, seed] = (threshold_exits(p, tau), False)
                    thresholds.append({"train_set": train_set, "arch": arch, "lam": lam, "seed": seed, "tau": tau})
                    for part, mask in (("train", train), ("val", val), ("report", split == "report")):
                        if mask.any():
                            metrics = head_quality(p[mask], label[mask], task_weights(pd.Series(tasks[mask])), tau)
                            quality.append({"train_set": train_set, "arch": arch, "lam": lam, "seed": seed,
                                            "part": part, **metrics})
                            if part == "val":
                                print(f"adaptor {arch} {train_set} lam={lam} seed={seed}: "
                                      f"val AUROC {metrics['auroc']:.3f} | tau {tau:.3f}")
        table, pairs = evaluate_gates(inputs, exits, ctrl, gate)
        curves.append(table.assign(train_set=train_set))
        matched.append(pairs.assign(train_set=train_set))
        fits.append(fit_table(data, exits, ctrl).assign(train_set=train_set))
        scores = {**score_rules(data, same, decode, ctrl, gate), **score_gates(data, exits, ctrl)}
        for group, use in groups_of(data.keys, gate).items():
            for (method, arch, lam), (_, _, paths) in scores.items():
                if method != "gate" and not (method.startswith("fixed_") or method == "oracle"):
                    continue
                rows = [stop_metrics(correct[use], path[use]) for path in paths]
                stops.append({"train_set": train_set, "arch": arch if method == "gate" else method,
                              "lam": lam, "group": group, **pd.DataFrame(rows).mean().to_dict()})
    for name, table in (("curves", pd.concat(curves)), ("matched", pd.concat(matched)),
                        ("fit", pd.concat(fits)), ("stops", pd.DataFrame(stops)),
                        ("quality", pd.DataFrame(quality)), ("train_log", pd.DataFrame(logs)),
                        ("thresholds", pd.DataFrame(thresholds))):
        _save(out, f"step4_{name}", table)


def run_stop_gate(cfg: dict, ctrl: dict, gate: dict, root: str | Path, steps: list[int]) -> Path:
    """The requested steps (1: gate at k = 1; 2: gate at low k; 3: LOOK labels) -> <out_dir>/stop_gate/."""
    out = Path(root) / cfg["out_dir"] / gate["out_dir"]
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    data, summary = load_stop_inputs(cfg, ctrl, gate, root)
    _save(out, "data_summary", summary)
    if 1 in steps or 2 in steps:  # step 2 also needs the k = 1 models; training is seeded, so they are the same
        if 1 in steps:
            models = run_gate_at_full(data, ctrl, gate, out)
        else:
            models, _ = train_gates(data[1.0][0], ctrl, gate, 1.0)
        if 2 in steps:
            run_gate_at_low(data, ctrl, gate, models, out)
    if 3 in steps:
        run_look_labels(data, gate, out)
    if 4 in steps:
        run_adaptor_heads(data[1.0], ctrl, gate, out)
    torch.use_deterministic_algorithms(previous)
    (out / "meta.json").write_text(json.dumps({"gate": gate, "lambdas": ctrl["lambdas"], "seeds": ctrl["seeds"],
                                               "model_id": cfg["model_id"]}, indent=1) + "\n")
    return out
