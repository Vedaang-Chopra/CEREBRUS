"""Train the stop / loop gate, score it beside the simple stopping rules, and save the tables. CPU only."""
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adaloop.core.controller.look_labels import LABELS, cv_auroc, look_labels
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


def score_gates(data: TreeData, models: dict, ctrl: dict, gate: dict) -> dict:
    """{("gate", arch, lam): (correct (N,), cost (N,), exits (seeds, N))}, correct and cost averaged over seeds."""
    paying = leaf_costs(data, *charged_costs({**ctrl, "features": gate["features"]}))[:, 0] / data.cost_ref[:, None]
    runs: dict = {}
    for (arch, lam, seed), (policy, norm) in models.items():
        _, exits = greedy_exits(policy, data, norm, gate_settings(ctrl, gate, arch))
        runs.setdefault(("gate", arch, lam), []).append(exits)
    return {key: (np.mean([_picked(data.correct[:, 0], e) for e in exits], axis=0),
                  np.mean([_picked(paying, e) for e in exits], axis=0), np.stack(exits))
            for key, exits in runs.items()}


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
        for arch in gate["archs"]:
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


def evaluate_gates(inputs: tuple, models: dict, ctrl: dict, gate: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(curves, matched) of `models` and the rules on one (TreeData, same-answer, decode FLOPs)."""
    data, same, decode = inputs
    scores = {**score_rules(data, same, decode, ctrl, gate), **score_gates(data, models, ctrl, gate)}
    return curve_table(scores, data.keys, ctrl, gate, data.correct.shape[2]), \
        matched_table(scores, data.keys, ctrl, gate)


def _save(out: Path, name: str, table: pd.DataFrame) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    print(f"{name}: {len(table)} rows -> {out / name}.csv")


def fit_table(data: TreeData, models: dict, ctrl: dict, gate: dict) -> pd.DataFrame:
    """Gate beside the fixed-R mix at the gate's cost on train, val and report items: does it only fit train?"""
    scores = score_gates(data, models, ctrl, gate)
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


def run_gate_at_full(data: dict, ctrl: dict, gate: dict, out: Path) -> dict:
    """Step 1: train and score the gate on the k = 1 passes; saves step1_*.csv and returns the models.

    Beside the gate trained on every task, one trained on the main benchmarks alone is scored on them. The matched
    table is also computed with the early readout free: the same decisions, only their cost changes.
    """
    models, runs = train_gates(data[1.0][0], ctrl, gate, 1.0)
    curves, matched = evaluate_gates(data[1.0], models, ctrl, gate)
    full, same, decode = data[1.0]
    main = full.keys["benchmark"].isin(gate["main_tasks"]).to_numpy()
    part = (take_items(full, main), same[main], decode[main])
    own, own_runs = train_gates(part[0], ctrl, gate, 1.0)
    own_curves, own_matched = evaluate_gates(part, own, ctrl, gate)
    free = {**ctrl, "charge_features": False}
    own_matched = pd.concat([own_matched.assign(readout="charged"),
                             evaluate_gates(part, own, free, gate)[1].assign(readout="free")])
    matched = pd.concat([matched.assign(readout="charged"),
                         evaluate_gates(data[1.0], models, free, gate)[1].assign(readout="free")])
    keep = ["pooled_main", *gate["main_tasks"]]
    runs, curves, matched = (
        pd.concat([a.assign(train_set="all_tasks"), b.assign(train_set="main_only")], ignore_index=True)
        for a, b in ((runs, own_runs), (curves, own_curves[own_curves["group"].isin(keep)]),
                     (matched, own_matched[own_matched["group"].isin(keep)])))
    _save(out, "step1_fit", fit_table(full, models, ctrl, gate))
    for name, table in (("step1_runs", runs), ("step1_curves", curves), ("step1_matched", matched)):
        _save(out, name, table)
    return models


def run_gate_at_low(data: dict, ctrl: dict, gate: dict, models_full: dict, out: Path) -> None:
    """Step 2: at k < 1, the k = 1 gate as it is and a gate trained at that k; saves step2_*.csv.

    The k = 1 gate saw kept_frac = 1 only, so it is given 1 again (a constant input has no trained meaning).
    """
    curves, matched, runs = [], [], []
    for k in [k for k in gate["ks"] if k != 1.0]:
        sample, same, decode = data[k]
        own, own_runs = train_gates(sample, ctrl, gate, k)
        runs.append(own_runs)
        transfer = (replace(sample, kept_frac=np.ones_like(sample.kept_frac)), same, decode)
        for k_train, inputs, models in ((1.0, transfer, models_full), (k, data[k], own)):
            found = evaluate_gates(inputs, models, ctrl, gate)
            for tables, table in zip((curves, matched), found):
                tables.append(table.assign(k=k, k_train=k_train))
    for name, tables in (("step2_runs", runs), ("step2_curves", curves), ("step2_matched", matched)):
        _save(out, name, pd.concat(tables, ignore_index=True))


def run_look_labels(data: dict, gate: dict, out: Path) -> None:
    """Step 3: LOOK labels per item and their shares per task, and a probe of h_last(p) at k0 for
    vision_limited (positive) against loop_fixable; saves step3_*.csv."""
    settings, probe = gate["look_labels"], gate["look_labels"]["probe"]
    full = data[1.0][0].correct[:, 0]
    items, shares, probes = [], [], []
    for k0 in settings["k0"]:
        low = data[k0][0]
        keys = low.keys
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
    torch.use_deterministic_algorithms(previous)
    (out / "meta.json").write_text(json.dumps({"gate": gate, "lambdas": ctrl["lambdas"], "seeds": ctrl["seeds"],
                                               "model_id": cfg["model_id"]}, indent=1) + "\n")
    return out
