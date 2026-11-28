"""H2 (state knows when to stop), H5 (loops replace tokens), H6 (a gate transfers) on saved rows. CPU, no model.

Run from the repo root: python scripts/hypothesis_checks.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from adaloop.core.eval.bootstrap import paired_bootstrap_ci
from adaloop.core.eval.regrade import add_correct_clean
from adaloop.core.signals.patterns import stop_rule_table, stop_when_stable
from adaloop.core.signals.probe import auroc, fit_logistic, probe_inputs, probe_target, run_probe
from adaloop.orchestration.features import load_features
from adaloop.schemas.signals import SCALARS, LoopData

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/hypothesis_checks.yaml").read_text())
SIG = yaml.safe_load((ROOT / "configs/loop_signals.yaml").read_text())
MVP = ROOT / CFG["root"]
TARGETS = {"now": "correct now", "fixed_later": "wrong now, fixed later"}
INPUTS = {"h": "h_p", "scalars": "scalars"}


### Step-1:- Load saved rows and features

def read_rows() -> tuple[dict, dict]:
    """({task: rows}, {task: features folder or None}); refuses test rows."""
    rows, folders = {}, {}
    grid = pd.read_parquet(MVP / CFG["grid"] / "grid.parquet")
    for task, part in grid.groupby("benchmark"):
        rows[task], folders[task] = part, MVP / CFG["grid"] / "features"
    for path in sorted((MVP / CFG["extra"]).iterdir()):
        rows[path.name], folders[path.name] = pd.read_parquet(path / "grid_partial.parquet"), path / "features"
    rows["chartqa_clean"] = add_correct_clean(rows["chartqa"]).assign(correct=lambda t: t["correct_clean"])
    folders["chartqa_clean"] = folders["chartqa"]
    for task, folder in CFG["rows_only"].items():
        part = pd.concat([pd.read_json(p, lines=True) for p in glob.glob(str(MVP / folder / "rows_*.jsonl"))])
        if "mode" in part and "direct" in set(part["mode"]):
            part = part[part["mode"] == "direct"]
        rows[task], folders[task] = part, None
    for task, part in rows.items():
        if "split" in part and "test" in set(part["split"]):
            raise ValueError(f"{task} holds test rows: the test split stays sealed")
        if "rerun_id" in part:
            part = part[part["rerun_id"] == 0]
        if part["correct"].isna().any() or part.duplicated(["item_id", "k", "R"]).any():
            raise ValueError(f"{task}: ungraded or duplicated (item, k, R) rows")
        rows[task] = part
    return rows, folders


def wide(part: pd.DataFrame, k: float, column: str) -> pd.DataFrame:
    """(N items, R) table of one column at keep fraction k, items in sorted order."""
    if column == "pred":  # no parsed answer (token limit): never counts as a repeated answer
        part = part.assign(pred=part["pred"].fillna("<none R" + part["R"].astype(str) + ">"))
    table = part[part["k"] == k].pivot(index="item_id", columns="R", values=column)
    if table.isna().any().any():
        raise ValueError(f"missing (item, R) cells in {column} at k={k}")
    return table


def loop_data(task: str, part: pd.DataFrame, folder: Path) -> LoopData:
    """The package's LoopData for one task at `probe_k`."""
    k = CFG["probe_k"]
    correct, pred = wide(part, k, "correct") > 0.5, wide(part, k, "pred")
    first = part.drop_duplicates("item_id").set_index("item_id").loc[correct.index]
    h, scalars = [], []
    for item_id, benchmark, digest in zip(correct.index, first["benchmark"], first["config_hash"]):
        saved = load_features(folder / "base" / digest / f"{benchmark}_{item_id}.pt")
        passes = [saved[k, R] for R in correct.columns]
        h.append(np.stack([f["h_last"].float().numpy() for f in passes]))
        scalars.append([[f[name] for name in SCALARS] for f in passes])
    items = pd.DataFrame({"benchmark": task, "item_id": correct.index, "split": first["split"].to_numpy()})
    return LoopData(items=items, correct=correct, pred=pred, h=np.stack(h),
                    scalars=np.array(scalars, dtype=np.float64), tag=task)


### Step-2:- Probe scores and their uncertainty

def scores(X: np.ndarray, y: np.ndarray, fit: np.ndarray, test: np.ndarray) -> np.ndarray | None:
    """Test-item scores of the package probe (same scaling and C as `run_probe`); None when fit has one class."""
    if len(set(y[fit])) < 2:
        return None
    probe = SIG["probe"]
    mean, std = X[fit].mean(axis=0), X[fit].std(axis=0)
    Z = (X - mean) / np.where(std > 0, std, 1.0)
    C = probe["c_wide"] if X.shape[1] > probe["wide_above"] else probe["c_narrow"]
    w, b = fit_logistic(Z[fit], y[fit], C, probe["max_iter"])
    return Z[test] @ w + b


def boot_auroc(y: np.ndarray, *score: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval over items of AUROC(score[0]), or of AUROC(score[0]) - AUROC(score[1])."""
    rng = np.random.default_rng(CFG["seed"])
    values = []
    for pick in rng.integers(0, len(y), size=(CFG["n_boot"], len(y))):
        v = auroc(score[0][pick], y[pick])
        if len(score) > 1:
            v -= auroc(score[1][pick], y[pick])
        values.append(v)
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def verdict(y: np.ndarray, value: float, low: float, high: float) -> str:
    """Strict reading of one AUROC; 'not' means the interval rules out a useful signal (>= 0.6)."""
    if np.isnan(value) or min(y.sum(), (~y).sum()) < CFG["min_class"] or len(y) < CFG["min_eval"]:
        return "cannot tell"
    return "supported" if low > 0.5 else "not supported" if high < 0.6 else "cannot tell"


def within_ci(score: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """95% interval of the within-task AUROC, items resampled inside each task."""
    rng = np.random.default_rng(CFG["seed"])
    rows = [np.flatnonzero(groups == t) for t in pd.unique(groups)]
    values = []
    for _ in range(CFG["n_boot"]):
        pick = np.concatenate([r[rng.integers(0, len(r), len(r))] for r in rows])
        values.append(within_task(score[pick], y[pick], groups[pick]))
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def half_mask(groups: np.ndarray, seed: int) -> np.ndarray:
    """(N,) True for the fit half: a seeded half of the items of every task."""
    rng = np.random.default_rng(seed)
    fit = np.zeros(len(groups), bool)
    for task in pd.unique(groups):
        rows = rng.permutation(np.flatnonzero(groups == task))
        fit[rows[:len(rows) // 2]] = True
    return fit


### Step-3:- H2, per task and pooled

def stack(datas: list[LoopData], p: int, target: str, kind: str) -> tuple[np.ndarray, ...]:
    """(X, y, task of each item) of the items that take part, over several tasks."""
    X, y, groups = [], [], []
    for data in datas:
        use, label = probe_target(data, p, TARGETS[target])
        X.append(probe_inputs(data, p, INPUTS[kind]).astype(np.float64)[use])
        y.append(label[use])
        groups.append(np.full(int(use.sum()), data.tag))
    return np.concatenate(X), np.concatenate(y), np.concatenate(groups)


def within_task(score: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Mean over tasks of the AUROC inside the task (tasks with one class left out)."""
    return float(np.nanmean([auroc(score[groups == t], y[groups == t]) for t in pd.unique(groups)]))


def h2_row(name: str, datas: list[LoopData], p: int, target: str) -> dict:
    """One task (or pool): half-split AUROC of the state probe, its interval and the scalar baseline."""
    X, y, groups = stack(datas, p, target, "h")
    S = stack(datas, p, target, "scalars")[0]
    fit = half_mask(groups, CFG["seed"])
    test = ~fit
    row = {"task": name, "pass": p, "target": target, "n": len(y), "pos": int(y.sum()), "n_fit": int(fit.sum()),
           "pos_fit": int(y[fit].sum()), "n_eval": int(test.sum()), "pos_eval": int(y[test].sum())}
    one = [half for half, m in (("fit", fit), ("eval", test)) if len(set(y[m])) < 2]
    row["one_class_half"] = "+".join(one)
    h, s = scores(X, y, fit, test), scores(S, y, fit, test)
    if h is not None and "eval" not in one:
        row["auroc"] = auroc(h, y[test])
        row["lo"], row["hi"] = boot_auroc(y[test], h)
        row["auroc_scalars"] = auroc(s, y[test])
        row["h_minus_scalars_lo"], row["h_minus_scalars_hi"] = boot_auroc(y[test], h, s)
        if len(datas) > 1:
            prior = pd.Series(y[fit]).groupby(groups[fit]).mean()
            base = prior.reindex(groups[test]).fillna(y[fit].mean()).to_numpy()
            row["auroc_task_prior"] = auroc(base, y[test])
            row["within_task_auroc"] = within_task(h, y[test], groups[test])
            row["within_lo"], row["within_hi"] = within_ci(h, y[test], groups[test])
    many = []
    for seed in range(1, CFG["n_splits"] + 1):
        f = half_mask(groups, seed)
        got = scores(X, y, f, ~f)
        if got is not None and len(set(y[~f])) == 2:
            many.append(auroc(got, y[~f]))
    row["splits_used"] = len(many)
    if many:
        row["split_mean"] = float(np.mean(many))
        row["split_lo"], row["split_hi"] = np.percentile(many, [2.5, 97.5])
    keys = ("within_task_auroc", "within_lo", "within_hi") if len(datas) > 1 else ("auroc", "lo", "hi")
    row["verdict"] = verdict(y[test], *(row.get(key, np.nan) for key in keys))
    # a single half split can be lucky: the 50 splits have to agree
    if row["verdict"] == "supported" and not row.get("split_lo", 0) > 0.5:
        row["verdict"] = "cannot tell"
    return row


### Step-4:- Stop when the answer repeats

def stop_row(task: str, part: pd.DataFrame) -> dict:
    """Rule vs fixed R at k=1: accuracy (%), mean passes, paired gap to fixed R=1 and R=3 (items or episodes)."""
    correct, pred = wide(part, 1.0, "correct") > 0.5, wide(part, 1.0, "pred")
    table = stop_rule_table(correct, pred)
    ruled = correct.to_numpy()[np.arange(len(correct)), correct.columns.get_indexer(stop_when_stable(pred))]
    row = {"task": task, "n": len(correct), "rule_acc": table.loc["stop when answer repeats", "accuracy"],
           "rule_passes": table.loc["stop when answer repeats", "mean_passes"]}
    for R in (1, 2, 3):
        row[f"R{R}_acc"] = table.loc[f"fixed R={R}", "accuracy"]
    row["oracle_acc"] = table.loc["oracle over R", "accuracy"]
    cluster = None
    if "episode_id" in part and task == "androidcontrol":
        cluster = part.drop_duplicates("item_id").set_index("item_id").loc[correct.index, "episode_id"].to_numpy()
    for R in (1, 3):
        diff = 100.0 * (ruled.astype(float) - correct[R].to_numpy().astype(float))
        if cluster is None:
            _, low, high = paired_bootstrap_ci(diff, np.zeros(len(diff)), CFG["n_boot"], CFG["seed"])
        else:
            low, high = cluster_ci(diff, cluster)
        row.update({f"minus_R{R}": diff.mean(), f"minus_R{R}_lo": low, f"minus_R{R}_hi": high})
    return row


def stop_pooled(rows: dict) -> dict:
    """Equal task weight (chartqa strict only): rule minus fixed R=1 and R=3 in points, items resampled per task."""
    out = {"task": "POOLED"}
    diffs, passes = {1: [], 3: []}, []
    for task, part in rows.items():
        if task == "chartqa_clean":
            continue
        correct, pred = wide(part, 1.0, "correct") > 0.5, wide(part, 1.0, "pred")
        stop = stop_when_stable(pred)
        ruled = correct.to_numpy()[np.arange(len(correct)), correct.columns.get_indexer(stop)].astype(float)
        passes.append(stop.mean())
        for R in diffs:
            diffs[R].append(100.0 * (ruled - correct[R].to_numpy().astype(float)))
    out["n"] = sum(len(d) for d in diffs[1])
    out["rule_passes"] = float(np.mean(passes))
    for R, groups in diffs.items():
        out[f"minus_R{R}"], out[f"minus_R{R}_lo"], out[f"minus_R{R}_hi"] = stratified_ci(groups)
    return out


def cluster_ci(diff: np.ndarray, cluster: np.ndarray) -> tuple[float, float]:
    """95% interval of mean(diff) when whole clusters (episodes) are resampled."""
    totals = pd.DataFrame({"d": diff, "c": cluster}).groupby("c")["d"].agg(["sum", "count"]).to_numpy()
    picks = np.random.default_rng(CFG["seed"]).integers(0, len(totals), size=(CFG["n_boot"], len(totals)))
    means = totals[picks, 0].sum(axis=1) / totals[picks, 1].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


### Step-5:- H5, fewer tokens with more loops

def h5_cells(task: str, part: pd.DataFrame) -> pd.DataFrame:
    """Accuracy (%, stored score), GFLOPs and KV MB of every (k, R) cell."""
    cells = part.groupby(["k", "R"], as_index=False)[["correct", "flops_total", "kv_mb"]].mean()
    return cells.assign(task=task, n=part["item_id"].nunique(), accuracy=100 * cells["correct"],
                        gflops=cells["flops_total"] / 1e9)[["task", "k", "R", "n", "accuracy", "gflops", "kv_mb"]]


def item_scores(part: pd.DataFrame, cell: list, column: str = "correct") -> pd.Series:
    return wide(part, cell[0], column)[cell[1]]


def h5_diffs(part: pd.DataFrame, small: list, big: list) -> dict[str, np.ndarray]:
    """Per item (points): small-with-more-loops minus big; the gap at R=3; what the loops add at the small k."""
    a, b = item_scores(part, small), item_scores(part, big)
    base = item_scores(part, [small[0], big[1]])  # small k at the big cell's R
    return {"diff": 100 * (a - b).to_numpy(float), "gap_same_R": 100 * (base - b).to_numpy(float),
            "loop_gain": 100 * (a - base).to_numpy(float)}


def stratified_ci(groups: list[np.ndarray]) -> tuple[float, float, float]:
    """(mean of task means, 95% interval): items resampled inside each task, tasks weighted equally."""
    rng = np.random.default_rng(CFG["seed"])
    boots = np.mean([d[rng.integers(0, len(d), size=(CFG["n_boot"], len(d)))].mean(axis=1) for d in groups], axis=0)
    return (float(np.mean([d.mean() for d in groups])), *np.percentile(boots, [2.5, 97.5]))


def h5_verdict(row: dict) -> str:
    """Supported: a clear gap at equal R, loops clearly add accuracy, and the small cell is not clearly behind."""
    if row["diff_hi"] < 0:
        return "not supported"
    if row["gap_same_R_hi"] < 0 and row["loop_gain_lo"] > 0:
        return "supported"
    return "cannot tell"


def h5_row(task: str, name: str, groups: list[dict], extra: dict) -> dict:
    row = {"task": task, "pair": name, **extra}
    for key in ("diff", "gap_same_R", "loop_gain"):
        row[key], row[f"{key}_lo"], row[f"{key}_hi"] = stratified_ci([g[key] for g in groups])
    row["wins"] = int(sum((g["diff"] > 0).sum() for g in groups))
    row["losses"] = int(sum((g["diff"] < 0).sum() for g in groups))
    row["verdict"] = h5_verdict(row)
    return row


def h5_table(rows: dict) -> pd.DataFrame:
    """Per task and pooled (equal task weight, chartqa strict only) each configured pair."""
    out = []
    tasks = {t: p for t, p in rows.items() if set(p["k"].unique()) >= {0.25, 0.5, 1.0}}
    for name, small, big in CFG["h5_pairs"]:
        pooled = []
        for task, part in tasks.items():
            diffs = h5_diffs(part, small, big)
            ratios = {f"{c}_ratio": item_scores(part, small, col).mean() / item_scores(part, big, col).mean()
                      for c, col in (("flops", "flops_total"), ("kv", "kv_mb"))}
            out.append(h5_row(task, name, [diffs], {"n": len(diffs["diff"]), **ratios}))
            if task != "chartqa_clean":
                pooled.append((diffs, ratios))
        mean_ratios = {key: float(np.mean([r[key] for _, r in pooled])) for key in pooled[0][1]}
        out.append(h5_row("POOLED", name, [d for d, _ in pooled],
                          {"n": sum(len(d["diff"]) for d, _ in pooled), **mean_ratios}))
    return pd.DataFrame(out)


### Step-6:- H6, leave one task out

def h6_row(held: str, datas: dict, p: int, target: str) -> dict:
    """Fit on every other task, AUROC on all items of the held-out one."""
    same = "chartqa" if held == "chartqa_clean" else held
    train = [d for t, d in datas.items() if t not in (same, "chartqa_clean")]
    row = {"task": held, "pass": p, "target": target}
    out = {}
    for kind in INPUTS:
        Xa, ya, _ = stack(train, p, target, kind)
        Xb, yb, _ = stack([datas[held]], p, target, kind)
        y = np.concatenate([ya, yb])
        fit = np.arange(len(y)) < len(ya)
        out[kind] = scores(np.concatenate([Xa, Xb]), y, fit, ~fit)
    row.update({"n_train": len(ya), "n": len(yb), "pos": int(yb.sum()), "auroc": auroc(out["h"], yb)})
    if not np.isnan(row["auroc"]):
        row["lo"], row["hi"] = boot_auroc(yb, out["h"])
        row["auroc_scalars"] = auroc(out["scalars"], yb)
    row["verdict"] = verdict(yb, row["auroc"], row.get("lo", np.nan), row.get("hi", np.nan))
    return row


### Step-7:- Check against the package, then run

def check_against_package(data: LoopData) -> None:
    """On the grid's own ctrl_train -> dev split, `scores` must give the AUROC `run_probe` gives."""
    split = data.items["split"].to_numpy()
    use, y = probe_target(data, 1, TARGETS["now"])
    fit, test = use & (split == SIG["splits"]["fit"]), use & (split == SIG["splits"]["eval"])
    mine = auroc(scores(probe_inputs(data, 1, "h_p").astype(np.float64), y, fit, test), y[test])
    theirs = run_probe(data, 1, TARGETS["now"], "h_p", SIG)
    assert abs(mine - theirs) < 1e-9, (mine, theirs)
    print(f"✓ probe matches run_probe on {data.tag} ctrl_train->dev: AUROC {mine:.3f}, n_dev {int(test.sum())}")


def main() -> None:
    out = ROOT / CFG["out"]
    out.mkdir(parents=True, exist_ok=True)
    rows, folders = read_rows()
    save = lambda table, name: table.to_csv(out / f"{name}.csv", index=False, float_format="%.3f")

    stop = pd.DataFrame([stop_row(t, p) for t, p in rows.items()] + [stop_pooled(rows)])
    save(stop, "h2_stop_rule")
    save(pd.concat([h5_cells(t, p) for t, p in rows.items()]), "h5_cells")
    save(h5_table(rows), "h5_pairs")
    print(f"stop rule and H5 done ({len(rows)} sources)")

    datas = {t: loop_data(t, rows[t], f) for t, f in folders.items() if f is not None}
    check_against_package(datas["gqa"])
    real = [d for t, d in datas.items() if t != "chartqa_clean"]
    extras = [d for d in real if d.tag not in ("gqa", "textvqa")]
    pools = {"POOLED_all": real, "POOLED_13_extra": extras}
    h2, h6 = [], []
    for target in TARGETS:
        for p in CFG["passes"]:
            h2 += [h2_row(t, [d], p, target) for t, d in datas.items()]
            h2 += [h2_row(name, pool, p, target) for name, pool in pools.items()]
            h6 += [h6_row(t, datas, p, target) for t in datas]
            save(pd.DataFrame(h2), "h2_probe")
            save(pd.DataFrame(h6), "h6_leave_one_task_out")
            print(f"probes done: target {target}, pass {p}")
    print(f"tables in {out}")


if __name__ == "__main__":
    main()
