"""Linear probes on the pass state: fit on one split, AUROC on another."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from adaloop.schemas.signals import LoopData

TASKS = ("correct now", "wrong now, fixed later")
INPUTS = ("scalars", "h_p", "h_p + diffs", "h_p + diffs + scalars")


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Rank AUROC with ties at their mean rank; NaN when `y` has one class."""
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    rank = pd.Series(score).rank().to_numpy()
    n_pos = y.sum()
    return float((rank[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (~y).sum()))


def fit_logistic(X: np.ndarray, y: np.ndarray, C: float, max_iter: int) -> tuple[np.ndarray, float]:
    """L2 logistic regression, 0.5*||w||^2 + C * summed log loss (intercept free). Returns (w, b).

    The same objective as scikit-learn's LogisticRegression, which is not a dependency of this project.
    """
    sign = np.where(y, 1.0, -1.0)

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:-1], theta[-1]
        z = sign * (X @ w + b)  # (n,)
        g = -C * sign * expit(-z)  # d loss / d (Xw + b)
        return 0.5 * w @ w + C * np.logaddexp(0, -z).sum(), np.append(w + X.T @ g, g.sum())

    result = minimize(loss, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options={"maxiter": max_iter, "gtol": 1e-5})
    return result.x[:-1], float(result.x[-1])


def probe_inputs(data: LoopData, p: int, kind: str) -> np.ndarray:
    """(N, D) inputs at pass number `p` (1-based), from what is known after p passes."""
    n = len(data.items)
    s = np.nan_to_num(data.scalars)  # delta_norm and kl_prev have no value at pass 1: 0
    if kind == "scalars":
        return s[:, p - 1]
    if kind == "h_p":
        return data.h[:, p - 1]
    steps = [data.h[:, q] - data.h[:, q - 1] for q in range(1, p)]  # h_q - h_{q-1}
    if kind == "h_p + diffs":
        return np.concatenate([data.h[:, p - 1], *steps], axis=1)
    if kind == "h_p + diffs + scalars":
        return np.concatenate([data.h[:, p - 1], *steps, s[:, :p].reshape(n, -1)], axis=1)
    raise ValueError(f"unknown probe input {kind!r}, expected one of {INPUTS}")


def probe_target(data: LoopData, p: int, task: str) -> tuple[np.ndarray, np.ndarray]:
    """((N,) which items take part, (N,) label) of a task at pass `p`."""
    right = data.correct.to_numpy()  # (N, P)
    if task == "correct now":
        return np.ones(len(right), bool), right[:, p - 1]
    if task == "wrong now, fixed later":
        return ~right[:, p - 1], right[:, p:].any(axis=1)
    raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")


def run_probe(data: LoopData, p: int, task: str, kind: str, sig: dict) -> float:
    """AUROC on the eval split of a probe fit on the fit split (NaN when either has one class)."""
    probe, splits = sig["probe"], sig["splits"]
    use, y = probe_target(data, p, task)
    split = data.items["split"].to_numpy()
    fit, test = use & (split == splits["fit"]), use & (split == splits["eval"])
    if len(set(y[fit])) < 2 or len(set(y[test])) < 2:
        return float("nan")
    X = probe_inputs(data, p, kind).astype(np.float64)
    mean, std = X[fit].mean(axis=0), X[fit].std(axis=0)
    X = (X - mean) / np.where(std > 0, std, 1.0)  # standardized with fit-split statistics only
    C = probe["c_wide"] if X.shape[1] > probe["wide_above"] else probe["c_narrow"]
    w, b = fit_logistic(X[fit], y[fit], C, probe["max_iter"])
    return auroc(X[test] @ w + b, y[test])


def probe_table(data: LoopData, sig: dict) -> pd.DataFrame | None:
    """Rows (task, pass): item counts of both splits and one eval AUROC column per input.

    None, with a printed reason, when the folder lacks the fit or the eval split.
    """
    splits = sig["splits"]
    split = data.items["split"].to_numpy()
    missing = [name for name in (splits["fit"], splits["eval"]) if name not in set(split)]
    if missing:
        print(f"probe skipped: {data.tag} has no {', '.join(missing)} rows (it has {sorted(set(split))})")
        return None
    rows = []
    for task in TASKS:
        for p in sig["probe"]["passes"]:
            use, y = probe_target(data, p, task)
            fit, test = use & (split == splits["fit"]), use & (split == splits["eval"])
            row = {"task": task, "pass": p, "n_fit": int(fit.sum()), "pos_fit": int(y[fit].sum()),
                   "n_dev": int(test.sum()), "pos_dev": int(y[test].sum())}
            for kind in INPUTS:
                row[kind] = round(run_probe(data, p, task, kind, sig), 3)
            rows.append(row)
            print(f"probe {task} | pass {p} | dev n={row['n_dev']} (pos {row['pos_dev']}) done")
    return pd.DataFrame(rows).set_index(["task", "pass"])
