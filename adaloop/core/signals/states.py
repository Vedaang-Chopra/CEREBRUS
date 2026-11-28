"""Views of the pass states: per-pass features, 2-D embeddings and per-dimension summaries."""
import numpy as np
import pandas as pd
import torch

from adaloop.core.signals.patterns import loop_pattern_labels
from adaloop.schemas.signals import SCALARS, LoopData


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,) cosine of the rows of two (N, d) arrays."""
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def pass_feature_table(data: LoopData) -> pd.DataFrame:
    """One row per item and pass: scalars, cosine to the R=1 and last-R states, right / wrong and pattern."""
    pattern = loop_pattern_labels(data.correct).to_numpy()
    last = data.correct.columns[-1]
    parts = []
    for p, R in enumerate(data.correct.columns):
        part = data.items.assign(R=R, pattern=pattern, correct=data.correct[R].to_numpy())
        part[SCALARS] = data.scalars[:, p]
        part["cos_to_R1"] = _cosine(data.h[:, p], data.h[:, 0])
        part[f"cos_to_R{last}"] = _cosine(data.h[:, p], data.h[:, -1])  # hindsight: needs the full run
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def pca_points(data: LoopData) -> tuple[np.ndarray, np.ndarray]:
    """((N, P, 2) coordinates, (2,) explained variance %) of one PCA over all items x passes."""
    n, P, d = data.h.shape
    X = torch.from_numpy(data.h.reshape(n * P, d)).double()
    X = X - X.mean(0)
    values, vectors = torch.linalg.eigh(X.T @ X)  # ascending, (d,), (d, d)
    top = vectors[:, [-1, -2]]
    share = (values[[-1, -2]] / values.sum() * 100).numpy()
    return (X @ top).numpy().reshape(n, P, 2), share


def umap_points(data: LoopData, seed: int) -> np.ndarray:
    """(N, P, 2) UMAP coordinates; needs the optional `umap-learn` package."""
    import umap  # optional: not a project dependency

    n, P, d = data.h.shape
    return umap.UMAP(random_state=seed).fit_transform(data.h.reshape(n * P, d)).reshape(n, P, 2)


def trajectory_items(labels: pd.Series, n: int, seed: int) -> np.ndarray:
    """Row positions of about `n` seeded items, taking the patterns in turn so each one is shown."""
    rng = np.random.default_rng(seed)
    queues = [list(rng.permutation(np.flatnonzero(labels.to_numpy() == p))) for p in sorted(labels.unique())]
    picked: list[int] = []
    while len(picked) < min(n, len(labels)):
        picked += [q.pop() for q in queues if q and len(picked) < n]
    return np.array(picked)


def state_dim_change(data: LoopData) -> pd.DataFrame:
    """Per hidden dimension the mean |h_R - h_{R-1}| over items, one column per step; sorted by the mean."""
    step = np.abs(np.diff(data.h, axis=1)).mean(axis=0)  # (P-1, d)
    columns = [f"R{a}->R{b}" for a, b in zip(data.correct.columns[:-1], data.correct.columns[1:])]
    table = pd.DataFrame(step.T, columns=columns).rename_axis("dim")
    table["mean"] = step.mean(axis=0)
    return table.sort_values("mean", ascending=False)


def right_wrong_difference(data: LoopData) -> np.ndarray:
    """(P, d) mean state of the right items minus mean state of the wrong items, at each pass."""
    out = []
    for p, R in enumerate(data.correct.columns):
        right = data.correct[R].to_numpy()
        if right.all() or not right.any():
            raise ValueError(f"R={R}: every item has the same outcome, no right-wrong difference")
        out.append(data.h[right, p].mean(axis=0) - data.h[~right, p].mean(axis=0))
    return np.stack(out)


def difference_summary(data: LoopData, diff: np.ndarray, top: int) -> pd.DataFrame:
    """Per pass: size of the difference vector, its cosine with the R=1 one and the `top` dimensions."""
    rows = []
    for p, R in enumerate(data.correct.columns):
        right = data.correct[R]
        rows.append({
            "R": R, "n_right": int(right.sum()), "n_wrong": int((~right).sum()),
            "norm_diff / mean_norm_h": np.linalg.norm(diff[p]) / np.linalg.norm(data.h[:, p], axis=1).mean(),
            "cos_with_R1_diff": float(_cosine(diff[[p]], diff[[0]])[0]),
            "top_dims": np.argsort(-np.abs(diff[p]))[:top].tolist(),
        })
    return pd.DataFrame(rows).set_index("R")
