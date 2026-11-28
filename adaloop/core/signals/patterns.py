"""Right / wrong patterns over the passes and the stop-when-the-answer-is-stable rule."""
import numpy as np
import pandas as pd

PATTERNS = {
    "A": "right at every R",
    "B": "wrong at every R",
    "C": "wrong at R=1, right from some R on",
    "D": "right at R=1, then wrong",
    "E": "flips back and forth",
}


def _label(bits: str) -> str:
    """Pattern letter of one item; bits[i] is '1' when the answer at R = i+1 is right."""
    if "0" not in bits:
        return "A"
    if "1" not in bits:
        return "B"
    if bits[0] == "0" and "0" not in bits[bits.index("1"):]:
        return "C"
    if bits[0] == "1" and "1" not in bits[bits.index("0"):]:
        return "D"
    return "E"


def loop_pattern_labels(correct: pd.DataFrame) -> pd.Series:
    """Letter A..E per item from the (N, P) bool table."""
    bits = correct.astype(int).astype(str).agg("".join, axis=1)
    return bits.map(_label).rename("pattern")


def pattern_table(labels: pd.Series) -> pd.DataFrame:
    """% of the items per pattern, one column per benchmark plus `all`, and the item count `n`."""
    bench = labels.index.get_level_values("benchmark")
    table = pd.crosstab(labels.to_numpy(), bench.to_numpy(), normalize="columns") * 100
    table["all"] = labels.value_counts(normalize=True) * 100
    table = table.reindex(list(PATTERNS)).fillna(0.0).round(1)
    table["n"] = labels.value_counts().reindex(list(PATTERNS)).fillna(0).astype(int)
    table.insert(0, "meaning", [PATTERNS[p] for p in table.index])
    return table.rename_axis(index="pattern", columns=None)


def stop_when_stable(pred: pd.DataFrame) -> pd.Series:
    """Per item the first R >= 2 whose answer equals the one at R-1, else the last R."""
    values = pred.to_numpy()  # (N, P)
    same = values[:, 1:] == values[:, :-1]  # (N, P-1): column i compares R = i+2 with R = i+1
    first = np.where(same.any(axis=1), same.argmax(axis=1) + 1, values.shape[1] - 1)
    return pd.Series(pred.columns.to_numpy()[first], index=pred.index, name="stop_R")


def stop_rule_table(correct: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Accuracy (%) and mean passes: the stable-answer rule, each fixed R and the oracle (any R right)."""
    stop = stop_when_stable(pred)
    column = correct.columns.get_indexer(stop)
    ruled = correct.to_numpy()[np.arange(len(correct)), column]
    rows = [("stop when answer repeats", ruled.mean() * 100, stop.mean())]
    rows += [(f"fixed R={R}", correct[R].mean() * 100, float(R)) for R in correct.columns]
    # the oracle needs the label, so it has no meaningful pass count to run
    rows.append(("oracle over R", correct.any(axis=1).mean() * 100, np.nan))
    table = pd.DataFrame(rows, columns=["rule", "accuracy", "mean_passes"]).set_index("rule")
    return table.assign(n=len(correct)).round({"accuracy": 1, "mean_passes": 2})
