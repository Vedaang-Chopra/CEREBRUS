"""Summarise the learned exit gate runs on held-out items (split sft_val) from saved val_rows.

Usage: python scripts/halt_gate_summary.py
Reads execution_results/halt_sft/<run>/val_rows/step_NNNN.jsonl (one row per item and depth, with gate_probs)
and writes execution_results/tables/halt_gate/{policies,signal}.csv.
"""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"sanity_lam0.1": [0, 40], "mix2k_lam0.3": [0, 40, 125]}  # step 0 = before training; 40 = best checkpoint
COST = {1: 0.328, 2: 0.496, 3: 0.664, 4: 0.832, 5: 1.0}  # prefill FLOPs at R / FLOPs at R5 (configs/halt_sft.yaml)
TAUS = [0.2, 0.3, 0.5]
OUT = ROOT / "execution_results" / "tables" / "halt_gate"


def load(path: Path) -> list[dict]:
    """Held-out items: {bench, p (gate exit probs after passes 1..4), c {R: correct}}."""
    items = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        if r["split"] != "sft_val":
            continue
        it = items[(r["benchmark"], r["item_id"])]
        it["bench"], it["p"] = r["benchmark"], r["gate_probs"]
        it.setdefault("c", {})[r["R"]] = float(r["correct"]) >= 0.5
    return list(items.values())


def exit_depth(p: list[float], tau: float) -> int:
    """First pass whose exit probability passes tau; pass 5 always exits."""
    return next((r for r, pr in enumerate(p, 1) if pr > tau), 5)


def auroc(scores: list[float], labels: list[bool]) -> float:
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def within_task_auroc(xs: list[dict]) -> float:
    """Pool positive-negative pairs only inside each benchmark, so task identity cannot help."""
    wins = pairs = 0.0
    for b in {it["bench"] for it in xs}:
        bs = [it for it in xs if it["bench"] == b]
        pos = [it["p"][0] for it in bs if it["c"][1]]
        neg = [it["p"][0] for it in bs if not it["c"][1]]
        wins += sum((a > c) + 0.5 * (a == c) for a in pos for c in neg)
        pairs += len(pos) * len(neg)
    return wins / pairs if pairs else float("nan")


def boot_ci(xs: list[dict], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI (items resampled) for AUROC of p_1 vs 'R1 is correct'."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [rng.choice(xs) for _ in xs]
        v = auroc([it["p"][0] for it in s], [it["c"][1] for it in s])
        if v == v:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pol_rows, sig_rows = [], []
    for run, steps in RUNS.items():
        for step in steps:
            path = ROOT / "execution_results" / "halt_sft" / run / "val_rows" / f"step_{step:04d}.jsonl"
            xs = load(path)
            n = len(xs)
            for R in range(1, 6):
                pol_rows.append([run, step, f"fixed_R{R}", "", sum(it["c"][R] for it in xs) / n, COST[R], n])
            for tau in TAUS:
                ds = [exit_depth(it["p"], tau) for it in xs]
                pol_rows.append([run, step, "gate", tau, sum(it["c"][d] for it, d in zip(xs, ds)) / n,
                                 sum(COST[d] for d in ds) / n, n])
            orc = [next((r for r in range(1, 6) if it["c"][r]), None) for it in xs]
            pol_rows.append([run, step, "oracle_cheapest_correct", "", sum(o is not None for o in orc) / n,
                             sum(COST[o or 5] for o in orc) / n, n])
            a = auroc([it["p"][0] for it in xs], [it["c"][1] for it in xs])
            lo, hi = boot_ci(xs) if a == a else (float("nan"), float("nan"))
            mean_p1 = sum(it["p"][0] for it in xs) / n
            sig_rows.append([run, step, n, a, lo, hi, within_task_auroc(xs), mean_p1])
            print(f"{run} step {step}: n={n} AUROC p1 {a:.3f} [{lo:.3f}, {hi:.3f}] within-task "
                  f"{sig_rows[-1][6]:.3f} mean p1 {mean_p1:.3f}")
    with open(OUT / "policies.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "policy", "tau", "accuracy", "cost", "n_items"])
        w.writerows(pol_rows)
    with open(OUT / "signal.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "n_items", "auroc_p1", "ci_lo", "ci_hi", "auroc_p1_within_task", "mean_p1"])
        w.writerows(sig_rows)
    for r in pol_rows:
        print(f"  {r[0]:14s} step {r[1]:3d} {r[2]:24s} {str(r[3]):4s} acc {r[4]:.3f} cost {r[5]:.3f}")
    print(f"wrote {OUT / 'policies.csv'} and {OUT / 'signal.csv'}")


if __name__ == "__main__":
    main()
