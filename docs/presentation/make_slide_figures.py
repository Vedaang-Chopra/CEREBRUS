"""Slide charts (one panel, big font) from saved result tables. Run from repo root:
python3 docs/presentation/make_slide_figures.py
Same sources as docs/report/<report dir>/make_figures.py (see its figures/CAPTIONS.md). Plotted values are printed."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "presentation" / "slide_figures"
RES = ROOT / "execution_results"
D02 = RES / "tables" / "final_dec02"
N30 = RES / "inara_pull" / "nov30" / "tables"
P02 = RES / "inara_pull" / "dec02"

BG, LOOK, THINK, GREY, TEAL, GOOD, BAD, INK = "#FDFCFA", "#2F5F93", "#A85A12", "#8A93A6", "#3A8F8A", "#2E6B30", "#A83232", "#16213A"
NAME = {"none": "Full image", "lowres": "Lowres", "divprune": "DivPrune", "rediprune": "ReDiPrune", "crisp_lite": "CRISP-Lite",
        "uniform": "Uniform", "random": "Random", "visionzip": "VisionZip", "text_mean": "Text-mean"}

mpl.rcParams.update({
    "font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 16, "ytick.labelsize": 16,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.facecolor": BG, "figure.facecolor": BG,
    "axes.grid": True, "grid.color": "#E6E3DC", "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def new(figsize=(10, 5.6)):
    return plt.subplots(figsize=figsize)


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=200, facecolor=BG, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path)


def cell(df, m, k, R):
    return df[(df.method == m) & (df.k == k) & (df.R == R)].iloc[0]


def loops(df):
    f = df[df.method == "none"].sort_values("R")
    print("loops", f[["R", "acc", "ci_low", "ci_high"]].round(2).values.tolist())
    fig, ax = new()
    ax.fill_between(f.R, f.ci_low, f.ci_high, color=THINK, alpha=0.2, lw=0)
    ax.plot(f.R, f.acc, "-o", color=THINK, lw=3, ms=10)
    a = dict(zip(f.R, f.acc))
    ax.annotate(f"+{a[3] - a[1]:.1f} points (R1→R3)", (2, (a[1] + a[3]) / 2), xytext=(1.0, 63.6), fontsize=22,
                color=GOOD, fontweight="bold", ha="left")
    ax.annotate(f"{a[5] - a[3]:+.1f} (R3→R5)".replace("-", "−"), (4, a[4]), xytext=(3.4, 56.5), fontsize=22,
                color=BAD, fontweight="bold", ha="left")
    ax.set_xticks(f.R); ax.set_xlabel("Passes R"); ax.set_ylabel("Macro accuracy (%)"); ax.set_ylim(50, 66)
    save(fig, "loops")


def compression(df):
    d = df[(df.R == 1) & (df.k == 0.25) & (df.method != "none")].sort_values("acc", ascending=False)
    print("compression", d[["method", "acc", "ci_low", "ci_high"]].round(2).values.tolist())
    full = cell(df, "none", 1.0, 1).acc
    fig, ax = new()
    x = np.arange(len(d))
    err = [d.acc - d.ci_low, d.ci_high - d.acc]
    ax.bar(x, d.acc, 0.7, yerr=err, color=[LOOK if m == "lowres" else GREY for m in d.method],
           error_kw=dict(lw=2, capsize=4, ecolor=INK))
    ax.axhline(full, color=INK, ls="--", lw=2)
    ax.text(len(d) - 0.5, full + 0.5, f"Full image, 1 pass: {full:.1f}", ha="right", va="bottom", fontsize=17)
    lo, dp = d[d.method == "lowres"].acc.iloc[0], d[d.method == "divprune"].acc.iloc[0]
    ax.text(1.5, 45.5, f"Lowres − DivPrune\n= +{lo - dp:.1f}", ha="left", va="bottom", fontsize=22, color=LOOK, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([NAME[m] for m in d.method], rotation=30, ha="right")
    ax.set_ylabel("Macro accuracy (%), 25% of tokens"); ax.set_ylim(20, 60); ax.grid(axis="x", visible=False)
    save(fig, "compression")


def tradeoff(df):
    base = cell(df, "none", 1.0, 3)
    thr = base.acc - 2
    fig, ax = new()
    ax.axhspan(thr, 70, color=GOOD, alpha=0.1, lw=0)
    ax.axhline(thr, color=GOOD, ls="--", lw=2)
    ax.text(1.5, thr + 0.3, f"target \u2265 {thr:.1f}", fontsize=17, color=GOOD, va="bottom")
    for m, k, col, lab, dy in [("none", 1.0, THINK, "Full image", 0.4), ("lowres", 0.75, LOOK, "Lowres 75%", -0.5),
                               ("divprune", 0.75, GREY, "DivPrune 75%", -0.5)]:
        g = df[(df.method == m) & (df.k == k)].sort_values("R")
        ax.plot(g.gflops_total / 1000, g.acc, "-o", color=col, lw=3, ms=8)
        r5 = g.iloc[-1]
        ax.text(r5.gflops_total / 1000 + 0.1, r5.acc + dy * 1.5, lab, color=col, fontsize=17, fontweight="bold", va="center")
        print("tradeoff", lab, g[["R", "gflops_total", "acc"]].round(2).values.tolist())
    ax.scatter(base.gflops_total / 1000, base.acc, marker="*", s=600, color="gold", edgecolor=INK, lw=1.5, zorder=5)
    ax.text(base.gflops_total / 1000, base.acc + 1.6, "baseline\n(full, 3 passes)", ha="center", fontsize=16)
    c = cell(df, "lowres", 0.75, 5)
    ex = c.gflops_total / base.gflops_total - 1
    print("tradeoff candidate", round(c.acc, 2), round(c.acc - base.acc, 2), f"{ex:+.1%} compute")
    ax.annotate(f"closest: {c.acc:.1f} ({c.acc - base.acc:+.1f}),\n+{ex:.0%} compute".replace("-", "−"),
                (c.gflops_total / 1000, c.acc), xytext=(3.6, 49.5), fontsize=18, fontweight="bold", color=LOOK,
                arrowprops=dict(arrowstyle="->", color=LOOK, lw=2))
    ax.set_xlabel("Total TFLOPs per question"); ax.set_ylabel("Macro accuracy (%)")
    ax.set_ylim(40, 68); ax.set_xlim(1.4, 7.0)
    save(fig, "tradeoff")


def latency():
    lat = pd.read_csv(D02 / "latency_b1.csv")
    fig, ax = new()
    fin = lat[lat.method == "none"].sort_values("R")
    print("latency full", fin[["R", "median_s"]].round(3).values.tolist())
    ax.plot(fin.R, fin.median_s, "-o", color=THINK, lw=3, ms=10)
    ax.text(5.1, fin.median_s.iloc[-1], "Full image", color=THINK, fontsize=17, fontweight="bold", va="center")
    for m, col in [("lowres", LOOK), ("divprune", GREY)]:
        g = lat[(lat.method == m) & (lat.k == 0.25) & lat.R.isin([1, 3])].sort_values("R")
        print("latency", m, g[["R", "median_s"]].round(3).values.tolist())
        ax.plot(g.R, g.median_s, "o", color=col, ms=11, mfc="white", mew=2.5)
    ax.text(3.15, 0.60, "Lowres, DivPrune (25%)\nbarely differ", fontsize=15, color=GREY, va="top")
    a, b = fin.median_s.iloc[0], fin.median_s.iloc[-1]
    ax.text(1.0, 1.0, f"{a:.2f} s → {b:.2f} s", fontsize=26, fontweight="bold", color=THINK)
    ax.set_xticks(range(1, 6)); ax.set_xlim(0.7, 5.9); ax.set_ylim(0, 1.4)
    ax.set_xlabel("Passes R"); ax.set_ylabel("Median latency (s), batch 1")
    save(fig, "latency")


def headroom():
    ev = pd.read_csv(N30 / "final_nov30" / "evidence_v2_accuracy.csv")
    ev = ev[ev.dataset == "docvqa"].set_index("condition")
    rows = [("Full image", "full"), ("Keymap (oracle)", "keymap"), ("Lowres", "lowres"), ("DivPrune", "divprune"),
            ("ReDiPrune", "rediprune"), ("CRISP-Lite", "crisp_lite"), ("Text-mean", "text_mean"), ("Random", "random")]
    vals = [(l, ev.loc[c, "accuracy"], ev.loc[c, "ci_low"], ev.loc[c, "ci_high"]) for l, c in rows]
    print("headroom", [(l, round(v, 1)) for l, v, *_ in vals])
    fig, ax = new()
    for i, (l, v, lo, hi) in enumerate(vals):
        if l == "Full image":
            ax.barh(i, v, color="none", edgecolor=INK, lw=2.5, height=0.7)
        elif l.startswith("Keymap"):
            ax.barh(i, v, color=GOOD, hatch="///", edgecolor="white", height=0.7)
        else:
            ax.barh(i, v, color=LOOK if l == "Lowres" else GREY, height=0.7)
        ax.text(v + 1, i, f"{v:.1f}", va="center", fontsize=18, fontweight="bold")
    ax.text(2, 1, "oracle: reads attention from the full image", va="center", ha="left", color="white", fontsize=15, fontweight="bold",
            bbox=dict(fc=GOOD, ec="none", pad=2))
    ax.set_yticks(range(len(vals))); ax.set_yticklabels([v[0] for v in vals]); ax.invert_yaxis()
    ax.set_xlim(0, 108); ax.set_xlabel("DocVQA accuracy (%), 25% of tokens, 3 passes"); ax.grid(axis="y", visible=False)
    save(fig, "headroom")


def policies():
    gate = pd.read_csv(P02 / "stop_gate" / "step4_matched.csv")
    def head(group):
        r = gate[(gate.group == group) & (gate.arch == "adaptor_B_stop") & (gate.rule == "fixed_3") & (gate.train_set == "main_only")].iloc[0]
        return r["diff"], r.lo, r.hi
    rt = pd.read_csv(P02 / "router" / "compare.csv")
    r = rt[(rt.method == "router_no_question") & (rt.cap_frac == 0.5)].iloc[0]
    t3 = pd.read_csv(N30 / "T3_controller_policies.csv")
    t3 = t3[(t3.k == 1.0) & (t3.selection == "exploratory")].set_index("policy")
    def t(p):
        return t3.loc[p, "diff_matched_fixed"], t3.loc[p, "diff_low"], t3.loc[p, "diff_high"]
    rows = [("Stop when answer repeats", t("repeat_string"), False), ("Confidence stop (entropy)", t("threshold_entropy"), False),
            ("Linear head B, same tasks", head("pooled_main"), False), ("Linear head B, new tasks", head("pooled_probe"), False),
            ("Router (no question, cap 0.5)", (r.diff_pts, r.ci_low, r.ci_high), False),
            ("Oracle stop (privileged)", t("oracle"), True)]
    for l, v, _ in rows:
        print("policies", l, [round(float(x), 2) for x in v])
    fig, ax = new()
    for i, (l, (d, lo, hi), priv) in enumerate(rows):
        col = GOOD if priv else (BAD if hi < 0 else INK)
        ax.plot([lo, hi], [i, i], color=col, lw=3.5)
        ax.plot(d, i, "o", ms=14, color=col, mfc=BG if priv else col, mew=2.5)
        ax.text(hi + 0.4, i, f"{d:+.1f}".replace("-", "−"), va="center", fontsize=18, fontweight="bold", color=col)
    ax.axvline(0, color=INK, lw=1.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([x[0] for x in rows]); ax.invert_yaxis()
    ax.set_xlim(-11, 14); ax.set_xlabel("Change vs fixed at same compute (points), 95% CI"); ax.grid(axis="y", visible=False)
    save(fig, "policies")


def depth_sft():
    hist = {}
    for v in ["standard", "uniform", "progressive"]:
        rows = [json.loads(l) for l in open(P02 / "depth_sft_v2" / f"pilot_v2_{v}" / "val_history.jsonl")]
        hist[v] = {r["step"]: r for r in rows}
    Rs = range(1, 6)
    series = [("Base", hist["standard"][0], "k", THINK), ("Standard fine-tuning (R=3 only)", hist["standard"][32], "", GREY),
              ("Depth fine-tuning, uniform", hist["uniform"][32], "", LOOK), ("Depth fine-tuning, progressive", hist["progressive"][32], "", TEAL)]
    fig, ax = new()
    ys = {}
    for lab, h, _, col in series:
        y = [100 * h[f"acc_{r}"] for r in Rs]
        print("depth_sft", lab, [round(v, 1) for v in y])
        ax.plot(Rs, y, "-o", color=INK if lab == "Base" else col, lw=3, ms=8)
        ys[lab] = (y, INK if lab == "Base" else col)
    # label order by R=5 value, spread to avoid overlap
    order = sorted(ys, key=lambda k: -ys[k][0][-1])
    last = None
    for lab in order:
        y, col = ys[lab]
        ty = y[-1] + 0.5 if last is None else min(y[-1], last - 1.2)
        ax.text(5.12, ty, lab, color=col, fontsize=16, fontweight="bold", va="center"); last = ty
    ax.set_xticks(list(Rs)); ax.set_xlim(0.8, 8.4); ax.set_xlabel("Passes R"); ax.set_ylabel("Validation accuracy (%)")
    save(fig, "depth_sft")


def probe():
    # Source: no CSV holds the pooled values; numbers are those reported in main.tex / docs/RESULTS.md:
    # AUROC 0.78 (current correctness, GQA/TextVQA 0.76/0.78) and 0.54, CI [0.41, 0.68], n=349 (later fix).
    # Per-task rows: execution_results/tables/hypotheses/h2_probe.csv. No CI for 0.78 is reported.
    vals = [("Is the answer\nright now?", 0.78, None), ("Will one more pass\nfix it?", 0.54, (0.41, 0.68))]
    print("probe", vals)
    fig, ax = new((8, 5.6))
    for i, (l, v, ci) in enumerate(vals):
        ax.bar(i, v, 0.55, color=GOOD if i == 0 else BAD)
        if ci:
            ax.plot([i, i], ci, color=INK, lw=3); ax.plot([i - .08, i + .08], [ci[0]] * 2, color=INK, lw=3); ax.plot([i - .08, i + .08], [ci[1]] * 2, color=INK, lw=3)
        ax.text(i, (ci[1] if ci else v) + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=26, fontweight="bold")
    ax.axhline(0.5, color=INK, ls="--", lw=2); ax.text(1.58, 0.51, "chance", ha="right", va="bottom", fontsize=17)
    ax.set_xticks([0, 1]); ax.set_xticklabels([v[0] for v in vals]); ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0.3, 0.95); ax.set_ylabel("AUROC"); ax.grid(axis="x", visible=False)
    save(fig, "probe")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(D02 / "macro_setB_cells.csv")
    loops(df); compression(df); tradeoff(df); latency(); headroom(); policies(); depth_sft(); probe()
