"""Build every paper figure from saved result tables. No numbers are typed in here.

Run from the repo root:  python docs/report/<report dir>/make_figures.py
Writes PDFs to figures/ and 200-dpi PNGs to figures/png/.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "figures"
RES = ROOT / "execution_results"
D02 = RES / "tables" / "final_dec02"
N30 = RES / "inara_pull" / "nov30" / "tables"
P02 = RES / "inara_pull" / "dec02"

# Okabe-Ito colourblind-safe palette, one colour per method everywhere.
COL = {"none": "#0072B2", "lowres": "#D55E00", "divprune": "#009E73",
       "rediprune": "#8c8c8c", "crisp_lite": "#b0b0b0", "uniform": "#6e6e6e",
       "random": "#d0d0d0", "visionzip": "#4d4d4d", "text_mean": "#9a9a9a",
       "keymap": "#CC79A7"}
NAME = {"none": "Full image", "lowres": "Lowres (resize)", "divprune": "DivPrune",
        "rediprune": "ReDiPrune", "crisp_lite": "CRISP-Lite", "uniform": "Uniform",
        "random": "Random", "visionzip": "VisionZip", "text_mean": "Text-mean"}
TICK = {"lowres": "Lowres\n(resize)", "divprune": "Div-\nPrune", "rediprune": "ReDi-\nPrune", "random": "Random",
        "uniform": "Uniform", "visionzip": "Vision-\nZip", "crisp_lite": "CRISP-\nLite", "text_mean": "Text-\nmean"}
MARK = {0.25: "o", 0.5: "s", 0.75: "^", 1.0: "D"}
W = 5.5

mpl.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
})


def save(fig, name):
    (OUT / "png").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / "png" / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def panel(ax, label):
    ax.text(-0.02, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom", ha="right")


def cells():
    return pd.read_csv(D02 / "macro_setB_cells.csv")


def cell(df, method, k, R):
    return df[(df.method == method) & (df.k == k) & (df.R == R)].iloc[0]



# ---------------------------------------------------------------- 0. results at a glance
def fig_overview():
    """Key paired differences with 95% CIs, one row per claim, grouped by research question."""
    pd_ = pd.read_csv(D02 / "paired_differences.csv")
    def diff(a, b):
        r = pd_[(pd_.a == a) & (pd_.b == b)].iloc[0]
        return r.diff_pts, r.ci_low, r.ci_high
    pv = pd.read_csv(D02 / "prereg_verdict.csv")
    def prereg(cand):
        r = pv[pv.candidate == cand].iloc[0]
        return r.diff_pts, r.ci_low, r.ci_high
    gate = pd.read_csv(P02 / "stop_gate" / "step4_matched.csv")
    def head(group):
        r = gate[(gate.group == group) & (gate.arch == "adaptor_B_stop") & (gate.rule == "fixed_3")
                 & (gate.train_set == "main_only")].iloc[0]
        return r["diff"], r.lo, r.hi
    rt = pd.read_csv(P02 / "router" / "compare.csv")
    r = rt[(rt.method == "router_no_question") & (rt.cap_frac == 0.5)].iloc[0]
    router = (r.diff_pts, r.ci_low, r.ci_high)
    t3 = pd.read_csv(N30 / "T3_controller_policies.csv")
    o = t3[(t3.k == 1.0) & (t3.policy == "oracle")].iloc[0]
    oracle = (o.diff_matched_fixed, o.diff_low, o.diff_high)
    rows = [  # (group, label, (diff, lo, hi), privileged)
        ("Think more", "3 passes vs 1 (full image)", diff("none/1.0/3", "none/1.0/1"), False),
        ("Think more", "5 passes vs 3", diff("none/1.0/5", "none/1.0/3"), False),
        ("Look less", "Resize vs DivPrune (25% tokens)", diff("lowres/0.25/1", "divprune/0.25/1"), False),
        ("Look less", "Question-text pick vs random (25%)", diff("text_mean/0.25/1", "random/0.25/1"), False),
        ("Both", "Best cheaper-vision setting vs baseline\n(resize 75%, 5 passes)", prereg("lowres/0.75/5"), False),
        ("Adapt", "Learned stop head vs 3 passes", head("pooled_main"), False),
        ("Adapt", "  same head on new tasks", head("pooled_probe"), False),
        ("Adapt", "Router vs best fixed (half cost)", router, False),
        ("Adapt", "Oracle stop vs fixed (reads labels)", oracle, True),
    ]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    y = np.arange(len(rows))[::-1]
    gcol = {"Think more": "#D9822B", "Look less": "#3A6EA5", "Both": "#7B4EA3", "Adapt": "#2E7D32"}
    for yi, (g, lab, (d, lo, hi), priv) in zip(y, rows):
        c = gcol[g]
        ax.plot([lo, hi], [yi, yi], color=c, lw=1.4)
        ax.plot(d, yi, "o", ms=5, color=c, mfc="white" if priv else c, mew=1.2)
        ax.text(hi + 0.4, yi, f"{d:+.1f}", va="center", fontsize=7.5, color=c)
    ax.axvline(0, color="#444", lw=0.8)
    ax.axvline(-2, color="#C62828", lw=0.8, ls="--")
    ax.text(-2.15, y[-1] - 0.45, "preregistered margin (-2)", ha="right", va="center", fontsize=7.5, color="#C62828")
    ax.set_yticks(y); ax.set_yticklabels([r[1] for r in rows], fontsize=7.5)
    for t, (g, *_ ) in zip(ax.get_yticklabels(), rows):
        t.set_color(gcol[g])
    ax.set_xlabel("Accuracy difference (points), 95% paired CI"); ax.set_xlim(-11, 13); ax.set_ylim(y[-1] - 0.9, y[0] + 0.6)
    ax.grid(axis="y", visible=False)
    h = [mpl.lines.Line2D([], [], color=c, marker="o", lw=1.4, label=g) for g, c in gcol.items()]
    ax.legend(handles=h, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.35, 1.0))
    save(fig, "fig_overview")


# ---------------------------------------------------------------- capability heatmap
def fig_capability():
    """Three main effects per capability group; bold = 95% CI excludes 0."""
    cg = pd.read_csv(D02 / "capability_gains.csv")
    cols = [("loops_R3_vs_R1", "More loops\n(R3 vs R1)"),
            ("lowres_vs_divprune_k25_R1", "Resize vs\nprune (25%)"),
            ("lowres75_R3_vs_full_R3", "Resize cost\n(75% vs full)")]
    name = {"grounding": "Grounding", "general": "General VQA", "compositional_counting": "Counting",
            "ocr_scene_text": "Scene-text OCR", "docs_charts_tables": "Docs, charts, tables", "math": "Math",
            "spatial": "Spatial", "hallucination": "Hallucination"}
    caps = (cg[cg.comparison == "loops_R3_vs_R1"].sort_values("diff_pts", ascending=False).capability.tolist())
    n_ds = cg.drop_duplicates("capability").set_index("capability").n_ds
    val = np.array([[cg[(cg.capability == c) & (cg.comparison == k)].diff_pts.iloc[0] for k, _ in cols] for c in caps])
    sig = np.array([[(lambda r: r.ci_low > 0 or r.ci_high < 0)(cg[(cg.capability == c) & (cg.comparison == k)].iloc[0])
                     for k, _ in cols] for c in caps])
    fig, ax = plt.subplots(figsize=(W * 0.62, 2.5))
    im = ax.imshow(val, cmap="RdBu", vmin=-20, vmax=20, aspect="auto")
    for i in range(len(caps)):
        for j in range(len(cols)):
            v = val[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if sig[i, j] else "normal", color="white" if abs(v) > 14 else "#111")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[1] for c in cols], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(caps))); ax.set_yticklabels([f"{name[c]} ({n_ds[c]})" for c in caps], fontsize=7.5)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("points", fontsize=7.5); cb.ax.tick_params(labelsize=7.5)
    save(fig, "fig_capability")

# ---------------------------------------------------------------- 1. loops
def fig_loops():
    df = cells()
    full = df[df.method == "none"].sort_values("R")
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.15], "wspace": 0.8})

    ax = axs[0]
    ax.plot(full.R, full.acc, "-o", color=COL["none"], ms=3.5)
    ax.fill_between(full.R, full.ci_low, full.ci_high, color=COL["none"], alpha=0.2, lw=0)
    ax.set_xlabel("Passes R"); ax.set_ylabel("Macro accuracy (%)")
    ax.set_xticks(full.R)
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim()); ax2.set_xticks(full.R)
    ax2.set_xticklabels([f"{g / 1000:.1f}" for g in full.gflops_total], fontsize=7.5)
    ax2.set_xlabel("Total TFLOPs / item", fontsize=7.5, labelpad=2)
    ax2.spines["top"].set_visible(True); ax2.spines["top"].set_linewidth(0.6); ax2.grid(False)
    ax.text(-0.02, 1.2, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom", ha="right")

    tr = pd.read_csv(N30 / "loop_transitions.csv")
    tr = tr[tr.n >= 80].groupby("R_from")[["wrong_right", "right_wrong"]].sum()  # same core set as panel (c)
    ax = axs[1]
    x = np.arange(len(tr)); w = 0.38
    ax.bar(x - w / 2, tr.wrong_right, w, color=COL["none"], label="wrong → right")
    ax.bar(x + w / 2, tr.right_wrong, w, color="#9a9a9a", label="right → wrong")
    ax.set_xticks(x); ax.set_xticklabels([f"{a}-{a + 1}" for a in tr.index])
    ax.set_xlabel("Pass step"); ax.set_ylabel("Answers changed (count)")
    ax.legend(frameon=False, loc="upper right", handlelength=1, borderaxespad=0)
    ax.set_ylim(0, tr.values.max() * 1.35)
    panel(ax, "(b)")

    g = pd.read_csv(N30 / "loop_gains.csv")
    # core loop-depth set only (128 items; DocVQA 80); the other datasets have 32 items and judge-graded babyvision 20
    g = g[(g.method == "none") & (g.k == 1.0) & (g.from_R == 1) & (g.to_R == 3) & (g.n >= 80)].sort_values("gain")
    for c in ["gain", "ci_low", "ci_high"]:
        g[c] = g[c] * 100
    ax = axs[2]
    y = np.arange(len(g))
    colors = [COL["none"] if lo > 0 else "#9a9a9a" for lo in g.ci_low]
    ax.hlines(y, g.ci_low, g.ci_high, color=colors, lw=0.7)
    ax.scatter(g.gain, y, c=colors, s=7, zorder=3)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(g.dataset.str.replace("cauldron_", ""), fontsize=7)
    ax.set_ylim(-1, len(g)); ax.grid(False)
    ax.set_xlabel("Gain, R3 − R1 (pts)")
    panel(ax, "(c)")
    save(fig, "fig_loops")


# ---------------------------------------------------------------- 2. pareto
def pareto_front(x, y):
    """Upper-left frontier as step line: lowest cost first, accuracy must strictly improve."""
    order = np.argsort(x)
    fx, fy, best = [], [], -np.inf
    for i in order:
        if y[i] > best:
            fx.append(x[i]); fy.append(y[i]); best = y[i]
    return np.array(fx), np.array(fy)


def fig_pareto():
    df = cells()
    df = df[df.method.isin(["none", "lowres", "divprune"])]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw={"wspace": 0.28})
    ax = axs[0]
    for (m, k), g in df.groupby(["method", "k"]):
        g = g.sort_values("R")
        ax.plot(g.gflops_total / 1000, g.acc, "-", color=COL[m], lw=0.7, alpha=0.7)
        ax.scatter(g.gflops_total / 1000, g.acc, marker=MARK[k], color=COL[m], s=14, zorder=3,
                   edgecolor="white", lw=0.3)
    fx, fy = pareto_front(df.gflops_total.values / 1000, df.acc.values)
    ax.step(fx, fy, where="post", color="k", ls="--", lw=0.9, zorder=2)
    base = cell(df, "none", 1.0, 3)
    ax.scatter(base.gflops_total / 1000, base.acc, marker="*", s=90, color="gold", edgecolor="k", lw=0.7, zorder=5)
    ax.set_xlabel("Total TFLOPs / item"); ax.set_ylabel("Macro accuracy (%)")
    h = [plt.Line2D([], [], color=COL[m], lw=1.5, label=NAME[m]) for m in ["none", "lowres", "divprune"]]
    h += [plt.Line2D([], [], color="#555", marker=MARK[k], ls="", ms=3.5, label=f"k={k:g}") for k in MARK]
    h += [plt.Line2D([], [], color="k", ls="--", lw=0.9, label="Pareto frontier"),
          plt.Line2D([], [], color="gold", marker="*", mec="k", ls="", ms=7, label="Baseline (R=3)"),
          plt.Line2D([], [], color="#555", marker="o", ls="", ms=4, label="R=3 (b: filled)"),
          plt.Line2D([], [], color="#555", marker="o", mfc="white", ls="", ms=4, label="R=5 (b: hollow)")]
    fig.legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5,
               columnspacing=1.0, handlelength=1.3)
    panel(ax, "(a)")

    ax = axs[1]
    thr = base.acc - 2.0
    ax.axhspan(thr, 100, color=COL["none"], alpha=0.1, lw=0)
    ax.axhline(base.acc, color=COL["none"], lw=0.6, ls=":")
    ax.text(0.02, 0.98, "within 2 pts of baseline", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5, color=COL["none"])
    for m in ["none", "lowres", "divprune"]:
        for i, k in enumerate(sorted(df[df.method == m].k.unique())):
            # DivPrune and full image share one vision cost: shift x a little so points stay visible
            dx = {"divprune": -8 * (3 - i), "none": 8}.get(m, 0)
            for R, hollow in [(3, False), (5, True)]:
                r = cell(df, m, k, R)
                ax.errorbar(r.gflops_vit + dx, r.acc, yerr=[[r.acc - r.ci_low], [r.ci_high - r.acc]],
                            fmt=MARK[k], color=COL[m], ms=4, lw=0.6, capsize=1.2,
                            mfc="white" if hollow else COL[m], zorder=3)
    ax.set_xlabel("Vision-encoder GFLOPs / item"); ax.set_ylabel("Macro accuracy (%)")
    ax.set_ylim(36, 66); ax.set_xlim(60, 520)
    panel(ax, "(b)")
    save(fig, "fig_pareto")


# ---------------------------------------------------------------- 3. heatmap + latency
def fig_heatmap():
    """(a, b) accuracy over k and R for lowres and DivPrune; (c) batch-1 median latency against R."""
    df = cells()
    lat = pd.read_csv(D02 / "latency_b1.csv")
    ks = [0.25, 0.5, 0.75, 1.0]
    fig = plt.figure(figsize=(W, 2.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.15, 0.07], wspace=0.6)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    vmin, vmax = df[df.method.isin(["lowres", "divprune", "none"])].acc.agg(["min", "max"])
    for ax, m, lab in zip(axs, ["lowres", "divprune"], ["(a) Lowres (resize)", "(b) DivPrune"]):
        z = np.array([[cell(df, "none" if k == 1.0 else m, k, R).acc for R in range(1, 6)] for k in ks])
        im = ax.imshow(z, cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(len(ks)):
            for j in range(5):
                ax.text(j, i, f"{z[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if z[i, j] < (vmin + vmax) / 2 + 3 else "black")
        ax.set_xticks(range(5)); ax.set_xticklabels(range(1, 6))
        ax.set_yticks(range(4)); ax.set_yticklabels([f"{k:g}" if k < 1 else "1 (full)" for k in ks])
        ax.set_xlabel("Passes R"); ax.grid(False)
        ax.spines[["left", "bottom"]].set_visible(False); ax.tick_params(length=0)
        ax.text(0, 1.04, lab, transform=ax.transAxes, fontweight="bold", fontsize=8)
    axs[0].set_ylabel("Token share k")
    axs[1].set_yticklabels([])
    ax = fig.add_subplot(gs[0, 2])
    f = lat[lat.method == "none"].sort_values("R")
    ax.errorbar(f.R, f.median_s, yerr=[f.median_s - f.q25_s, f.q75_s - f.median_s], fmt="-o", color=COL["none"],
                ms=3.5, lw=1, capsize=1.5)
    for m, offs in [("lowres", (-0.2, -0.1)), ("divprune", (0.1, 0.2))]:
        for (k, mk), off in zip([(0.25, "o"), (0.5, "s")], offs):
            g = lat[(lat.method == m) & (lat.k == k) & lat.R.isin([1, 3])]
            ax.errorbar(g.R + off, g.median_s,
                        yerr=[g.median_s - g.q25_s, g.q75_s - g.median_s], fmt=mk, color=COL[m],
                        mfc=COL[m] if k == 0.25 else "white", ms=3.5, lw=0.6, capsize=1.2)
    ax.set_xticks(range(1, 6)); ax.set_xlabel("Passes R"); ax.set_ylabel("Median latency (s)")
    ax.text(0, 1.04, "(c) Latency", transform=ax.transAxes, fontweight="bold", fontsize=8)
    h = [plt.Line2D([], [], color=COL["none"], marker="o", ms=3.5, label="Full"),
         plt.Line2D([], [], color=COL["lowres"], marker="o", ls="", ms=3.5, label="Lowres"),
         plt.Line2D([], [], color=COL["divprune"], marker="o", ls="", ms=3.5, label="DivPrune"),
         plt.Line2D([], [], color="#555", marker="o", ls="", ms=3.5, label="k=0.25"),
         plt.Line2D([], [], color="#555", marker="o", mfc="white", ls="", ms=3.5, label="k=0.5")]
    ax.legend(handles=h, frameon=False, loc="upper left", ncol=1, handlelength=1.0, labelspacing=0.2, columnspacing=0.6, borderaxespad=0)
    ax.set_ylim(0, 2.6)
    fig.colorbar(im, cax=fig.add_subplot(gs[0, 3])).set_label("Macro accuracy (%)")
    save(fig, "fig_heatmap")


# ---------------------------------------------------------------- 4. compression
def fig_compression():
    df = cells()
    d1 = df[(df.R == 1) & (df.k < 1)]
    order = d1.groupby("method").acc.mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(W, 2.2))
    ks = [0.25, 0.5, 0.75]; w = 0.26
    shade = {0.25: 0.45, 0.5: 0.72, 0.75: 1.0}
    for i, k in enumerate(ks):
        r = [d1[(d1.method == m) & (d1.k == k)].iloc[0] for m in order]
        x = np.arange(len(order)) + (i - 1) * w
        acc = np.array([v.acc for v in r])
        err = np.array([[v.acc - v.ci_low for v in r], [v.ci_high - v.acc for v in r]])
        cols = [mpl.colors.to_rgba(COL[m], shade[k]) for m in order]
        ax.bar(x, acc, w, yerr=err, color=cols, error_kw=dict(lw=0.6, capsize=1, ecolor="#333"))
    full = cell(df, "none", 1.0, 1).acc
    ax.axhline(full, color=COL["none"], ls="--", lw=0.9)
    ax.text(len(order) - 0.45, full - 0.5, f"Full image, R=1 ({full:.1f}%)", ha="right", va="top",
            fontsize=7.5, color=COL["none"])
    ax.set_xticks(range(len(order))); ax.set_xticklabels([TICK[m] for m in order], fontsize=7.5)
    ax.set_ylabel("Macro accuracy (%), R=1"); ax.set_ylim(20, 60); ax.grid(axis="x", visible=False)
    h = [mpl.patches.Patch(color=mpl.colors.to_rgba("#555", shade[k]), label=f"k={k:g}") for k in ks]
    ax.legend(handles=h, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_compression")


# ---------------------------------------------------------------- 6. evidence + QAFE
def fig_evidence_qafe():
    ev = pd.read_csv(N30 / "final_nov30" / "evidence_v2_accuracy.csv")
    qa = pd.read_csv(N30 / "final_nov30" / "qafe_ablations_macro.csv")
    fig = plt.figure(figsize=(W, 3.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], wspace=0.55, hspace=0.6, height_ratios=[0.85, 1])

    ax = fig.add_subplot(gs[0, :])
    dsets = ["docvqa", "textvqa", "gqa", "screenspot"]
    dlab = ["DocVQA", "TextVQA", "GQA", "ScreenSpot"]
    conds = [("full", "none", "Full"), ("lowres", "lowres", "Lowres"), ("divprune", "divprune", "DivPrune"),
             ("text_mean", "text_mean", "Text-mean"), ("keymap", "keymap", "Keymap (oracle)")]
    w = 0.15
    for i, (c, ckey, lab) in enumerate(conds):
        r = [ev[(ev.dataset == d) & (ev.condition == c)].iloc[0] for d in dsets]
        acc = np.array([v.accuracy for v in r])
        err = np.array([acc - [v.ci_low for v in r], [v.ci_high for v in r] - acc])
        ax.bar(np.arange(4) + (i - 2) * w, acc, w, yerr=err, color=COL[ckey], label=lab,
               hatch="////" if c == "keymap" else None, edgecolor="white" if c == "keymap" else "none",
               error_kw=dict(lw=0.5, capsize=0.8, ecolor="#333"))
    ax.set_xticks(range(4)); ax.set_xticklabels(dlab, fontsize=7.5)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 105); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=0.8, handlelength=1)
    panel(ax, "(a)")

    ax = fig.add_subplot(gs[1, 0])
    main = qa[(qa.factor == "budget") & (qa.budget == 0.25)]
    def val(cond, **kw):
        s = main[main.condition == cond]
        for k_, v in kw.items():
            s = s[s[k_] == v]
        return s["mean"].iloc[0]
    rows = [("Lowres", "lowres", COL["lowres"], None), ("DivPrune", "divprune", COL["divprune"], None),
            ("Global only", "global_only", "#8c8c8c", None), ("Global + random crop", "global_random", COL["keymap"], None),
            ("Global + noun crop", "global_relevant", COL["keymap"], None),
            ("Global + attn. crop", "global_attn", COL["keymap"], None),
            ("Global + oracle crop", "global_attn_full", COL["keymap"], "////"),
            ("Local only", "local_only", "#8c8c8c", None)]
    for i, (lab, cond, col, hatch) in enumerate(rows):
        ax.barh(i, val(cond), color=col, hatch=hatch, edgecolor="white" if hatch else "none", height=0.7)
        ax.text(val(cond) + 0.8, i, f"{val(cond):.1f}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlim(0, 68); ax.set_xlabel("Macro accuracy (%), 5 datasets"); ax.grid(axis="y", visible=False)
    panel(ax, "(b)")

    ax = fig.add_subplot(gs[1, 1])
    sh = qa[(qa.factor == "share") & (qa.budget == 0.25)]
    for cond, lab, col, ls in [("global_attn", "Global + attn crop", COL["keymap"], "-"), ("global_only", "Global only", "#8c8c8c", "-")]:
        g = sh[sh.condition == cond].sort_values("share")
        ax.plot(g.share, g["mean"], ls, marker="o", ms=3, color=col, label=lab)
    ax.axhline(val("lowres"), color=COL["lowres"], ls="--", lw=0.8)
    ax.text(0.75, val("lowres") + 0.6, "Lowres", color=COL["lowres"], fontsize=7.5, va="bottom", ha="right")
    ax.set_xticks([0.25, 0.5, 0.75]); ax.set_xlabel("Thumbnail share")
    ax.set_ylabel("Macro accuracy (%)"); ax.set_ylim(20, 58); ax.legend(frameon=False, loc="lower right", handlelength=1)
    panel(ax, "(c)")
    save(fig, "fig_evidence_qafe")


# ---------------------------------------------------------------- 7. policies
def fig_policies():
    st = pd.read_csv(P02 / "stop_gate" / "step4_curves.csv")
    st = st[(st.group == "pooled_main") & (st.train_set == "main_only")]
    t3 = pd.read_csv(N30 / "T3_controller_policies.csv")
    t3 = t3[(t3.k == 1.0) & (t3.selection == "exploratory")].set_index("policy")
    r3 = t3.loc["fixed_R3", "mean_gflops"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"wspace": 0.32})

    ax = axs[0]
    fx = st[st.method.str.startswith("fixed")].sort_values("cost")
    ax.plot(fx.cost, fx.acc, "-o", color="k", ms=3, lw=0.9, label="Fixed R=1..5")
    for _, r in fx.iterrows():
        ax.annotate(f"R{r.method[-1]}", (r.cost, r.acc), textcoords="offset points", xytext=(-11, 3) if r.method == "fixed_1" else (2, -10), fontsize=7.5)
    for arch, col, lab in [("adaptor_A_correct", COL["lowres"], "Stop head A"),
                           ("adaptor_B_stop", COL["divprune"], "Stop head B")]:
        g = st[(st.method == "gate") & (st.arch == arch)].drop_duplicates(["cost", "acc"]).sort_values("cost")
        ax.plot(g.cost, g.acc, "-s", color=col, ms=2.8, lw=0.8, label=lab)
    for i, p in enumerate(["repeat_string", "threshold_entropy", "threshold_top1_prob", "threshold_kl_prev"]):
        ax.scatter(t3.loc[p, "mean_gflops"] / r3, t3.loc[p, "accuracy"], marker="v", s=18, color="#8c8c8c",
                   edgecolor="k", lw=0.4, zorder=4, label="Stop rules (4)" if i == 0 else None)
    o = st[st.method == "oracle"].iloc[0]
    ax.scatter(o.cost, o.acc, marker="*", s=80, facecolor="white", edgecolor="k", lw=0.9, zorder=5)
    ax.annotate("oracle (privileged)", (o.cost, o.acc), textcoords="offset points", xytext=(5, 0), fontsize=7.5, va="center")
    ax.set_xlabel("Compute (1 = fixed R=3)"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(58, 72); ax.set_xlim(0.5, 1.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.3, columnspacing=0.8)
    panel(ax, "(a)")

    ax = axs[1]
    cp = pd.read_csv(P02 / "router" / "compare.csv").dropna(subset=["accuracy"])
    cp["fixed"] = cp.accuracy - cp.diff_pts
    bf = cp.groupby("cap_frac").fixed.mean()
    ax.plot(bf.index, bf.values, "-o", color="k", ms=3, lw=0.9, label="Best fixed (hull mix)")
    for m, col, lab in [("router_full", COL["lowres"], "Router + question"),
                        ("router_no_question", COL["divprune"], "Router, no question"),
                        ("task_rule", "#8c8c8c", "Task rule")]:
        g = cp[cp.method == m].sort_values("cap_frac")
        ax.plot(g.cap_frac, g.accuracy, "-s", color=col, ms=3, lw=0.8, label=lab)
    orc = cp.oracle_accuracy.iloc[0]
    ax.axhline(orc, color="k", ls=":", lw=0.8)
    ax.text(0.5, orc - 0.6, "oracle (reads labels)", fontsize=7.5, va="top")
    ax.set_xlabel("Compute cap (1 = fixed R=3)"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(54, 78)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.3, columnspacing=0.8)
    panel(ax, "(b)")
    save(fig, "fig_policies")


# ---------------------------------------------------------------- 8. depth SFT
def fig_depth_sft():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.0), gridspec_kw={"wspace": 0.3}, sharey=False)
    col = {"base": "k", "standard": "#8c8c8c", "uniform": COL["lowres"], "progressive": COL["divprune"]}
    lab = {"base": "Frozen", "standard": "Standard (R=3)", "uniform": "Depth uniform",
           "progressive": "Depth progressive"}
    hist = {}
    for v in ["standard", "uniform", "progressive"]:
        rows = [json.loads(l) for l in open(P02 / "depth_sft_v2" / f"pilot_v2_{v}" / "val_history.jsonl")]
        hist[v] = {r["step"]: r for r in rows}
    ax = axs[0]
    Rs = range(1, 6)
    ax.plot(Rs, [100 * hist["standard"][0][f"acc_{r}"] for r in Rs], "-o", color=col["base"], ms=3, label=lab["base"])
    for v in ["standard", "uniform", "progressive"]:
        ax.plot(Rs, [100 * hist[v][32][f"acc_{r}"] for r in Rs], "-o", color=col[v], ms=3, label=lab[v])
    ax.set_xlabel("Passes R"); ax.set_ylabel("Validation accuracy (%)"); ax.set_xticks(list(Rs))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.3, columnspacing=0.8)
    panel(ax, "(a)")

    a = pd.read_csv(P02 / "depth_sft" / "tables" / "accuracy.csv")
    a = a[a.dataset == "macro"]
    ax = axs[1]
    for v in ["base", "uniform", "progressive"]:
        g = a[a.model_variant == v].sort_values("R")
        ax.plot(g.R, 100 * g.accuracy, "-o", color=col[v], ms=3, label=lab[v])
    ax.set_xlabel("Passes R"); ax.set_ylabel("Dev accuracy (%)"); ax.set_xticks(list(Rs))
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.3, columnspacing=0.8)
    panel(ax, "(b)")
    save(fig, "fig_depth_sft")


def main():
    for f in [fig_overview, fig_capability, fig_loops, fig_pareto, fig_heatmap, fig_compression,
              fig_evidence_qafe, fig_policies, fig_depth_sft]:
        f()


if __name__ == "__main__":
    main()
