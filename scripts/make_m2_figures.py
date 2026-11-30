"""
make_m2_figures.py -- figures for the Milestone 2 report (needs results/m2/summary.json,
repr_stats.json, repr_embed.npz, recon_examples.npz and the per-run JSON files).

    python scripts/make_m2_figures.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from sklearn.manifold import TSNE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import features as F  # noqa: E402

M2 = os.path.join(ROOT, "results", "m2")
FIG = os.path.join(ROOT, "figures", "m2")

# classes: same colours as Milestone 1 (N neutral; S, V, F the first three CVD-safe slots)
CCOL = {"N": "#a8a6a0", "S": "#2a78d6", "V": "#eb6834", "F": "#1baf7a"}
CMARK = {"N": "o", "S": "s", "V": "^", "F": "D"}
# strategies: ALQ in ink, random as the neutral reference, others from a validated palette that
# avoids the class hues
SCOL = {"alq": "#0b0b0b", "alq_lam0": "#0b0b0b", "alqn": "#0b0b0b", "random": "#898781", "entropy": "#6250d6", "bald": "#eda100",
        "coreset": "#e87ba4", "typiclust": "#008300"}
SNAME = {"alq": "ALQ", "alq_lam0": "ALQ, no density", "alqn": "ALQ-N (expl.)", "random": "Random", "entropy": "Entropy", "bald": "BALD",
         "coreset": "Core-set", "typiclust": "TypiClust"}
SLS = {"random": (0, (1, 1.2)), "alq_lam0": (0, (4, 1.5)), "alqn": (0, (4, 1.5))}
SLW = {"alq": 1.6, "alq_lam0": 1.5, "alqn": 1.4}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e6e5e1"
TEXTWIDTH = 5.5

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "savefig.dpi": 300, "pdf.fonttype": 42, "figure.facecolor": "white"})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def budget_axis(ax):
    ax.set_xscale("log")
    ticks = [20, 50, 100, 200, 500, 1000]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(18, 1100)
    ax.set_xlabel("labels queried")


def end_labels(ax, ends, x, min_gap):
    """Direct labels at the right end of lines, nudged apart with leader lines when they collide."""
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for (name, y0, col, bold), y in zip(ends, ys):
        ax.annotate(name, (x, y0), xytext=(x * 1.12, y), fontsize=6.4, va="center", color=INK if bold else INK2,
                    fontweight="bold" if bold else "normal",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=0, shrinkB=1))


def fig_representation(D, S, R):
    ex = np.load(os.path.join(M2, "recon_examples.npz"))
    emb = np.load(os.path.join(M2, "repr_embed.npz"))
    y = D["y"][emb["idx"]]
    fig = plt.figure(figsize=(TEXTWIDTH, 2.25))
    gs = fig.add_gridspec(2, 4, width_ratios=[0.62, 0.62, 1.2, 1.2], wspace=0.38, hspace=0.55)
    tb = (np.arange(256) - 90) / 360 * 1000
    for j, c in enumerate(ex["classes"]):
        ax = fig.add_subplot(gs[j // 2, j % 2])
        ax.plot(tb, ex["x"][j], color=INK, lw=0.9)
        ax.plot(tb, ex["xh_vae"][j], color=CCOL["S"], lw=1.1)
        ax.plot(tb, ex["xh_pca"][j], color=MUTED, lw=0.8, ls=(0, (2, 1.2)))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(("(a) " if j == 0 else "") + str(c), fontsize=7.2, color=INK, pad=1)
    ax0 = fig.axes[0]
    ax0.legend(handles=[plt.Line2D([], [], color=INK, lw=0.9, label="beat"),
                        plt.Line2D([], [], color=CCOL["S"], lw=1.1, label="VAE"),
                        plt.Line2D([], [], color=MUTED, lw=0.8, ls=(0, (2, 1.2)), label="PCA-16")],
               frameon=False, loc="upper left", bbox_to_anchor=(-0.05, -1.5), ncol=3, handlelength=1.3,
               columnspacing=0.8, handletextpad=0.3)
    pur = R["purity"]
    panels = [("emb_u", "(b) Raw codes", f"{100 * pur['vae']['same_patient']:.0f}% same-patient neighbours"),
              ("emb_c", "(c) Patient-centred codes", f"{100 * pur['vae_c']['same_patient']:.0f}% same-patient neighbours")]
    for k, (key, title, sub) in enumerate(panels):
        ax = fig.add_subplot(gs[:, 2 + k])
        E = emb[key]
        for c in ["N", "V", "F", "S"]:
            m = y == "NSVF".index(c)
            ax.scatter(E[m, 0], E[m, 1], s=1.6 if c == "N" else 2.6, marker=CMARK[c], c=CCOL[c], linewidths=0,
                       alpha=0.55 if c == "N" else 0.85, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=7.2, color=INK, pad=11)
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=6.2, color=INK2, va="bottom")
    fig.axes[-1].legend(handles=[plt.Line2D([], [], marker=CMARK[c], color=CCOL[c], ls="none", ms=3.6, label=c)
                                 for c in "NSVF"], frameon=False, loc="lower right", ncol=4,
                        bbox_to_anchor=(1.02, -0.13), handletextpad=0.05, columnspacing=0.6)
    save(fig, "fig2_representation")


def fig_curves(S):
    runs = S["runs"]
    order = ["random", "typiclust", "coreset", "bald", "entropy", "alq", "alq_lam0"]
    sty = lambda s: dict(color=SCOL[s], lw=SLW.get(s, 1.0), ls=SLS.get(s, "-"), zorder=3 if s.startswith("alq") else 2)
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.45), gridspec_kw={"wspace": 0.42, "width_ratios": [1.3, 1, 1]})
    pf = S["phi_full"]["vae_c"]["mean"]
    small_ticks = [20, 100, 1000]

    ax = axs[0]
    ax.axhline(pf, color=MUTED, lw=0.7)
    ax.axhline(0.9 * pf, color=MUTED, lw=0.7, ls=(0, (2, 2)))
    ax.text(21, pf + 0.005, f"all {S['n_pool']:,} labels", fontsize=6, color=INK2, va="bottom")
    ax.text(21, 0.9 * pf + 0.005, "90% of that", fontsize=6, color=INK2, va="bottom")
    for s in order:
        e = runs.get(f"vae_c|{s}")
        if e is None:
            continue
        B = np.array(e["budgets"]); m = np.array(e["f1_mean"])
        if s in ("alq", "random"):
            ax.fill_between(B, e["f1_lo"], e["f1_hi"], color=SCOL[s], alpha=0.10 if s == "alq" else 0.07, lw=0)
        ax.plot(B, m, label=SNAME[s], **sty(s))
    budget_axis(ax)
    ax.set_ylabel("macro-F1, 22 test patients")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("(a) Learning curves", color=INK)

    ax = axs[1]
    for s in order:
        e = runs.get(f"vae_c|{s}")
        if e is None:
            continue
        B = np.array(e["budgets"]); c = np.array(e["counts_mean"])
        ax.plot(B, c[:, 1] + c[:, 3], **sty(s))
    budget_axis(ax)
    ax.xaxis.set_major_locator(FixedLocator(small_ticks))
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("S + F beats labelled")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("(b) S + F labelled", color=INK)

    ax = axs[2]
    for s in order:
        e = runs.get(f"vae_c|{s}")
        if e is None:
            continue
        B = np.array(e["budgets"]); v = np.array(e["se_S_mean"])
        ax.plot(B, v, **sty(s))
    budget_axis(ax)
    ax.xaxis.set_major_locator(FixedLocator(small_ticks))
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("S sensitivity")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("(c) S sensitivity", color=INK)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.0, columnspacing=1.0, handletextpad=0.4, fontsize=6.4)
    save(fig, "fig3_label_efficiency")


def fig_queries(D, S):
    """Where the first 500 labels go: random vs ALQ (seed 0), on a t-SNE map of the pool."""
    pool = np.where(D["split"] == "pool")[0]
    V = F.build("vae_c", D)
    rng = np.random.default_rng(0)
    q = {s: json.load(open(os.path.join(M2, "al", f"vae_c__{s}__seed0.json")))["query_order"][:500]
         for s in ("random", "alq")}
    yq = D["y"][pool]
    bg = []
    for i, cap in ((0, 2500), (1, 10 ** 9), (2, 1200), (3, 10 ** 9)):
        ii = np.where(yq == i)[0]
        bg.append(rng.choice(ii, min(cap, len(ii)), replace=False))
    allidx = np.unique(np.concatenate(bg + [np.array(q["random"]), np.array(q["alq"])]))
    E = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(V[pool][allidx])
    pos = {int(i): k for k, i in enumerate(allidx)}
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.05), gridspec_kw={"wspace": 0.08, "width_ratios": [1, 1, 0.95]})
    for ax, s in zip(axs[:2], ("random", "alq")):
        ax.scatter(E[:, 0], E[:, 1], s=1.0, c="#dcdad5", linewidths=0, rasterized=True)
        k = np.array([pos[i] for i in q[s]])
        lab = yq[np.array(q[s])]
        for c in ["N", "V", "F", "S"]:
            m = lab == "NSVF".index(c)
            ax.scatter(E[k[m], 0], E[k[m], 1], s=5 if c == "N" else 7, marker=CMARK[c], c=CCOL[c],
                       edgecolors="white", linewidths=0.25, zorder=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        n = np.bincount(lab, minlength=4)
        ax.set_title(f"({'a' if s == 'random' else 'b'}) {SNAME[s]}: S {n[1]}, V {n[2]}, F {n[3]}",
                     fontsize=7.2, color=INK)
    axs[1].legend(handles=[plt.Line2D([], [], marker=CMARK[c], color=CCOL[c], ls="none", ms=3.6, label=c)
                           for c in "NSVF"], frameon=False, loc="lower center", ncol=4,
                  bbox_to_anchor=(-0.02, -0.14), handletextpad=0.05, columnspacing=0.6)
    # (c) composition of the labelled set at 500 labels, all strategies (shares, stacked)
    ax = axs[2]
    order = ["random", "entropy", "bald", "coreset", "typiclust", "alq", "alq_lam0"]
    rows = [s for s in order if f"vae_c|{s}" in S["runs"]]
    for r, s in enumerate(rows):
        e = S["runs"][f"vae_c|{s}"]
        j = e["budgets"].index(500)
        cnt = np.array(e["counts_mean"][j]); sh = cnt / cnt.sum()
        left = 0
        for c in range(4):
            ax.barh(r, sh[c], left=left, color=CCOL["NSVF"[c]], height=0.62, edgecolor="white", linewidth=0.8)
            left += sh[c]
        ax.text(1.02, r, f"{100 * (1 - sh[0]):.0f}%", va="center", fontsize=6.2, color=INK2)
    ax.set_yticks(range(len(rows)), [SNAME[s] for s in rows])
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.yaxis.set_label_position("right")
    ax.tick_params(axis="y", length=0)
    ax.yaxis.tick_left()
    for sp in ("left",):
        ax.spines[sp].set_visible(False)
    ax.set_title("(c) Label mix at 500", color=INK)
    ax.text(1.02, len(rows) - 0.35, "non-N", fontsize=6, color=MUTED, va="bottom")
    fig.subplots_adjust(left=0.02)
    pos_c = ax.get_position()
    ax.set_position([pos_c.x0 + 0.1, pos_c.y0, pos_c.width * 0.72, pos_c.height])
    save(fig, "fig4_where_labels_go")


def main():
    D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
    S = json.load(open(os.path.join(M2, "summary.json")))
    S["n_pool"] = int((D["split"] == "pool").sum())
    R = json.load(open(os.path.join(M2, "repr_stats.json")))
    fig_representation(D, S, R)
    fig_curves(S)
    fig_queries(D, S)


if __name__ == "__main__":
    main()
