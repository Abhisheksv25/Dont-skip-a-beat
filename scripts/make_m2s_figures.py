"""
make_m2s_figures.py -- figures for Sneha's Milestone 2 report (needs results/m2s/summary.json,
analysis.json and example_<patient>.npz).

    python scripts/make_m2s_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2S = os.path.join(ROOT, "results", "m2s")
FIG = os.path.join(ROOT, "figures", "m2s")

CL = ["N", "S", "V", "F"]
CCOL = {"N": "#a8a6a0", "S": "#2a78d6", "V": "#eb6834", "F": "#1baf7a"}   # same class colours as the team
CMARK = {"N": "o", "S": "s", "V": "^", "F": "D"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e6e5e1"
# learners: TGLS in ink, the supervised MLP as the neutral reference, others from the team's validated palette
LCOL = {"tgls": INK, "mlp": MUTED, "ls": "#6250d6", "hybrid_wps": "#eda100", "harm": "#e87ba4"}
LNAME = {"tgls": "TGLS", "mlp": "MLP (supervised)", "ls": "Pool spreading", "hybrid_wps": "Hybrid + WPS",
         "harm": "Harmonic"}
LLS = {"mlp": (0, (1, 1.2)), "harm": (0, (4, 1.5))}
LLW = {"tgls": 1.7}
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


def log_axis(ax, axis="x", ticks=(20, 50, 100, 200, 500, 1000), lim=(18, 1100)):
    getattr(ax, f"set_{axis}scale")("log")
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())
    getattr(ax, f"set_{axis}lim")(*lim)


def end_labels(ax, ends, x, min_gap):
    """Direct labels at the right end of lines, spread apart symmetrically around their mean height."""
    ends = sorted(ends, key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    shift = np.mean([e[1] for e in ends]) - np.mean(ys)
    ys = [y + shift for y in ys]
    for (name, y0, col, bold), y in zip(ends, ys):
        ax.annotate(name, (x, y0), xytext=(x * 1.12, y), fontsize=6.4, va="center", color=INK if bold else INK2,
                    fontweight="bold" if bold else "normal",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=0, shrinkB=1))


def fig_curves(S):
    m = S["main"]
    B = np.array(m["budgets"])
    phi = S["phi_full_team"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.45), gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.95})
    order = ["mlp", "ls", "hybrid_wps", "tgls"]
    ends = []
    for v in order:
        e = m[v]
        mu = np.array(e["f1_mean"])
        if v in ("tgls", "mlp"):
            a.fill_between(B, e["f1_lo"], e["f1_hi"], color=LCOL[v], alpha=0.10 if v == "tgls" else 0.12, lw=0)
        a.plot(B, mu, color=LCOL[v], lw=LLW.get(v, 1.1), ls=LLS.get(v, "-"), zorder=3 if v == "tgls" else 2)
        ends.append((LNAME[v], mu[-1], LCOL[v], v == "tgls"))
    for frac, lab in ((0.9, "90%"), (0.95, "95%")):
        a.axhline(frac * phi, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        a.text(19.5, frac * phi + 0.003, lab, fontsize=5.8, color=INK2, va="bottom")
    log_axis(a)
    a.set_xlabel("labelled beats (random)")
    a.set_ylabel("macro-F1, 22 unseen patients")
    a.set_ylim(0.28, 0.6)
    a.grid(axis="y")
    end_labels(a, ends, 1000, 0.024)
    a.set_title("a  Same labels, different learners", pad=6)

    # b: label equivalence
    LE = S["label_equivalence"]
    b.axhspan(1000, 20000, color="#f3f2ef", lw=0, zorder=0)
    b.text(23, 13500, "MLP on larger random\nsubsets (3 seeds)", fontsize=5.6, color=INK2, va="top")
    for v in ("ls", "tgls"):
        xs = [int(k) for k in LE[v] if LE[v][k] is not None]
        ys = [LE[v][str(k)]["labels_needed_by_mlp"] for k in xs]
        b.plot(xs, ys, color=LCOL[v], lw=LLW.get(v, 1.1), marker="o", ms=3.2,
               mec="white", mew=0.6, zorder=3, label=LNAME[v])
    xx = np.array([15, 1100])
    for mult, lab in ((1, "1×"), (3, "3×"), (10, "10×")):
        b.plot(xx, mult * xx, color=MUTED, lw=0.6, ls=(0, (3, 2)) if mult > 1 else "-", zorder=1)
        b.text(1180, mult * 1100, lab, fontsize=6, color=INK2, ha="left", va="center", clip_on=False)
    log_axis(b, "x")
    log_axis(b, "y", ticks=(20, 100, 1000, 10000), lim=(15, 20000))
    b.set_xlabel("labels given to the graph learner")
    b.set_ylabel("labels the MLP needs to match")
    b.grid(True, which="major")
    b.legend(frameon=False, loc="lower right", handlelength=1.6, bbox_to_anchor=(1.0, 0.02))
    b.set_title("b  Label equivalence", pad=6)
    save(fig, "fig2_curves")


def fig_example(S, A):
    p = A["example_patient_fig"]
    E = np.load(os.path.join(M2S, f"example_{p}.npz"))
    Z, y = E["Z"], E["y"]
    panels = [("True class", y), ("MLP", E["mlp"]), ("Pool spreading", E["ls"]), ("+ within-patient", E["tgls"])]
    fig, axs = plt.subplots(1, 4, figsize=(TEXTWIDTH, 1.85), sharex=True, sharey=True,
                            gridspec_kw={"wspace": 0.08})
    for k, (ax, (title, lab)) in enumerate(zip(axs, panels)):
        for c in range(4):
            mk = lab == c
            if not mk.any():
                continue
            ax.scatter(Z[mk, 0], Z[mk, 1], s=2.0 if c == 0 else 3.0, c=CCOL[CL[c]], marker="o", lw=0,
                       alpha=0.55 if c == 0 else 0.9, rasterized=True, zorder=1 if c == 0 else 2)
        if k > 0:
            wrong = lab != y
            ax.scatter(Z[wrong, 0], Z[wrong, 1], s=6, facecolors="none", edgecolors=INK, lw=0.3, alpha=0.75,
                       zorder=3, rasterized=True)
            sub = f"{int(wrong.sum())} errors"
        else:
            sub = f"rec. {p}, {len(y):,} beats"
        ax.set_title(f"{'abcd'[k]}  {title}\n", fontsize=7, pad=2)
        ax.text(0.0, 1.02, sub, transform=ax.transAxes, fontsize=6.2, color=INK2, va="bottom")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_ in ("left", "bottom"):
            ax.spines[sp_].set_visible(False)
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=4, mfc=CCOL[c], mec="none", label=c) for c in CL]
    handles.append(plt.Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", mec=INK, mew=0.6, label="error"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=5, frameon=False,
               handletextpad=0.2, columnspacing=1.2)
    save(fig, "fig3_example")


def fig_diagnostics(S, A):
    g = A["graph"]
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.25),
                            gridspec_kw={"width_ratios": [0.85, 1.2, 1.25], "wspace": 0.62})
    pct_axis = lambda ax: (ax.set_ylim(0, 1.18), ax.set_yticks([0, 0.5, 1]),  # noqa: E731
                           ax.set_yticklabels(["0", "50%", "100%"]))
    # a: centring opens the graph between patients
    a = axs[0]
    raw = [g["vae"]["pool"]["cross_patient_edge_share"], g["vae"]["pool"]["cross_patient_homophily"]]
    cen = [g["vae_c"]["pool"]["cross_patient_edge_share"], g["vae_c"]["pool"]["cross_patient_homophily"]]
    x = np.arange(2)
    w = 0.36
    a.bar(x - w / 2 - 0.01, raw, w, color="#c9c7c1", label="raw codes")
    a.bar(x + w / 2 + 0.01, cen, w, color=INK, label="centred codes")
    for xi, (r, c) in enumerate(zip(raw, cen)):
        a.text(xi - w / 2 - 0.01, r + 0.02, f"{100 * r:.0f}%", ha="center", fontsize=5.6, color=INK2)
        a.text(xi + w / 2 + 0.01, c + 0.02, f"{100 * c:.0f}%", ha="center", fontsize=5.6, color=INK2)
    a.set_xticks(x)
    a.set_xticklabels(["edges\nacross\npatients", "of those,\nsame\nclass"], fontsize=5.6)
    pct_axis(a)
    a.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=1, handlelength=0.9)
    a.set_title("a  Patient centring", pad=4)
    # b: per-class homophily across vs within patients
    b = axs[1]
    kinds = [("across patients (pool graph)", [g["vae_c"]["pool"][f"class_{c}_cross"] for c in CL], "#c9c7c1"),
             ("test beat to pool (stage 2)", [g["vae_c"]["test_to_pool"][f"class_{c}"] for c in CL], MUTED),
             ("within the patient (stage 3)", [g["vae_c"]["test_within_patient"][f"class_{c}"] for c in CL], INK)]
    x = np.arange(4)
    w = 0.26
    for j, (lab, vals, col) in enumerate(kinds):
        b.bar(x + (j - 1) * (w + 0.02), vals, w, color=col, label=lab)
    b.set_xticks(x)
    b.set_xticklabels(CL)
    b.set_xlabel("true class of the beat")
    pct_axis(b)
    b.set_ylabel("edge weight on the same class")
    b.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=1, handlelength=0.9)
    b.set_title("b  Where labels can flow", pad=4)
    # c: error structure
    c = axs[2]
    conds = [("100", "ls", "pool\nspr."), ("100", "mlp", "MLP"), ("1000", "ls", "pool\nspr."), ("1000", "mlp", "MLP")]
    x = np.arange(len(conds)) * 1.0
    w = 0.38
    ISO, ISO_D, CLU, CLU_D = "#d4cff5", "#6250d6", "#d9d7d2", INK2
    for i, (B, base, lab) in enumerate(conds):
        st = A["errors"][B]["structure"][base]
        for j, (tot, fix, light, dark) in enumerate(((st["isolated"], st["fixed_isolated"], ISO, ISO_D),
                                                     (st["clustered"], st["fixed_clustered"], CLU, CLU_D))):
            xx = x[i] + (j - 0.5) * (w + 0.03)
            c.bar(xx, tot, w, color=light)
            c.bar(xx, fix, w, color=dark)
            c.text(xx, tot + 90, f"{100 * fix / tot:.0f}%", ha="center", fontsize=5.3, color=INK2)
    c.set_xticks(x)
    c.set_xticklabels([q[2] for q in conds], fontsize=5.8)
    for xi, B in ((0.5, "100 labels"), (2.5, "1,000 labels")):
        c.text(xi, -0.28, B, transform=c.get_xaxis_transform(), ha="center", fontsize=6.0, color=INK2)
        c.plot([xi - 0.85, xi + 0.85], [-0.185, -0.185], transform=c.get_xaxis_transform(), color=MUTED, lw=0.5,
               clip_on=False)
    c.set_ylabel("errors on 49,661 test beats")
    c.set_ylim(0, 6000)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ISO, label="isolated errors"),
               plt.Rectangle((0, 0), 1, 1, color=ISO_D, label="  ...fixed by stage 3"),
               plt.Rectangle((0, 0), 1, 1, color=CLU, label="clustered errors"),
               plt.Rectangle((0, 0), 1, 1, color=CLU_D, label="  ...fixed by stage 3")]
    c.legend(handles=handles, frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2,
             handlelength=0.9, columnspacing=0.8)
    c.set_title("c  What stage 3 can fix", pad=4)
    save(fig, "fig4_diagnostics")


def fig_al(S):
    P = S["preview"]
    srcs = [("random", "Random"), ("bald", "BALD"), ("entropy", "Entropy"), ("alq_lam0", "ALQ, no density")]
    learners = ["mlp", "hybrid_wps", "tgls"]
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.62, 1.75))
    for i, (key, lab) in enumerate(srcs):
        e = S["main"] if key == "random" else P[key]
        for j, v in enumerate(learners):
            a = e[v]["alc"]
            yy = i + (j - 1) * 0.22
            ax.plot([a["lo"], a["hi"]], [yy, yy], color=LCOL[v], lw=1.0)
            ax.plot(a["mean"], yy, marker="o", ms=4.2 if v == "tgls" else 3.6, color=LCOL[v], mec="white", mew=0.6,
                    ls="none", label=LNAME[v] if i == 0 else None)
    ax.set_yticks(range(len(srcs)))
    ax.set_yticklabels([s[1] for s in srcs])
    ax.invert_yaxis()
    ax.set_xlabel("ALC (area under macro-F1 vs log labels, 20–1,000)")
    ax.grid(axis="x")
    ax.set_ylabel("labels chosen by")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(1.0, 0.25), handlelength=0.8)
    save(fig, "fig5_al_ssl")


def main():
    S = json.load(open(os.path.join(M2S, "summary.json")))
    A = json.load(open(os.path.join(M2S, "analysis.json")))
    A["example_patient_fig"] = 233
    fig_curves(S)
    fig_example(S, A)
    fig_diagnostics(S, A)
    fig_al(S)


if __name__ == "__main__":
    main()
