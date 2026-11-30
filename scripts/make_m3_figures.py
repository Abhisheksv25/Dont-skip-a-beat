"""
make_m3_figures.py -- figures for the Milestone 3 team report.

    python scripts/make_m3_figures.py      # needs results/m3/{summary.json, noise_eval.json, explain.json}
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M3 = os.path.join(ROOT, "results", "m3")
FIG = os.path.join(ROOT, "figures", "m3")
BUDGETS = [20 + 20 * i for i in range(25)] + [550 + 50 * i for i in range(10)]

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e6e5e1"
CCOL = {"N": "#a8a6a0", "S": "#2a78d6", "V": "#eb6834", "F": "#1baf7a"}
C_ABH, C_SNE = "#6250d6", "#eda100"
RULES = ["random", "entropy", "alq_lam0", "entropy_cov", "graph", "hybrid"]
RULE_SHORT = {"random": "Random", "entropy": "Entropy", "alq_lam0": "BALD + cov.",
              "entropy_cov": "Entropy + cov.", "graph": "Graph ent. + cov.", "hybrid": "Hybrid ent. + cov."}
LEARNERS = ["mlp", "tgls", "hybrid_wps"]
LNAME = {"mlp": "MLP", "tgls": "TGLS", "hybrid_wps": "Hybrid + WPS"}
TEXTWIDTH = 5.5

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.6, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "savefig.dpi": 300, "pdf.fonttype": 42, "figure.facecolor": "white"})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def log_axis(ax, ticks=(20, 50, 100, 200, 500, 1000), lim=(18, 1100)):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*lim)


def configs(S):
    fr, fv = S["final"]
    out = [(("random", "mlp"), "Random + MLP (team baseline)", MUTED, (0, (1, 1.2)), 1.1),
           (("alq_lam0", "mlp"), "BALD + coverage + MLP (Abhishek, M2)", C_ABH, "-", 1.1),
           (("random", "tgls"), "Random + TGLS (Sneha, M2)", C_SNE, "-", 1.1)]
    out.append(((fr, fv), f"{RULE_SHORT[fr]} + {LNAME[fv]} (final, chosen by CV)", INK, "-", 1.8))
    return out


def fig_selection(S):
    """CV ALC (selection) next to test ALC (reported) for every rule x learner pair."""
    fig, axs = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.25), gridspec_kw={"wspace": 0.16})
    mats = []
    for key in ("cv", "test"):
        M = np.full((len(RULES), len(LEARNERS)), np.nan)
        for i, r in enumerate(RULES):
            for j, v in enumerate(LEARNERS):
                d = S[key].get(r, {}).get(v)
                if d is not None:
                    M[i, j] = d["alc"] if key == "cv" else d["alc"]["mean"]
        mats.append(M)
    fr, fv = S["final"]
    for k, (ax, M, title) in enumerate(zip(axs, mats, ["a  Cross-validation in DS1 (selects)",
                                                      "b  22 test patients (reports)"])):
        lo, hi = np.nanmin(M), np.nanmax(M)
        ax.imshow(M, cmap="Greys", vmin=lo - 0.35 * (hi - lo), vmax=hi + 0.05 * (hi - lo), aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    dark = (M[i, j] - lo) / max(hi - lo, 1e-9) > 0.55
                    ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.6,
                            color="white" if dark else INK, fontweight="bold" if (RULES[i], LEARNERS[j]) == (fr, fv) else "normal")
        i0, j0 = RULES.index(fr), LEARNERS.index(fv)
        ax.add_patch(plt.Rectangle((j0 - 0.5, i0 - 0.5), 1, 1, fill=False, ec=C_SNE, lw=1.8))
        ax.set_xticks(range(len(LEARNERS)))
        ax.set_xticklabels([LNAME[v] for v in LEARNERS])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(RULES)))
        ax.set_yticklabels([RULE_SHORT[r] for r in RULES] if k == 0 else [])
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.set_title(title, pad=18, fontsize=7.4)
    axs[0].set_ylabel("acquisition rule (who chooses the labels)")
    fig.text(0.5, -0.02, "learner (who learns from them); cell = learning-curve area (ALC), 20-1,000 labels; "
             "outlined = chosen by cross-validation", ha="center", fontsize=6.4, color=INK2)
    save(fig, "fig2_selection")


def fig_curves(S):
    T = S["test"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.35), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.35})
    phi = S["phi_full"]
    B = np.array(BUDGETS)
    for cfg, name, col, ls, lw in configs(S):
        e = T[cfg[0]][cfg[1]]
        mu = np.array(e["f1_mean"])
        if col in (INK, MUTED):
            a.fill_between(B, e["f1_lo"], e["f1_hi"], color=col, alpha=0.12, lw=0)
        a.plot(B, mu, color=col, ls=ls, lw=lw, label=name, zorder=3 if col == INK else 2)
    for frac, lab in ((0.9, "90%"), (0.95, "95%")):
        a.axhline(frac * phi, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        a.text(1050, frac * phi - 0.004, lab, fontsize=5.8, color=INK2, va="top", ha="right")
    log_axis(a)
    a.set_ylim(0.28, 0.66)
    a.set_xlabel("labelled beats")
    a.set_ylabel("macro-F1, 22 unseen patients")
    a.grid(axis="y")
    a.set_title("a  Learning curves", pad=6)
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=2, handlelength=1.8,
             columnspacing=1.0)
    # b: paired gain over the team baseline, per budget
    base = T["random"]["mlp"]
    for cfg, name, col, ls, lw in configs(S)[1:]:
        e = T[cfg[0]][cfg[1]]
        d = np.array(e["f1_mean"]) - np.array(base["f1_mean"])
        b.plot(B, d, color=col, lw=lw, ls=ls)
    b.axhline(0, color=MUTED, lw=0.7)
    log_axis(b)
    b.set_xlabel("labelled beats")
    b.set_ylabel("macro-F1 gain over random + MLP")
    b.grid(axis="y")
    b.set_title("b  Gain over the team baseline", pad=6)
    save(fig, "fig3_curves")


def fig_noise(S):
    path = os.path.join(M3, "noise_eval.json")
    if not os.path.exists(path):
        return
    R = json.load(open(path))
    fr, fv = S["final"]
    cfgs = [(("random", "mlp"), "Random + MLP", MUTED, (0, (1, 1.2)), 1.1),
            (("alq_lam0", "mlp"), "BALD + cov. + MLP", C_ABH, "-", 1.1),
            (("random", "tgls"), "Random + TGLS", C_SNE, "-", 1.1),
            ((fr, fv), "Final (chosen by CV)", INK, "-", 1.8)]
    snrs = ["clean", 24, 12, 6, 0]
    kinds = [("bw", "a  Baseline wander"), ("ma", "b  Muscle artefact"), ("em", "c  Electrode motion")]
    fig, axs = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.0), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (kind, title) in zip(axs, kinds):
        for (rule, learner), name, col, ls, lw in cfgs:
            ys, lo, hi = [], [], []
            for snr in snrs:
                cond = "clean" if snr == "clean" else f"{kind}_{snr}"
                v = [r["macro_f1"] for r in R if r["rule"] == rule and r["learner"] == learner
                     and r["budget"] == 1000 and r["cond"] == cond]
                ys.append(np.mean(v) if v else np.nan)
            ax.plot(range(len(snrs)), ys, color=col, ls=ls, lw=lw, marker="o", ms=2.8, label=name)
        ax.set_xticks(range(len(snrs)))
        ax.set_xticklabels(["clean", "24", "12", "6", "0"])
        ax.set_xlabel("SNR (dB)")
        ax.grid(axis="y")
        ax.set_title(title, pad=4)
    axs[0].set_ylabel("macro-F1 at 1,000 labels")
    axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.65, -0.3), ncol=4, handlelength=1.6)
    save(fig, "fig4_noise")


def fig_explain():
    path = os.path.join(M3, "explain.json")
    if not os.path.exists(path):
        return
    E = json.load(open(path))
    cases = E["cases"]
    t = (np.arange(256) - 90) / 360.0
    fig, axs = plt.subplots(len(cases), 4, figsize=(TEXTWIDTH, 1.1 * len(cases) + 0.35), sharex=True,
                            gridspec_kw={"wspace": 0.4, "hspace": 0.95})
    for i, c in enumerate(cases):
        ax = axs[i, 0]
        ax.plot(t, c["x"], color=INK, lw=0.9)
        ax.set_title(f"{c['case'][0].upper() + c['case'][1:]}, rec. {c['patient']}\n"
                     f"called {c['pred']}, p = {max(c['p']):.2f}", fontsize=6.0, pad=2)
        for j in range(3):
            ax = axs[i, j + 1]
            if j < len(c["exemplars"]):
                ex = c["exemplars"][j]
                ax.plot(t, c["x"], color=GRID, lw=0.9)
                ax.plot(t, ex["x"], color=CCOL[ex["class"]], lw=0.9)
                ax.set_title(f"labelled {ex['class']}, rec. {ex['patient']}\n"
                             f"{100 * ex['share']:.0f}% of the {c['pred']} score", fontsize=6.0, pad=2,
                             fontweight="normal")
        for ax in axs[i]:
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_xticks([-0.2, 0, 0.2, 0.4])
            ax.set_xticklabels(["-0.2", "0", "0.2", "0.4"], fontsize=5.8)
        axs[i, 3].text(1.06, 0.5, f"{c['n90']} labelled\nbeat{'s carry' if c['n90'] > 1 else ' carries'}\n90% of the score",
                       transform=axs[i, 3].transAxes, fontsize=5.9, color=INK2, va="center")
    fig.supxlabel("time from R peak (s); grey: the test beat, repeated behind each labelled exemplar",
                  fontsize=6.6, color=INK2, y=0.0)
    save(fig, "fig5_explain")


def main():
    S = json.load(open(os.path.join(M3, "summary.json")))
    S["final"] = tuple(S["final"])
    fig_selection(S)
    fig_curves(S)
    fig_noise(S)
    fig_explain()


if __name__ == "__main__":
    main()
