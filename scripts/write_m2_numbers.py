"""
write_m2_numbers.py -- writes paper/milestone2/numbers.tex (LaTeX macros) and the result
tables (tab_main.tex, tab_repr.tex, tab_ablation.tex) from the experiment outputs, so no
number in the report is typed by hand.

    python scripts/write_m2_numbers.py
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2 = os.path.join(ROOT, "results", "m2")
OUT = os.path.join(ROOT, "paper", "milestone2")

S = json.load(open(os.path.join(M2, "summary.json")))
R = json.load(open(os.path.join(M2, "repr_stats.json")))
PP = json.load(open(os.path.join(M2, "per_patient.json"))) if os.path.exists(os.path.join(M2, "per_patient.json")) else {}
D = np.load(os.path.join(ROOT, "data", "m2_beats.npz"))
RUNS = S["runs"]
mac = []


def put(name, value):
    mac.append(f"\\newcommand{{\\{name}}}{{{value}}}")


def n(v):
    return f"{int(round(v)):,}".replace(",", "{,}")


def f3(v):
    return f"{v:.3f}"


def f2(v):
    return f"{v:.2f}"


def pct(v, d=0):
    return f"{100 * v:.{d}f}\\%"


def ci_str(c, d=3, signed=False):
    fmt = f"{{:{'+' if signed else ''}.{d}f}}"
    return f"{fmt.format(c['mean'])} {{\\scriptsize[{fmt.format(c['lo'])}, {fmt.format(c['hi'])}]}}"


def get(feat, strat):
    return RUNS.get(f"{feat}|{strat}")


# ---------------- data sizes ----------------
split = D["split"]
put("nPool", n((split == "pool").sum()))
put("nVal", n((split == "val").sum()))
put("nTest", n((split == "test").sum()))

# ---------------- representation ----------------
vs = R["vae_short"]
put("activeUnits", vs["active_units"])
put("vaeEpochs", vs["epochs"])
put("mseVaeVal", f"{vs['mse_val']:.4f}")
put("mseVaeTest", f"{vs['mse_test']:.4f}")
put("msePcaVal", f"{R['pca_mse_val']:.4f}")
put("msePcaTest", f"{R['pca_mse_test']:.4f}")
pur = R["purity"]
put("purPatRaw", pct(pur["vae"]["same_patient"]))
put("purPatCen", pct(pur["vae_c"]["same_patient"]))
put("purClsRaw", pct(pur["vae"]["same_class"]))
put("purClsCen", pct(pur["vae_c"]["same_class"]))
put("purPatChance", pct(pur["chance"]["same_patient"]))
put("purClsChance", pct(pur["chance"]["same_class"]))
put("pidRaw", pct(R["patient_id_acc"]["vae"]))
put("pidCen", pct(R["patient_id_acc"]["vae_c"]))
put("pidChance", pct(R["patient_id_chance"]))
put("tsneNM", n(len(np.load(os.path.join(M2, "repr_embed.npz"))["idx"])))

pf = S["phi_full"]
for feat, tag in (("vae_c", "VaeC"), ("vae", "Vae"), ("pca_c", "PcaC"), ("long_c", "LongC"), ("vae_c_noRR", "NoRR")):
    put(f"full{tag}", f3(pf[feat]["mean"]))
    put(f"fullVal{tag}", f3(S["phi_full_val"][feat]["mean"]))
fd = S["full_detail"]["vae_c"]
for k in ("se_S", "se_F", "se_V", "ppv_S", "ppv_F"):
    put("full" + k.replace("_", "").replace("se", "Se").replace("ppv", "Ppv"), f2(fd[k]["mean"]))

# ---------------- main comparison ----------------
order = ["random", "entropy", "bald", "coreset", "typiclust", "alq"]
names = {"random": "Random", "entropy": "Entropy", "bald": "BALD", "coreset": "Core-set",
         "typiclust": "TypiClust", "alq": "\\textbf{ALQ (ours)}"}
best_alc = max(get("vae_c", s)["alc"]["mean"] for s in order + ["alq_lam0"] if get("vae_c", s))
names.update({"alqn": "ALQ-N", "alqd": "ALQ-D", "alq_lam0": "ALQ without density ($\\lambda\\equiv0$)"})
lines = []
for s in order + ["alq_lam0", "alqn", "alqd"]:
    if s == "alq_lam0":
        lines.append("\\midrule \\multicolumn{10}{@{}l}{\\emph{Pre-planned ablation of ALQ (Table~\\ref{tab:ablation})}} \\\\")
    if s == "alqn":
        lines.append("\\midrule \\multicolumn{10}{@{}l}{\\emph{Exploratory revisions (designed after the prototype, selected on validation; Section~\\ref{sec:res-alqn})}} \\\\")
    e = get("vae_c", s)
    if e is None:
        continue
    a = e["at"]
    d = e.get("dalc_vs_random")
    alc_s = ci_str(e["alc"])
    if abs(e["alc"]["mean"] - best_alc) < 1e-12:
        alc_s = "\\textbf{" + f3(e["alc"]["mean"]) + "}" + alc_s[len(f3(e['alc']['mean'])):]
    lines.append(" & ".join([
        names[s], alc_s, ci_str(d, signed=True) if d else "--",
        f3(a["100"]["f1"]["mean"]), f3(a["500"]["f1"]["mean"]), f3(a["1000"]["f1"]["mean"]),
        f2(a["500"]["se_S"]["mean"]), f2(a["500"]["se_F"]["mean"]),
        f"{a['500']['n_S']['mean']:.0f}\\,/\\,{a['500']['n_F']['mean']:.0f}",
        str(e["L_0.9"]) if e["L_0.9"] else "$>$1000"]) + " \\\\")
tab = r"""\begin{table}[t]
  \caption{\textbf{Label efficiency on the 22 test patients} (5 seeds; brackets: 95\% intervals).
  ALC: normalised area under macro-F1 vs.\ $\log$ labels, 20--1,000 (Eq.~\ref{eq:alc}). $\Delta$: paired
  difference from random. Se: sensitivity. S\,/\,F: rare beats among the first 500 labels.
  $L_{0.9}$: first budget at which the mean curve reaches 90\% of full supervision ($0.9\times""" + f3(pf["vae_c"]["mean"]) + r"""=""" + f3(0.9 * pf["vae_c"]["mean"]) + r"""$).}
  \label{tab:main}
  \centering\scriptsize\setlength{\tabcolsep}{3.2pt}
  \begin{tabular}{@{}lllccccccr@{}}
    \toprule
    & & & \multicolumn{3}{c}{macro-F1 at} & \multicolumn{2}{c}{Se at 500} & S\,/\,F & \\
    \cmidrule(lr){4-6}\cmidrule(lr){7-8}
    Strategy & ALC & $\Delta$ALC vs random & 100 & 500 & 1000 & S & F & at 500 & $L_{0.9}$ \\
    \midrule
""" + "\n".join("    " + l for l in lines) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
open(os.path.join(OUT, "tab_main.tex"), "w").write(tab)

for s, tag in zip(order + ["alqn", "alqd", "alq_lam0"], ("Rand", "Ent", "Bald", "Core", "Typi", "Alq", "AlqN", "AlqD", "AlqZ")):
    e = get("vae_c", s)
    if e is None:
        continue
    put(f"alc{tag}", f3(e["alc"]["mean"]))
    put(f"alcLo{tag}", f3(e["alc"]["lo"]))
    put(f"alcHi{tag}", f3(e["alc"]["hi"]))
    if e.get("dalc_vs_random"):
        d = e["dalc_vs_random"]
        put(f"dalc{tag}", f"{d['mean']:+.3f}")
        put(f"dalcLo{tag}", f"{d['lo']:+.3f}")
        put(f"dalcHi{tag}", f"{d['hi']:+.3f}")
    for b in ("20", "100", "200", "500", "1000"):
        a = e["at"][b]
        bb = {"20": "Twenty", "100": "Hundred", "200": "TwoHundred", "500": "FiveHundred", "1000": "Thousand"}[b]
        put(f"fOne{tag}{bb}", f3(a["f1"]["mean"]))
        put(f"seS{tag}{bb}", f2(a["se_S"]["mean"]))
        put(f"seF{tag}{bb}", f2(a["se_F"]["mean"]))
        put(f"seV{tag}{bb}", f2(a["se_V"]["mean"]))
        put(f"nS{tag}{bb}", f"{a['n_S']['mean']:.0f}")
        put(f"nF{tag}{bb}", f"{a['n_F']['mean']:.0f}")
        put(f"nV{tag}{bb}", f"{a['n_V']['mean']:.0f}")
        put(f"nPat{tag}{bb}", f"{a['n_patients']['mean']:.1f}")
    put(f"Lnine{tag}", str(e["L_0.9"]) if e["L_0.9"] else "more than 1{,}000")
    put(f"Lninefive{tag}", str(e["L_0.95"]) if e["L_0.95"] else "more than 1{,}000")
    fm = np.array(e["f1_mean"]); Bs = np.array(e["budgets"])
    hit = np.where(fm >= pf["vae_c"]["mean"])[0]
    put(f"matchFull{tag}", str(int(Bs[hit[0]])) if len(hit) else "never")
    put(f"maxF{tag}", f3(fm.max()))
    cnt = np.array(e["counts_mean"][list(Bs).index(500)])
    put(f"nonN{tag}", pct(1 - cnt[0] / cnt.sum()))
    for bb, word in ((40, "Forty"), (60, "Sixty"), (140, "OneForty"), (300, "ThreeHundred")):
        put(f"fOne{tag}{word}", f3(fm[list(Bs).index(bb)]))
    put(f"alcSd{tag}", f3(e["alc"]["sd"]))
    put(f"Leight{tag}", str(e["L_0.8"]) if e["L_0.8"] else "more than 1{,}000")
    ff = [x for x in e["first_F_budget"] if x is not None]
    put(f"firstF{tag}", f"{np.median(ff):.0f}" if ff else "never")
    put(f"secRun{tag}", f"{e['seconds_per_run']:.0f}")
    put(f"alcVal{tag}", f3(e["alc_val"]["mean"]))
    for ref in ("random",):
        pass

# paired difference: ALQ without density vs entropy
from scipy import stats as _st
_a, _b = get("vae_c", "alq_lam0")["alc_by_seed"], get("vae_c", "entropy")["alc_by_seed"]
_d = np.array([_a[k] - _b[k] for k in _a if k in _b])
_h = _st.t.ppf(0.975, len(_d) - 1) * _d.std(ddof=1) / np.sqrt(len(_d))
put("dalcAlqZvsEnt", f"{_d.mean():+.3f}"); put("dalcLoAlqZvsEnt", f"{_d.mean() - _h:+.3f}"); put("dalcHiAlqZvsEnt", f"{_d.mean() + _h:+.3f}")
_a2 = get("vae_c", "bald")["alc_by_seed"]
_d2 = np.array([_a[k] - _a2[k] for k in _a if k in _a2])
_h2 = _st.t.ppf(0.975, len(_d2) - 1) * _d2.std(ddof=1) / np.sqrt(len(_d2))
put("dalcAlqZvsBald", f"{_d2.mean():+.3f}"); put("dalcLoAlqZvsBald", f"{_d2.mean() - _h2:+.3f}"); put("dalcHiAlqZvsBald", f"{_d2.mean() + _h2:+.3f}")

_n = get("vae_c", "alqn")["alc_by_seed"]
_d3 = np.array([_n[k] - _b[k] for k in _n if k in _b])
_h3 = _st.t.ppf(0.975, len(_d3) - 1) * _d3.std(ddof=1) / np.sqrt(len(_d3))
put("dalcAlqNvsEnt", f"{_d3.mean():+.3f}"); put("dalcLoAlqNvsEnt", f"{_d3.mean() - _h3:+.3f}"); put("dalcHiAlqNvsEnt", f"{_d3.mean() + _h3:+.3f}")

# S3: paired differences ALQ - random in S and F sensitivity at 500 labels, from the per-run files
import glob as _glob
def _se_at(strat, key, budget=500):
    out = {}
    for f in _glob.glob(os.path.join(M2, "al", f"vae_c__{strat}__seed*.json")):
        r = json.load(open(f))
        row = [c for c in r["curve"] if c["budget"] == budget][0]
        out[r["seed"]] = row["test"][key]
    return out
for key, word in (("se_S", "S"), ("se_F", "F")):
    a_, r_ = _se_at("alq", key), _se_at("random", key)
    dd = np.array([a_[k] - r_[k] for k in a_ if k in r_])
    hh = _st.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd))
    put(f"dSe{word}AlqRand", f"{dd.mean():+.3f}"); put(f"dSe{word}AlqRandLo", f"{dd.mean() - hh:+.3f}")
    put(f"dSe{word}AlqRandHi", f"{dd.mean() + hh:+.3f}")
# pool composition
yp_ = D["y"][split == "pool"]
put("poolNormal", pct((yp_ == 0).mean(), 1))
put("poolNonNormal", pct((yp_ != 0).mean(), 1))
put("fullCIhalf", f3(pf["vae_c"]["hi"] - pf["vae_c"]["mean"]))
put("thrNine", f3(0.9 * pf["vae_c"]["mean"]))
put("thrNineFive", f3(0.95 * pf["vae_c"]["mean"]))

# winner at each budget
B = np.array(get("vae_c", "alq")["budgets"])
worder = order + ["alq_lam0"]
M = np.array([get("vae_c", s)["f1_mean"] for s in worder])
win = [worder[i] for i in M.argmax(0)]
S_win = {}
for s in worder:
    bs = B[[w == s for w in win]]
    S_win[s] = bs.tolist()
json.dump({"winner_by_budget": dict(zip(map(int, B), win))}, open(os.path.join(M2, "winners.json"), "w"), indent=1)

alq = get("vae_c", "alq")
put("secPerRoundALQ", f"{alq['seconds_per_run'] / len(alq['budgets']):.1f}")
put("minPerRunALQ", f"{alq['seconds_per_run'] / 60:.0f}")

# ---------------- large budgets (random) ----------------
if "random_large" in S:
    rl = S["random_large"]
    for b, c in rl.items():
        put("randLarge" + {"1000": "OneK", "2000": "TwoK", "5000": "FiveK", "10000": "TenK"}.get(b, "Forty"), f3(c["mean"]))
    forty = [b for b in rl if b not in ("1000", "2000", "5000", "10000")][0]
    put("fortyBudget", n(int(forty)))
    big = [(int(b), c["mean"]) for b, c in rl.items()]
    big.sort()
    l9 = [b for b, v in big if v >= 0.9 * pf["vae_c"]["mean"]]
    l95 = [b for b, v in big if v >= 0.95 * pf["vae_c"]["mean"]]
    put("randLnineLarge", n(l9[0]) if l9 else "more than 40\\%")
    put("randLninefiveLarge", n(l95[0]) if l95 else "more than 40\\%")
    put("fortyRatio", pct(rl[forty]["mean"] / pf["vae_c"]["mean"]))

# ---------------- representation table ----------------
# active-learning columns use seeds 0-2 for every row, so all rows are compared on the same seeds
from scipy import stats as _st2


def _ci_seeds(vals):
    v = np.asarray(vals, float)
    h = _st2.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "lo": float(v.mean() - h), "hi": float(v.mean() + h)}


SEEDS3 = ["0", "1", "2"]
rows = []
reps = [("vae_c", "VAE, patient-centred + RR (main)"), ("vae", "VAE, raw codes + RR"),
        ("pca_c", "PCA-16, patient-centred + RR"), ("long_c", "VAE on 1.42-s window, centred + RR"),
        ("vae_c_noRR", "VAE, patient-centred, no RR")]
for feat, label in reps:
    r, a = get(feat, "random"), get(feat, "alq")
    ar = [r["alc_by_seed"][k] for k in SEEDS3]
    aa = [a["alc_by_seed"][k] for k in SEEDS3]
    d = _ci_seeds(np.array(aa) - np.array(ar))
    rows.append(" & ".join([label, f3(pf[feat]["mean"]) + f" {{\\scriptsize$\\pm${pf[feat]['hi'] - pf[feat]['mean']:.3f}}}",
                            f3(S["phi_full_val"][feat]["mean"]), f3(np.mean(ar)), f3(np.mean(aa)),
                            ci_str(d, signed=True)]) + " \\\\")
    tag = {"vae_c": "VaeC", "vae": "Vae", "pca_c": "PcaC", "long_c": "LongC", "vae_c_noRR": "NoRR"}[feat]
    put(f"alcThreeRand{tag}", f3(np.mean(ar)))
    put(f"alcThreeAlq{tag}", f3(np.mean(aa)))
tab = r"""\begin{table}[t]
  \caption{\textbf{Which representation?} Same classifier and protocol, different inputs. Full supervision uses
  all """ + n((split == "pool").sum()) + r""" pool labels (5 seeds, $\pm$ 95\% half-width). The active-learning
  columns use seeds 0--2 for every row, and $\Delta$ is the paired difference with its 95\% interval.}
  \label{tab:repr}
  \centering\scriptsize\setlength{\tabcolsep}{3.5pt}
  \begin{tabular}{@{}lccccc@{}}
    \toprule
    & \multicolumn{2}{c}{Full supervision} & \multicolumn{3}{c}{Active learning, 20--1,000 labels} \\
    \cmidrule(lr){2-3}\cmidrule(l){4-6}
    Representation & test F1 & val F1 & ALC random & ALC ALQ & $\Delta$ALC (ALQ$-$random) \\
    \midrule
""" + "\n".join("    " + l for l in rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
open(os.path.join(OUT, "tab_repr.tex"), "w").write(tab)

# ---------------- ablation table ----------------
abl = [("alq", "ALQ (full method)"), ("alq_lam1", "density only ($\\lambda\\equiv1$)"),
       ("alq_lam0", "no density term ($\\lambda\\equiv0$)"), ("alq_lam05", "no annealing ($\\lambda\\equiv0.5$)"),
       ("alq_noclust", "no cluster coverage (top-$b$)"), ("alq_nocap", "no patient cap")]
rows = []
for s, label in abl:
    e = get("vae_c", s)
    if e is None:
        continue
    d = e.get("dalc_vs_alq")
    a = e["at"]
    rows.append(" & ".join([label, ci_str(e["alc"]), ci_str(d, signed=True) if d else "--",
                            f3(a["100"]["f1"]["mean"]), f3(a["1000"]["f1"]["mean"]),
                            f"{a['500']['n_S']['mean'] + a['500']['n_F']['mean']:.0f}",
                            f"{a['500']['n_patients']['mean']:.1f}"]) + " \\\\")
    tag = {"alq": "Full", "alq_lam1": "LamOne", "alq_lam0": "LamZero", "alq_lam05": "LamHalf",
           "alq_noclust": "NoClust", "alq_nocap": "NoCap"}[s]
    put(f"ablAlc{tag}", f3(e["alc"]["mean"]))
    if d:
        put(f"ablD{tag}", f"{d['mean']:+.3f}")
        put(f"ablDlo{tag}", f"{d['lo']:+.3f}")
        put(f"ablDhi{tag}", f"{d['hi']:+.3f}")
    put(f"ablFHundred{tag}", f3(a["100"]["f1"]["mean"]))
    put(f"ablFThousand{tag}", f3(a["1000"]["f1"]["mean"]))
    put(f"ablSF{tag}", f"{a['500']['n_S']['mean'] + a['500']['n_F']['mean']:.0f}")
tab = r"""\begin{table}[t]
  \caption{\textbf{Ablations of ALQ}: one component changed at a time (5 seeds). $\Delta$: paired difference
  from full ALQ. S+F: rare beats among the first 500 labels; patients: pool patients labelled by then (of 18).}
  \label{tab:ablation}
  \centering\scriptsize\setlength{\tabcolsep}{3.5pt}
  \begin{tabular}{@{}llcccc c@{}}
    \toprule
    Variant & ALC & $\Delta$ALC vs ALQ & F1 at 100 & F1 at 1000 & S+F at 500 & patients \\
    \midrule
""" + "\n".join("    " + l for l in rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
open(os.path.join(OUT, "tab_ablation.tex"), "w").write(tab)

# ---------------- per-patient ----------------
for key, tag in (("random|1000", "Rand"), ("coreset|1000", "Core"), ("alq|1000", "Alq"), ("bald|1000", "Bald"),
                 ("entropy|1000", "Ent"), ("alqn|1000", "AlqN"), ("typiclust|1000", "Typi"), ("alq_lam0|1000", "AlqZ")):
    if key in PP:
        p = PP[key]
        put(f"seSTwoThreeTwo{tag}", pct(p["se_S_232"]))
        put(f"seSNotTwoThreeTwo{tag}", pct(p["se_S_not232"]))
        put(f"seFTwoOneThree{tag}", pct(p["se_F_213"]))
        put(f"seFNotTwoOneThree{tag}", pct(p["se_F_not213"]))

with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    f.write("% Auto-generated by scripts/write_m2_numbers.py. Do not edit.\n")
    f.write("\n".join(mac) + "\n")
print(f"wrote {len(mac)} macros and 3 tables")
print("winner by budget:", dict(zip(B.tolist(), win)))
