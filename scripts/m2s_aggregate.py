"""
m2s_aggregate.py -- summarises Sneha's TGLS runs into results/m2s/summary.json.

    python scripts/m2s_aggregate.py

* learning curves (test and validation) for every variant, mean and 95% t-interval over 5 seeds
* ALC (normalised area under macro-F1 vs log budget, 20..1000 labels), paired dALC between variants
* L_alpha against the team's fully supervised classifier, label equivalence against the MLP curve
* ablations (5 budgets) as paired differences from the default settings
* labels chosen by active learning (entropy, ALQ-lambda0, BALD)
Also checks that the MLP baseline reproduces the team's random-sampling runs exactly.
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from m2_aggregate import alc, ci  # noqa: E402

OUT = os.path.join(ROOT, "results", "m2s")
M2 = os.path.join(ROOT, "results", "m2")
VARIANTS = ["mlp", "ls", "tgls", "mlp_wps", "hybrid", "hybrid_wps", "harm", "harm_wps", "harm_nocmn"]
CLASSES = ["N", "S", "V", "F"]
PAIRS = [("tgls", "mlp"), ("ls", "mlp"), ("tgls", "ls"), ("mlp_wps", "mlp"), ("hybrid", "mlp"),
         ("hybrid_wps", "mlp"), ("hybrid_wps", "tgls"), ("hybrid_wps", "hybrid"), ("hybrid", "ls")]


def load(tag):
    runs = {}
    for f in sorted(glob.glob(os.path.join(OUT, f"{tag}__seed*.json"))):
        r = json.load(open(f))
        runs[r["seed"]] = r
    return runs


def curves(runs, split, key="macro_f1"):
    seeds = sorted(runs)
    B = [row["budget"] for row in runs[seeds[0]]["curve"]]
    vs = [v for v in VARIANTS if v in runs[seeds[0]]["curve"][0][split]]
    return seeds, np.array(B), {v: np.array([[row[split][v][key] for row in runs[s]["curve"]] for s in seeds])
                                for v in vs}


def l_alpha(B, mean_curve, target):
    hit = np.where(mean_curve >= target)[0]
    return int(B[hit[0]]) if len(hit) else None


def summarise(runs, phi_full):
    out = {}
    seeds, B, Ft = curves(runs, "test")
    _, _, Fv = curves(runs, "val")
    out["budgets"], out["seeds"] = B.tolist(), seeds
    for v, M in Ft.items():
        e = {"f1_mean": M.mean(0).tolist(),
             "f1_lo": [ci(M[:, j])["lo"] for j in range(len(B))],
             "f1_hi": [ci(M[:, j])["hi"] for j in range(len(B))],
             "f1_val_mean": Fv[v].mean(0).tolist()}
        a, av = [alc(B, f) for f in M], [alc(B, f) for f in Fv[v]]
        e["alc"], e["alc_val"], e["alc_by_seed"], e["alc_val_by_seed"] = ci(a), ci(av), a, av
        for alpha in (0.8, 0.9, 0.95):
            e[f"L{alpha}"] = l_alpha(B, M.mean(0), alpha * phi_full)
        e["at"] = {}
        for b in (20, 40, 100, 200, 500, 1000):
            if b not in B:
                continue
            j = int(np.where(B == b)[0][0])
            row = {"f1": ci(M[:, j]), "f1_val": ci(Fv[v][:, j])}
            for key in [f"{m}_{c}" for m in ("se", "ppv", "f1") for c in CLASSES] + ["se_S_232", "se_S_not232", "se_F_213"]:
                vals = [runs[s]["curve"][j]["test"][v].get(key, np.nan) for s in seeds]
                row[key] = ci(vals)
            e["at"][str(b)] = row
        out[v] = e
    out["pairs"] = {}
    for a_, b_ in PAIRS:
        if a_ in Ft and b_ in Ft:
            d = np.array(out[a_]["alc_by_seed"]) - np.array(out[b_]["alc_by_seed"])
            dv = np.array(out[a_]["alc_val_by_seed"]) - np.array(out[b_]["alc_val_by_seed"])
            dcurve = Ft[a_] - Ft[b_]
            out["pairs"][f"{a_}-{b_}"] = {"dalc": ci(d), "dalc_val": ci(dv),
                                          "budgets_won": int((dcurve.mean(0) > 0).sum()),
                                          "n_budgets": len(B)}
    return out


def label_equivalence(main, random_large):
    """For each budget B, the number of labels the supervised MLP needs to reach TGLS@B (mean curves),
    interpolating linearly in log budget; beyond 1,000 labels, the team's large random-label runs."""
    B = np.array(main["budgets"], float)
    pts_B = list(B) + [int(k) for k in sorted(random_large, key=int) if int(k) > 1000]
    pts_F = list(main["mlp"]["f1_mean"]) + [random_large[k]["mean"] for k in sorted(random_large, key=int) if int(k) > 1000]
    # running maximum so the curve is monotone before inverting it
    pts_F = np.maximum.accumulate(np.array(pts_F))
    lb = np.log(np.array(pts_B, float))
    res = {}
    for v in ("tgls", "ls", "hybrid_wps"):
        res[v] = {}
        for b in (20, 40, 60, 100, 200, 500, 1000):
            target = main[v]["f1_mean"][int(np.where(B == b)[0][0])]
            hit = np.where(pts_F >= target)[0]
            if not len(hit):
                res[v][str(b)] = None
                continue
            j = hit[0]
            if j == 0:
                need = pts_B[0]
            else:
                f0, f1 = pts_F[j - 1], pts_F[j]
                t = (target - f0) / max(f1 - f0, 1e-12)
                need = float(np.exp(lb[j - 1] + t * (lb[j] - lb[j - 1])))
            res[v][str(b)] = {"labels_needed_by_mlp": need, "ratio": need / b}
    return res


def ablations(main_runs):
    small = [40, 100, 200, 500, 1000]
    seeds = sorted(main_runs)

    def at_small(runs, v, split="test"):
        M = []
        for s in seeds:
            rows = {row["budget"]: row for row in runs[s]["curve"]}
            M.append([rows[b][split][v]["macro_f1"] for b in small])
        return np.array(M)

    base = {v: at_small(main_runs, v) for v in ("ls", "tgls")}
    res = {"budgets": small, "default": {v: {"mean_f1": ci(base[v].mean(1)),
                                             "f1_100": ci(base[v][:, 1]), "f1_1000": ci(base[v][:, 4])}
                                         for v in base}}
    for f in sorted(glob.glob(os.path.join(OUT, "abl_*__seed0.json"))):
        tag = os.path.basename(f).split("__")[0]
        runs = load(tag)
        if sorted(runs) != seeds:
            continue
        res[tag] = {}
        for v in ("ls", "tgls"):
            M = at_small(runs, v)
            res[tag][v] = {"mean_f1": ci(M.mean(1)), "d_mean_f1": ci(M.mean(1) - base[v].mean(1)),
                           "f1_100": ci(M[:, 1]), "f1_1000": ci(M[:, 4])}
    return res


def main():
    team = json.load(open(os.path.join(M2, "summary.json")))
    phi_full = team["phi_full"]["vae_c"]["mean"]
    S = {"phi_full_team": phi_full}

    main_runs = load("main")
    # the supervised baseline must reproduce the team's random-sampling runs exactly
    worst = 0.0
    for s, r in main_runs.items():
        ref = json.load(open(os.path.join(M2, "al", f"vae_c__random__seed{s}.json")))["curve"]
        for a, b in zip(r["curve"], ref):
            worst = max(worst, abs(a["test"]["mlp"]["macro_f1"] - b["test"]["macro_f1"]))
    S["mlp_reproduces_team_random_max_abs_diff"] = worst
    print(f"MLP vs team random runs: max |diff| = {worst:.2e}")

    S["main"] = summarise(main_runs, phi_full)
    S["label_equivalence"] = label_equivalence(S["main"], team["random_large"])
    harm = load("harm")
    if len(harm) == 5:
        H = summarise(harm, phi_full)
        for a_, b_ in (("harm", "mlp"), ("harm", "ls"), ("tgls", "harm"), ("harm_wps", "harm"), ("harm", "harm_nocmn"),
                       ("ls", "harm"), ("tgls", "harm_wps")):
            A_ = H[a_] if a_ in H else S["main"][a_]
            B_ = H[b_] if b_ in H else S["main"][b_]
            d = np.array(A_["alc_by_seed"]) - np.array(B_["alc_by_seed"])
            dv = np.array(A_["alc_val_by_seed"]) - np.array(B_["alc_val_by_seed"])
            H["pairs"][f"{a_}-{b_}"] = {"dalc": ci(d), "dalc_val": ci(dv)}
        S["harmonic"] = H
    S["ablations"] = ablations(main_runs)
    S["preview"] = {}
    for strat in ("entropy", "alq_lam0", "bald"):
        runs = load(f"preview_{strat}")
        if len(runs) == 5:
            S["preview"][strat] = summarise(runs, phi_full)
            S["preview"][strat]["team_alc"] = team["runs"][f"vae_c|{strat}"]["alc"]["mean"]
    full = json.load(open(os.path.join(OUT, "full.json")))
    FV = [v for v in VARIANTS if v in full[0]["test"]]
    S["full"] = {v: {"test": ci([r["test"][v]["macro_f1"] for r in full if v in r["test"]]),
                     "val": ci([r["val"][v]["macro_f1"] for r in full if v in r["val"]])}
                 for v in FV}
    for v in FV:
        S["full"][v]["detail"] = {k: float(np.mean([r["test"][v][k] for r in full]))
                                  for k in full[0]["test"][v]}
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    m = S["main"]
    print(f"\nPhi_full (team MLP, all pool labels) = {phi_full:.3f}")
    print(f"{'variant':12s} {'ALC test':>16s} {'ALC val':>16s} {'F1@20':>6s} {'F1@100':>6s} {'F1@1000':>7s} {'L0.9':>5s} {'L0.95':>5s}")
    for v in VARIANTS[:6]:
        e = m[v]
        print(f"{v:12s} {e['alc']['mean']:.3f} [{e['alc']['lo']:.3f},{e['alc']['hi']:.3f}] "
              f"{e['alc_val']['mean']:.3f} [{e['alc_val']['lo']:.3f},{e['alc_val']['hi']:.3f}] "
              f"{e['at']['20']['f1']['mean']:.3f} {e['at']['100']['f1']['mean']:.3f} {e['at']['1000']['f1']['mean']:.3f} "
              f"{e['L0.9']!s:>5s} {e['L0.95']!s:>5s}")
    print("\npaired dALC (test | val)")
    for k, p in m["pairs"].items():
        d, dv = p["dalc"], p["dalc_val"]
        print(f"  {k:20s} {d['mean']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}] | {dv['mean']:+.3f} [{dv['lo']:+.3f},{dv['hi']:+.3f}]  wins {p['budgets_won']}/{p['n_budgets']}")
    if "harmonic" in S:
        H = S["harmonic"]
        for v in ("harm", "harm_wps", "harm_nocmn"):
            e = H[v]
            print(f"{v:12s} {e['alc']['mean']:.3f} [{e['alc']['lo']:.3f},{e['alc']['hi']:.3f}] "
                  f"{e['alc_val']['mean']:.3f} [{e['alc_val']['lo']:.3f},{e['alc_val']['hi']:.3f}] "
                  f"{e['at']['20']['f1']['mean']:.3f} {e['at']['100']['f1']['mean']:.3f} {e['at']['1000']['f1']['mean']:.3f} "
                  f"{e['L0.9']!s:>5s} {e['L0.95']!s:>5s}")
        for k, p in H["pairs"].items():
            d, dv = p["dalc"], p["dalc_val"]
            print(f"  {k:20s} {d['mean']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}] | {dv['mean']:+.3f} [{dv['lo']:+.3f},{dv['hi']:+.3f}]")
    print("\nlabel equivalence (MLP labels needed to match):")
    for v, d in S["label_equivalence"].items():
        print("  ", v, {b: (None if x is None else round(x["labels_needed_by_mlp"])) for b, x in d.items()})
    print("\nper-class at 100 and 1000 labels (test)")
    for b in ("100", "1000"):
        for v in ("mlp", "ls", "tgls", "hybrid_wps"):
            a = m[v]["at"][b]
            print(f"  {b:>4s} {v:11s} " + " ".join(f"F1_{c} {a['f1_' + c]['mean']:.2f}" for c in CLASSES)
                  + " | " + " ".join(f"Se_{c} {a['se_' + c]['mean']:.2f}" for c in CLASSES)
                  + f" | Se_S(232) {a['se_S_232']['mean']:.2f} Se_S(others) {a['se_S_not232']['mean']:.2f} Se_F(213) {a['se_F_213']['mean']:.2f}")
    print("\nablations (mean F1 over budgets 40,100,200,500,1000; paired diff vs default)")
    A_ = S["ablations"]
    for v in ("ls", "tgls"):
        print(f"  default {v}: {A_['default'][v]['mean_f1']['mean']:.3f}")
    for tag, e in A_.items():
        if tag.startswith("abl_"):
            print(f"  {tag:16s} " + "  ".join(f"{v} {e[v]['mean_f1']['mean']:.3f} ({e[v]['d_mean_f1']['mean']:+.3f} [{e[v]['d_mean_f1']['lo']:+.3f},{e[v]['d_mean_f1']['hi']:+.3f}])" for v in ("ls", "tgls")))
    print("\nactive-learning labels:")
    for strat, e in S["preview"].items():
        print(f"  {strat:9s} team ALC {e['team_alc']:.3f}  " + "  ".join(f"{v} {e[v]['alc']['mean']:.3f}" for v in VARIANTS[:6])
              + f"  dALC tgls-mlp {e['pairs']['tgls-mlp']['dalc']['mean']:+.3f} [{e['pairs']['tgls-mlp']['dalc']['lo']:+.3f},{e['pairs']['tgls-mlp']['dalc']['hi']:+.3f}]"
              + f"  hybrid_wps-mlp {e['pairs']['hybrid_wps-mlp']['dalc']['mean']:+.3f} [{e['pairs']['hybrid_wps-mlp']['dalc']['lo']:+.3f},{e['pairs']['hybrid_wps-mlp']['dalc']['hi']:+.3f}]")
    print("\nall pool labels:", {v: round(S["full"][v]["test"]["mean"], 3) for v in S["full"]},
          "val:", {v: round(S["full"][v]["val"]["mean"], 3) for v in S["full"]})


if __name__ == "__main__":
    main()
