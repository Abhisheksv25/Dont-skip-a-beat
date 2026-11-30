"""
m2_aggregate.py -- turns the per-run JSON files into one summary (results/m2/summary.json).

For every (feature set, strategy) it computes, over seeds:
  * learning curves of test macro-F1, per-class sensitivity / PPV, labelled-set composition
  * ALC  = normalised area under macro-F1 vs log(budget), 20..1000 labels      (Eq. 2)
  * dALC = ALC - ALC(random), paired by seed (same seed set, inits, dropout masks)
  * L_alpha = smallest budget whose mean macro-F1 reaches alpha * Phi_full
Means come with 95% t-intervals over seeds.

    python scripts/m2_aggregate.py
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2 = os.path.join(ROOT, "results", "m2")


def ci(a):
    a = np.asarray(a, float)
    if len(a) < 2:
        return {"mean": float(a.mean()), "lo": float("nan"), "hi": float("nan"), "n": len(a), "sd": float("nan")}
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return {"mean": float(a.mean()), "lo": float(a.mean() - h), "hi": float(a.mean() + h),
            "n": len(a), "sd": float(a.std(ddof=1))}


def alc(budgets, f1):
    lb = np.log(budgets)
    return float(np.trapezoid(f1, lb) / (lb[-1] - lb[0]))


def main():
    runs = defaultdict(dict)
    for p in glob.glob(os.path.join(M2, "al", "*.json")):
        r = json.load(open(p))
        runs[(r["features"], r["strategy"])][r["seed"]] = r
    full = json.load(open(os.path.join(M2, "full_supervision.json")))
    phi_full = {f: ci([x["test"]["macro_f1"] for x in v]) for f, v in full.items()}
    phi_full_val = {f: ci([x["val"]["macro_f1"] for x in v]) for f, v in full.items()}
    full_detail = {f: {k: ci([x["test"][k] for x in v]) for k in v[0]["test"]} for f, v in full.items()}

    S = {"phi_full": phi_full, "phi_full_val": phi_full_val, "full_detail": full_detail, "runs": {}}
    for (feat, strat), by_seed in sorted(runs.items()):
        seeds = sorted(by_seed)
        curves = [by_seed[s]["curve"] for s in seeds]
        B = np.array([c["budget"] for c in curves[0]])
        get = lambda split, key: np.array([[c[split][key] for c in cur] for cur in curves])
        F1 = get("test", "macro_f1")
        F1v = get("val", "macro_f1")
        counts = np.array([[c["counts"] for c in cur] for cur in curves])        # seeds x budgets x 4
        npat = np.array([[c["n_patients"] for c in cur] for cur in curves])
        alcs = [alc(B, f) for f in F1]
        entry = {"seeds": seeds, "budgets": B.tolist(),
                 "f1_mean": F1.mean(0).tolist(), "f1_lo": [], "f1_hi": [],
                 "f1_val_mean": F1v.mean(0).tolist(),
                 "alc": ci(alcs), "alc_by_seed": dict(zip(map(str, seeds), alcs)),
                 "alc_val": ci([alc(B, f) for f in F1v]),
                 "counts_mean": counts.mean(0).tolist(), "npat_mean": npat.mean(0).tolist(),
                 "seconds_per_run": float(np.mean([by_seed[s]["seconds"] for s in seeds]))}
        for j in range(len(B)):
            c = ci(F1[:, j]); entry["f1_lo"].append(c["lo"]); entry["f1_hi"].append(c["hi"])
        for key in ("se_N", "se_S", "se_V", "se_F", "ppv_S", "ppv_F", "ppv_V", "f1_S", "f1_F", "f1_V", "f1_N"):
            entry[f"{key}_mean"] = get("test", key).mean(0).tolist()
        at = {}
        for b in (20, 100, 200, 500, 1000):
            j = int(np.where(B == b)[0][0])
            at[str(b)] = {"f1": ci(F1[:, j]), "se_S": ci(get("test", "se_S")[:, j]),
                          "se_F": ci(get("test", "se_F")[:, j]), "se_V": ci(get("test", "se_V")[:, j]),
                          "ppv_S": ci(get("test", "ppv_S")[:, j]), "ppv_F": ci(get("test", "ppv_F")[:, j]),
                          "n_S": ci(counts[:, j, 1]), "n_F": ci(counts[:, j, 3]), "n_V": ci(counts[:, j, 2]),
                          "n_patients": ci(npat[:, j])}
        entry["at"] = at
        first_F = [int(B[np.argmax(counts[s, :, 3] > 0)]) if (counts[s, :, 3] > 0).any() else None
                   for s in range(len(seeds))]
        entry["first_F_budget"] = first_F
        pf = phi_full[feat]["mean"]
        for a in (0.8, 0.9, 0.95):
            hit = np.where(F1.mean(0) >= a * pf)[0]
            entry[f"L_{a}"] = int(B[hit[0]]) if len(hit) else None
        lam = [c.get("lambda") for c in curves[0]]
        entry["lambda"] = lam
        S["runs"][f"{feat}|{strat}"] = entry

    # paired differences against random (same feature set) and against ALQ for ablations
    for key, e in S["runs"].items():
        feat, strat = key.split("|")
        for ref in ("random", "alq"):
            rk = f"{feat}|{ref}"
            if rk in S["runs"] and strat != ref:
                common = [s for s in e["alc_by_seed"] if s in S["runs"][rk]["alc_by_seed"]]
                d = [e["alc_by_seed"][s] - S["runs"][rk]["alc_by_seed"][s] for s in common]
                e[f"dalc_vs_{ref}"] = ci(d)

    # random sampling at large budgets
    lp = os.path.join(M2, "random_large_vae_c.json")
    if os.path.exists(lp):
        L = json.load(open(lp))
        by_b = defaultdict(list)
        for r in L:
            by_b[r["budget"]].append(r["test"]["macro_f1"])
        S["random_large"] = {str(b): ci(v) for b, v in sorted(by_b.items())}
    json.dump(S, open(os.path.join(M2, "summary.json"), "w"), indent=1)

    # console table
    print(f"{'config':28s} {'ALC':>16s} {'dALC vs random':>22s} {'F1@100':>7s} {'F1@500':>7s} {'F1@1000':>8s} "
          f"{'SeS@500':>8s} {'SeF@500':>8s} {'nS@500':>7s} {'nF@500':>7s} {'L.9':>5s}")
    for key, e in S["runs"].items():
        d = e.get("dalc_vs_random")
        ds = f"{d['mean']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]" if d else ""
        a = e["at"]
        print(f"{key:28s} {e['alc']['mean']:.3f}±{(e['alc']['hi'] - e['alc']['mean']):.3f} n={e['alc']['n']} {ds:>22s} "
              f"{a['100']['f1']['mean']:7.3f} {a['500']['f1']['mean']:7.3f} {a['1000']['f1']['mean']:8.3f} "
              f"{a['500']['se_S']['mean']:8.2f} {a['500']['se_F']['mean']:8.2f} {a['500']['n_S']['mean']:7.1f} "
              f"{a['500']['n_F']['mean']:7.1f} {str(e['L_0.9']):>5s}")
    print("phi_full:", {k: round(v["mean"], 3) for k, v in phi_full.items()})
    if "random_large" in S:
        print("random large:", {k: round(v["mean"], 3) for k, v in S["random_large"].items()})


if __name__ == "__main__":
    main()
