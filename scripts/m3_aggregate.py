"""
m3_aggregate.py -- Milestone 3 summaries: cross-validated model selection inside DS1, then the
test comparison on the 22 DS2 patients with seed-paired and patient-bootstrap intervals.

    python scripts/m3_aggregate.py            # -> results/m3/summary.json (and prints the tables)

Selection rule (results/m3/protocol.txt, fixed in advance): the (acquisition rule, learner) pair
with the highest mean cross-validated ALC is the team's final method.
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from m2_aggregate import alc, ci  # noqa: E402
import active as A  # noqa: E402

M3 = os.path.join(ROOT, "results", "m3")
M2 = os.path.join(ROOT, "results", "m2")
RULES = ["random", "entropy", "alq_lam0", "entropy_cov", "graph", "hybrid"]
LEARNERS = ["mlp", "tgls", "hybrid_wps"]
RULE_NAME = {"random": "Random", "entropy": "Entropy", "alq_lam0": "BALD + coverage",
             "entropy_cov": "Entropy + coverage", "graph": "Graph entropy + coverage",
             "hybrid": "Hybrid entropy + coverage (ALQ-G)"}
LEARNER_NAME = {"mlp": "MLP", "tgls": "TGLS", "hybrid_wps": "Hybrid + WPS", "ls": "Pool spreading"}
BUDGETS = A.budget_schedule()


def f1_from_conf(C):
    """C: (..., K, K) [true, pred] -> macro-F1 over the last two axes (zero_division = 0)."""
    C = np.asarray(C, float)
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    pred, true = C.sum(-2), C.sum(-1)
    pr = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rc = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f = np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(tp), where=(pr + rc) > 0)
    return f.mean(-1)


def alc_rows(F, budgets=BUDGETS):
    """F: (..., n_budgets) macro-F1 -> normalised area under the curve in log budget."""
    lb = np.log(np.asarray(budgets, float))
    return np.trapezoid(F, lb, axis=-1) / (lb[-1] - lb[0])


# ------------------------------------------------------------------ cross-validation
def load_cv():
    """conf[rule][learner] -> (seeds, budgets, K, K) pooled over the four held-out folds."""
    out = {}
    for rule in RULES:
        files = sorted(glob.glob(os.path.join(M3, "cv", f"{rule}__fold*__seed*.json")))
        runs = [json.load(open(f)) for f in files]
        if not runs:
            continue
        seeds = sorted({r["seed"] for r in runs})
        folds = sorted({r["fold"] for r in runs})
        if len(runs) != len(seeds) * len(folds) or len(folds) != 4 or len(seeds) < 2:
            print("incomplete CV", rule, len(runs))
            continue
        out[rule] = {"seeds": seeds, "folds": folds}
        learners = [k for k in runs[0]["curve"][0]["cv"] if k != "ls"] + ["ls"]
        for v in learners:
            C = np.zeros((len(seeds), len(BUDGETS), 4, 4))
            for r in runs:
                for j, row in enumerate(r["curve"]):
                    C[seeds.index(r["seed"]), j] += np.asarray(row["cv"][v]["conf"]).sum(0)
            out[rule][v] = C
    return out


def cv_summary(cv):
    S = {}
    for rule, d in cv.items():
        S[rule] = {}
        for v in [k for k in d if k not in ("seeds", "folds")]:
            F = f1_from_conf(d[v])                        # (seeds, budgets)
            a = alc_rows(F)
            S[rule][v] = {"alc_by_seed": a.tolist(), "alc": float(a.mean()),
                          "f1_mean": F.mean(0).tolist(),
                          "se_S_1000": float(np.mean([np.diag(c)[1] / max(c[1].sum(), 1) for c in d[v][:, -1]]))}
    cand = [(S[r][v]["alc"], r, v) for r in S for v in LEARNERS if v in S[r]]
    best = max(cand)
    return S, {"rule": best[1], "learner": best[2], "cv_alc": best[0],
               "ranking": sorted(cand, reverse=True)}


# ------------------------------------------------------------------ test
def load_test():
    out = {}
    for rule in RULES:
        files = sorted(glob.glob(os.path.join(M3, "test", f"{rule}__seed*.json")))
        runs = sorted([json.load(open(f)) for f in files], key=lambda r: r["seed"])
        if len(runs) < 5:
            print("incomplete test", rule, len(runs))
            if not runs:
                continue
        out[rule] = {"seeds": [r["seed"] for r in runs], "runs": runs}
    return out


def test_summary(T, phi_full):
    S = {}
    for rule, d in T.items():
        runs = d["runs"]
        S[rule] = {"seeds": d["seeds"],
                   "rare_at_500": np.mean([r["curve"][BUDGETS.index(500)]["counts"] for r in runs], 0).tolist(),
                   "patients_at_100": float(np.mean([r["curve"][BUDGETS.index(100)]["n_patients"] for r in runs]))}
        for v in runs[0]["curve"][0]["test"]:
            Ft = np.array([[row["test"][v]["macro_f1"] for row in r["curve"]] for r in runs])
            Fv = np.array([[row["val"][v]["macro_f1"] for row in r["curve"]] for r in runs])
            e = {"f1_mean": Ft.mean(0).tolist(),
                 "f1_lo": [ci(Ft[:, j])["lo"] for j in range(len(BUDGETS))],
                 "f1_hi": [ci(Ft[:, j])["hi"] for j in range(len(BUDGETS))],
                 "alc_by_seed": alc_rows(Ft).tolist(), "alc_val_by_seed": alc_rows(Fv).tolist()}
            e["alc"], e["alc_val"] = ci(e["alc_by_seed"]), ci(e["alc_val_by_seed"])
            mu = Ft.mean(0)
            for a in (0.9, 0.95):
                ok = mu >= a * phi_full
                e[f"L{a}"] = int(BUDGETS[int(np.argmax(ok))]) if ok.any() else None
                e[f"Lstay{a}"] = next((int(BUDGETS[j]) for j in range(len(BUDGETS)) if ok[j:].all()), None)
            e["at"] = {}
            for b in (20, 40, 100, 200, 500, 1000):
                j = BUDGETS.index(b)
                e["at"][str(b)] = {k: ci([r["curve"][j]["test"][v][k] for r in runs])
                                   for k in runs[0]["curve"][j]["test"][v] if k != "conf"}
            e["conf"] = np.array([[row["test"][v]["conf"] for row in r["curve"]] for r in runs])  # (s, b, p, K, K)
            S[rule][v] = e
    return S


def paired(S, a, b, key="alc_by_seed"):
    return ci(np.array(S[a[0]][a[1]][key]) - np.array(S[b[0]][b[1]][key]))


def patient_bootstrap(S, pairs, n_boot=2000, seed=0):
    """Resample the 22 test patients with replacement; ALC from summed confusions, mean over seeds."""
    rng = np.random.default_rng(seed)
    n_p = S["random"]["mlp"]["conf"].shape[2]
    W = rng.multinomial(n_p, np.ones(n_p) / n_p, size=n_boot).astype(float)     # (n_boot, n_p)
    cache = {}

    def boot_alc(cfg):
        if cfg not in cache:
            C = S[cfg[0]][cfg[1]]["conf"].astype(float)                       # (s, b, p, K, K)
            Cb = np.einsum("rp,sbpij->rsbij", W, C)
            cache[cfg] = alc_rows(f1_from_conf(Cb)).mean(1)                   # (n_boot,)
        return cache[cfg]
    out = {}
    for a, b in pairs:
        d = boot_alc(a) - boot_alc(b)
        out[f"{a[0]}:{a[1]}-{b[0]}:{b[1]}"] = {"mean": float(d.mean()), "lo": float(np.percentile(d, 2.5)),
                                                "hi": float(np.percentile(d, 97.5)),
                                                "p_le_0": float((d <= 0).mean())}
    single = {f"{c[0]}:{c[1]}": {"lo": float(np.percentile(boot_alc(c), 2.5)),
                                  "hi": float(np.percentile(boot_alc(c), 97.5))}
              for c in {x for p in pairs for x in p}}
    return out, single


def reproduction(T):
    """Rules shared with Milestone 2 must reproduce the team's saved MLP curves."""
    worst = 0.0
    for rule in ("random", "entropy", "alq_lam0"):
        if rule not in T:
            continue
        for r in T[rule]["runs"]:
            ref = json.load(open(os.path.join(M2, "al", f"vae_c__{rule}__seed{r['seed']}.json")))
            qa, qb = r["query_order"], ref["query_order"]
            assert qa == qb[:len(qa)], f"query order differs for {rule} seed {r['seed']}"
            for a, b in zip(r["curve"], ref["curve"]):
                worst = max(worst, abs(a["test"]["mlp"]["macro_f1"] - b["test"]["macro_f1"]))
    return worst


def main():
    team = json.load(open(os.path.join(M2, "summary.json")))
    phi_full = team["phi_full"]["vae_c"]["mean"]
    cv = load_cv()
    CVS, choice = cv_summary(cv)
    T = load_test()
    TS = test_summary(T, phi_full)
    final = (choice["rule"], choice["learner"])
    # the best test configuration of each member's Milestone 2 (by their own reports)
    base = {"random_mlp": ("random", "mlp"), "abhishek_best": ("alq_lam0", "mlp"),
            "abhishek_entropy": ("entropy", "mlp"), "sneha_best": ("random", "tgls")}
    pairs = [(final, b) for b in base.values() if b != final]
    pairs += [(("hybrid", "tgls"), ("random", "tgls")), (("hybrid", "hybrid_wps"), ("alq_lam0", "mlp"))]
    pairs = [p for p in pairs if p[0] != p[1]]
    seedpaired = {f"{a[0]}:{a[1]}-{b[0]}:{b[1]}": {"test": paired(TS, a, b), "val": paired(TS, a, b, "alc_val_by_seed")}
                  for a, b in pairs}
    boot, boot_single = patient_bootstrap(TS, pairs)
    repro = reproduction(T)
    # the CV ranking against the test ranking (does CV choose what test would have chosen?)
    test_rank = sorted([(TS[r][v]["alc"]["mean"], r, v) for r in TS for v in LEARNERS], reverse=True)
    cv_vals = {(r, v): CVS[r][v]["alc"] for r in CVS for v in LEARNERS if v in CVS[r]}
    tv = [(cv_vals[(r, v)], a) for a, r, v in test_rank if (r, v) in cv_vals]
    from scipy.stats import spearmanr
    rho = spearmanr([x[0] for x in tv], [x[1] for x in tv]).correlation if len(tv) > 3 else None

    for r in TS:
        for v in list(TS[r]):
            if isinstance(TS[r][v], dict) and "conf" in TS[r][v]:
                TS[r][v].pop("conf")
    S = {"phi_full": phi_full, "cv": CVS, "choice": choice, "test": TS, "base": base, "final": final,
         "paired_seed": seedpaired, "boot_patient": boot, "boot_single": boot_single,
         "repro_max_abs_diff": repro, "cv_test_spearman": rho,
         "rr_cv": json.load(open(os.path.join(M3, "rr_choice.json")))}
    json.dump(S, open(os.path.join(M3, "summary.json"), "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else (list(o) if isinstance(o, tuple) else str(o)))

    print(f"reproduction of Milestone 2 MLP curves: max |diff| = {repro:.2e}")
    print("\nCROSS-VALIDATED ALC inside DS1 (mean of 2 seeds; 22 patients pooled out of fold)")
    print(f"{'rule':38s}" + "".join(f"{LEARNER_NAME[v]:>14s}" for v in LEARNERS + ["ls"]))
    for r in RULES:
        if r in CVS:
            print(f"{RULE_NAME[r]:38s}" + "".join(f"{CVS[r][v]['alc']:14.3f}" if v in CVS[r] else f"{'':14s}"
                                                   for v in LEARNERS + ["ls"]))
    print("CV choice:", choice["rule"], choice["learner"], round(choice["cv_alc"], 3),
          "| spearman(CV, test) over pairs:", None if rho is None else round(rho, 2))
    print("\nTEST ALC (22 DS2 patients, 5 seeds)")
    print(f"{'rule':38s}" + "".join(f"{LEARNER_NAME[v]:>22s}" for v in LEARNERS))
    for r in RULES:
        if r in TS:
            print(f"{RULE_NAME[r]:38s}" + "".join(
                f"   {TS[r][v]['alc']['mean']:.3f} [{TS[r][v]['alc']['lo']:.3f},{TS[r][v]['alc']['hi']:.3f}]"
                for v in LEARNERS))
    print("\nfinal vs baselines (seed-paired | patient bootstrap):")
    for k, d in seedpaired.items():
        b = boot[k]
        print(f"  {k:40s} {d['test']['mean']:+.3f} [{d['test']['lo']:+.3f},{d['test']['hi']:+.3f}]"
              f" | {b['mean']:+.3f} [{b['lo']:+.3f},{b['hi']:+.3f}]  val {d['val']['mean']:+.3f}")
    fr, fv = final
    e = TS[fr][fv]
    print(f"\nfinal {fr}/{fv}: F1@100 {e['at']['100']['macro_f1']['mean']:.3f} F1@1000 {e['at']['1000']['macro_f1']['mean']:.3f}"
          f" L0.9 {e['L0.9']} (stays {e['Lstay0.9']}) L0.95 {e['L0.95']} (stays {e['Lstay0.95']})")


if __name__ == "__main__":
    main()
