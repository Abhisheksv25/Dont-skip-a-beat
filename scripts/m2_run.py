"""
m2_run.py -- runs the Milestone 2 prototype experiments and saves every result as JSON.

    python scripts/m2_run.py full                      # full-supervision reference, all feature sets
    python scripts/m2_run.py large                     # random sampling at large budgets (2k..40%)
    python scripts/m2_run.py al --features vae_c --strategies random alq --seeds 0 1 2 3 4
    python scripts/m2_run.py al --strategies alq_lam05 ...   # ablations (names in ABLATIONS)

Results go to results/m2/al/<features>__<strategy>__seed<k>.json (one file per run, so runs
can be split across processes and resumed).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import active as A  # noqa: E402
import features as F  # noqa: E402

OUT = os.path.join(ROOT, "results", "m2")

ABLATIONS = {   # ALQ variants: one component removed or changed at a time
    "alq": {},
    "alq_nocap": {"cap_frac": None},
    "alq_lam05": {"lam": 0.5},                 # no annealing: fixed equal weight
    "alq_lam1": {"lam": 1.0},                  # density only (no BALD)
    "alq_lam0": {"lam": 0.0},                  # BALD only (no typicality), still clustered
    "alq_noclust": {"use_clusters": False},    # top-b of the fused score, no cluster coverage
}


def load(features):
    D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
    V = F.build(features, D)
    s = D["split"]
    pool, val, test = s == "pool", s == "val", s == "test"
    ev = {"val": (V[val], D["y"][val]), "test": (V[test], D["y"][test])}
    return D, V, pool, ev


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def full(args):
    res = {}
    for feat in args.features or list(F.FEATURE_SETS):
        D, V, pool, ev = load(feat)
        rows = []
        for seed in args.seeds:
            t0 = time.time()
            clf = A.train_classifier(V[pool], D["y"][pool], seed=seed)
            r = {k: A.evaluate(clf, Vx, yx, seed=seed)[0] for k, (Vx, yx) in ev.items()}
            r["seconds"] = time.time() - t0
            rows.append(r)
            print(feat, seed, f"val {r['val']['macro_f1']:.3f}  test {r['test']['macro_f1']:.3f}", flush=True)
        res[feat] = rows
    jdump(res, os.path.join(OUT, "full_supervision.json"))


def large(args):
    feat = (args.features or ["vae_c"])[0]
    D, V, pool, ev = load(feat)
    Vp, yp = V[pool], D["y"][pool]
    n = len(yp)
    res = []
    for B in [1000, 2000, 5000, 10000, int(0.4 * n)]:
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            L = rng.choice(n, B, replace=False)
            clf = A.train_classifier(Vp[L], yp[L], seed=seed)
            r = {"budget": B, "seed": seed, **{k: A.evaluate(clf, Vx, yx, seed=seed)[0] for k, (Vx, yx) in ev.items()}}
            res.append(r)
            print(B, seed, f"test {r['test']['macro_f1']:.3f}", flush=True)
    jdump(res, os.path.join(OUT, f"random_large_{feat}.json"))


def al(args):
    os.makedirs(os.path.join(OUT, "al"), exist_ok=True)
    for feat in args.features or ["vae_c"]:
        D, V, pool, ev = load(feat)
        Gp, yp, pp = V[pool], D["y"][pool], D["patient"][pool]
        tau = A.typicality(Gp)
        for strat in args.strategies:
            for seed in args.seeds:
                path = os.path.join(OUT, "al", f"{feat}__{strat}__seed{seed}.json")
                if os.path.exists(path) and not args.overwrite:
                    continue
                t0 = time.time()
                kw = ABLATIONS.get(strat) if strat in ABLATIONS else None
                base = "alq" if strat in ABLATIONS else strat
                out = A.run(base, Gp, yp, pp, ev, seed=seed, tau=tau, alq_kw=kw, record_queries=True)
                out.update({"features": feat, "strategy": strat, "seed": seed, "seconds": time.time() - t0})
                jdump(out, path)
                c = out["curve"]
                print(f"{feat} {strat} seed{seed}: {time.time() - t0:.0f}s  F1@100 "
                      f"{c[4]['test']['macro_f1']:.3f}  F1@500 {c[24]['test']['macro_f1']:.3f}  "
                      f"F1@1000 {c[-1]['test']['macro_f1']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["full", "large", "al"])
    ap.add_argument("--features", nargs="*")
    ap.add_argument("--strategies", nargs="*", default=["random", "entropy", "bald", "coreset", "typiclust", "alq"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    {"full": full, "large": large, "al": al}[args.mode](args)


if __name__ == "__main__":
    main()
