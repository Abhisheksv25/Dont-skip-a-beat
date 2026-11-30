"""
m3_run.py -- Milestone 3 experiments (team): the joint method ALQ-G against both members'
Milestone 2 methods, with model selection by patient-grouped cross-validation inside DS1.

    python scripts/m3_run.py rr_cv                                   # choose the RR weight of the graph metric
    python scripts/m3_run.py cv   --acq hybrid --seeds 0 1           # CV runs inside DS1 (4 patient folds)
    python scripts/m3_run.py test --acq hybrid --seeds 0 1 2 3 4     # final runs on the 22 DS2 patients
    python scripts/m3_run.py replay --acq entropy                    # shared rules: replay the M2 query orders

Protocol (fixed before any Milestone 3 result):
  * every choice (acquisition rule, learner, RR weight) is made on cross-validated DS1 results;
  * the 22 DS2 test patients are scored once per configuration, and the configuration chosen by
    CV is reported as the team's final method;
  * cross-validated macro-F1 pools the out-of-fold predictions of all 22 DS1 patients.
Results: results/m3/{rr_cv.json, cv/<acq>__fold<f>__seed<s>.json, test/<acq>__seed<s>.json}.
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
import graph_ssl as G  # noqa: E402
import joint as J  # noqa: E402

OUT = os.path.join(ROOT, "results", "m3")

# Four patient folds over the 22 DS1 patients (18 pool + 4 former validation patients),
# dealt by hand so that every fold holds S-rich and V-rich records. Record 208 holds 90% of
# DS1's F beats and cannot be split.
FOLDS = [[209, 106, 101, 112, 230, 114],
         [208, 220, 115, 122, 109],
         [201, 223, 118, 108, 116],
         [207, 203, 119, 124, 205, 215]]
RR_WEIGHTS = [1.0, 2.0, 3.0]


def load():
    D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
    V = F.build("vae_c", D)
    return D, V


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def fold_split(D, f):
    ds1 = np.isin(D["split"], ["pool", "val"])
    held = ds1 & np.isin(D["patient"], FOLDS[f])
    return ds1 & ~held, held


def rr_cv(args):
    """RR weight for the graph metric, chosen on random labels (9 budgets, CV folds)."""
    D, V = load()
    budgets = [20, 40, 60, 100, 160, 200, 300, 500, 1000]
    res = {str(w): {} for w in RR_WEIGHTS}
    for f in range(len(FOLDS)):
        tr, ho = fold_split(D, f)
        Vp, yp = V[tr], D["y"][tr]
        ev = {"cv": {"V": V[ho], "y": D["y"][ho], "patient": D["patient"][ho]}}
        pats = np.unique(D["patient"][ho])
        for w in RR_WEIGHTS:
            g = J.GraphLearner(Vp, ev, w_rr=w)
            for seed in args.seeds:
                rng = np.random.default_rng(seed)
                order = rng.permutation(len(yp))
                for B in budgets:
                    L = np.sort(order[:B])
                    P = g.stage3(g.stage2(g.spread(L, yp[L]), "cv"), "cv")
                    C = J.confusion_by_patient(ev["cv"]["y"], P.argmax(1), ev["cv"]["patient"], pats)
                    res[str(w)].setdefault(f"{seed}|{B}", []).append(C.sum(0).tolist())
            print(f"fold {f} done", flush=True)
    jdump({"budgets": budgets, "seeds": args.seeds, "conf": res}, os.path.join(OUT, "rr_cv.json"))


def chosen_rr():
    p = os.path.join(OUT, "rr_choice.json")
    return json.load(open(p))["w"] if os.path.exists(p) else None


def cv(args):
    D, V = load()
    w = chosen_rr()
    os.makedirs(os.path.join(OUT, "cv"), exist_ok=True)
    for f in args.folds:
        tr, ho = fold_split(D, f)
        Vp, yp, pp = V[tr], D["y"][tr], D["patient"][tr]
        ev = {"cv": {"V": V[ho], "y": D["y"][ho], "patient": D["patient"][ho]}}
        g = J.GraphLearner(Vp, ev, w_rr=1.0)
        extra = {"rr": J.GraphLearner(Vp, ev, w_rr=w)} if w and w != 1.0 else None
        for seed in args.seeds:
            path = os.path.join(OUT, "cv", f"{args.acq}__fold{f}__seed{seed}.json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            r = J.run_joint(args.acq, Vp, yp, pp, ev, seed, g, extra_graphs=extra)
            r.update({"acq": args.acq, "fold": f, "seed": seed, "rr_w": w, "seconds": time.time() - t0})
            jdump(r, path)
            print(f"cv {args.acq} fold{f} seed{seed}: {time.time() - t0:.0f}s", flush=True)


def test(args):
    D, V = load()
    w = chosen_rr()
    s = D["split"]
    pool = s == "pool"
    Vp, yp, pp = V[pool], D["y"][pool], D["patient"][pool]
    ev = {k: {"V": V[s == k], "y": D["y"][s == k], "patient": D["patient"][s == k]} for k in ("test", "val")}
    g = J.GraphLearner(Vp, ev, w_rr=1.0)
    extra = {"rr": J.GraphLearner(Vp, ev, w_rr=w)} if w and w != 1.0 else None
    os.makedirs(os.path.join(OUT, "test"), exist_ok=True)
    for seed in args.seeds:
        path = os.path.join(OUT, "test", f"{args.acq}__seed{seed}.json")
        if os.path.exists(path):
            continue
        t0 = time.time()
        r = J.run_joint(args.acq, Vp, yp, pp, ev, seed, g, extra_graphs=extra)
        r.update({"acq": args.acq, "seed": seed, "rr_w": w, "seconds": time.time() - t0})
        jdump(r, path)
        print(f"test {args.acq} seed{seed}: {time.time() - t0:.0f}s", flush=True)


def replay(args):
    """Rules shared with Milestone 2: re-evaluate every learner on the saved Milestone 2 query
    orders (same labelled sets as run_joint would choose; checked in m3_aggregate.py)."""
    D, V = load()
    s = D["split"]
    pool = s == "pool"
    Vp, yp, pp = V[pool], D["y"][pool], D["patient"][pool]
    ev = {k: {"V": V[s == k], "y": D["y"][s == k], "patient": D["patient"][s == k]} for k in ("test", "val")}
    g = J.GraphLearner(Vp, ev, w_rr=1.0)
    os.makedirs(os.path.join(OUT, "test"), exist_ok=True)
    for seed in args.seeds:
        path = os.path.join(OUT, "test", f"{args.acq}__seed{seed}.json")
        if os.path.exists(path):
            continue
        q = json.load(open(os.path.join(ROOT, "results", "m2", "al", f"vae_c__{args.acq}__seed{seed}.json")))["query_order"]
        t0 = time.time()
        r = J.replay(q, Vp, yp, pp, ev, seed, g)
        r.update({"acq": args.acq, "seed": seed, "rr_w": 1.0, "replayed_from_m2": True, "seconds": time.time() - t0})
        jdump(r, path)
        print(f"replay {args.acq} seed{seed}: {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rr_cv", "cv", "test", "replay"])
    ap.add_argument("--acq", default="hybrid")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"rr_cv": rr_cv, "cv": cv, "test": test, "replay": replay}[args.mode](args)


if __name__ == "__main__":
    main()
