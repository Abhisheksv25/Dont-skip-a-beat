"""
m2s_run.py -- Sneha's Milestone 2 prototype: Two-Graph Label Spreading (TGLS) against the
supervised classifier, on the same labelled sets.

    python scripts/m2s_run.py main --seeds 0 1 2 3 4     # random labelled sets, 35 budgets
    python scripts/m2s_run.py ablate                     # alpha, beta, k, seeding, features
    python scripts/m2s_run.py preview                    # labels chosen by active learning
    python scripts/m2s_run.py full                       # all pool labels
    python scripts/m2s_run.py harmonic                   # comparator: harmonic functions (Zhu et al., 2003)
    python scripts/m2s_run.py timing                     # graph build and per-labelled-set run time

Labelled sets are the random-sampling query orders saved by the team's active-learning runs
(results/m2/al/vae_c__random__seed<k>.json), so the supervised baseline here reproduces the
team's random-sampling curve exactly, and every method sees exactly the same labels.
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

OUT = os.path.join(ROOT, "results", "m2s")
M2 = os.path.join(ROOT, "results", "m2")


class Setup:
    def __init__(self, feat="vae_c", k=10):
        D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
        V = F.build(feat, D)
        s = D["split"]
        self.pool, self.test, self.val = s == "pool", s == "test", s == "val"
        self.Vp, self.yp = V[self.pool], D["y"][self.pool]
        self.sets = {}
        t0 = time.time()
        self.S_pool = G.normalise(G.knn_graph(self.Vp, k=k))
        from sklearn.neighbors import NearestNeighbors
        dp, _ = NearestNeighbors(n_neighbors=8).fit(self.Vp).kneighbors(self.Vp)
        pool_scale = dp[:, 7] + 1e-8
        for name, m in (("test", self.test), ("val", self.val)):
            self.sets[name] = {"V": V[m], "y": D["y"][m], "patient": D["patient"][m],
                               "ext": G.Extension(self.Vp, V[m], k=k, pool_scale=pool_scale),
                               "wps": G.WithinPatient(V[m], D["patient"][m], k=k)}
        self.build_seconds = time.time() - t0


def evaluate_all(st, L, seed, t, alpha=0.99, beta=0.9, balanced=True, with_mlp=True, keep_pred=False):
    """All method variants for one labelled set. Returns {split: {variant: metrics}}."""
    out, preds = {}, {}
    Y = G.seed_matrix(len(st.yp), L, st.yp[L], balanced=balanced)
    Fp = G.spread(st.S_pool, Y, alpha=alpha)
    clf = A.train_classifier(st.Vp[L], st.yp[L], seed=seed * 1000 + t) if with_mlp else None
    for name, d in st.sets.items():
        p_ls = G.to_prob(d["ext"](Fp))
        P = {"ls": p_ls, "tgls": d["wps"](p_ls, beta)}
        if with_mlp:
            p_mlp = clf.predict_samples(d["V"], T=10, seed=seed).mean(0)
            hyb = 0.5 * (p_mlp + p_ls)
            P.update({"mlp": p_mlp, "mlp_wps": d["wps"](p_mlp, beta), "hybrid": hyb,
                      "hybrid_wps": d["wps"](hyb, beta)})
        out[name] = {v: A.metrics(d["y"], p.argmax(1)) for v, p in P.items()}
        if name == "test":
            pt, yt = d["patient"], d["y"]
            for v, p in P.items():
                pr = p.argmax(1)
                out[name][v]["se_S_232"] = float((pr[(pt == 232) & (yt == 1)] == 1).mean())
                out[name][v]["se_S_not232"] = float((pr[(pt != 232) & (yt == 1)] == 1).mean())
                out[name][v]["se_F_213"] = float((pr[(pt == 213) & (yt == 3)] == 3).mean())
            if keep_pred:
                preds = {v: p.argmax(1).astype(np.int8) for v, p in P.items()}
    return out, preds


def run_harmonic(seeds):
    """Comparator learner on the same labelled sets: harmonic functions with and without class
    mass normalisation, each extended to new patients, plus within-patient spreading."""
    st = Setup()
    W = G.knn_graph(st.Vp, k=10)
    for seed in seeds:
        path = os.path.join(OUT, f"harm__seed{seed}.json")
        if os.path.exists(path):
            continue
        q = query_order("random", seed)
        rows = []
        for B in A.budget_schedule():
            L = np.sort(q[:B])
            Fb, info_b = G.harmonic(W, L, st.yp[L], balanced=True)
            Fu, info_u = G.harmonic(W, L, st.yp[L], balanced=False)
            row = {"budget": B, "cg_info": max(info_b, info_u)}
            for name, d in st.sets.items():
                pb, pu = G.to_prob(d["ext"](Fb)), G.to_prob(d["ext"](Fu))
                P = {"harm": pb, "harm_wps": d["wps"](pb, 0.9), "harm_nocmn": pu}
                row[name] = {v: A.metrics(d["y"], p.argmax(1)) for v, p in P.items()}
            rows.append(row)
        json.dump({"seed": seed, "strategy": "random", "curve": rows}, open(path, "w"))
        r = rows[A.budget_schedule().index(100)]
        print(f"harm seed{seed}: F1@100 " + "  ".join(f"{v} {m['macro_f1']:.3f}" for v, m in r["test"].items()), flush=True)


def query_order(strategy, seed):
    return np.array(json.load(open(os.path.join(M2, "al", f"vae_c__{strategy}__seed{seed}.json")))["query_order"])


def run_curves(st, strategy, seeds, budgets, tag, **kw):
    sched = A.budget_schedule()
    for seed in seeds:
        path = os.path.join(OUT, f"{tag}__seed{seed}.json")
        if os.path.exists(path):
            continue
        q = query_order(strategy, seed)
        rows = []
        for B in budgets:
            t = sched.index(B)
            t0 = time.time()
            res, _ = evaluate_all(st, np.sort(q[:B]), seed, t, **kw)
            rows.append({"budget": B, **res, "seconds": time.time() - t0})
        json.dump({"seed": seed, "strategy": strategy, "curve": rows, "settings": kw}, open(path, "w"))
        r = rows[[x["budget"] for x in rows].index(100)] if 100 in budgets else rows[0]
        print(f"{tag} seed{seed}: F1@100 " + "  ".join(f"{v} {m['macro_f1']:.3f}" for v, m in r["test"].items()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["main", "ablate", "preview", "full", "harmonic", "timing"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    budgets = A.budget_schedule()
    if args.mode == "main":
        st = Setup()
        print(f"graphs built in {st.build_seconds:.0f} s", flush=True)
        run_curves(st, "random", args.seeds, budgets, "main")
    elif args.mode == "preview":
        st = Setup()
        for strat in ("entropy", "alq_lam0", "bald"):
            run_curves(st, strat, args.seeds, budgets, f"preview_{strat}")
    elif args.mode == "ablate":
        small = [40, 100, 200, 500, 1000]
        st = Setup()
        for a in (0.9, 0.999):
            run_curves(st, "random", args.seeds, small, f"abl_alpha{a}", alpha=a, with_mlp=False)
        for b in (0.5, 0.99):
            run_curves(st, "random", args.seeds, small, f"abl_beta{b}", beta=b, with_mlp=False)
        run_curves(st, "random", args.seeds, small, "abl_unbalanced", balanced=False, with_mlp=False)
        for k in (5, 20):
            stk = Setup(k=k)
            run_curves(stk, "random", args.seeds, small, f"abl_k{k}", with_mlp=False)
        stu = Setup(feat="vae")
        run_curves(stu, "random", args.seeds, small, "abl_rawcodes", with_mlp=False)
    elif args.mode == "harmonic":
        run_harmonic(args.seeds)
    elif args.mode == "timing":
        st = Setup()
        q, sched, ts = query_order("random", 0), A.budget_schedule(), []
        for B in (20, 100, 500, 1000):
            t0 = time.time()
            evaluate_all(st, np.sort(q[:B]), 0, sched.index(B), with_mlp=False)
            ts.append(time.time() - t0)
        res = {"graph_build_s": st.build_seconds, "graph_learner_s": float(np.mean(ts))}
        json.dump(res, open(os.path.join(OUT, "timing.json"), "w"))
        print(res)
    elif args.mode == "full":
        st = Setup()
        rows = []
        L = np.arange(len(st.yp))
        for seed in args.seeds:
            res, _ = evaluate_all(st, L, seed, 0, with_mlp=(seed < 5))
            rows.append({"seed": seed, **res})
            print("full", seed, {v: round(m["macro_f1"], 3) for v, m in res["test"].items()}, flush=True)
        json.dump(rows, open(os.path.join(OUT, "full.json"), "w"))


if __name__ == "__main__":
    main()
