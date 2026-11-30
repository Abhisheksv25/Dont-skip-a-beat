"""
m3_explain.py -- explanation by example for the graph learner (prompted by the professor's
pointer to ECG-XPLAIM, Pantelidis et al., Front Cardiovasc Med 2025, which explains a CNN with
Grad-CAM heat maps).

A graph prediction is a weighted vote of labelled beats, so it can be explained exactly by the
cardiologist-labelled beats that produced it. For a test beat x with nearest pool beats N(x)
(stage 2 weights w_m) and spread scores F* = G Y (stage 1, G = (1 - alpha)(I - alpha S)^{-1},
Y_jk = 1 / n_k for labelled beats), the score of class k is

    P0_k(x)  proportional to  sum_m w_m F*_mk = sum_{j in L, y_j = k}  I_j(x),
    I_j(x) = sum_m w_m G_mj / n_{y_j},

so I_j(x) is labelled beat j's exact contribution. The columns of G for the labelled beats come
from one conjugate-gradient solve each. The same quantity also flags likely errors: a prediction
carried by one or two labelled look-alikes is more trustworthy than one spread thinly over many.

    python scripts/m3_explain.py --rule hybrid --seed 0 --budget 200
Writes results/m3/explain.json (beat waveforms and their top labelled exemplars).
"""
import argparse
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import features as F  # noqa: E402
import graph_ssl as G  # noqa: E402
import joint as J  # noqa: E402

M3 = os.path.join(ROOT, "results", "m3")
CL = ["N", "S", "V", "F"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="hybrid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=200)
    args = ap.parse_args()
    D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
    V = F.build("vae_c", D)
    s = D["split"]
    pool, test = s == "pool", s == "test"
    Vp, yp, pp, Xp = V[pool], D["y"][pool], D["patient"][pool], D["x_short"][pool]
    ev = {"test": {"V": V[test], "y": D["y"][test], "patient": D["patient"][test]}}
    yt, pt, Xt = D["y"][test], D["patient"][test], D["x_short"][test]
    g = J.GraphLearner(Vp, ev)
    q = np.array(json.load(open(os.path.join(M3, "test", f"{args.rule}__seed{args.seed}.json")))["query_order"])
    L = np.sort(q[:args.budget])
    Fp = g.spread(L, yp[L])
    P0 = g.stage2(Fp, "test")
    P = g.stage3(P0, "test")
    pred = P.argmax(1)
    conf = P.max(1)
    ext = g.ext["test"]
    # three cases: a found S beat outside record 232, a found V beat, and a missed S beat
    cases = []
    ok_S = np.where((yt == 1) & (pred == 1) & (pt != 232))[0]
    ok_V = np.where((yt == 2) & (pred == 2))[0]
    miss_S = np.where((yt == 1) & (pred == 0) & (pt != 232))[0]
    for name, pool_idx in (("found S", ok_S), ("found V", ok_V), ("missed S", miss_S)):
        if len(pool_idx):
            cases.append((name, int(pool_idx[np.argmax(conf[pool_idx])])))
    # G restricted to the labelled columns: one conjugate-gradient solve per labelled beat
    A = (sp.identity(g.n, format="csr") - g.alpha * g.S).tocsr()
    GL = np.zeros((g.n, len(L)))
    for c, j in enumerate(L):
        e = np.zeros(g.n)
        e[j] = 1.0
        GL[:, c], _ = cg(A, (1 - g.alpha) * e, rtol=1e-10, maxiter=3000)
    n_k = np.bincount(yp[L], minlength=4).astype(float)
    W = GL / np.maximum(n_k[yp[L]], 1)[None, :]                 # pool beat x labelled beat influence
    infl_all = np.einsum("nk,nkl->nl", ext.w, W[ext.idx])        # test beat x labelled beat
    same_all = yp[L][None, :] == pred[:, None]
    I_same = np.where(same_all, infl_all, 0.0)
    tot_all = I_same.sum(1)
    top1 = I_same.max(1) / np.maximum(tot_all, 1e-300)
    srt = -np.sort(-I_same, axis=1)
    n90_all = (np.cumsum(srt, 1) / np.maximum(tot_all, 1e-300)[:, None] < 0.9).sum(1) + 1
    correct = pred == yt
    from sklearn.metrics import roc_auc_score
    out = {"rule": args.rule, "seed": args.seed, "budget": args.budget, "cases": [],
           "flag_errors": {"auroc_top1_share": float(roc_auc_score(~correct, -top1)),
                           "auroc_confidence": float(roc_auc_score(~correct, -conf)),
                           "auroc_both": float(roc_auc_score(~correct, -(np.argsort(np.argsort(top1)) + np.argsort(np.argsort(conf))))),
                           "median_n90_correct": float(np.median(n90_all[correct])),
                           "median_n90_wrong": float(np.median(n90_all[~correct])),
                           "median_top1_correct": float(np.median(top1[correct])),
                           "median_top1_wrong": float(np.median(top1[~correct])),
                           "error_rate": float((~correct).mean()),
                           "by_class": {CL[k]: {"median_top1_correct": float(np.median(top1[correct & (yt == k)])) if (correct & (yt == k)).any() else None,
                                                "median_top1_wrong": float(np.median(top1[~correct & (yt == k)])) if (~correct & (yt == k)).any() else None}
                                        for k in range(4)}}}
    print("flag errors:", out["flag_errors"], flush=True)
    for name, i in cases:
        infl = infl_all[i]
        k = int(pred[i])
        same = yp[L] == k
        tot = infl[same].sum()
        order = np.argsort(-np.where(same, infl, -np.inf))[:3]
        top5 = np.sort(infl[same])[::-1][:5].sum() / max(tot, 1e-300)
        out["cases"].append({
            "case": name, "true": CL[int(yt[i])], "pred": CL[k], "patient": int(pt[i]),
            "p": P[i].round(3).tolist(), "p_stage2": P0[i].round(3).tolist(),
            "x": Xt[i].round(4).tolist(), "top5_share": float(top5), "n90": int(n90_all[i]),
            "n_labelled_same_class": int(same.sum()),
            "exemplars": [{"x": Xp[L[j]].round(4).tolist(), "class": CL[int(yp[L[j]])],
                           "patient": int(pp[L[j]]), "share": float(infl[j] / tot)} for j in order]})
        print(name, "record", int(pt[i]), "true", CL[int(yt[i])], "pred", CL[k], "p", P[i].round(2),
              "top-3 shares", [round(float(infl[j] / tot), 2) for j in order],
              "patients", [int(pp[L[j]]) for j in order], "top5", round(top5, 2), "n90", int(n90_all[i]), flush=True)
    json.dump(out, open(os.path.join(M3, "explain.json"), "w"))


if __name__ == "__main__":
    main()
