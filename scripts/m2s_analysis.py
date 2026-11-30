"""
m2s_analysis.py -- why Two-Graph Label Spreading works (and where it does not).

    python scripts/m2s_analysis.py

1. Graph diagnostics: how often an edge joins beats of the same class (homophily), overall, per
   class and across patients, for patient-centred vs raw VAE codes. Label spreading can only move
   labels along edges, so homophily of cross-patient edges is what lets labels reach new patients.
2. Per-patient and error-structure analysis at 100 and 1,000 labels (5 seeds): which test patients
   gain, and whether the errors of the stage-2 predictions are isolated (most within-patient
   neighbours predicted correctly, so within-patient smoothing can fix them) or clustered.
3. One worked example for the figure: a test patient's beats in 2-D, true class vs predictions.
Writes results/m2s/analysis.json and results/m2s/example.npz.
"""
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import active as A  # noqa: E402
import features as F  # noqa: E402
import graph_ssl as G  # noqa: E402
import m2s_run as R  # noqa: E402

OUT = os.path.join(ROOT, "results", "m2s")
CL = ["N", "S", "V", "F"]


def homophily(W, y, patient):
    W = W.tocoo()
    i, j, w = W.row, W.col, W.data
    same_y, same_p = y[i] == y[j], patient[i] == patient[j]
    res = {"overall": float(w[same_y].sum() / w.sum()),
           "cross_patient_edge_share": float(w[~same_p].sum() / w.sum()),
           "cross_patient_homophily": float(w[same_y & ~same_p].sum() / max(w[~same_p].sum(), 1e-12)),
           "chance": float(((np.bincount(y, minlength=4) / len(y)) ** 2).sum())}
    for k, c in enumerate(CL):
        m = y[i] == k
        res[f"class_{c}"] = float(w[m & same_y].sum() / max(w[m].sum(), 1e-12))
        mx = m & ~same_p
        res[f"class_{c}_cross"] = float(w[mx & same_y].sum() / max(w[mx].sum(), 1e-12))
        res[f"class_{c}_cross_share"] = float(w[mx].sum() / max(w[m].sum(), 1e-12))
    return res


def graph_diagnostics():
    D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
    pool = D["split"] == "pool"
    test = D["split"] == "test"
    out = {}
    for feat in ("vae_c", "vae"):
        V = F.build(feat, D)
        W = G.knn_graph(V[pool], k=10)
        out[feat] = {"pool": homophily(W, D["y"][pool], D["patient"][pool])}
        # within-patient graphs of the test patients (stage 3)
        Vt, yt, pt = V[test], D["y"][test], D["patient"][test]
        num, den = np.zeros(4), np.zeros(4)
        num_x, den_x = np.zeros(4), np.zeros(4)   # without record 232, where S beats are the majority
        for p in np.unique(pt):
            ii = np.where(pt == p)[0]
            Wp = G.knn_graph(Vt[ii], k=10).tocoo()
            a, b = yt[ii][Wp.row], yt[ii][Wp.col]
            for k in range(4):
                m = a == k
                num[k] += Wp.data[m & (b == k)].sum()
                den[k] += Wp.data[m].sum()
                if p != 232:
                    num_x[k] += Wp.data[m & (b == k)].sum()
                    den_x[k] += Wp.data[m].sum()
        out[feat]["test_within_patient"] = {f"class_{c}": float(num[k] / max(den[k], 1e-12)) for k, c in enumerate(CL)}
        out[feat]["test_within_patient_excl232"] = {f"class_{c}": float(num_x[k] / max(den_x[k], 1e-12))
                                                    for k, c in enumerate(CL)}
        # where do a test beat's pool neighbours (stage 2) point?
        ext = G.Extension(V[pool], Vt, k=10)
        same = (D["y"][pool][ext.idx] == yt[:, None])
        out[feat]["test_to_pool"] = {f"class_{c}": float((ext.w * same)[yt == k].sum() / max(ext.w[yt == k].sum(), 1e-12))
                                     for k, c in enumerate(CL)}
        print(feat, json.dumps(out[feat], indent=None)[:900], flush=True)
    return out


def error_structure(st, budgets=(100, 1000), seeds=(0, 1, 2, 3, 4)):
    sched = A.budget_schedule()
    d = st.sets["test"]
    yt, pt, Vt = d["y"], d["patient"], d["V"]
    # within-patient neighbours (same graph construction as stage 3)
    nbr = np.zeros((len(yt), 10), int)
    for p in np.unique(pt):
        ii = np.where(pt == p)[0]
        _, idx = NearestNeighbors(n_neighbors=11).fit(Vt[ii]).kneighbors(Vt[ii])
        nbr[ii] = ii[idx[:, 1:]]
    patients = np.unique(pt)
    res = {}
    for B in budgets:
        t = sched.index(B)
        acc = {v: [] for v in ("mlp", "ls", "tgls", "mlp_wps", "hybrid_wps")}
        struct = {"ls": [], "mlp": []}
        per_patient = {v: [] for v in acc}
        for seed in seeds:
            q = R.query_order("random", seed)
            _, preds = R.evaluate_all(st, np.sort(q[:B]), seed, t, keep_pred=True)
            for v in acc:
                pr = preds[v]
                per_patient[v].append([float((pr[pt == p] != yt[pt == p]).sum()) for p in patients])
                # per-patient macro-F1 is unstable for patients with few ectopic beats; use errors on
                # ectopic beats and false alarms on normal beats instead
            for base, smooth in (("ls", "tgls"), ("mlp", "mlp_wps")):
                b, s = preds[base], preds[smooth]
                wrong = b != yt
                frac_ok_nbrs = (b[nbr] == yt[nbr]).mean(1)
                iso = wrong & (frac_ok_nbrs > 0.5)
                clu = wrong & ~iso
                struct[base].append({
                    "errors": int(wrong.sum()), "isolated": int(iso.sum()), "clustered": int(clu.sum()),
                    "fixed_isolated": int((iso & (s == yt)).sum()), "fixed_clustered": int((clu & (s == yt)).sum()),
                    "new_errors": int((~wrong & (s != yt)).sum()),
                    "new_errors_by_true_class": np.bincount(yt[~wrong & (s != yt)], minlength=4).tolist(),
                    "fixed_by_true_class": np.bincount(yt[wrong & (s == yt)], minlength=4).tolist(),
                    "errors_by_true_class": np.bincount(yt[wrong], minlength=4).tolist()})
        res[str(B)] = {
            "per_patient_errors_mean": {v: np.mean(per_patient[v], 0).tolist() for v in per_patient},
            "patients": patients.tolist(),
            "n_beats": [int((pt == p).sum()) for p in patients],
            "n_ectopic": [int(((pt == p) & (yt > 0)).sum()) for p in patients],
            "structure": {b: {k: (np.mean([s[k] for s in struct[b]], 0).tolist() if isinstance(struct[b][0][k], list)
                                  else float(np.mean([s[k] for s in struct[b]]))) for k in struct[b][0]}
                          for b in struct}}
        s = res[str(B)]["structure"]["ls"]
        print(f"B={B} LS errors {s['errors']:.0f}: isolated {s['isolated']:.0f} (fixed {s['fixed_isolated']:.0f}), "
              f"clustered {s['clustered']:.0f} (fixed {s['fixed_clustered']:.0f}), new errors {s['new_errors']:.0f}", flush=True)
        s = res[str(B)]["structure"]["mlp"]
        print(f"B={B} MLP errors {s['errors']:.0f}: isolated {s['isolated']:.0f} (fixed {s['fixed_isolated']:.0f}), "
              f"clustered {s['clustered']:.0f} (fixed {s['fixed_clustered']:.0f}), new errors {s['new_errors']:.0f}", flush=True)
    return res


def example(st, patient=None, B=100, seed=0):
    """2-D picture of one test patient: true classes, stage-2 predictions, stage-3 predictions."""
    sched = A.budget_schedule()
    d = st.sets["test"]
    q = R.query_order("random", seed)
    _, preds = R.evaluate_all(st, np.sort(q[:B]), seed, sched.index(B), keep_pred=True)
    yt, pt = d["y"], d["patient"]
    if patient is None:  # the patient whose error count drops most from LS to TGLS
        gains = {p: int((preds["ls"][pt == p] != yt[pt == p]).sum() - (preds["tgls"][pt == p] != yt[pt == p]).sum())
                 for p in np.unique(pt)}
        patient = max(gains, key=gains.get)
    m = pt == patient
    Z = PCA(2, random_state=0).fit_transform(d["V"][m])
    np.savez(os.path.join(OUT, f"example_{patient}.npz"), Z=Z, y=yt[m], ls=preds["ls"][m], tgls=preds["tgls"][m],
             mlp=preds["mlp"][m], patient=patient, B=B, seed=seed)
    print("example patient", patient, "beats", int(m.sum()), "classes", np.bincount(yt[m], minlength=4),
          "errors ls", int((preds["ls"][m] != yt[m]).sum()), "tgls", int((preds["tgls"][m] != yt[m]).sum()),
          "mlp", int((preds["mlp"][m] != yt[m]).sum()))
    return int(patient)


def main():
    out = {"graph": graph_diagnostics()}
    st = R.Setup()
    out["errors"] = error_structure(st)
    out["example_patient"] = example(st)
    for p in (228, 233):
        example(st, patient=p)
    json.dump(out, open(os.path.join(OUT, "analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
