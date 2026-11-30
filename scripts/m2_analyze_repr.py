"""
m2_analyze_repr.py -- label-free and label-based checks of the learned representation.

    python scripts/m2_analyze_repr.py

Writes results/m2/repr_stats.json and results/m2/repr_embed.npz (2-D maps for the figures).
"""
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import features as F  # noqa: E402
from nn_numpy import VAE  # noqa: E402

M2 = os.path.join(ROOT, "results", "m2")


def knn_purity(Z, patient, y, k=10):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    _, idx = nn.kneighbors(Z)
    idx = idx[:, 1:]
    return (float((patient[idx] == patient[:, None]).mean()), float((y[idx] == y[:, None]).mean()))


def main():
    D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
    pool, val, test = (D["split"] == s for s in ("pool", "val", "test"))
    S = {}
    rng = np.random.default_rng(0)

    # ---- reconstruction quality and active units ------------------------------------
    for w in ("short", "long"):
        vae = VAE.load(os.path.join(M2, f"vae_{w}.npz"))
        X = D[f"x_{w}"].astype(np.float64)
        mu = np.load(os.path.join(M2, f"latent_{w}.npz"))["mu"]
        var_mu = mu[pool].var(0)
        rec = {}
        for name, m in (("val", val), ("test", test)):
            xh = vae.reconstruct(X[m])
            rec[name] = float(((xh - X[m]) ** 2).mean())
        S[f"vae_{w}"] = {"active_units": int((var_mu > 0.01).sum()), "d": int(vae.d),
                         "var_mu_sorted": sorted(var_mu.tolist(), reverse=True),
                         "mse_val": rec["val"], "mse_test": rec["test"],
                         "epochs": len(json.load(open(os.path.join(M2, f"vae_{w}_history.json")))["history"])}
        if w == "short":
            pca = PCA(vae.d, random_state=0).fit(X[pool])
            for name, m in (("val", val), ("test", test)):
                xh = pca.inverse_transform(pca.transform(X[m]))
                S[f"pca_mse_{name}"] = float(((xh - X[m]) ** 2).mean())
            # per-class reconstruction error on test (does the VAE model rare beats well?)
            xh = vae.reconstruct(X[test])
            yt = D["y"][test]
            S["vae_short_mse_test_by_class"] = {c: float(((xh[yt == i] - X[test][yt == i]) ** 2).mean())
                                               for i, c in enumerate("NSVF")}
            xp = pca.inverse_transform(pca.transform(X[test]))
            S["pca_mse_test_by_class"] = {c: float(((xp[yt == i] - X[test][yt == i]) ** 2).mean())
                                          for i, c in enumerate("NSVF")}
            # examples for the figure: one beat of each class from test patients
            ex = {}
            for i, c in enumerate("NSVF"):
                cand = np.where(test & (D["y"] == i))[0]
                j = cand[np.argsort(((vae.reconstruct(X[cand]) - X[cand]) ** 2).mean(1))[len(cand) // 2]]
                ex[c] = j                                   # median-error example
            S["recon_examples"] = {c: int(j) for c, j in ex.items()}
            np.savez_compressed(os.path.join(M2, "recon_examples.npz"),
                                x=X[list(ex.values())], xh_vae=vae.reconstruct(X[list(ex.values())]),
                                xh_pca=pca.inverse_transform(pca.transform(X[list(ex.values())])),
                                classes=np.array(list(ex.keys())))

    # ---- what the codes encode: patient vs class -------------------------------------
    sub = []
    for i, cap in ((0, 3000), (1, 10 ** 9), (2, 1500), (3, 10 ** 9)):
        ii = np.where(pool & (D["y"] == i))[0]
        sub.append(rng.choice(ii, min(cap, len(ii)), replace=False))
    sub = np.concatenate(sub)
    ps, ys = D["patient"][sub], D["y"][sub]
    mu = np.load(os.path.join(M2, "latent_short.npz"))["mu"].astype(np.float64)
    pc = np.load(os.path.join(M2, "latent_pca.npz"))["mu"].astype(np.float64)
    reps = {"vae": mu, "vae_c": F.patient_centre(mu, D["patient"]),
            "pca": pc, "pca_c": F.patient_centre(pc, D["patient"])}
    S["purity"] = {}
    for name, Z in reps.items():
        Zs = StandardScaler().fit(Z[pool]).transform(Z)
        S["purity"][name] = dict(zip(("same_patient", "same_class"), knn_purity(Zs[sub], ps, ys)))
    _, pcnt = np.unique(ps, return_counts=True)
    _, ccnt = np.unique(ys, return_counts=True)
    S["purity"]["chance"] = {"same_patient": float(((pcnt / pcnt.sum()) ** 2).sum()),
                             "same_class": float(((ccnt / ccnt.sum()) ** 2).sum())}

    # patient identification from a single normal beat's code (5-fold CV, linear probe)
    nN = np.where(pool & (D["y"] == 0))[0]
    nN = rng.choice(nN, 12000, replace=False)
    S["patient_id_acc"] = {}
    for name in ("vae", "vae_c"):
        acc = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                              reps[name][nN], D["patient"][nN],
                              cv=StratifiedKFold(5, shuffle=True, random_state=0))
        S["patient_id_acc"][name] = float(acc.mean())
    S["patient_id_chance"] = float(np.bincount(np.unique(D["patient"][nN], return_inverse=True)[1]).max() / len(nN))

    # ---- 2-D maps for the figures (t-SNE of the classifier features) -----------------
    V = F.build("vae_c", D)
    Vu = F.build("vae", D)
    emb_c = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(V[sub])
    emb_u = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(Vu[sub])
    np.savez_compressed(os.path.join(M2, "repr_embed.npz"), idx=sub, emb_c=emb_c, emb_u=emb_u)

    json.dump(S, open(os.path.join(M2, "repr_stats.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in S.items() if k not in ("recon_examples",)}, indent=1)[:3000])


if __name__ == "__main__":
    main()
