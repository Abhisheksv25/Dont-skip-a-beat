"""
test_label_spreading.py -- checks the conjugate-gradient label-spreading solver against the closed form
F* = (1 - alpha)(I - alpha S)^{-1} Y on a small random graph, that the graph is symmetric
with eigenvalues of S in [-1, 1], that the harmonic-function comparator is harmonic (every
unlabelled beat equals the weighted mean of its neighbours), and that within-patient spreading
never mixes beats of different patients.

    python tests/test_label_spreading.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import graph_ssl as G  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    V = np.vstack([rng.normal(0, 1, (60, 3)), rng.normal(4, 1, (60, 3))])
    W = G.knn_graph(V, k=8)
    S = G.normalise(W).toarray()
    sym = np.abs(W.toarray() - W.toarray().T).max()
    ev = np.linalg.eigvalsh(S)
    y = np.r_[np.zeros(60, int), np.ones(60, int)]
    lab = np.array([0, 5, 70, 90])
    Y = G.seed_matrix(120, lab, y[lab])
    for alpha in (0.5, 0.9, 0.99):
        F_it = G.spread(G.normalise(W), Y, alpha=alpha, tol=1e-12)
        F_cf = (1 - alpha) * np.linalg.solve(np.eye(120) - alpha * S, Y)
        err = np.abs(F_it - F_cf).max() / np.abs(F_cf).max()
        acc = (F_it.argmax(1)[:120] == np.r_[np.zeros(60), np.ones(60)]).mean()
        print(f"alpha={alpha}: relative error vs closed form {err:.1e}; accuracy from 4 labels {acc:.2f}")
        assert err < 1e-6
    print(f"W symmetric (max asym {sym:.1e}); eigenvalues of S in [{ev.min():.3f}, {ev.max():.3f}]")
    assert sym < 1e-12 and ev.min() >= -1 - 1e-9 and ev.max() <= 1 + 1e-9

    Fh, info = G.harmonic(W, lab, y[lab], balanced=False, tol=1e-12)
    Wd = W.toarray()
    unl = np.setdiff1d(np.arange(120), lab)
    resid = np.abs(Fh[unl] - (Wd[unl] @ Fh) / Wd[unl].sum(1, keepdims=True)).max()
    print(f"harmonic: max |F_i - weighted mean of neighbours| = {resid:.1e} (CG info {info})")
    assert resid < 1e-8 and info == 0

    patient = np.r_[np.zeros(60, int), np.ones(60, int)]
    wp = G.WithinPatient(V, patient, k=8)
    P0 = np.zeros((120, 4))
    P0[:60, 1] = 1.0          # patient 0 all class 1, patient 1 all class 2
    P0[60:, 2] = 1.0
    P = wp(P0, beta=0.9)
    leak = max(P[:60, 2].max(), P[60:, 1].max())
    print(f"within-patient spreading: largest probability leaked across patients {leak:.1e}")
    assert leak < 1e-6

    # Section 3.4 of the report: on a clique of c beats, stage 3 returns the clique mean plus
    # g = (1 - beta)(c - 1)/(c - 1 + beta) times each beat's deviation from it
    import scipy.sparse as sp
    c, beta = 10, 0.9
    Sc = G.normalise(sp.csr_matrix(np.ones((c, c)) - np.eye(c)))
    P0 = rng.dirichlet(np.ones(4), size=c)
    P = G.spread(Sc, P0, alpha=beta, tol=1e-13)
    g = (1 - beta) * (c - 1) / (c - 1 + beta)
    err = np.abs(P - (P0.mean(0) + g * (P0 - P0.mean(0)))).max()
    print(f"clique: stage 3 = mean + {g:.3f} x deviation, max error {err:.1e}")
    assert err < 1e-9
    print("PASS")


if __name__ == "__main__":
    main()
