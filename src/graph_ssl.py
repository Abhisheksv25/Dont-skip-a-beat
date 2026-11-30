"""
graph_ssl.py -- graph-based semi-supervised learning for heartbeat classification
(Sneha's Milestone 2 approach: Two-Graph Label Spreading, TGLS).

Stage 1  label spreading over a kNN graph of the unlabelled pool beats   (Zhou et al., 2004)
Stage 2  inductive extension to a new patient's beats through their pool neighbours
Stage 3  within-patient spreading over the new patient's own kNN graph (no labels needed)

All graphs use self-tuning Gaussian weights (Zelnik-Manor & Perona, 2004) and the symmetric
normalisation S = D^{-1/2} W D^{-1/2}.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

K_CLASSES = 4


def knn_graph(V, k=10, k_scale=7):
    """Symmetric kNN graph with self-tuning weights w_ij = exp(-||v_i - v_j||^2 / (s_i s_j)),
    s_i = distance from i to its k_scale-th neighbour. Returns a sparse CSR matrix W."""
    n = len(V)
    kk = min(k + 1, n)
    nn = NearestNeighbors(n_neighbors=kk).fit(V)
    dist, idx = nn.kneighbors(V)
    dist, idx = dist[:, 1:], idx[:, 1:]
    s = dist[:, min(k_scale, dist.shape[1]) - 1] + 1e-8
    w = np.exp(-(dist ** 2) / (s[:, None] * s[idx]))
    rows = np.repeat(np.arange(n), idx.shape[1])
    W = sp.csr_matrix((w.ravel(), (rows, idx.ravel())), shape=(n, n))
    return W.maximum(W.T).tocsr()


def normalise(W):
    d = np.asarray(W.sum(1)).ravel()
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    return sp.diags(dinv) @ W @ sp.diags(dinv)


def spread(S, Y, alpha=0.99, tol=1e-8, maxiter=2000):
    """Label spreading: F* = (1 - alpha)(I - alpha S)^{-1} Y, the unique minimiser of
        Q(F) = 1/2 tr(F^T (I - S) F) + mu/2 ||F - Y||^2,
    where tr(F^T (I - S) F) = 1/2 sum_ij W_ij || F_i / sqrt(d_i) - F_j / sqrt(d_j) ||^2,
    with alpha = 1 / (1 + mu). I - alpha S is symmetric positive definite (eigenvalues in
    [1 - alpha, 1 + alpha]), so each class column is solved by conjugate gradients
    (about 135 iterations for alpha = 0.99, against about 1,800 for the fixed-point iteration)."""
    from scipy.sparse.linalg import cg
    n = S.shape[0]
    A = sp.identity(n, format="csr") - alpha * S
    F = np.zeros_like(Y, dtype=float)
    for c in range(Y.shape[1]):
        b = (1 - alpha) * Y[:, c]
        if not b.any():
            continue
        x, info = cg(A, b, rtol=tol, maxiter=maxiter)
        F[:, c] = x
    return F


def seed_matrix(n, labelled_idx, labels, balanced=True):
    """Y_ik = 1/n_k for labelled beats of class k (class-balanced seeding), 0 elsewhere."""
    Y = np.zeros((n, K_CLASSES))
    counts = np.bincount(labels, minlength=K_CLASSES).astype(float)
    val = 1.0 / np.maximum(counts[labels], 1) if balanced else np.ones(len(labels))
    Y[labelled_idx, labels] = val
    return Y


def harmonic(W, labelled_idx, labels, balanced=True, tol=1e-6, maxiter=3000):
    """Comparator: the harmonic-function solution of Zhu, Ghahramani & Lafferty (2003).
    Labelled beats are clamped to their one-hot labels and every unlabelled beat takes the
    weighted average of its neighbours, i.e. (D - W)_UU F_U = W_UL Y_L, solved by conjugate
    gradients. With balanced=True each class column is rescaled to equal total mass (class
    mass normalisation with a uniform target prior). Returns (F, max CG info code)."""
    from scipy.sparse.linalg import cg
    n = W.shape[0]
    lab = np.zeros(n, bool)
    lab[labelled_idx] = True
    U = np.where(~lab)[0]
    d = np.asarray(W.sum(1)).ravel()
    Lap = (sp.diags(d) - W).tocsr()
    A = Lap[U][:, U]
    YL = np.zeros((len(labelled_idx), K_CLASSES))
    YL[np.arange(len(labelled_idx)), labels] = 1.0
    R = W[U][:, labelled_idx] @ YL
    F = np.zeros((n, K_CLASSES))
    F[labelled_idx] = YL
    worst = 0
    for c in range(K_CLASSES):
        if not R[:, c].any():
            continue
        x, info = cg(A, R[:, c], rtol=tol, maxiter=maxiter)
        F[U, c] = x
        worst = max(worst, info)
    if balanced:
        F = np.maximum(F, 0)
        F = F / np.maximum(F.sum(0, keepdims=True), 1e-12)
    return F, worst


def to_prob(F, eps=1e-9):
    F = np.maximum(F, 0) + eps
    return F / F.sum(1, keepdims=True)


class Extension:
    """Stage 2: F(x) = sum_j w(x, v_j) F_j / sum_j w(x, v_j) over the k nearest pool beats."""

    def __init__(self, V_pool, V_new, k=10, k_scale=7, pool_scale=None):
        nn = NearestNeighbors(n_neighbors=k).fit(V_pool)
        dist, self.idx = nn.kneighbors(V_new)
        s_new = dist[:, min(k_scale, k) - 1] + 1e-8
        if pool_scale is None:
            dp, _ = NearestNeighbors(n_neighbors=k_scale + 1).fit(V_pool).kneighbors(V_pool)
            pool_scale = dp[:, k_scale] + 1e-8
        self.w = np.exp(-(dist ** 2) / (s_new[:, None] * pool_scale[self.idx]))
        self.w /= self.w.sum(1, keepdims=True) + 1e-12

    def __call__(self, F_pool):
        return np.einsum("nk,nkc->nc", self.w, F_pool[self.idx])


class WithinPatient:
    """Stage 3: block-diagonal graph, one kNN graph per patient; smoothing
    P = (1 - beta)(I - beta S_p)^{-1} P0 on each patient's beats."""

    def __init__(self, V, patient, k=10, k_scale=7):
        blocks, order = [], []
        for p in np.unique(patient):
            ii = np.where(patient == p)[0]
            blocks.append(normalise(knn_graph(V[ii], k, k_scale)))
            order.append(ii)
        self.order = np.concatenate(order)
        self.S = sp.block_diag(blocks).tocsr()
        self.inv = np.empty_like(self.order)
        self.inv[self.order] = np.arange(len(self.order))

    def __call__(self, P0, beta=0.9):
        if beta <= 0:
            return P0
        P = spread(self.S, P0[self.order], alpha=beta)
        return to_prob(P[self.inv])
