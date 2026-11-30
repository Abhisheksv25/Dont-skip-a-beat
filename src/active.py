"""
active.py -- the pool-based active-learning loop and the acquisition strategies.

Strategies (all choose a batch of b beats from the unlabelled pool each round):

    random     uniform at random
    entropy    top-b predictive entropy H[ p_bar(y|v) ]
    bald       top-b mutual information I(y; theta | v, L)   (Houlsby et al., 2011)
    coreset    greedy k-center in feature space            (Sener & Savarese, 2018)
    typiclust  most typical beat of each of the largest uncovered k-means clusters
               (Hacohen et al., 2022)
    alq        Active Latent Querying (this project), see `select_alq`

The experiment simulates the expert: every beat's cardiologist label is known but hidden,
and revealed only when a strategy queries it.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.neighbors import NearestNeighbors

from nn_numpy import MCDropoutMLP, uncertainty

K = 4  # classes N, S, V, F


# --------------------------------------------------------------------------------------
# Pool-level quantities that do not change between rounds
# --------------------------------------------------------------------------------------

def typicality(G, k=20):
    """tau(v) = 1 / (mean distance to the k nearest neighbours)  -- a kNN density estimate."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(G)
    dist, _ = nn.kneighbors(G)
    return 1.0 / (dist[:, 1:].mean(1) + 1e-8)


def pct_rank(a):
    """Percentile rank in [0, 1] (ties broken by position); makes scores scale-free."""
    r = np.empty(len(a))
    r[np.argsort(a, kind="stable")] = np.arange(len(a))
    return r / max(len(a) - 1, 1)


def kmeans_labels(G, k, seed):
    if k <= 50:
        return KMeans(k, n_init=1, random_state=seed).fit_predict(G)
    return MiniBatchKMeans(k, n_init=1, batch_size=4096, max_iter=50, random_state=seed).fit_predict(G)


# --------------------------------------------------------------------------------------
# Acquisition strategies
# --------------------------------------------------------------------------------------

def select_cluster_coverage(G, labelled, unl, score, b, seed, patient=None, cap=None,
                            priority="mass"):
    """Shared by TypiClust and ALQ.

    1. k-means on the whole pool with k = |L| + b clusters (so at least b clusters contain
       no labelled beat: the "uncovered" clusters);
    2. order the uncovered clusters by priority: their size ("size"), or the sum of the
       acquisition score over their unlabelled members ("mass");
    3. from each cluster in that order take its highest-scoring unlabelled beat, skipping a
       candidate whose patient already has `cap` beats in this batch.
    """
    k = int(labelled.sum()) + b
    cl = kmeans_labels(G, k, seed)
    covered = np.zeros(k, bool)
    covered[np.unique(cl[labelled])] = True
    s_unl = np.where(unl, score, -np.inf)
    best = np.full(k, -1)
    best_val = np.full(k, -np.inf)
    np.maximum.at(best_val, cl, s_unl)
    is_best = (s_unl == best_val[cl]) & unl
    best[cl[is_best]] = np.where(is_best)[0]          # one argmax per cluster
    if priority == "size":
        pri = np.bincount(cl[unl], minlength=k).astype(float)
    else:
        pri = np.bincount(cl[unl], weights=score[unl], minlength=k)
    order = [c for c in np.argsort(-pri) if not covered[c] and best[c] >= 0]
    chosen, per_patient = [], {}
    for c in order:
        i = best[c]
        if cap is not None:
            p = patient[i]
            if per_patient.get(p, 0) >= cap:
                continue
            per_patient[p] = per_patient.get(p, 0) + 1
        chosen.append(i)
        if len(chosen) == b:
            break
    if len(chosen) < b:                                   # cap too tight: fill without it
        rest = [best[c] for c in order if best[c] not in set(chosen)]
        chosen += rest[: b - len(chosen)]
    return np.array(chosen[:b])


def anneal(n_labelled, n_cold):
    """lambda_t = min(1, n_cold / |L_t|): trust density while labels are scarce."""
    return min(1.0, n_cold / max(n_labelled, 1))


def select_alq(G, labelled, unl, bald, tau, b, seed, patient, n_cold=40, cap_frac=0.25,
               lam=None, use_clusters=True):
    """Active Latent Querying.

    a_t(i) = lambda_t * R_tau(i) + (1 - lambda_t) * R_BALD(i)

    with R = percentile ranks over the unlabelled pool, lambda_t = min(1, n_cold / |L_t|),
    batch chosen by cluster coverage with priority = acquisition mass, and at most
    ceil(cap_frac * b) beats per patient per batch.
    """
    lam_t = anneal(labelled.sum(), n_cold) if lam is None else lam
    a = np.zeros(len(G))
    a[unl] = lam_t * pct_rank(tau[unl]) + (1 - lam_t) * pct_rank(bald[unl])
    cap = None if cap_frac is None else int(np.ceil(cap_frac * b))
    if use_clusters:
        return select_cluster_coverage(G, labelled, unl, a, b, seed, patient, cap, "mass"), lam_t
    # ablation: plain top-b with the patient cap
    order = np.argsort(-np.where(unl, a, -np.inf))
    chosen, per = [], {}
    for i in order:
        if cap is not None and per.get(patient[i], 0) >= cap:
            continue
        per[patient[i]] = per.get(patient[i], 0) + 1
        chosen.append(i)
        if len(chosen) == b:
            break
    return np.array(chosen), lam_t


def select_alq_novelty(G, cs, labelled, unl, bald, tau, b, seed, patient, n_cold=40, cap_frac=0.25,
                       use_bald=True):
    """ALQ-N, the exploratory variant (designed after the prototype, selected on validation).

    The warm-phase term replaces BALD alone by novelty, the distance to the nearest labelled
    beat (the quantity core-set maximises), optionally averaged with BALD:

        a_t(i) = lambda_t R_tau(i) + (1 - lambda_t) [ 1/2 R_BALD(i) + 1/2 R_delta(i) ]

    Beats are taken greedily one at a time; after each pick delta is updated, which keeps the
    batch diverse without k-means. Rounds with lambda_t = 1 (cold start) are identical to ALQ.
    """
    lam = anneal(labelled.sum(), n_cold)
    cap = int(np.ceil(cap_frac * b))
    if lam >= 1.0:
        a = np.zeros(len(G))
        a[unl] = pct_rank(tau[unl])
        new = select_cluster_coverage(G, labelled, unl, a, b, seed, patient, cap, "mass")
        cs.update(new)
        return new, lam
    idx = np.where(unl)[0]
    Rt = pct_rank(tau[idx])
    Rb = pct_rank(bald[idx]) if use_bald else None
    avail = np.ones(len(idx), bool)
    chosen, per = [], {}
    for _ in range(b):
        Rd = pct_rank(cs.dmin[idx])
        u = 0.5 * Rb + 0.5 * Rd if use_bald else Rd
        a = np.where(avail, lam * Rt + (1 - lam) * u, -np.inf)
        for j in np.argsort(-a):
            if per.get(patient[idx[j]], 0) < cap:
                break
        i = idx[j]
        chosen.append(i)
        per[patient[i]] = per.get(patient[i], 0) + 1
        avail[j] = False
        cs.update(i)
    return np.array(chosen), lam


class CoresetState:
    """Greedy k-center: repeatedly take the pool point farthest from all labelled points."""

    def __init__(self, G):
        self.G, self.dmin = G, np.full(len(G), np.inf)

    def update(self, idx):
        for i in np.atleast_1d(idx):
            self.dmin = np.minimum(self.dmin, ((self.G - self.G[i]) ** 2).sum(1))

    def select(self, unl, b):
        chosen = []
        for _ in range(b):
            i = int(np.argmax(np.where(unl, self.dmin, -1)))
            chosen.append(i)
            unl = unl.copy(); unl[i] = False
            self.update(i)
        return np.array(chosen)


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    return {"macro_f1": float(f1_score(y, pred, labels=range(K), average="macro", zero_division=0)),
            "acc": float((y == pred).mean()),
            **{f"se_{c}": float(r[i]) for i, c in enumerate("NSVF")},
            **{f"ppv_{c}": float(p[i]) for i, c in enumerate("NSVF")},
            **{f"f1_{c}": float(f[i]) for i, c in enumerate("NSVF")}}


def train_classifier(V, y, seed, steps=None):
    n = len(y)
    if n <= 1500:
        clf = MCDropoutMLP(V.shape[1], seed=seed).fit(V, y, steps=steps or 400, lr=3e-3, seed=seed)
    else:   # large labelled sets: minibatches, ~30 passes over the data
        st = steps or max(400, int(30 * n / 512))
        clf = MCDropoutMLP(V.shape[1], seed=seed).fit(V, y, steps=st, lr=1e-3, batch=512, seed=seed)
    return clf


def evaluate(clf, V, y, seed, T=10):
    pbar = clf.predict_samples(V, T=T, seed=seed).mean(0)
    return metrics(y, pbar.argmax(1)), pbar


# --------------------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------------------

def budget_schedule(n0=20, b_small=20, switch=500, b_large=50, b_max=1000):
    sizes = [n0]
    while sizes[-1] < b_max:
        sizes.append(sizes[-1] + (b_small if sizes[-1] < switch else b_large))
    return sizes


def run(strategy, Gp, yp, pp, evalsets, seed, schedule=None, T=20, alq_kw=None, tau=None,
        record_queries=False):
    """One active-learning run.

    Gp, yp, pp: pool features, labels (hidden until queried), patient ids
    evalsets: {"test": (V, y), "val": (V, y)}
    Returns a list with one dict per budget.
    """
    rng = np.random.default_rng(seed)
    schedule = schedule or budget_schedule()
    n = len(yp)
    labelled = np.zeros(n, bool)
    labelled[rng.choice(n, schedule[0], replace=False)] = True       # same seed set for all strategies
    order = list(np.where(labelled)[0])
    if tau is None and (strategy == "typiclust" or strategy.startswith("alq")):
        tau = typicality(Gp)
    cs = CoresetState(Gp) if strategy in ("coreset", "alqn", "alqd") else None
    if cs is not None:
        cs.update(np.where(labelled)[0])
    curve = []
    for t, B in enumerate(schedule):
        t0 = time.time()
        L = np.where(labelled)[0]
        clf = train_classifier(Gp[L], yp[L], seed=seed * 1000 + t)
        row = {"budget": int(B), "n_labelled": int(labelled.sum()),
               "counts": np.bincount(yp[L], minlength=K).tolist(),
               "n_patients": int(len(np.unique(pp[L])))}
        for name, (V, y) in evalsets.items():
            row[name] = evaluate(clf, V, y, seed=seed)[0]
        if t + 1 < len(schedule):
            b = schedule[t + 1] - B
            unl = ~labelled
            lam = None
            if strategy == "random":
                new = rng.choice(np.where(unl)[0], b, replace=False)
            elif strategy == "coreset":
                new = cs.select(unl, b)
            elif strategy == "typiclust":
                new = select_cluster_coverage(Gp, labelled, unl, tau, b, seed * 1000 + t, priority="size")
            else:
                S = clf.predict_samples(Gp, T=T, seed=seed * 1000 + t)
                _, H, bald = uncertainty(S)
                if strategy == "entropy":
                    new = np.argsort(-np.where(unl, H, -np.inf))[:b]
                elif strategy == "bald":
                    new = np.argsort(-np.where(unl, bald, -np.inf))[:b]
                elif strategy in ("alqn", "alqd"):
                    new, lam = select_alq_novelty(Gp, cs, labelled, unl, bald, tau, b, seed * 1000 + t, pp,
                                                  use_bald=(strategy == "alqn"))
                elif strategy.startswith("alq"):
                    new, lam = select_alq(Gp, labelled, unl, bald, tau, b, seed * 1000 + t, pp, **(alq_kw or {}))
                else:
                    raise ValueError(strategy)
            assert not labelled[new].any() and len(np.unique(new)) == b
            labelled[new] = True
            order += list(new)
            row["lambda"] = lam
        row["seconds"] = time.time() - t0
        curve.append(row)
    out = {"curve": curve}
    if record_queries:
        out["query_order"] = [int(i) for i in order]
    return out
