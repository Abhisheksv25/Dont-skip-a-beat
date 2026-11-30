"""
joint.py -- Milestone 3 joint method: Active Latent Querying with Graph label spreading (ALQ-G).

The team's two Milestone 2 approaches answer different halves of one question:

    Abhishek (ALQ)   which beats should the cardiologist label?    (acquisition)
    Sneha (TGLS)     how do we learn from the beats nobody labels?  (learner)

ALQ-G couples them in one loop. Every round:

    1. the MC-dropout MLP is trained on the labelled beats              (Abhishek, M2)
    2. labels are spread over the k-NN graph of all pool beats          (Sneha, M2, stage 1)
    3. the *hybrid* prediction for every unlabelled pool beat is
          p_hyb(v) = 1/2 ( p_MLP(v) + p_graph(v) ),
       and the acquisition score is its entropy H[p_hyb(v)]            (new in M3)
    4. the batch is one beat per uncovered k-means cluster, in order of acquisition mass,
       at most a quarter of a batch from one patient                    (Abhishek, M2)
    5. a new patient's beats are labelled by extension + within-patient spreading
       of the hybrid prediction                                         (Sneha, M2, stages 2-3)

so the model that will be deployed (the hybrid) is also the model that decides what to label.
Other acquisition rules run through the same loop so that every comparison is paired.

Rules ("acq"):
    random        uniform at random                                   (baseline)
    entropy       top-b MLP predictive entropy                        (Abhishek M2, best at large budgets)
    alq_lam0      BALD + cluster coverage + patient cap               (Abhishek M2, best ALC)
    entropy_cov   MLP entropy + cluster coverage + patient cap        (Abhishek M2 next step 3)
    graph         entropy of the graph prediction + coverage + cap    (graph-only, no MLP in the loop)
    hybrid        entropy of the hybrid prediction + coverage + cap   (ALQ-G)

Every round evaluates three learners on each evaluation set: the MLP, TGLS (graph stages 1-3),
and the hybrid with within-patient spreading, and records per-patient confusion matrices so
that intervals can resample patients as well as seeds.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.neighbors import NearestNeighbors

import active as A
import graph_ssl as G
from nn_numpy import uncertainty

K = 4
RR = slice(16, 20)            # the four RR features in the vae_c feature vector


def weight_rr(V, w):
    """Scale the four timing features by w inside the graph metric (w = 1: unchanged)."""
    if w == 1:
        return V
    V = V.copy()
    V[:, RR] *= w
    return V


def entropy(P):
    P = np.clip(P, 1e-12, 1)
    return -(P * np.log(P)).sum(1)


class GraphLearner:
    """Sneha's TGLS on a fixed pool and fixed evaluation sets (graphs built once)."""

    def __init__(self, Vp, evalsets, k=10, w_rr=1.0, alpha=0.99, beta=0.9):
        self.alpha, self.beta, self.n = alpha, beta, len(Vp)
        Vw = weight_rr(Vp, w_rr)
        self.S = G.normalise(G.knn_graph(Vw, k=k))
        dp, _ = NearestNeighbors(n_neighbors=8).fit(Vw).kneighbors(Vw)
        scale = dp[:, 7] + 1e-8
        self.ext, self.wps = {}, {}
        for name, d in evalsets.items():
            Ve = weight_rr(d["V"], w_rr)
            self.ext[name] = G.Extension(Vw, Ve, k=k, pool_scale=scale)
            self.wps[name] = G.WithinPatient(Ve, d["patient"], k=k)

    def spread(self, L, yL):
        return G.spread(self.S, G.seed_matrix(self.n, L, yL), alpha=self.alpha)

    def stage2(self, F, name):
        return G.to_prob(self.ext[name](F))

    def stage3(self, P0, name):
        return self.wps[name](P0, self.beta)


def confusion_by_patient(y, pred, patient, patients):
    """(n_patients, K, K) counts: [p, true, predicted]."""
    C = np.zeros((len(patients), K, K), np.int32)
    idx = np.searchsorted(patients, patient)
    np.add.at(C, (idx, y, pred), 1)
    return C


def evaluate_round(Vp, yp, L, evalsets, seed, t, graph, pats, extra_graphs=None):
    """Train the MLP and spread the labels for labelled set L; score every learner on every set."""
    clf = A.train_classifier(Vp[L], yp[L], seed=seed * 1000 + t)
    F = graph.spread(L, yp[L])
    res = {}
    for name, d in evalsets.items():
        p_mlp = clf.predict_samples(d["V"], T=10, seed=seed).mean(0)
        p_ls = graph.stage2(F, name)
        P = {"mlp": p_mlp, "tgls": graph.stage3(p_ls, name),
             "hybrid_wps": graph.stage3(0.5 * (p_mlp + p_ls), name), "ls": p_ls}
        for tag, g2 in (extra_graphs or {}).items():
            P[f"tgls_{tag}"] = g2.stage3(g2.stage2(g2.spread(L, yp[L]), name), name)
        res[name] = {}
        for v, p in P.items():
            pred = p.argmax(1)
            m = A.metrics(d["y"], pred)
            m["conf"] = confusion_by_patient(d["y"], pred, d["patient"], pats[name]).tolist()
            res[name][v] = m
    return clf, F, res


def replay(order, Vp, yp, pp, evalsets, seed, graph, schedule=None, extra_graphs=None):
    """Re-evaluate every learner on a saved query order (identical to run_joint for that rule)."""
    schedule = schedule or A.budget_schedule()
    pats = {name: np.unique(d["patient"]) for name, d in evalsets.items()}
    curve = []
    for t, B in enumerate(schedule):
        t0 = time.time()
        L = np.sort(np.asarray(order[:B]))
        _, _, res = evaluate_round(Vp, yp, L, evalsets, seed, t, graph, pats, extra_graphs)
        curve.append({"budget": int(B), "counts": np.bincount(yp[L], minlength=K).tolist(),
                      "n_patients": int(len(np.unique(pp[L]))), **res, "seconds": time.time() - t0})
    return {"curve": curve, "query_order": [int(i) for i in order[:schedule[-1]]]}


def run_joint(acq, Vp, yp, pp, evalsets, seed, graph, schedule=None, T=20, cap_frac=0.25,
              eval_learners=("mlp", "tgls", "hybrid_wps"), extra_graphs=None):
    """One active-learning run of rule `acq`; evaluates every learner at every budget.

    evalsets: {name: {"V", "y", "patient"}}; graph: GraphLearner built on (Vp, evalsets).
    extra_graphs: {tag: GraphLearner} evaluated as additional TGLS variants (e.g. RR weights).
    The seed set, the random draws and the MLP seeds match active.run exactly, so rules that
    exist in both (random, entropy, alq_lam0) reproduce the team's Milestone 2 runs.
    """
    rng = np.random.default_rng(seed)
    schedule = schedule or A.budget_schedule()
    n = len(yp)
    labelled = np.zeros(n, bool)
    labelled[rng.choice(n, schedule[0], replace=False)] = True
    order = list(np.where(labelled)[0])
    pats = {name: np.unique(d["patient"]) for name, d in evalsets.items()}
    curve = []
    for t, B in enumerate(schedule):
        t0 = time.time()
        L = np.where(labelled)[0]
        clf = A.train_classifier(Vp[L], yp[L], seed=seed * 1000 + t)
        F = graph.spread(L, yp[L])
        row = {"budget": int(B), "counts": np.bincount(yp[L], minlength=K).tolist(),
               "n_patients": int(len(np.unique(pp[L])))}
        for name, d in evalsets.items():
            p_mlp = clf.predict_samples(d["V"], T=10, seed=seed).mean(0)
            p_ls = graph.stage2(F, name)
            P = {"mlp": p_mlp, "tgls": graph.stage3(p_ls, name),
                 "hybrid_wps": graph.stage3(0.5 * (p_mlp + p_ls), name), "ls": p_ls}
            for tag, g2 in (extra_graphs or {}).items():
                P[f"tgls_{tag}"] = g2.stage3(g2.stage2(g2.spread(L, yp[L]), name), name)
            row[name] = {}
            for v, p in P.items():
                pred = p.argmax(1)
                m = A.metrics(d["y"], pred)
                m["conf"] = confusion_by_patient(d["y"], pred, d["patient"], pats[name]).tolist()
                row[name][v] = m
        if t + 1 < len(schedule):
            b = schedule[t + 1] - B
            unl = ~labelled
            cap = int(np.ceil(cap_frac * b))
            sd = seed * 1000 + t
            if acq == "random":
                new = rng.choice(np.where(unl)[0], b, replace=False)
            elif acq == "graph":
                s = entropy(G.to_prob(F))
                new = A.select_cluster_coverage(Vp, labelled, unl, A.pct_rank(s), b, sd, pp, cap, "mass")
            else:
                S = clf.predict_samples(Vp, T=T, seed=sd)
                pbar, H, bald = uncertainty(S)
                if acq == "entropy":
                    new = np.argsort(-np.where(unl, H, -np.inf))[:b]
                elif acq == "alq_lam0":
                    new, _ = A.select_alq(Vp, labelled, unl, bald, np.zeros(n), b, sd, pp, lam=0.0)
                elif acq == "entropy_cov":
                    a = np.zeros(n)
                    a[unl] = A.pct_rank(H[unl])
                    new = A.select_cluster_coverage(Vp, labelled, unl, a, b, sd, pp, cap, "mass")
                elif acq == "hybrid":
                    s = entropy(0.5 * (pbar + G.to_prob(F)))
                    a = np.zeros(n)
                    a[unl] = A.pct_rank(s[unl])
                    new = A.select_cluster_coverage(Vp, labelled, unl, a, b, sd, pp, cap, "mass")
                else:
                    raise ValueError(acq)
            assert not labelled[new].any() and len(np.unique(new)) == b
            labelled[new] = True
            order += [int(i) for i in new]
        row["seconds"] = time.time() - t0
        curve.append(row)
    return {"curve": curve, "query_order": [int(i) for i in order]}
