"""
m2_per_patient.py -- rebuilds each run's labelled set from its saved query order, retrains the
classifier exactly as in the run (same seed), and scores every test patient separately.

Answers: is a strategy's S-class result just record 232 (75% of test S beats)?  Does it find
the F beats of record 213?

    python scripts/m2_per_patient.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import active as A  # noqa: E402
import features as F  # noqa: E402

M2 = os.path.join(ROOT, "results", "m2")


def main(strategies=("random", "entropy", "bald", "coreset", "typiclust", "alq", "alq_lam0", "alqn"), budgets=(100, 1000)):
    D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
    V = F.build("vae_c", D)
    pool, test = D["split"] == "pool", D["split"] == "test"
    Vp, yp = V[pool], D["y"][pool]
    Vt, yt, pt = V[test], D["y"][test], D["patient"][test]
    sched = A.budget_schedule()
    out = {}
    for s in strategies:
        for B in budgets:
            t = sched.index(B)
            rows = []
            for seed in range(5):
                path = os.path.join(M2, "al", f"vae_c__{s}__seed{seed}.json")
                if not os.path.exists(path):
                    continue
                # sorted, exactly as the run stored its labelled set (row order sets the dropout masks)
                q = np.sort(np.array(json.load(open(path))["query_order"][:B]))
                clf = A.train_classifier(Vp[q], yp[q], seed=seed * 1000 + t)
                m, pbar = A.evaluate(clf, Vt, yt, seed=seed)
                pred = pbar.argmax(1)
                r = {"overall": m}
                for rec, cls in ((232, 1), (213, 3), (222, 1)):
                    mk = (pt == rec) & (yt == cls)
                    r[f"se_{'NSVF'[cls]}_{rec}"] = float((pred[mk] == cls).mean())
                mS = (yt == 1) & (pt != 232)
                r["se_S_not232"] = float((pred[mS] == 1).mean())
                mF = (yt == 3) & (pt != 213)
                r["se_F_not213"] = float((pred[mF] == 3).mean())
                cm = np.zeros((4, 4), int)
                np.add.at(cm, (yt, pred), 1)
                r["confusion"] = cm.tolist()
                rows.append(r)
            keys = [k for k in rows[0] if k not in ("overall", "confusion")]
            out[f"{s}|{B}"] = {k: float(np.mean([r[k] for r in rows])) for k in keys}
            out[f"{s}|{B}"]["confusion_mean"] = np.mean([r["confusion"] for r in rows], axis=0).round(1).tolist()
            out[f"{s}|{B}"]["f1_check"] = float(np.mean([r["overall"]["macro_f1"] for r in rows]))
            print(s, B, {k: round(v, 3) for k, v in out[f"{s}|{B}"].items() if k != "confusion_mean"}, flush=True)
    json.dump(out, open(os.path.join(M2, "per_patient.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
