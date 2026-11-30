"""
m3_noise.py -- noise stress test of the Milestone 3 pipelines (prompted by the professor's
pointer to Ruiperez-Campillo et al., Eur Heart J 2026, on ambulatory ECG noise).

Wearable recordings are noisy. Following the three artefact types of the MIT-BIH Noise Stress
Test Database (baseline wander, muscle artefact, electrode motion), we add synthetic noise of
each type to the raw lead-MLII signal of every DS2 test record at 24, 12, 6 and 0 dB, then run
the *unchanged* pipeline: band-pass filter, beat windows, VAE codes, patient centring, features.
Classifiers trained on the clean pool are evaluated on the noisy test patients.

    python scripts/m3_noise.py build        # noisy test features -> results/m3/noise_features.npz
    python scripts/m3_noise.py eval         # all pipelines, 5 seeds, 100 and 1,000 labels

SNR = 10 log10(P_signal / P_noise), with P_signal the power of the band-passed clean ECG and
P_noise the power of the added (raw) noise, so low-frequency wander that the 0.5-40 Hz filter
removes is counted at full strength, as in the stress-test database.
The R-peak positions (and therefore the four RR features) come from the annotations and are not
perturbed; a deployed system would detect them on the noisy signal (a stated limitation).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import active as A  # noqa: E402
import ecg_data as E  # noqa: E402
import features as F  # noqa: E402
import joint as J  # noqa: E402
from nn_numpy import VAE  # noqa: E402

OUT = os.path.join(ROOT, "results", "m3")
SNRS = [24, 12, 6, 0]
TYPES = ["bw", "ma", "em"]
CLASSES = ["N", "S", "V", "F"]


def band(x, fs, lo, hi):
    if lo is None:
        b, a = butter(2, hi / (fs / 2), btype="low")
    elif hi is None:
        b, a = butter(2, lo / (fs / 2), btype="high")
    else:
        b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def make_noise(kind, n, fs, rng):
    t = np.arange(n) / fs
    if kind == "bw":        # baseline wander: slow drifts (respiration, posture), mostly below 0.5 Hz
        x = sum(rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * rng.uniform(0.05, 0.5) * t + rng.uniform(0, 6.3))
                for _ in range(4))
        x = x + 0.3 * band(np.cumsum(rng.standard_normal(n)) / np.sqrt(fs), fs, None, 0.7)
    elif kind == "ma":      # muscle artefact: broadband EMG, roughly 20-150 Hz
        x = band(rng.standard_normal(n), fs, 20.0, 150.0)
    elif kind == "em":      # electrode motion: in-band 0.5-10 Hz bursts lasting a few seconds
        base = band(rng.standard_normal(n), fs, 0.5, 10.0)
        env = band(np.abs(rng.standard_normal(n)) ** 3, fs, None, 0.3)
        x = base * np.maximum(env, 0)
    else:
        raise ValueError(kind)
    return x - x.mean()


def build(args):
    D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
    folder = E.find_record_dir(os.path.join(ROOT, "data", "mitdb"))
    vae = VAE.load(os.path.join(ROOT, "results", "m2", "vae_short.npz"))
    test = D["split"] == "test"
    out = {}
    for kind in TYPES:
        for snr in SNRS:
            X = np.zeros((test.sum(), 256), np.float32)
            for r in E.DS2:
                rec = E.load_record(folder, r)
                ch = E.mlii_index(rec)
                clean = rec.signal[:, ch].astype(np.float64)
                p_sig = np.var(E.bandpass(clean, rec.fs))
                rng = np.random.default_rng(1000 * r + 7 * SNRS.index(snr) + TYPES.index(kind))
                nz = make_noise(kind, len(clean), rec.fs, rng)
                nz *= np.sqrt(p_sig / (np.var(nz) * 10 ** (snr / 10)))
                sig = rec.signal.copy()
                sig[:, ch] = clean + nz
                rec.signal = sig
                B = E.extract_beats(rec)
                keep = np.isin(B["aami"], CLASSES)
                m = test & (D["patient"] == r)
                assert np.array_equal(B["sample"][keep], D["sample"][m]), r
                xs = B["X"][keep]
                X[np.where(m[test])[0]] = (xs - xs.mean(1, keepdims=True)) / (xs.std(1, keepdims=True) + 1e-6)
            out[f"{kind}_{snr}"] = vae.embed(X.astype(np.float64)).astype(np.float32)
            print(kind, snr, "done", flush=True)
    np.savez_compressed(os.path.join(OUT, "noise_codes.npz"), **out)


def noisy_features(D, codes):
    """Same construction as features.build('vae_c'): centred code + RR, pool standardisation."""
    Z = np.load(os.path.join(ROOT, "results", "m2", "latent_short.npz"))["mu"].astype(np.float64)
    Vraw = np.hstack([F.patient_centre(Z, D["patient"]), D["r"].astype(np.float64)])
    pool = D["split"] == "pool"
    mu, sd = Vraw[pool].mean(0), Vraw[pool].std(0) + 1e-8
    test = D["split"] == "test"
    Uc = F.patient_centre(codes.astype(np.float64), D["patient"][test])
    return (np.hstack([Uc, D["r"][test].astype(np.float64)]) - mu) / sd


def evaluate(args):
    D = dict(np.load(os.path.join(ROOT, "data", "m2_beats.npz")))
    V = F.build("vae_c", D)
    s = D["split"]
    pool, test = s == "pool", s == "test"
    Vp, yp = V[pool], D["y"][pool]
    yt, pt = D["y"][test], D["patient"][test]
    C = np.load(os.path.join(OUT, "noise_codes.npz"))
    conds = {"clean": V[test]}
    conds.update({k: noisy_features(D, C[k]) for k in C.files})
    t0 = time.time()
    g = J.GraphLearner(Vp, {k: {"V": Vt, "y": yt, "patient": pt} for k, Vt in conds.items()})
    print(f"graphs for {len(conds)} conditions: {time.time() - t0:.0f}s", flush=True)
    sched = A.budget_schedule()
    rules = {"random": "random", "entropy": "entropy", "alq_lam0": "alq_lam0", "hybrid": "hybrid"}
    res = []
    for rule in rules:
        for seed in args.seeds:
            path = os.path.join(OUT, "test", f"{rule}__seed{seed}.json")
            if not os.path.exists(path) and rule != "hybrid":
                # rules shared with Milestone 2 have identical query orders (checked in m3_aggregate.py)
                path = os.path.join(ROOT, "results", "m2", "al", f"vae_c__{rule}__seed{seed}.json")
            while rule == "hybrid" and not os.path.exists(path):
                time.sleep(20)
            if not os.path.exists(path):
                print("missing", path, flush=True)
                continue
            q = np.array(json.load(open(path))["query_order"])
            for B in (100, 1000):
                t = sched.index(B)
                L = np.sort(q[:B])
                clf = A.train_classifier(Vp[L], yp[L], seed=seed * 1000 + t)
                Fp = g.spread(L, yp[L])
                for cname, Vt in conds.items():
                    p_mlp = clf.predict_samples(Vt, T=10, seed=seed).mean(0)
                    p_ls = g.stage2(Fp, cname)
                    P = {"mlp": p_mlp, "mlp_wps": g.stage3(p_mlp, cname), "ls": p_ls,
                         "tgls": g.stage3(p_ls, cname), "hybrid_wps": g.stage3(0.5 * (p_mlp + p_ls), cname)}
                    for v, p in P.items():
                        m = A.metrics(yt, p.argmax(1))
                        res.append({"rule": rule, "seed": seed, "budget": B, "cond": cname, "learner": v,
                                    "macro_f1": m["macro_f1"], **{k: m[k] for k in m if k.startswith(("se_", "ppv_"))}})
            print(rule, seed, f"{time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(os.path.join(OUT, "noise_eval.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "eval"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    {"build": build, "eval": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
