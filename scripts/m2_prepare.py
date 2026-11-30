"""
m2_prepare.py -- builds the beat dataset used by every Milestone 2 experiment.

For each AAMI-labelled beat (N, S, V, F; the 15 Q beats are dropped) of the 44 non-paced
MIT-BIH records it stores:

    x_short  256 samples at 360 Hz around the R peak (0.25 s before, 0.46 s after)
    x_long   256 samples at 180 Hz covering 1.0 s before to 0.42 s after the R peak,
             so the window usually also contains the previous beat (prematurity is visible)
    r        4 label-free RR features (log ratios; see below)
    y        class index 0..3 = N, S, V, F
    patient  record number
    split    "pool" (18 DS1 patients), "val" (4 DS1 patients), "test" (22 DS2 patients)

Each window is z-normalised on its own (zero mean, unit variance), as in Milestone 1.

    python scripts/m2_prepare.py --data data/mitdb
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import ecg_data as E  # noqa: E402

CLASSES = ["N", "S", "V", "F"]
VAL_PATIENTS = [114, 119, 220, 223]     # held out from DS1 for early stopping / design checks
POOL_PATIENTS = [r for r in E.DS1 if r not in VAL_PATIENTS]


def znorm(X):
    return ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)).astype(np.float32)


def windows(sig, centers, pre, post, step=1):
    """Fixed windows around `centers`, edge-padded at the record boundaries."""
    pad = np.pad(sig, (pre, post), mode="edge")
    idx = centers[:, None] + np.arange(0, pre + post, step)[None, :]
    return pad[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "mitdb"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "m2_beats.npz"))
    args = ap.parse_args()
    folder = E.find_record_dir(args.data)

    parts = []
    for r in E.DS1 + E.DS2:
        rec = E.load_record(folder, r)
        B = E.extract_beats(rec)                       # short windows + RR features
        keep = np.isin(B["aami"], CLASSES)
        x = E.bandpass(rec.signal[:, E.mlii_index(rec)], rec.fs)
        x_long = windows(x, B["sample"][keep], pre=360, post=152, step=2)   # 512 -> 256 samples
        rr = np.c_[np.log(B["rr_pre"] / B["rr_long"]),     # prematurity vs 10-min baseline
                   np.log(B["rr_post"] / B["rr_long"]),    # pause after the beat
                   np.log(B["rr_pre"] / B["rr_local"]),    # prematurity vs last 10 beats
                   np.log(B["rr_post"] / B["rr_pre"])][keep]  # compensatory-pause ratio
        split = "test" if r in E.DS2 else ("val" if r in VAL_PATIENTS else "pool")
        parts.append({
            "x_short": znorm(B["X"][keep]), "x_long": znorm(x_long), "r": rr.astype(np.float32),
            "y": np.array([CLASSES.index(a) for a in B["aami"][keep]], dtype=np.int64),
            "label": B["label"][keep], "patient": np.full(keep.sum(), r),
            "split": np.full(keep.sum(), split), "sample": B["sample"][keep]})
        print(r, split, keep.sum())
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(args.out, **D)
    for s in ("pool", "val", "test"):
        m = D["split"] == s
        print(s, m.sum(), "beats", len(np.unique(D["patient"][m])), "patients",
              dict(zip(CLASSES, np.bincount(D["y"][m], minlength=4).tolist())))


if __name__ == "__main__":
    main()
