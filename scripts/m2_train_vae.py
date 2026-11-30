"""
m2_train_vae.py -- trains the VAE on the unlabelled pool beats and writes latent codes for
every beat (pool, validation and test). Labels are never used.

    python scripts/m2_train_vae.py --window short     # 0.71-s window at 360 Hz
    python scripts/m2_train_vae.py --window long      # 1.42-s window at 180 Hz (includes previous beat)

Outputs (results/m2/):
    vae_<window>.npz          weights
    latent_<window>.npz       mu, logvar for all beats
    vae_<window>_history.json training curve
Also writes latent_pca.npz: a 16-component PCA of the short windows (the linear baseline).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.decomposition import PCA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nn_numpy import VAE  # noqa: E402

OUT = os.path.join(ROOT, "results", "m2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", choices=["short", "long"], default="short")
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    D = np.load(os.path.join(ROOT, "data", "m2_beats.npz"))
    X = D[f"x_{args.window}"].astype(np.float64)
    pool, val = D["split"] == "pool", D["split"] == "val"

    t0 = time.time()
    vae = VAE(D=X.shape[1], d=args.d, seed=args.seed)
    hist = vae.fit(X[pool], X[val], epochs=args.epochs, seed=args.seed)
    vae.save(os.path.join(OUT, f"vae_{args.window}.npz"))
    mu, lv = vae.posterior(X)
    np.savez_compressed(os.path.join(OUT, f"latent_{args.window}.npz"), mu=mu.astype(np.float32),
                        logvar=lv.astype(np.float32))
    json.dump({"history": hist, "train_seconds": time.time() - t0, "d": args.d},
              open(os.path.join(OUT, f"vae_{args.window}_history.json"), "w"), indent=1)

    if args.window == "short":
        pca = PCA(args.d, random_state=0).fit(X[pool])
        np.savez_compressed(os.path.join(OUT, "latent_pca.npz"), mu=pca.transform(X).astype(np.float32),
                            evr=pca.explained_variance_ratio_)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
