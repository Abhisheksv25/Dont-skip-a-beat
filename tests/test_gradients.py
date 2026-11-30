"""
test_gradients.py -- checks every hand-derived gradient in src/nn_numpy.py against
central finite differences:  (L(theta + h) - L(theta - h)) / 2h.

    python tests/test_gradients.py        # prints the worst relative error per parameter
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from nn_numpy import VAE, MCDropoutMLP  # noqa: E402


def rel_err(a, b):
    return np.abs(a - b).max() / max(1e-8, np.abs(a).max() + np.abs(b).max())


def check(name, params, loss_fn, analytic, n_probe=12, h=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    worst = {}
    for k, P in params.items():
        idx = [tuple(rng.integers(0, s) for s in P.shape) for _ in range(n_probe)]
        num, ana = [], []
        for i in idx:
            old = P[i]
            P[i] = old + h; lp = loss_fn()
            P[i] = old - h; lm = loss_fn()
            P[i] = old
            num.append((lp - lm) / (2 * h)); ana.append(analytic[k][i])
        worst[k] = rel_err(np.array(num), np.array(ana))
    ok = all(v < 1e-5 for v in worst.values())
    print(f"{name:14s} {'PASS' if ok else 'FAIL'}  worst relative error "
          + "  ".join(f"{k}:{v:.1e}" for k, v in worst.items()))
    return ok


def main():
    rng = np.random.default_rng(1)
    # --- VAE: small sizes, fixed noise so the loss is a deterministic function of theta
    vae = VAE(D=12, d=3, h1=10, h2=8, seed=2, beta=0.7)
    for k in ("b1", "b2", "bm", "bv", "c1", "c2", "c3"):
        vae.params[k] = rng.normal(0, 0.1, vae.params[k].shape)
    x = rng.standard_normal((7, 12))
    eps = rng.standard_normal((7, 3))
    _, G = vae.loss_and_grads(x, eps=eps)
    ok1 = check("VAE", vae.params, lambda: vae.loss_and_grads(x, eps=eps, grads=False)[0]["loss"], G)

    # --- classifier: fixed dropout masks and weights
    mlp = MCDropoutMLP(m=6, K=4, h=9, p_drop=0.3, wd=1e-3, seed=3)
    for k in ("b1", "b2", "b3"):   # nonzero biases: no unit sits exactly on ReLU's kink at 0
        mlp.params[k] = rng.normal(0, 0.1, mlp.params[k].shape)
    V = rng.standard_normal((11, 6)); y = rng.integers(0, 4, 11)
    w = rng.random(11); w /= w.sum()
    masks = mlp._masks(np.random.default_rng(4), 11)
    _, G = mlp.loss_and_grads(V, y, w, masks)
    ok2 = check("MC-dropout MLP", mlp.params, lambda: mlp.loss_and_grads(V, y, w, masks)[0], G)
    if not (ok1 and ok2):
        sys.exit(1)


if __name__ == "__main__":
    main()
