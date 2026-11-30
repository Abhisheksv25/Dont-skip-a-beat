"""
nn_numpy.py -- the two neural networks of Active Latent Querying, written in numpy with
hand-derived backpropagation (no deep-learning framework needed).

    VAE           variational autoencoder for heartbeat windows, with the "optimal sigma"
                  Gaussian decoder (one shared variance, set analytically each batch)
    MCDropoutMLP  classifier on latent codes + RR features, with dropout that stays on at
                  prediction time so repeated passes approximate a Bayesian posterior
    Adam          the optimiser

Every gradient below is checked against finite differences in tests/test_gradients.py.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------


def he_init(rng, n_in, n_out):
    """Kaiming/He initialisation for layers followed by ReLU."""
    return rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out)).astype(np.float64)


class Adam:
    """Adam (Kingma & Ba, 2015) over a dict of parameter arrays."""

    def __init__(self, params: dict, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: dict):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            self.p[k] -= self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)


def relu(a):
    return np.maximum(a, 0.0)


def softmax(a):
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------------------
# Variational autoencoder
# --------------------------------------------------------------------------------------


class VAE:
    """MLP variational autoencoder.

    encoder  x (D) -> 256 -> 128 -> (mu, logvar) in R^d
    decoder  z (d) -> 128 -> 256 -> x_hat (D)

    Loss per batch of N windows (negative ELBO, averaged over the batch):

        L = (D/2) log(2 pi s^2) + D/2  +  beta * (1/N) sum_i KL( q(z|x_i) || N(0, I) )

    where s^2 = (1/ND) sum_i ||x_i - x_hat_i||^2 is the maximum-likelihood variance of a
    Gaussian decoder with one shared variance ("optimal sigma-VAE", Rybkin et al. 2021).
    Plugging the optimum in turns the reconstruction term into (D/2) log s^2 + const, so the
    balance between reconstruction and KL is set by the data rather than a hand-tuned beta.
    """

    def __init__(self, D, d=16, h1=256, h2=128, seed=0, beta=1.0):
        rng = np.random.default_rng(seed)
        self.D, self.d, self.beta = D, d, beta
        z = lambda n: np.zeros(n)
        self.params = {
            "W1": he_init(rng, D, h1), "b1": z(h1),
            "W2": he_init(rng, h1, h2), "b2": z(h2),
            "Wm": rng.normal(0, 1e-2, (h2, d)), "bm": z(d),
            "Wv": rng.normal(0, 1e-2, (h2, d)), "bv": z(d),
            "D1": he_init(rng, d, h2), "c1": z(h2),
            "D2": he_init(rng, h2, h1), "c2": z(h1),
            "D3": rng.normal(0, np.sqrt(1.0 / h1), (h1, D)), "c3": z(D),
        }

    # ---------------- forward pieces ----------------
    def encode(self, x):
        P = self.params
        a1 = x @ P["W1"] + P["b1"]; h1 = relu(a1)
        a2 = h1 @ P["W2"] + P["b2"]; h2 = relu(a2)
        mu = h2 @ P["Wm"] + P["bm"]
        lv = np.clip(h2 @ P["Wv"] + P["bv"], -10.0, 10.0)
        return mu, lv, (a1, h1, a2, h2)

    def decode(self, z):
        P = self.params
        g1a = z @ P["D1"] + P["c1"]; g1 = relu(g1a)
        g2a = g1 @ P["D2"] + P["c2"]; g2 = relu(g2a)
        xh = g2 @ P["D3"] + P["c3"]
        return xh, (g1a, g1, g2a, g2)

    # ---------------- loss and gradients ----------------
    def loss_and_grads(self, x, eps=None, rng=None, grads=True):
        """Negative ELBO on a batch and its gradients. `eps` fixes the noise (for testing)."""
        P, N, D = self.params, x.shape[0], self.D
        mu, lv, (a1, h1, a2, h2) = self.encode(x)
        if eps is None:
            eps = rng.standard_normal(mu.shape)
        sd = np.exp(0.5 * lv)
        z = mu + sd * eps
        xh, (g1a, g1, g2a, g2) = self.decode(z)
        r = xh - x
        s2 = (r * r).mean()
        kl = 0.5 * (mu * mu + np.exp(lv) - 1.0 - lv).sum(axis=1)
        rec = 0.5 * D * np.log(2 * np.pi * s2) + 0.5 * D
        loss = rec + self.beta * kl.mean()
        out = {"loss": loss, "rec": rec, "kl": kl.mean(), "mse": s2}
        if not grads:
            return out, None
        G = {}
        dxh = r / (N * s2)                                  # d rec / d x_hat
        G["D3"] = g2.T @ dxh; G["c3"] = dxh.sum(0)
        dg2 = dxh @ P["D3"].T * (g2a > 0)
        G["D2"] = g1.T @ dg2; G["c2"] = dg2.sum(0)
        dg1 = dg2 @ P["D2"].T * (g1a > 0)
        G["D1"] = z.T @ dg1; G["c1"] = dg1.sum(0)
        dz = dg1 @ P["D1"].T
        dmu = dz + self.beta * mu / N                      # reparameterisation: dz/dmu = 1
        dlv = dz * 0.5 * sd * eps + self.beta * 0.5 * (np.exp(lv) - 1.0) / N
        dlv = dlv * ((lv > -10.0) & (lv < 10.0))           # clip has zero gradient outside
        G["Wm"] = h2.T @ dmu; G["bm"] = dmu.sum(0)
        G["Wv"] = h2.T @ dlv; G["bv"] = dlv.sum(0)
        dh2 = (dmu @ P["Wm"].T + dlv @ P["Wv"].T) * (a2 > 0)
        G["W2"] = h1.T @ dh2; G["b2"] = dh2.sum(0)
        dh1 = dh2 @ P["W2"].T * (a1 > 0)
        G["W1"] = x.T @ dh1; G["b1"] = dh1.sum(0)
        return out, G

    # ---------------- training ----------------
    def fit(self, X, Xval, epochs=60, batch=256, lr=1e-3, patience=6, seed=0, verbose=True):
        rng = np.random.default_rng(seed)
        opt = Adam(self.params, lr=lr)
        best, best_params, bad, hist = np.inf, None, 0, []
        for ep in range(epochs):
            idx = rng.permutation(len(X))
            tr = []
            for s in range(0, len(X) - batch + 1, batch):
                out, G = self.loss_and_grads(X[idx[s:s + batch]], rng=rng)
                opt.step(G)
                tr.append(out["loss"])
            v = self.evaluate(Xval, seed=ep)
            hist.append({"epoch": ep + 1, "train_loss": float(np.mean(tr)), **{f"val_{k}": float(x) for k, x in v.items()}})
            if verbose:
                print(f"epoch {ep + 1:3d}  train {np.mean(tr):9.2f}  val {v['loss']:9.2f}  "
                      f"val mse {v['mse']:.4f}  val kl {v['kl']:.2f}", flush=True)
            if v["loss"] < best - 1e-3:
                best, bad = v["loss"], 0
                best_params = {k: p.copy() for k, p in self.params.items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        self.params.update(best_params)
        return hist

    def evaluate(self, X, seed=0, batch=4096):
        rng = np.random.default_rng(seed)
        se, kls, n = 0.0, 0.0, 0
        for s in range(0, len(X), batch):
            xb = X[s:s + batch]
            mu, lv, _ = self.encode(xb)
            z = mu + np.exp(0.5 * lv) * rng.standard_normal(mu.shape)
            xh, _ = self.decode(z)
            se += ((xh - xb) ** 2).sum()
            kls += (0.5 * (mu * mu + np.exp(lv) - 1 - lv).sum(1)).sum()
            n += len(xb)
        s2 = se / (n * self.D)
        rec = 0.5 * self.D * np.log(2 * np.pi * s2) + 0.5 * self.D
        return {"loss": rec + self.beta * kls / n, "rec": rec, "kl": kls / n, "mse": s2}

    def embed(self, X, batch=8192):
        """Posterior means mu(x): the latent code used downstream."""
        return np.vstack([self.encode(X[s:s + batch])[0] for s in range(0, len(X), batch)])

    def posterior(self, X, batch=8192):
        mus, lvs = [], []
        for s in range(0, len(X), batch):
            m, l, _ = self.encode(X[s:s + batch])
            mus.append(m); lvs.append(l)
        return np.vstack(mus), np.vstack(lvs)

    def reconstruct(self, X):
        return self.decode(self.embed(X))[0]

    def save(self, path):
        np.savez(path, D=self.D, d=self.d, beta=self.beta, **self.params)

    @classmethod
    def load(cls, path):
        f = np.load(path)
        m = cls(int(f["D"]), int(f["d"]), beta=float(f["beta"]))
        m.params = {k: f[k] for k in m.params}
        return m


# --------------------------------------------------------------------------------------
# Classifier with Monte Carlo dropout
# --------------------------------------------------------------------------------------


class MCDropoutMLP:
    """v (m) -> 64 -> ReLU -> dropout -> 64 -> ReLU -> dropout -> K logits.

    Training loss: class-weighted cross-entropy + (wd/2)||W||^2, weights w_k proportional to
    1 / (number of labelled beats of class k), so each class present in the labelled set
    contributes equally however few examples it has.

    Prediction: T passes with fresh dropout masks (Gal & Ghahramani, 2016) give samples
    p_t(y|v); their mean is the predictive distribution and their spread measures
    epistemic uncertainty (used by BALD).
    """

    def __init__(self, m, K=4, h=64, p_drop=0.25, wd=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        self.K, self.p, self.wd = K, p_drop, wd
        self.params = {"W1": he_init(rng, m, h), "b1": np.zeros(h),
                       "W2": he_init(rng, h, h), "b2": np.zeros(h),
                       "W3": rng.normal(0, np.sqrt(1.0 / h), (h, K)), "b3": np.zeros(K)}

    def _forward(self, V, masks):
        P = self.params
        a1 = V @ P["W1"] + P["b1"]; h1 = relu(a1) * masks[0]
        a2 = h1 @ P["W2"] + P["b2"]; h2 = relu(a2) * masks[1]
        return h2 @ P["W3"] + P["b3"], (a1, h1, a2, h2)

    def _masks(self, rng, n):
        keep = 1.0 - self.p
        h = self.params["b1"].shape[0]
        return [(rng.random((n, h)) < keep) / keep, (rng.random((n, h)) < keep) / keep]

    def loss_and_grads(self, V, y, w, masks):
        """w: per-sample weights (already normalised to sum to 1)."""
        P = self.params
        logits, (a1, h1, a2, h2) = self._forward(V, masks)
        pr = softmax(logits)
        n = len(y)
        nll = -(w * np.log(pr[np.arange(n), y] + 1e-12)).sum()
        reg = 0.5 * self.wd * sum((P[k] ** 2).sum() for k in ("W1", "W2", "W3"))
        dl = pr.copy(); dl[np.arange(n), y] -= 1.0; dl *= w[:, None]
        G = {"W3": h2.T @ dl + self.wd * P["W3"], "b3": dl.sum(0)}
        d2 = (dl @ P["W3"].T) * masks[1] * (a2 > 0)
        G["W2"] = h1.T @ d2 + self.wd * P["W2"]; G["b2"] = d2.sum(0)
        d1 = (d2 @ P["W2"].T) * masks[0] * (a1 > 0)
        G["W1"] = V.T @ d1 + self.wd * P["W1"]; G["b1"] = d1.sum(0)
        return nll + reg, G

    def fit(self, V, y, steps=400, lr=3e-3, batch=None, seed=0):
        rng = np.random.default_rng(seed)
        counts = np.bincount(y, minlength=self.K).astype(float)
        cw = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
        opt = Adam(self.params, lr=lr)
        for _ in range(steps):
            if batch is None or batch >= len(y):
                ib = np.arange(len(y))
            else:
                ib = rng.choice(len(y), batch, replace=False)
            w = cw[y[ib]]; w = w / w.sum()
            _, G = self.loss_and_grads(V[ib], y[ib], w, self._masks(rng, len(ib)))
            opt.step(G)
        return self

    def predict_samples(self, V, T=20, seed=0, batch=16384):
        """Returns array (T, n, K) of class probabilities, one slice per dropout mask."""
        rng = np.random.default_rng(seed)
        out = np.empty((T, len(V), self.K))
        for t in range(T):
            for s in range(0, len(V), batch):
                vb = V[s:s + batch]
                out[t, s:s + batch] = softmax(self._forward(vb, self._masks(rng, len(vb)))[0])
        return out


# --------------------------------------------------------------------------------------
# Uncertainty from Monte Carlo samples
# --------------------------------------------------------------------------------------


def entropy(p, axis=-1):
    return -(p * np.log(p + 1e-12)).sum(axis=axis)


def uncertainty(samples):
    """samples: (T, n, K). Returns predictive mean, total entropy, and BALD.

    BALD(x) = H[ mean_t p_t(y|x) ] - mean_t H[ p_t(y|x) ]
            = I(y ; theta | x, L)   (mutual information between label and weights)
    """
    pbar = samples.mean(0)
    H = entropy(pbar)
    EH = entropy(samples).mean(0)
    return pbar, H, np.maximum(H - EH, 0.0)
