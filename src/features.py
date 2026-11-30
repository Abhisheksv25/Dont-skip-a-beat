"""
features.py -- builds the classifier inputs v_i for the Milestone 2 experiments.

    v_i = standardise( [ code_i , r_i ] )

code_i is a latent code (VAE posterior mean, or PCA scores for the linear baseline), and
r_i are the four label-free RR features from scripts/m2_prepare.py.

"Patient-centred" codes subtract each patient's median code:

    u_i = mu_i - c_{p(i)},     c_p = coordinate-wise median of { mu_j : p(j) = p }

c_p uses only that patient's own unlabelled beats (about 90% of which are normal), so it is
available for a new patient at test time: it describes "this person's usual beat", and u_i
measures how far a beat departs from it.
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2 = os.path.join(ROOT, "results", "m2")

FEATURE_SETS = {
    # name:      (latent file, centred?, use RR?, keep raw code too?)
    "vae_c":     ("short", True, True, False),    # main configuration
    "vae":       ("short", False, True, False),   # no patient centring
    "pca_c":     ("pca", True, True, False),      # linear representation instead of a VAE
    "long_c":    ("long", True, True, False),     # VAE on the 1.42-s window with the previous beat
    "vae_c_noRR": ("short", True, False, False),  # shape only, no timing features
}


def patient_centre(Z, patient):
    U = np.empty_like(Z)
    for p in np.unique(patient):
        m = patient == p
        U[m] = Z[m] - np.median(Z[m], axis=0)
    return U


def build(name, data):
    """Returns the standardised feature matrix for all beats (scaler fitted on the pool)."""
    src, centred, use_rr, keep_raw = FEATURE_SETS[name]
    Z = np.load(os.path.join(M2, f"latent_{src}.npz"))["mu"].astype(np.float64)
    parts = []
    if keep_raw or not centred:
        parts.append(Z)
    if centred:
        parts.append(patient_centre(Z, data["patient"]))
    if use_rr:
        parts.append(data["r"].astype(np.float64))
    V = np.hstack(parts)
    pool = data["split"] == "pool"
    mu, sd = V[pool].mean(0), V[pool].std(0) + 1e-8
    return (V - mu) / sd
