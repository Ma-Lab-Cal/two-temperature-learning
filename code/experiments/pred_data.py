"""Task e4-held-out-predict: the datasets of the held-out machines and the a-priori visible pattern.

Every set follows the collapse scout's rule (experiments/e4_rkm_collapse.build_dataset): a class-balanced draw of 600 images per class from
the training pool (numpy default_rng(4242)), pixels / 255, threshold 0.5 -> +1 else -1. New resolutions:
  mnist10   MNIST, the central 20x20 crop of the 28x28 image (rows and columns 4..23), area-pooled 2x2 -> 10x10 (N_v 100)
  mnist20   MNIST, the central 20x20 crop (N_v 400)
  fashion14 Fashion-MNIST pooled 2x2 -> 14x14 (N_v 196; the twomode scout's set)
and, for the development check only, the landed mnist7 / mnist14 / mnist28 (pool 4 / 2 / 1).

The visible pattern used by the predictions is a property of the data alone: the top eigenvector of the uncentered second-moment matrix
<x x^T> of the training spins, normalized to mean square 1 (the direction the first PCD updates grow, dW ~ <x x^T> W0 - W0 in the paramagnet).
"""
from __future__ import annotations

import numpy as np

DATA_SEED = 4242
PER_CLASS = 600
THRESHOLD = 0.5

SPECS = {
    "mnist10": dict(kind="mnist", crop=True, pool=2, n_v=100),
    "mnist20": dict(kind="mnist", crop=True, pool=1, n_v=400),
    "fashion14": dict(kind="fashion", crop=False, pool=2, n_v=196),
    "mnist7": dict(kind="mnist", crop=False, pool=4, n_v=49),
    "mnist14": dict(kind="mnist", crop=False, pool=2, n_v=196),
    "mnist28": dict(kind="mnist", crop=False, pool=1, n_v=784),
}


def build(name):
    from clln_edges import data as cd
    spec = SPECS[name]
    d = cd.load_images(spec["kind"], pool=1 if spec["crop"] else spec["pool"])
    x, y = d[0], d[1]; pool_idx = d.train_pool
    if spec["crop"]:
        n = x.shape[0]; img = x.reshape(n, 28, 28)[:, 4:24, 4:24]
        p = spec["pool"]
        if p > 1:
            img = img.reshape(n, 20 // p, p, 20 // p, p).mean((2, 4))
        x = img.reshape(n, -1)
    rng = np.random.default_rng(DATA_SEED)
    idx = np.sort(np.concatenate([rng.choice(pool_idx[y[pool_idx] == c], PER_CLASS, replace=False) for c in range(10)]))
    s = np.where(x[idx] > THRESHOLD, 1.0, -1.0).astype(np.float64)
    assert s.shape[1] == spec["n_v"], (name, s.shape)
    return dict(spins=s, indices=idx, labels=y[idx])


def visible_pattern(spins):
    """(xi, u): the top eigenvector of <x x^T> with the sign of the data mean, xi normalized to mean square 1, u = xi / sqrt(N_v)."""
    M = spins.T @ spins / spins.shape[0]
    w, V = np.linalg.eigh(M); u = V[:, -1]
    if u @ spins.mean(0) < 0:
        u = -u
    return u * np.sqrt(len(u)), u


def hidden_pattern(n_h):
    """The a-priori hidden pattern: the N_h quantiles of a standard normal (the hidden singular vector grows along W0^T u, a Gaussian vector),
    normalized to mean square 1."""
    from scipy.stats import norm
    z = norm.ppf((np.arange(n_h) + 0.5) / n_h)
    return z / np.sqrt((z ** 2).mean())
