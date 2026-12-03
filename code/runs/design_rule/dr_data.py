"""Task e4-design-rule (copy of htc_data, test draw seed 20261203): data sets with a held-out split.

MNIST, Fashion-MNIST and KMNIST, the full 28x28 frame area-resampled to n x n (e4b2_data.area_matrix), pixels / 255, threshold 0.5 -> +-1.
A class-balanced draw of 600 images per class from the 60000 training images (numpy default_rng(seed)), then 500 per class for training
and 100 per class held out (a stratified split with the same generator). Development sets use DEV_SEED, the declared test sets TEST_SEED.
Name rule: <dataset><n>_<role>, role dev or test, e.g. fashion14_dev, kmnist12_test. Stored as <name>.npz (spins, labels, indices: the
5000 training images) and <name>_ho.npz (the 1000 held-out images).
"""
from __future__ import annotations

import gzip
import os
import sys
from pathlib import Path

import numpy as np

DEV_SEED = 20261129
TEST_SEED = 20261203
TST2_SEED = 20261205      # second declared round (new draw)
PER_CLASS = 600
HELD = 100
THRESHOLD = 0.5
RAW = Path(os.environ.get("HTC_RAW", "e4-third-dataset/raw"))


def area_matrix(n_in, n_out):
    s = n_in / n_out
    A = np.zeros((n_out, n_in))
    for i in range(n_out):
        lo, hi = i * s, (i + 1) * s
        for k in range(n_in):
            A[i, k] = max(0.0, min(hi, k + 1) - max(lo, k))
    return A / s


def _idx3(p):
    b = gzip.open(p, "rb").read()
    n = int.from_bytes(b[4:8], "big"); r = int.from_bytes(b[8:12], "big"); c = int.from_bytes(b[12:16], "big")
    return np.frombuffer(b, dtype=np.uint8, offset=16).reshape(n, r, c)


def _idx1(p):
    return np.frombuffer(gzip.open(p, "rb").read(), dtype=np.uint8, offset=8)


def load_raw(kind):
    if kind == "kmnist":
        return _idx3(RAW / "kmnist" / "train-images-idx3-ubyte.gz").astype(np.float64) / 255.0, _idx1(RAW / "kmnist" / "train-labels-idx1-ubyte.gz").astype(int)
    if kind == "mnist":
        z = np.load(Path.home() / ".keras/datasets/mnist.npz")
        return z["x_train"].astype(np.float64) / 255.0, z["y_train"].astype(int)
    if kind == "fashion":
        d = Path("datasets/fashion_mnist/raw")
        return _idx3(d / "train-images-idx3-ubyte.gz").astype(np.float64) / 255.0, _idx1(d / "train-labels-idx1-ubyte.gz").astype(int)
    raise KeyError(kind)


def parse(name):
    base, role = name.rsplit("_", 1)
    kind = base.rstrip("0123456789"); n = int(base[len(kind):])
    return kind, n, role


def build(name):
    kind, n, role = parse(name)
    seed = {"dev": DEV_SEED, "test": TEST_SEED, "tst2": TST2_SEED}[role]
    x, y = load_raw(kind)
    rng = np.random.default_rng(seed + 17 * n + {"mnist": 1, "fashion": 2, "kmnist": 3}[kind])
    tr, ho = [], []
    for c in range(10):
        idx = rng.choice(np.where(y == c)[0], PER_CLASS, replace=False)
        ho.append(idx[:HELD]); tr.append(idx[HELD:])
    tr = np.sort(np.concatenate(tr)); ho = np.sort(np.concatenate(ho))
    A = area_matrix(28, n)

    def conv(idx):
        img = np.einsum("ik,nkl,jl->nij", A, x[idx], A)
        return np.where(img.reshape(len(idx), -1) > THRESHOLD, 1.0, -1.0)
    return dict(spins=conv(tr), labels=y[tr], indices=tr), dict(spins=conv(ho), labels=y[ho], indices=ho)


def spec(name):
    kind, n, role = parse(name)
    return dict(kind=kind, n=n, role=role, n_v=n * n)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for nm in sys.argv[2:]:
        a, b = build(nm)
        np.savez(out / f"{nm}.npz", **a); np.savez(out / f"{nm}_ho.npz", **b)
        print("built", nm, a["spins"].shape, b["spins"].shape, "mean spin", round(a["spins"].mean(), 3), flush=True)
