"""Reader of the per-seed training records <run>.csv.gz (data/v8_logistic/curves) used by Figs. 1 and 2.
"""
import csv
import gzip
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "data" / "v8_logistic" / "curves"
SRC_TXT = "data/v8_logistic/curves/<run>.csv.gz"
COLS = ("step", "weff_u1", "mabs_u1", "mabsh_u1", "chiabs_u1", "chiabsh_u1", "sig_dE_h")


def load(run, nv=196, nh=784):
    rows = list(csv.DictReader(gzip.open(SRC / f"{run}.csv.gz", "rt")))
    d = {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]) for k in COLS}
    ok = np.isfinite(d["mabs_u1"])
    d = {k: v[ok] for k, v in d.items()}
    return dict(step=d["step"], gain=d["weff_u1"] ** 2, weff=d["weff_u1"],
                mv=d["mabs_u1"] * np.sqrt(nv), mh=d["mabsh_u1"] * np.sqrt(nh),       # alignment |cos| with the pattern, 0 to 1
                cv=d["chiabs_u1"] * nv, ch=d["chiabsh_u1"] * nh,                       # connected susceptibility, as chiv, chih of the v52 data
                Q=-d["sig_dE_h"])                                                     # heat per sweep into the hidden bath


def seeds(arm, nh=784, data="mnist14", nv=196):
    return [load(f"{data}_{arm}_nh{nh}_s{s}", nv, nh) for s in range(3)]


def stack(R, key):
    """Mean, min, max over seeds on the first seed's step grid (all seeds share it; checked)."""
    st = R[0]["step"]
    for r in R[1:]:
        assert np.array_equal(r["step"], st)
    A = np.array([r[key] for r in R])
    return st, A.mean(0), A.min(0), A.max(0)
