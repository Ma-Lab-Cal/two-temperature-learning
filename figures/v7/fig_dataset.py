"""Data set switch for Figs. 1 and 2 (default data/v8_logistic, the logistic MNIST machine).

Select another directory with --data <dir> or the environment variable E4_FIG_DATA=<dir>. Files read from <dir>:
  run_m14_rbm_y1.npz          learned pattern over training
  general2t_curves.json       step, weff, chiv, chih for every grid run and seed
  curves/<run>.csv.gz         per-seed training records
  own_size.json               peak chi of each layer per machine
"""
import os
from pathlib import Path

PAPERS = Path(__file__).resolve().parents[2]
REPO = PAPERS.parent
DEFAULT = PAPERS / "data" / "v8_logistic"
DEFAULT_CSV = DEFAULT / "curves"
DEFAULT_OWN = DEFAULT / "own_size.json"
OWN_SHAPES = [(196, 196), (196, 784), (196, 3136), (784, 196)]   # Fig. 3c machines (N_v, N_h); the last is the swap


def own_keys(machines):
    """The own_size.json key of each Fig. 3c machine: the two-temperature RBM row of that shape (probit 'dense|<nv>_<nh>|2t', logistic
    'slow|<nv>_<nh>|2t_logistic'); circuit (rkm) rows are never used."""
    out = []
    for nv, nh in OWN_SHAPES:
        ks = [k for k in machines if f"|{nv}_{nh}|" in k and "|2t" in k]
        if len(ks) != 1:
            raise SystemExit("fig_dataset: own_size.json has %d two-temperature rows for %d x %d: %s" % (len(ks), nv, nh, ks))
        out.append(ks[0])
    return out

DATA = CSV = OWN = None
LAW = "probit"


def rel(p):
    p = Path(p)
    if "/data/" in str(p):                       # a data set of this repository (worktree or primary checkout)
        return "data/" + str(p).split("/data/", 1)[1]
    for base, pre in ((PAPERS, ""),):
        try:
            return pre + str(p.resolve().relative_to(base.resolve()))
        except ValueError:
            pass
    return str(p)


def configure(path=None):
    """Point every reader at one data directory; returns it."""
    global DATA, CSV, OWN, LAW
    DATA = Path(path or os.environ.get("E4_FIG_DATA") or DEFAULT).resolve()
    default = DATA == DEFAULT.resolve()
    CSV = next((DATA / d for d in ("general2t_curves", "curves") if (DATA / d).is_dir()), DATA / "curves") if not default else DEFAULT_CSV
    OWN = DATA / "own_size.json" if (DATA / "own_size.json").exists() or not default else DEFAULT_OWN
    LAW = os.environ.get("E4_FIG_LAW") or ("logistic" if "logistic" in DATA.name else "probit")
    missing = [str(p) for p in (DATA / "run_m14_rbm_y1.npz", DATA / "general2t_curves.json", CSV, OWN) if not p.exists()]
    if missing:
        raise SystemExit("fig_dataset: data set %s lacks: %s" % (DATA, ", ".join(missing)))
    import style as V6                  # the v52 readers (npz, general2t_curves) read V6.DATA at call time
    V6.DATA = DATA
    import fig_runex_data as R
    R.SRC = CSV
    R.SRC_TXT = rel(CSV) + "/<run>.csv.gz"
    print("fig_dataset: %s (%s noise law); records %s; own size %s" % (rel(DATA), LAW, rel(CSV), rel(OWN)))
    return DATA


def from_argv():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="data directory (default data/v52, or $E4_FIG_DATA)")
    return configure(ap.parse_args().data)
