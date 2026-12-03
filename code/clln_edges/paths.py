"""Path resolution shared by every experiment script (torch-free).

The results root is `CLLN_EDGES_RESULTS` when set, otherwise `<repo>/results`. Later
campaigns point the variable at a durable location; nothing else in the package hardcodes
a results path.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEVICE_MODEL_DIR = Path(__file__).resolve().parent / "device_model"
NMOS_LVL1_LIB = DEVICE_MODEL_DIR / "nmos_lvl1_ald1106.lib"
BSIM4_PTM65_LIB = DEVICE_MODEL_DIR / "bsim4_ptm_65nm.lib"


def results_root() -> Path:
    env = os.environ.get("CLLN_EDGES_RESULTS")
    root = Path(env).expanduser() if env else REPO_ROOT / "results"
    root.mkdir(parents=True, exist_ok=True)
    return root


def results_dir(exp_id: str) -> Path:
    d = results_root() / exp_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def surfaces_dir() -> Path:
    """Where regenerated (large) tabulated surfaces live; small ones ship in the package."""
    d = results_root() / "surfaces"
    d.mkdir(parents=True, exist_ok=True)
    return d


# Tabulated surfaces (large, git-ignored) are resolved in this order; the first existing file wins:
#   1. $CLLN_EDGES_SURFACES/<name>            explicit override for one process
#   2. <results>/surfaces/<name>              this checkout's regenerated surface
#   3. ~/clln-edges-artifacts/surfaces/<name>   durable artifact root shared by every checkout
#   4. the packaged coarse small_<name> inside clln_edges/cells/data (smoke tests only, never parity claims)
SURFACES_ENV = "CLLN_EDGES_SURFACES"
ARTIFACT_SURFACES_DIR = Path(str(Path.home()) + "/clln-edges-artifacts/surfaces")
PACKAGED_SURFACES_DIR = Path(__file__).resolve().parent / "cells" / "data"
SURFACE_SOURCES = ("env", "results", "artifacts", "packaged")
_SURFACE_LOGGED: set = set()


def surface_candidates(name: str) -> list:
    """(source label, path) pairs in resolution order for a surface file name such as
    'bsim4_ptm65_bground.npz'; the packaged candidate is small_<name>."""
    out = []
    env = os.environ.get(SURFACES_ENV)
    if env:
        out.append(("env", Path(env).expanduser() / name))
    out.append(("results", results_root() / "surfaces" / name))
    out.append(("artifacts", ARTIFACT_SURFACES_DIR / name))
    out.append(("packaged", PACKAGED_SURFACES_DIR / f"small_{name}"))
    return out


def resolve_surface(name: str, log: bool = True):
    """Return (path, source) for the first existing candidate; prints one line per process and
    name saying which file was chosen (source in SURFACE_SOURCES)."""
    for source, path in surface_candidates(name):
        if path.exists():
            key = (name, str(path))
            if log and key not in _SURFACE_LOGGED:
                _SURFACE_LOGGED.add(key)
                print(f"[clln_edges.surfaces] {name}: {path} ({source})", flush=True)
            return path, source
    raise FileNotFoundError(f"no surface {name} in any of {[str(p) for _, p in surface_candidates(name)]}")


def surface_regen_command(name: str = "bsim4_ptm65_bground.npz") -> str:
    """The command that regenerates the dense BSIM4 surface at the artifact root (about 5 minutes, one core)."""
    return ("python -m clln_edges.spice.tabulate_cell --cell mos_bsim4 "
            f"--n-va 201 --n-vb 401 --n-theta 401 --out {ARTIFACT_SURFACES_DIR / name}")


# Raw datasets of the applications (task clln-e2-foundations, 2026-10-10): the UCI gas drift set, the smart pixel set, MIT-BIH, Wave_clus.
# They are never in the repository; `clln_edges/data_apps.py` reads them from $CLLN_EDGES_DATASETS when set, else the durable artifact root
# below (one subfolder per dataset, the raw archives under <dataset>/raw with their sha256 in checksums.txt, the compact caches beside them).
DATASETS_ENV = "CLLN_EDGES_DATASETS"
ARTIFACT_DATASETS_DIR = Path(str(Path.home()) + "/clln-edges-artifacts/datasets")


def datasets_root() -> Path:
    env = os.environ.get(DATASETS_ENV)
    return Path(env).expanduser() if env else ARTIFACT_DATASETS_DIR


def dataset_dir(name: str) -> Path:
    """<datasets root>/<name>; does not create it (a missing dataset is reported by the loader with its download command)."""
    return datasets_root() / name
