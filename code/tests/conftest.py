import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_default_dtype(torch.float64)

XOR_TOPOLOGY = Path(__file__).resolve().parents[1] / "experiments" / "reference" / "xor_topology.npz"


@pytest.fixture(scope="session")
def xor_topology():
    z = np.load(XOR_TOPOLOGY, allow_pickle=True)
    node_map = {str(k): int(v) for k, v in zip(z["node_map_keys"], z["node_map_vals"])}
    return z["edges"], node_map


from clln_edges.cells import cell_cases  # noqa: E402,F401  (shared with experiments/m0_parity.py)


def skip_if_coarse_surface(cell):
    """Cell C parity is only meaningful on the dense surface: skip with the regeneration command when the
    resolution (clln_edges.paths.resolve_surface) fell through to the packaged coarse table."""
    if cell != "mos_bsim4":
        return
    from clln_edges.cells.mos_bsim4 import dense_surface_available, surface_name
    from clln_edges.paths import ARTIFACT_SURFACES_DIR, SURFACES_ENV, resolve_surface, surface_regen_command
    if not dense_surface_available():
        pytest.skip(f"only the packaged coarse BSIM4 surface resolved ({resolve_surface(surface_name(), log=False)[0]}); "
                    f"put the dense surface in $CLLN_EDGES_RESULTS/surfaces, {ARTIFACT_SURFACES_DIR} or ${SURFACES_ENV}, "
                    f"or regenerate it: {surface_regen_command()}")


def pytest_addoption(parser):
    parser.addoption("--ngspice-build", action="store_true", default=False,
                     help="run the ngspice library parity test (marker ngspice_build), outside the fast suite")


def pytest_configure(config):
    config.addinivalue_line("markers", "ngspice_build: patched ngspice build parity (slow, needs CLLN_NGSPICE_LIBRARY); "
                                       "run with -m ngspice_build or --ngspice-build")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--ngspice-build") or "ngspice_build" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="outside the fast suite: run with -m ngspice_build or --ngspice-build")
    for item in items:
        if "ngspice_build" in item.keywords:
            item.add_marker(skip)
