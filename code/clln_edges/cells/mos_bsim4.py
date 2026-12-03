"""Cell C: PTM 65 nm BSIM4 nMOS (device_model/bsim4_ptm_65nm.lib, valid 0 to 1 V),
a = drain, b = source, gate = knob theta in [0, 1] V, body to ground. Real subthreshold
conduction. No analytic law: the cell reads a surface tabulated from ngspice
(clln_edges/spice/tabulate_cell.py) through TorchIVSurface. The default surface
bsim4_ptm65_bground.npz is resolved by clln_edges.paths.resolve_surface ($CLLN_EDGES_SURFACES, then
<results>/surfaces, then the artifact root, then the packaged coarse small_bsim4_ptm65_bground.npz,
which is for smoke tests only, not for parity claims); one log line names the chosen file.
Local rule: the paper's dV^2 proxy on the drain-source drop.
"""
from __future__ import annotations

from pathlib import Path

import torch

from clln_edges.cells.base import Cell
from clln_edges.cells.spice_specs import bsim4_spec
from clln_edges.cells.surface import load_surface
from clln_edges.paths import resolve_surface

PKG_DATA = Path(__file__).resolve().parent / "data"


def surface_name(body: str = "ground") -> str:
    return f"bsim4_ptm65_b{body}.npz"


def default_surface_path(body: str = "ground") -> Path:
    return resolve_surface(surface_name(body))[0]


def dense_surface_available(body: str = "ground") -> bool:
    """False when only the packaged coarse surface resolves (parity tests skip then)."""
    return resolve_surface(surface_name(body), log=False)[1] != "packaged"


class MosBsim4Cell(Cell):
    name = "mos_bsim4"
    reciprocal = False
    rule = "dv2"
    n_internal = 0

    def __init__(self, body: str = "ground", surface=None, device="cpu", dtype=torch.float64,
                 theta_lo: float = 0.0, theta_hi: float = 1.0, transform: str = "linear"):
        self.transform = transform
        assert body == "ground", "only body=ground is tabulated for M0"
        self.body = body
        self.surface_path = Path(surface) if surface else default_surface_path(body)
        self.surf = load_surface(self.surface_path, device=device, dtype=dtype, transform=transform)
        self.theta_lo, self.theta_hi = float(theta_lo), float(theta_hi)
        self.params = {"body": body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi, "transform": transform}
        self.operating_range = {"va": (self.surf.lo[0], self.surf.hi[0]), "vb": (self.surf.lo[1], self.surf.hi[1]),
                                "theta": (self.surf.lo[2], self.surf.hi[2])}

    def to(self, device, dtype=torch.float64):
        self.surf = load_surface(self.surface_path, device=device, dtype=dtype, transform=self.transform)
        return self

    def current(self, va, vb, theta):
        Ia, Ib = self.surf.currents(va, vb, theta)
        return 0.5 * (Ia + Ib)

    def terminal_currents(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        Ia, Ib = self.surf.currents(va, vb, theta)
        return Ia, Ib, None

    def didv(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        Ia, Ib = self.surf.currents(va, vb, theta)
        daa, dab, dba, dbb = self.surf.derivs(va, vb, theta)
        return Ia, Ib, daa, dab, dba, dbb, None

    def dI_dtheta(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        """dI/dtheta (mean of the two terminals) from the surface's tabulated central differences along theta: the local ingredient of the
        cell-specific rule (rules.dith_update; edge screen 1, candidate C4, the subthreshold knob range)."""
        da, db = self.surf.dI_dtheta(va, vb, theta)
        return 0.5 * (da + db), None

    def spice_spec(self):
        return bsim4_spec(self.body, self.theta_lo, self.theta_hi)
