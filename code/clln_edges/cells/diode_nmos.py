"""Cell A: diode from terminal a to internal node m, nMOS (Level-1 ALD1106 card) from m
(drain) to terminal b (source), gate = knob theta, body to ground (default) or to b.

Oriented: forward conduction a -> b only; reverse conduction is the diode's reverse leak.
The SPICE diode law is replicated from ngspice dioload.c (forward exponential, the
-IS(1 + (3 N Vt / (e V))^3) reverse branch, gmin in parallel) including the card's series
resistance RS, so the cell has four internal unknowns u = (V_a', V_m, V_m', V_b'):
  a --RS_diode-- a' --junction-- m --rd-- m' --channel(theta)-- b' --rs-- b
Residuals are the KCL at a', m, m', b' with the simulator shunt g_shunt at each.
Local rule for M0: the dV^2 proxy on the cell drop V_a - V_b (RESEARCH_PLAN.md table).
"""
from __future__ import annotations

import math

import torch

from clln_edges.cells.base import ImplicitCell
from clln_edges.cells.mos_lvl1 import mos1_wrapper_residuals
from clln_edges.cells.spice_specs import DIODE_1N4148, NMOS_LVL1, VT_27C, diode_nmos_spec

Tensor = torch.Tensor
_E = math.e


def diode_junction(vd: Tensor, is_: float, n: float, gmin: float, vt: float = VT_27C) -> Tensor:
    """ngspice DC diode junction current (no breakdown): area 1; `vt` the thermal voltage (27 C by default; a cell at another temperature
    passes vt(T) and its IS(T), cells/thermal.py, task clln-temperature)."""
    vte = n * vt
    x = torch.clamp(vd / vte, max=300.0)
    fwd = is_ * torch.expm1(x) + gmin * vd
    # The reverse branch is selected only for vd < -3 vte; evaluate its argument with vd clamped to that
    # range so the UNSELECTED branch never overflows (a reverse-biased edge whose nMOS is off lets its
    # internal nodes drift to |vd| about 1e-170 V, where (3 vte / vd)^3 is inf and autograd through
    # torch.where turns the Jacobian into NaN although the selected current is finite; E1 bug fix,
    # tests/test_cell_parity.py::test_diode_junction_finite_jacobian_at_tiny_reverse_bias).
    # Selected values are unchanged: for vd < -3 vte the clamp is the identity.
    vd_rev = torch.clamp(vd, max=-3.0 * vte)
    arg = (3.0 * vte / (vd_rev * _E)) ** 3
    rev = -is_ * (1.0 + arg) + gmin * vd
    return torch.where(vd >= -3.0 * vte, fwd, rev)


class DiodeNmosCell(ImplicitCell):
    name = "diode_nmos"
    rule = "dv2"
    n_internal = 4
    vm_index = 1                 # the internal node m (between the diode and the transistor) in u = (V_a', V_m, V_m', V_b'): the transistor's drain side
    gmin: float = 1e-12
    vj_step_max: float = 0.15     # junction-voltage step limit per Newton iteration (V)

    def __init__(self, body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0,
                 v_range=(0.0, 1.2), mos_params=NMOS_LVL1, diode_params=DIODE_1N4148):
        assert body in ("ground", "source")
        self.body = body
        self.p = dict(mos_params)
        self.d = dict(diode_params)
        self.rd = self.p["rsh"] * self.p["nrd"]
        self.rs = self.p["rsh"] * self.p["nrs"]
        self.rsd = self.d["rs"]
        self.theta_lo, self.theta_hi = float(theta_lo), float(theta_hi)
        self.params = {"body": body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}
        self.operating_range = {"va": tuple(v_range), "vb": tuple(v_range), "theta": (theta_lo, theta_hi)}

    def residual(self, u, va, vb, theta, g_shunt):
        vap, vm, vmp, vbp = u[..., 0], u[..., 1], u[..., 2], u[..., 3]
        ij = diode_junction(vap - vm, self.d["is_"], self.d["n"], self.gmin)
        vbody = torch.zeros_like(vb) if self.body == "ground" else vb
        r2, r3, _ = mos1_wrapper_residuals(vm, theta, vb, vmp, vbp, vbody, g_shunt, self.gmin, self.p)
        r0 = (va - vap) / self.rsd - ij - g_shunt * vap
        r1 = ij - (vm - vmp) / self.rd - g_shunt * vm
        return torch.stack([r0, r1, r2, r3], dim=-1)

    def terminals(self, u, va, vb, theta):
        Ia = (va - u[..., 0]) / self.rsd
        Ib = (u[..., 3] - vb) / self.rs
        if self.body == "source":
            _, _, i_bulk = mos1_wrapper_residuals(u[..., 1], theta, vb, u[..., 2], u[..., 3], vb, 0.0, self.gmin, self.p)
            Ib = Ib - i_bulk
        return Ia, Ib

    def initial_u(self, va, vb, theta):
        vm = torch.where(va > vb, torch.maximum(vb, va - 0.5), 0.5 * (va + vb))
        return torch.stack([va, vm, vm, vb], dim=-1)

    def limit_step(self, u, du):
        dvj = (du[..., 0] - du[..., 1]).abs()
        scale = torch.clamp(self.vj_step_max / torch.clamp(dvj, min=1e-30), max=1.0)
        return du * scale.unsqueeze(-1)

    def spice_spec(self):
        return diode_nmos_spec(self.body, self.theta_lo, self.theta_hi)

    def to_params(self):
        return {"body": self.body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}
