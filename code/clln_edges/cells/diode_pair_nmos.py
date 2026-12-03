"""Cell B: anti-parallel 1N4148 diode pair between terminal a and internal node m, nMOS (Level-1
ALD1106 card) from m (drain) to terminal b (source), gate = knob theta, body to ground.
The bidirectional version of cell A (RESEARCH_PLAN.md section 5, row B).

Orientation convention: an edge's current flows a -> b; the diode pair sits on the a side and the
nMOS on the b side of the cell, so the cell is NOT a symmetric two-terminal element:
  a --RS-- a1' --D1 junction--> m           (D1: anode a, cathode m, conducts a -> m)
  a <--D2 junction-- m2' --RS-- m           (D2: anode m, cathode a, conducts m -> a)
  m --rd-- m' --channel(theta)-- b' --rs-- b
Five internal unknowns u = (V_a1', V_m, V_m2', V_m', V_b'); residuals are the KCL at those nodes
with the simulator shunt g_shunt at each, exactly as ngspice loads the subcircuit (each diode's RS
creates its own internal node on the anode side, `dioload.c`).

Odd or not (measured, results/e1c_cellB/cell_parity/oddness.json): the diode pair is exactly odd in
its own drop and the Level-1 channel with the body at ground is exactly antisymmetric under the
drain-source exchange (mos1load.c swaps the roles for V_ds < 0), but the gate is referenced to
GROUND, so the channel's V_gs is theta - V_b when current flows a -> b (b is the source) and
theta - V_m when it flows b -> a (m, one diode drop above a, is the source). The cell law therefore
satisfies I(va, vb) = -I(vb, va) only up to that gate-overdrive shift (plus the rd != rs and body
junction asymmetries of the card); the anti-parallel pair makes the cell bidirectional, not odd.
Local rule: the dV^2 proxy on the cell drop V_a - V_b, as cell A.
"""
from __future__ import annotations

import torch

from clln_edges.cells.base import ImplicitCell
from clln_edges.cells.diode_nmos import diode_junction
from clln_edges.cells.mos_lvl1 import mos1_wrapper_residuals
from clln_edges.cells.spice_specs import DIODE_1N4148, NMOS_LVL1, diode_pair_nmos_spec

Tensor = torch.Tensor


class DiodePairNmosCell(ImplicitCell):
    name = "diode_pair_nmos"
    rule = "dv2"
    n_internal = 5
    gmin: float = 1e-12
    vj_step_max: float = 0.15     # junction-voltage step limit per Newton iteration (V), as cell A

    def __init__(self, body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0,
                 v_range=(0.0, 2.2), mos_params=NMOS_LVL1, diode_params=DIODE_1N4148):
        assert body == "ground", "cell B is specified with the body at ground"
        self.body = body
        self.p = dict(mos_params)
        self.d = dict(diode_params)
        self.rd = self.p["rsh"] * self.p["nrd"]
        self.rs = self.p["rsh"] * self.p["nrs"]
        self.rsd = self.d["rs"]
        self.theta_lo, self.theta_hi = float(theta_lo), float(theta_hi)
        self.params = {"body": body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}
        self.operating_range = {"va": tuple(v_range), "vb": tuple(v_range), "theta": (theta_lo, theta_hi)}

    def _junctions(self, u, va):
        ij1 = diode_junction(u[..., 0] - u[..., 1], self.d["is_"], self.d["n"], self.gmin)   # a1' -> m
        ij2 = diode_junction(u[..., 2] - va, self.d["is_"], self.d["n"], self.gmin)          # m2' -> a
        return ij1, ij2

    def residual(self, u, va, vb, theta, g_shunt):
        va1p, vm, vm2p, vmp, vbp = u[..., 0], u[..., 1], u[..., 2], u[..., 3], u[..., 4]
        ij1, ij2 = self._junctions(u, va)
        vbody = torch.zeros_like(vb)
        r3, r4, _ = mos1_wrapper_residuals(vm, theta, vb, vmp, vbp, vbody, g_shunt, self.gmin, self.p)
        r0 = (va - va1p) / self.rsd - ij1 - g_shunt * va1p
        r1 = ij1 - (vm - vm2p) / self.rsd - (vm - vmp) / self.rd - g_shunt * vm
        r2 = (vm - vm2p) / self.rsd - ij2 - g_shunt * vm2p
        return torch.stack([r0, r1, r2, r3, r4], dim=-1)

    def terminals(self, u, va, vb, theta):
        _, ij2 = self._junctions(u, va)
        Ia = (va - u[..., 0]) / self.rsd - ij2
        Ib = (u[..., 4] - vb) / self.rs
        return Ia, Ib

    def initial_u(self, va, vb, theta):
        vm = torch.where(va > vb, torch.maximum(vb, va - 0.5), torch.minimum(vb, va + 0.5))
        return torch.stack([va, vm, vm, vm, vb], dim=-1)

    def limit_step(self, u, du):
        dvj = torch.maximum((du[..., 0] - du[..., 1]).abs(), du[..., 2].abs())
        scale = torch.clamp(self.vj_step_max / torch.clamp(dvj, min=1e-30), max=1.0)
        return du * scale.unsqueeze(-1)

    def spice_spec(self):
        return diode_pair_nmos_spec(self.body, self.theta_lo, self.theta_hi)

    def to_params(self):
        return {"body": self.body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}
