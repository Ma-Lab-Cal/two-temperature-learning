"""Candidate C5 (edge screen 1, results/edge_screen_1): a Level-1 MOS diode (gate tied to drain) in series with the knob nMOS.

  a --rd-- a' --channel(gate = a)-- s1' --rs-- m --rd-- m' --channel(gate = theta)-- b' --rs-- b
Two ALD1106 Level-1 devices (NMOSWRAP, the paper's card with its series resistances rd = rsh nrd and rs = rsh nrs), bodies at
ground: the first has its gate tied to its own drain terminal a, so it conducts a -> m only when V_a exceeds V_m by its
threshold (0.75 V at zero source-body bias, more with the body effect) and then as a square law, I = beta/2 (V_a - V_m - V_t)^2
(1 + lambda V_ds), always in saturation; reverse it is off (the Level-1 law swaps roles and the gate sits at the source). The
second is cell A's knob device. Physics: the same one-way composition as cell A (a rectifier in series with a gate-set
channel) with a square-law rectifier in place of the exponential diode: if this cell reaches cell A's ceiling, cell A's edge
does not need the exponential, any convex one-way law will do; if it falls to the nMOS ceiling, the exponential is what
cell A adds. Five internal unknowns u = (V_a', V_s1', V_m, V_m', V_b'), the exact ImplicitCell machinery (autograd
Jacobian, damped Newton, one-step IFT), dI/dtheta by autograd through the IFT path (Cell.dI_dtheta), so the cell-specific
rule applies. Registry name `mosdiode_nmos` (param body, ground only); SPICE spec spice_specs.mosdiode_nmos_spec.
"""
from __future__ import annotations

import torch

from clln_edges.cells.base import ImplicitCell
from clln_edges.cells.mos_lvl1 import mos1_wrapper_residuals
from clln_edges.cells.spice_specs import NMOS_LVL1, mosdiode_nmos_spec

Tensor = torch.Tensor


class MosDiodeNmosCell(ImplicitCell):
    name = "mosdiode_nmos"
    rule = "dv2"
    n_internal = 5
    gmin: float = 1e-12

    def __init__(self, body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0, v_range=(0.0, 3.5), params=NMOS_LVL1):
        assert body == "ground", "C5 is gated with the bodies at ground (the ALD1106 array's common substrate)"
        self.body = body
        self.p = dict(params)
        self.rd = self.p["rsh"] * self.p["nrd"]
        self.rs = self.p["rsh"] * self.p["nrs"]
        self.theta_lo, self.theta_hi = float(theta_lo), float(theta_hi)
        self.params = {"body": body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}
        self.operating_range = {"va": tuple(v_range), "vb": tuple(v_range), "theta": (theta_lo, theta_hi)}

    def residual(self, u, va, vb, theta, g_shunt):
        vap, vs1p, vm, vmp, vbp = (u[..., k] for k in range(5))
        vbody = torch.zeros_like(vb)
        r0, r1, _ = mos1_wrapper_residuals(va, va, vm, vap, vs1p, vbody, g_shunt, self.gmin, self.p)       # the MOS diode: gate = terminal a
        r3, r4, _ = mos1_wrapper_residuals(vm, theta, vb, vmp, vbp, vbody, g_shunt, self.gmin, self.p)     # the knob device
        r2 = (vs1p - vm) / self.rs - (vm - vmp) / self.rd - g_shunt * vm
        return torch.stack([r0, r1, r2, r3, r4], dim=-1)

    def terminals(self, u, va, vb, theta):
        return (va - u[..., 0]) / self.rd, (u[..., 4] - vb) / self.rs

    def initial_u(self, va, vb, theta):
        vm = torch.where(va > vb, torch.maximum(vb, va - 1.2), 0.5 * (va + vb))
        return torch.stack([va, vm, vm, vm, vb], dim=-1)

    def spice_spec(self):
        return mosdiode_nmos_spec(self.body, self.theta_lo, self.theta_hi)

    def to_params(self):
        return dict(self.params)
