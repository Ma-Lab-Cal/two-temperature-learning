"""Synthetic family F (probe only) and the plain linear resistor cell.

I = w * F_beta(dv), dv = V_a - V_b, knob w >= 0 (siemens-like). Every member is increasing in
dv, so the co-content Phi = w * calF(dv) is convex and the exact rule is
delta w = -gamma [calF(dv_C) - calF(dv_F)] (RESEARCH_PLAN.md section 4.1):
  resistor  F = dv               calF = dv^2/2            (the PNAS rule)
  tanh      F = tanh(b dv)/b     calF = log cosh(b dv)/b^2
  exp       F = (e^{b dv}-1)/b   calF = (e^{b dv} - 1 - b dv)/b^2      (oriented)
  sinh      F = sinh(b dv)/b     calF = (cosh(b dv) - 1)/b^2
  cubic     F = dv + b dv^3      calF = dv^2/2 + b dv^4/4
beta = 1/V0 sets the strength; beta -> 0 recovers the linear resistor for every family.
ngspice runs the same law through a behavioral B source (spice_specs.synthetic_spec).
"""
from __future__ import annotations

import torch

from clln_edges.cells.base import Cell
from clln_edges.cells.spice_specs import synthetic_spec

Tensor = torch.Tensor
FAMILIES = ("resistor", "tanh", "exp", "sinh", "cubic")


def _logcosh(x: Tensor) -> Tensor:
    ax = x.abs()
    return ax + torch.log1p(torch.exp(-2.0 * ax)) - torch.log(torch.tensor(2.0, dtype=x.dtype, device=x.device))


class SyntheticCell(Cell):
    reciprocal = True
    rule = "exact"

    def __init__(self, family: str = "tanh", beta: float = 10.0, w_lo: float = 1e-6, w_hi: float = 1e-1,
                 v_range=(-1.0, 1.0)):
        assert family in FAMILIES, family
        if family == "resistor":
            beta = 0.0
        self.family = family
        self.beta = float(beta)
        self.theta_lo, self.theta_hi = float(w_lo), float(w_hi)
        self.name = "resistor" if family == "resistor" else f"syn_{family}"
        self.params = {"beta": self.beta, "w_lo": self.theta_lo, "w_hi": self.theta_hi}
        self.operating_range = {"va": tuple(v_range), "vb": tuple(v_range), "theta": (w_lo, w_hi)}

    # F and its antiderivative and derivative
    def F(self, dv: Tensor) -> Tensor:
        b = self.beta
        if self.family == "resistor":
            return dv
        if self.family == "tanh":
            return torch.tanh(b * dv) / b
        if self.family == "exp":
            return torch.expm1(b * dv) / b
        if self.family == "sinh":
            return torch.sinh(b * dv) / b
        return dv + b * dv ** 3

    def calF(self, dv: Tensor) -> Tensor:
        b = self.beta
        if self.family == "resistor":
            return 0.5 * dv ** 2
        if self.family == "tanh":
            return _logcosh(b * dv) / b ** 2
        if self.family == "exp":
            return (torch.expm1(b * dv) - b * dv) / b ** 2
        if self.family == "sinh":
            return (torch.cosh(b * dv) - 1.0) / b ** 2
        return 0.5 * dv ** 2 + 0.25 * b * dv ** 4

    def dF(self, dv: Tensor) -> Tensor:
        b = self.beta
        if self.family == "resistor":
            return torch.ones_like(dv)
        if self.family == "tanh":
            return 1.0 / torch.cosh(b * dv) ** 2
        if self.family == "exp":
            return torch.exp(b * dv)
        if self.family == "sinh":
            return torch.cosh(b * dv)
        return 1.0 + 3.0 * b * dv ** 2

    def current(self, va, vb, theta):
        return theta * self.F(va - vb)

    def didv(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        dv = va - vb
        I = theta * self.F(dv)
        g = theta * self.dF(dv)
        return I, I, g, -g, g, -g, None

    def cocontent(self, dv, theta):
        return theta * self.calF(dv)

    def dcocontent_dtheta(self, dv, theta):
        return self.calF(dv)

    def spice_spec(self):
        return synthetic_spec(self.family, self.beta, self.theta_lo, self.theta_hi)


class ResistorCell(SyntheticCell):
    def __init__(self, w_lo: float = 1e-6, w_hi: float = 1e-1, v_range=(-1.0, 1.0)):
        super().__init__("resistor", 0.0, w_lo, w_hi, v_range)


# ---------------------------------------------------------------------------------------
# Per-element family law (run-batched sweeps, clln_edges/runbatch.py): the same F, calF and
# dF as SyntheticCell with the family id and beta given as tensors broadcastable to dv, so
# runs of different families and strengths solve in lockstep. Unselected branches are
# evaluated with a safe beta so no NaN leaks through torch.where into autograd.
# ---------------------------------------------------------------------------------------
FAMILY_ID = {f: i for i, f in enumerate(FAMILIES)}      # resistor 0, tanh 1, exp 2, sinh 3, cubic 4


def _branches(dv: Tensor, beta: Tensor):
    b = torch.where(beta > 0, beta, torch.ones_like(beta))
    return b, b * dv


def family_F(dv: Tensor, fam: Tensor, beta: Tensor) -> Tensor:
    b, x = _branches(dv, beta)
    out = dv
    out = torch.where(fam == 1, torch.tanh(x) / b, out)
    out = torch.where(fam == 2, torch.expm1(x) / b, out)
    out = torch.where(fam == 3, torch.sinh(x) / b, out)
    out = torch.where(fam == 4, dv + beta * dv ** 3, out)
    return out


def family_calF(dv: Tensor, fam: Tensor, beta: Tensor) -> Tensor:
    b, x = _branches(dv, beta)
    out = 0.5 * dv ** 2
    out = torch.where(fam == 1, _logcosh(x) / b ** 2, out)
    out = torch.where(fam == 2, (torch.expm1(x) - x) / b ** 2, out)
    out = torch.where(fam == 3, (torch.cosh(x) - 1.0) / b ** 2, out)
    out = torch.where(fam == 4, 0.5 * dv ** 2 + 0.25 * beta * dv ** 4, out)
    return out


def family_dF(dv: Tensor, fam: Tensor, beta: Tensor) -> Tensor:
    b, x = _branches(dv, beta)
    out = torch.ones_like(dv)
    out = torch.where(fam == 1, 1.0 / torch.cosh(x) ** 2, out)
    out = torch.where(fam == 2, torch.exp(x), out)
    out = torch.where(fam == 3, torch.cosh(x), out)
    out = torch.where(fam == 4, 1.0 + 3.0 * beta * dv ** 2, out)
    return out


def kappa(family: str, beta: float, swing: float = 0.5) -> float:
    """Strength measure of RESEARCH_PLAN.md 4.4: |F''/F'| times the swing, at dv = swing."""
    import math
    b, v = float(beta), float(swing)
    if family == "resistor" or b <= 0:
        return 0.0
    if family == "tanh":
        return 2.0 * b * v * math.tanh(b * v)
    if family == "exp":
        return b * v
    if family == "sinh":
        return b * v * math.tanh(b * v)
    return 6.0 * b * v * v / (1.0 + 3.0 * b * v * v)
