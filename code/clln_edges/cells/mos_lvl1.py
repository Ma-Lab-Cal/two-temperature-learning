"""The paper's nMOS edge on the ALD1106 Level-1 card (SPICE mos1 law, replicated exactly).

Terminals: a = drain, b = source; knob theta = gate voltage referenced to ground; body to
ground (default) or to the source terminal. The Level-1 (Shichman-Hodges) channel law from
ngspice mos1load.c with body effect (gamma, phi), channel-length modulation (lambda), the
drain/source role swap for V_ds < 0, and the series resistances rd = rsh*nrd, rs = rsh*nrs
that the card implies (they create two internal nodes, drain' and source', exactly as in
ngspice). No subthreshold conduction (hard cutoff at vgst <= 0). The bulk-drain and
bulk-source junctions are included as ngspice loads them: for reverse bias a conductance
IS/vt + gmin, for forward bias IS (e^{v/vt} - 1) + gmin v (measured: with body = source and
V_a < V_b the bulk-drain junction is a forward-biased parasitic diode from b to a).

Local rule: the paper's dV^2 proxy on the drain-source drop (Methods, eq. methods-local-update).
"""
from __future__ import annotations

import math

import torch

from clln_edges.cells.base import ImplicitCell
from clln_edges.cells.spice_specs import NMOS_LVL1, VT_27C, mos_lvl1_spec

Tensor = torch.Tensor


def mos1_junction(vbx: Tensor, is_: float, gmin: float, vt: float = VT_27C) -> Tensor:
    """Bulk-to-node junction current of the Level-1 model (mos1load.c), A, positive from bulk
    into the node. Reverse: (IS/vt + gmin) v; forward: IS expm1(v/vt) + gmin v. `vt`: the thermal voltage (27 C by default;
    a cell at another temperature passes vt(T) and IS(T), cells/thermal.py)."""
    x = torch.clamp(vbx / vt, max=300.0)
    fwd = is_ * torch.expm1(x) + gmin * vbx
    rev = (is_ / vt + gmin) * vbx
    return torch.where(vbx > 0, fwd, rev)


def mos1_wrapper_residuals(va, vg, vb, vdp, vsp, vbody, g_shunt, gmin, p=NMOS_LVL1):
    """KCL residuals at the drain' and source' internal nodes of NMOSWRAP (a = external
    drain terminal, b = external source terminal) and the bulk currents. Returns
    (r_dp, r_sp, i_bulk) with i_bulk the total current the bulk terminal injects into the
    device (it returns through the bulk terminal: ground, or terminal b when body = source)."""
    rd = p["rsh"] * p["nrd"]; rs = p["rsh"] * p["nrs"]
    ich = mos1_channel(vdp, vg, vsp, vbody, p)
    c_bd = mos1_junction(vbody - vdp, p["is_"], gmin)
    c_bs = mos1_junction(vbody - vsp, p["is_"], gmin)
    r_dp = (va - vdp) / rd - ich - g_shunt * vdp + c_bd
    r_sp = ich - (vsp - vb) / rs - g_shunt * vsp + c_bs
    return r_dp, r_sp, c_bd + c_bs


def mos1_channel(vd: Tensor, vg: Tensor, vs: Tensor, vb: Tensor, p=NMOS_LVL1) -> Tensor:
    """Intrinsic drain-to-source current of the Level-1 model (both modes), A."""
    beta = p["kp"] * p["w"] / p["l"]
    gamma, phi, lam, vto = p["gamma"], p["phi"], p["lambda_"], p["vto"]
    vds = vd - vs
    fwd = vds >= 0
    vgx = torch.where(fwd, vg - vs, vg - vd)
    vbx = torch.where(fwd, vb - vs, vb - vd)
    vdsx = vds.abs()
    sphi = math.sqrt(phi)
    sarg_neg = torch.sqrt(torch.clamp(phi - vbx, min=1e-30))
    sarg_pos = torch.clamp(sphi - vbx / (2.0 * sphi), min=0.0)
    sarg = torch.where(vbx <= 0, sarg_neg, sarg_pos)
    von = (vto - gamma * sphi) + gamma * sarg
    vgst = vgx - von
    betap = beta * (1.0 + lam * vdsx)
    i_sat = 0.5 * betap * vgst * vgst
    i_lin = betap * vdsx * (vgst - 0.5 * vdsx)
    i = torch.where(vgst <= 0, torch.zeros_like(vgst), torch.where(vgst <= vdsx, i_sat, i_lin))
    return torch.where(fwd, i, -i)


class MosLvl1Cell(ImplicitCell):
    """u = (V_drain', V_source'); residuals are the KCL at the two internal nodes."""
    name = "mos_lvl1"
    rule = "dv2"
    n_internal = 2
    gmin: float = 1e-12

    def __init__(self, body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0,
                 v_range=(0.0, 1.2), params=NMOS_LVL1):
        assert body in ("ground", "source")
        self.body = body
        self.p = dict(params)
        self.rd = self.p["rsh"] * self.p["nrd"]
        self.rs = self.p["rsh"] * self.p["nrs"]
        self.theta_lo, self.theta_hi = float(theta_lo), float(theta_hi)
        self.params = {"body": body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}
        self.operating_range = {"va": tuple(v_range), "vb": tuple(v_range), "theta": (theta_lo, theta_hi)}

    def _vbody(self, u, vb):
        return torch.zeros_like(vb) if self.body == "ground" else vb

    def residual(self, u, va, vb, theta, g_shunt):
        r0, r1, _ = mos1_wrapper_residuals(va, theta, vb, u[..., 0], u[..., 1], self._vbody(u, vb),
                                           g_shunt, self.gmin, self.p)
        return torch.stack([r0, r1], dim=-1)

    def terminals(self, u, va, vb, theta):
        Ia = (va - u[..., 0]) / self.rd
        Ib = (u[..., 1] - vb) / self.rs
        if self.body == "source":
            _, _, i_bulk = mos1_wrapper_residuals(va, theta, vb, u[..., 0], u[..., 1], vb, 0.0, self.gmin, self.p)
            Ib = Ib - i_bulk
        return Ia, Ib

    def initial_u(self, va, vb, theta):
        return torch.stack([va, vb], dim=-1)

    def spice_spec(self):
        return mos_lvl1_spec(self.body, self.theta_lo, self.theta_hi)

    def to_params(self):
        return {"body": self.body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}
