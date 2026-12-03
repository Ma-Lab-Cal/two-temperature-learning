"""Cell E: OTA transconductance cell (RESEARCH_PLAN.md section 5, row E), built from the Level-1
ALD1107 pMOS and ALD1106 nMOS cards only (docs/NGSPICE_COST.md 3.3 rules out BJT edges).

Topology (15 transistors, 7 internal nodes; the same wiring in spice_specs.ota_pmos_spec):
  pMOS input pair MP1 (gate = terminal a) and MP2 (gate = terminal b), sources at the tail node t;
  tail pMOS MT from the 5 V rail to t, its gate the single knob theta (it sets the tail current
  w = I_tail); the pair's drain currents I1 (MP1) and I2 (MP2) flow into the nMOS diodes MN1 and MN3;
  MN2 (gate n1) sinks a copy of I1 from terminal b and MN4 (gate n2) sinks a copy of I2 from a;
  MN1C and MN3C copy I1 and I2 through the cascodes MC1 and MC3 (gates at the fixed 2.3 V bias
  vcasc_e) into the pMOS diodes MP1D and MP3D, whose outputs MP2O and MP4O source I1 into a and I2
  into b. Net current into b: I2 - I1; out of a: I2 - I1. The pair's gates draw no DC current, so
  the cell is a floating controlled current source between a and b:
  I(a -> b) = I2 - I1 = F(V_a - V_b; w), odd and saturating at +-w (the square-law pair's law,
  linear range v_s = sqrt(2 w / beta_p)); a pMOS pair because the network's nodes live in [0, 2 V]
  and a pMOS pair conducts at any gate voltage below VDD - 1.2 V (an nMOS pair is dead when both
  gates sit below about 1 V, which half of the complementary inputs do). The cascodes exist because
  the ALD1106 card's channel-length modulation (lambda 0.2 per V) makes an uncascoded copy at 4 V
  drain-source 1.5x its 1 V diode reference (measured: 0.4 w pushed into every node at zero drop);
  with the cascode the copies' drain-source voltage tracks the diodes' within a few tenths of a volt.
  Bodies: nMOS to ground, pMOS to the rail (ngspice loads both junction pairs with IS and gmin;
  replicated here).
  The nMOS devices of this cell carry no series resistance (the ALD1106 card's rsh with nrd = nrs = 0;
  at the cell's currents the wrapper's 73 ohm would drop a few mV, about 1 percent of the overdrive,
  and would add 16 internal nodes per edge; measured in results/e1d_cellE/cell_parity/rsh_check.json).
  The pMOS wrapper is the lab's drive-matched sizing (W/L 110.6/10, beta_p = kp W/L equal to the
  nMOS beta) so the mirrors' overdrives match.

Internal unknowns u = (V_t, V_n1, V_n2, V_x1, V_x2, V_p1, V_p2); residuals are the KCL at those nodes with the
simulator shunt g_shunt at each, exactly as ngspice loads the subcircuit. The pMOS law is the nMOS
Level-1 law on negated voltages (mos1load.c multiplies every voltage and current by the model type;
verified against ngspice to 2e-5 relative, the tolerance of the reference).

Knob coordinate: the local rule updates w = I_tail(theta) = beta_t / 2 (VDD - |Vt_p| - theta)^2 (the
tail pMOS in saturation, lambda ignored: the knob's own natural coordinate) and maps back to theta;
w decreases with theta. Exact co-content rule (primary): with Phi(dv; w) = integral of the ideal law,
  dPhi/dw = 2 sqrt(w / beta_p) - sqrt(4 w / beta_p - dv^2)            for |dv| <= v_s,
          = |dv| - (2 sqrt 2 - 2) sqrt(w / beta_p)                     for |dv| >  v_s,
  delta w = -gamma [dPhi/dw(dv_C) - dPhi/dw(dv_F)]; the dV^2 proxy delta w = -gamma [dv_C^2 - dv_F^2]
is the comparison. Both use only the edge's own drops and its own knob.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from clln_edges.cells.base import ImplicitCell
from clln_edges.cells.mos_lvl1 import mos1_channel, mos1_junction
from clln_edges.cells.spice_specs import (NMOS_LVL1_OTA, OTA_BETA_P, OTA_BETA_T, OTA_VCASC, OTA_VDD, PMOS_LVL1_OTA,
                                          ota_calF_np, ota_theta_to_w_np, ota_w_to_theta_np, ota_pmos_spec)

Tensor = torch.Tensor
SQRT2 = math.sqrt(2.0)


def pmos1_channel(vd: Tensor, vg: Tensor, vs: Tensor, vb: Tensor, p=PMOS_LVL1_OTA) -> Tensor:
    """Source-to-drain current of a Level-1 pMOS (positive in normal operation, vs > vd): the nMOS
    law on negated voltages with the card's |vto|."""
    return mos1_channel(-vd, -vg, -vs, -vb, p)


def pmos1_junction(vx: Tensor, vbulk: Tensor, is_: float, gmin: float) -> Tensor:
    """Current from node x (a p+ drain or source) into the n-well bulk; forward when vx > vbulk."""
    return mos1_junction(vx - vbulk, is_, gmin)


# ----- the ideal law and its co-content (torch), the same closed forms as spice_specs (numpy) -----
def ota_ideal_current(dv: Tensor, w: Tensor, beta: float = OTA_BETA_P) -> Tensor:
    c = 4.0 * w / beta
    inside = dv * dv <= 0.5 * c
    lin = 0.5 * beta * dv * torch.sqrt(torch.clamp(c - dv * dv, min=0.0))
    return torch.where(inside, lin, w * torch.sign(dv))


def ota_cocontent(dv: Tensor, w: Tensor, beta: float = OTA_BETA_P) -> Tensor:
    c = 4.0 * w / beta
    vs = torch.sqrt(0.5 * c)
    inside = dv * dv <= 0.5 * c
    lin = beta / 6.0 * (c ** 1.5 - torch.clamp(c - dv * dv, min=0.0) ** 1.5)
    sat = beta / 6.0 * (c ** 1.5 - (0.5 * c) ** 1.5) + w * (dv.abs() - vs)
    return torch.where(inside, lin, sat)


def ota_calF(dv: Tensor, w: Tensor, beta: float = OTA_BETA_P) -> Tensor:
    """dPhi/dw of the ideal law (the co-content rule's local signal)."""
    c = 4.0 * w / beta
    inside = dv * dv <= 0.5 * c
    lin = torch.sqrt(c) - torch.sqrt(torch.clamp(c - dv * dv, min=0.0))
    sat = dv.abs() - (2.0 * SQRT2 - 2.0) * torch.sqrt(w / beta)
    return torch.where(inside, lin, sat)


class OtaPmosCell(ImplicitCell):
    name = "ota_pmos"
    rule = "exact"
    n_internal = 7
    knob_coordinate = "w"
    gmin: float = 1e-12
    step_max: float = 0.5          # per-node voltage step limit per internal Newton iteration (V)
    newton_max_iter = 80

    def __init__(self, w_lo: float = 1e-6, w_hi: float = 1.5e-4, v_range=(0.0, 2.2), vdd: float = OTA_VDD,
                 vcasc: float = OTA_VCASC, pmos_params=PMOS_LVL1_OTA, nmos_params=NMOS_LVL1_OTA):
        self.vdd = float(vdd)
        self.vcasc = float(vcasc)
        self.pp = dict(pmos_params)
        self.pn = dict(nmos_params)
        self.beta_p = self.pp["kp"] * self.pp["w"] / self.pp["l"]
        self.beta_t = self.beta_p
        self.vto_p = self.pp["vto"]
        self.w_lo, self.w_hi = float(w_lo), float(w_hi)
        self.theta_lo = float(ota_w_to_theta_np(np.array(self.w_hi), self.vdd, self.vto_p, self.beta_t))
        self.theta_hi = float(ota_w_to_theta_np(np.array(self.w_lo), self.vdd, self.vto_p, self.beta_t))
        self.params = {"w_lo": self.w_lo, "w_hi": self.w_hi, "vdd": self.vdd, "vcasc": self.vcasc}
        self.operating_range = {"va": tuple(v_range), "vb": tuple(v_range), "theta": (self.theta_lo, self.theta_hi)}

    # ----- knob coordinate -------------------------------------------------------------------------
    def theta_to_w(self, theta: Tensor) -> Tensor:
        return 0.5 * self.beta_t * torch.clamp(self.vdd - self.vto_p - theta, min=0.0) ** 2

    def w_to_theta(self, w: Tensor) -> Tensor:
        return self.vdd - self.vto_p - torch.sqrt(2.0 * torch.clamp(w, min=0.0) / self.beta_t)

    def dw_dtheta(self, theta: Tensor) -> Tensor:
        return -self.beta_t * torch.clamp(self.vdd - self.vto_p - theta, min=0.0)

    # ----- ideal law, co-content and the local rule (in w) ----------------------------------------
    def ideal_current(self, dv: Tensor, theta: Tensor) -> Tensor:
        return ota_ideal_current(dv, self.theta_to_w(theta), self.beta_p)

    def cocontent(self, dv: Tensor, theta: Tensor) -> Tensor:
        return ota_cocontent(dv, self.theta_to_w(theta), self.beta_p)

    def dcocontent_dw(self, dv: Tensor, w: Tensor) -> Tensor:
        return ota_calF(dv, w, self.beta_p)

    def local_update(self, dv_free, dv_clamped, theta, gamma, rule=None):
        """delta w (the knob coordinate) from the edge's own drops: exact co-content rule or dV^2 proxy."""
        r = rule or self.rule
        if r == "exact":
            w = self.theta_to_w(theta)
            return -gamma * (self.dcocontent_dw(dv_clamped, w) - self.dcocontent_dw(dv_free, w))
        if r == "dv2":
            return -gamma * (dv_clamped ** 2 - dv_free ** 2)
        raise ValueError(r)

    # ----- the subcircuit ------------------------------------------------------------------------------
    def _devices(self, u, va, vb, theta):
        vt, n1, n2, x1, x2, p1, p2 = (u[..., i] for i in range(7))
        vdd = torch.full_like(va, self.vdd)
        vc = torch.full_like(va, self.vcasc)
        zero = torch.zeros_like(va)
        pp, pn = self.pp, self.pn
        It = pmos1_channel(vt, theta, vdd, vdd, pp)                 # tail
        I1 = pmos1_channel(n1, va, vt, vdd, pp)                     # pair
        I2 = pmos1_channel(n2, vb, vt, vdd, pp)
        In1 = mos1_channel(n1, n1, zero, zero, pn)                  # nMOS diodes
        In3 = mos1_channel(n2, n2, zero, zero, pn)
        In1c = mos1_channel(x1, n1, zero, zero, pn)                 # copies, cascoded
        In3c = mos1_channel(x2, n2, zero, zero, pn)
        Ic1 = mos1_channel(p1, vc, x1, zero, pn)
        Ic3 = mos1_channel(p2, vc, x2, zero, pn)
        Ip1 = pmos1_channel(p1, p1, vdd, vdd, pp)                   # pMOS diodes
        Ip3 = pmos1_channel(p2, p2, vdd, vdd, pp)
        return (vt, n1, n2, x1, x2, p1, p2, vdd, zero), (It, I1, I2, In1, In3, In1c, In3c, Ic1, Ic3, Ip1, Ip3)

    def residual(self, u, va, vb, theta, g_shunt):
        (vt, n1, n2, x1, x2, p1, p2, vdd, zero), (It, I1, I2, In1, In3, In1c, In3c, Ic1, Ic3, Ip1, Ip3) = self._devices(u, va, vb, theta)
        isp, isn, gmin = self.pp["is_"], self.pn["is_"], self.gmin
        jn = lambda v: mos1_junction(zero - v, isn, gmin)           # from the grounded p-substrate into an n+ node
        jp = lambda v: pmos1_junction(v, vdd, isp, gmin)            # from a p+ node into the n-well at VDD
        r_t = It - I1 - I2 - 3.0 * jp(vt) - g_shunt * vt            # MT drain, MP1 and MP2 sources
        r_n1 = I1 - jp(n1) - In1 + jn(n1) - g_shunt * n1
        r_n2 = I2 - jp(n2) - In3 + jn(n2) - g_shunt * n2
        r_x1 = -In1c + Ic1 + 2.0 * jn(x1) - g_shunt * x1            # MN1C drain, MC1 source
        r_x2 = -In3c + Ic3 + 2.0 * jn(x2) - g_shunt * x2
        r_p1 = -Ic1 + jn(p1) + Ip1 - jp(p1) - g_shunt * p1
        r_p2 = -Ic3 + jn(p2) + Ip3 - jp(p2) - g_shunt * p2
        return torch.stack([r_t, r_n1, r_n2, r_x1, r_x2, r_p1, r_p2], dim=-1)

    def terminals(self, u, va, vb, theta):
        n1, n2, p1, p2 = u[..., 1], u[..., 2], u[..., 5], u[..., 6]
        vdd = torch.full_like(va, self.vdd)
        zero = torch.zeros_like(va)
        isp, isn, gmin = self.pp["is_"], self.pn["is_"], self.gmin
        In4 = mos1_channel(va, n2, zero, zero, self.pn)             # sinks the copy of I2 from a
        Ip2 = pmos1_channel(va, p1, vdd, vdd, self.pp)             # sources the copy of I1 into a
        In2 = mos1_channel(vb, n1, zero, zero, self.pn)             # sinks the copy of I1 from b
        Ip4 = pmos1_channel(vb, p2, vdd, vdd, self.pp)             # sources the copy of I2 into b
        Ia = In4 - mos1_junction(zero - va, isn, gmin) - Ip2 + pmos1_junction(va, vdd, isp, gmin)
        Ib = -In2 + mos1_junction(zero - vb, isn, gmin) + Ip4 - pmos1_junction(vb, vdd, isp, gmin)
        return Ia, Ib

    def initial_u(self, va, vb, theta):
        """Internal nodes from the ideal analysis: the pair split by the square-law pair, each nMOS diode at its
        branch current, the cascode source 0.15 V below its diode, each pMOS diode at its branch current, the tail
        node one gate-source voltage (with the body effect at the rail) above the more conducting gate."""
        w = torch.clamp(self.theta_to_w(theta), min=1e-9)
        dv = va - vb
        half = 0.5 * (w - ota_ideal_current(dv, w, self.beta_p))         # I1 (gate a): smaller when va > vb
        i1 = torch.clamp(half, min=1e-9); i2 = torch.clamp(w - half, min=1e-9)
        vto_n, vto_p = self.pn["vto"], self.vto_p
        n1 = vto_n + torch.sqrt(2.0 * i1 / self.beta_p); n2 = vto_n + torch.sqrt(2.0 * i2 / self.beta_p)
        p1 = self.vdd - vto_p - torch.sqrt(2.0 * i1 / self.beta_p); p2 = self.vdd - vto_p - torch.sqrt(2.0 * i2 / self.beta_p)
        vg = torch.minimum(va, vb)
        i_hi = torch.maximum(i1, i2)
        vov = torch.sqrt(2.0 * i_hi / self.beta_p)
        gam, phi = self.pp["gamma"], self.pp["phi"]
        vt_body = vto_p + gam * (torch.sqrt(torch.clamp(phi + self.vdd - (vg + vto_p + vov), min=phi)) - math.sqrt(phi))
        vt = vg + vt_body + vov
        return torch.stack([vt, n1, n2, n1 - 0.15, n2 - 0.15, p1, p2], dim=-1)

    def limit_step(self, u, du):
        scale = torch.clamp(self.step_max / torch.clamp(du.abs().amax(-1), min=1e-30), max=1.0)
        return du * scale.unsqueeze(-1)

    def spice_spec(self):
        return ota_pmos_spec(self.w_lo, self.w_hi, self.vdd, self.vcasc)

    def to_params(self):
        return dict(self.params)
