"""Candidate C2 (edge screen 1, results/edge_screen_1): two 1N4148 diodes in series with the knob nMOS.

Cell A (clln_edges/cells/diode_nmos_var.py) with a second diode in the chain:
  a --RS_d-- a' --junction 1-- m1 --RS_d-- m1' --junction 2-- m --rd-- m' --channel(theta)-- b' --rs-- b
Six internal unknowns u = (V_a', V_m1, V_m1', V_m, V_m', V_b') with the simulator shunt g_shunt at each; gate and body at
ground (the tier's cell A wiring); the same cards as cell A. Physics: the composed law is exp(dv_d / (2 n V_T)) in the diode
share of the drop, so at a given input level twice the drop sits over the exponential element and the law is steeper in the
node voltages than cell A's (RESEARCH_PLAN.md 4.4: kappa doubles for the diode share); the price is one more 0.6 V of
turn-on, which the input level has to pay (the screen runs the cell at 2.5 V and 3.5 V).

Fast internal solve: the parent's scalar bracketed Newton on V_m is unchanged; the diode side of the chain is the two-junction
sub-chain (a', m1, m1'), solved given V_m by the equal-split closed form (identical junctions carry the same current, so each
takes half the drop, the parent's Lambert-W form with half the drop and twice the series resistance) polished by a few Newton
steps on the exact three-node KCL with the shunts (tridiagonal 3x3, elementwise). Its sensitivity to V_m comes from the
implicit function theorem on that 3x3 system. The exact 6-D residual is checked at the end as in the parent and elements
outside the acceptance fall back to the parent's damped Newton (solve_n). The internal Jacobian, the terminal derivatives
and dI/dtheta are analytic (`_parts`), so the cell-specific rule (rules.dith_update) applies.
Registry name `diode2_nmos` (param body, ground only); SPICE spec spice_specs.diode2_nmos_spec.
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from clln_edges.cells.diode_nmos import diode_junction
from clln_edges.cells.diode_nmos_var import DiodeNmosVarCell, diode_junction_deriv, lambertw_pos, mos1_channel_partials, mos1_junction_deriv
from clln_edges.cells.mos_lvl1 import mos1_junction
from clln_edges.cells.spice_specs import DIODE_1N4148, NMOS_LVL1, VT_27C, diode2_nmos_spec

Tensor = torch.Tensor


def _solve3_tri(J00, J01, J10, J11, J12, J21, J22, r0, r1, r2):
    """Elementwise solve of the tridiagonal 3x3 system J x = r (Gaussian elimination without pivoting)."""
    f1 = J10 / J00
    J11b = J11 - f1 * J01
    r1b = r1 - f1 * r0
    f2 = J21 / J11b
    J22b = J22 - f2 * J12
    r2b = r2 - f2 * r1b
    x2 = r2b / J22b
    x1 = (r1b - J12 * x2) / J11b
    x0 = (r0 - J01 * x1) / J00
    return x0, x1, x2


class Diode2NmosCell(DiodeNmosVarCell):
    name = "diode2_nmos"
    n_internal = 6
    n_polish: int = 6            # Newton steps on the exact three-node diode sub-chain after the equal-split closed form (the reverse region needs
                                 # six: there the nA shunt currents are as large as the leakage, so the two junctions do not split the drop equally)
    vm_index = 3
    vap_index = 0
    vmp_index = 4
    vbp_index = 5

    def __init__(self, body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0, v_range=(0.0, 3.5),
                 mos_params=NMOS_LVL1, diode_params=DIODE_1N4148, compile: Optional[bool] = None):
        assert body == "ground", "C2 is gated with the body at ground (the tier's cell A wiring)"
        super().__init__("ground", body, theta_lo, theta_hi, v_range, mos_params, diode_params, compile)
        self.params = {"body": body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}

    # ----- exact residual (the parent's machinery) ------------------------------------------------------------
    def residual(self, u, va, vb, theta, g_shunt):
        vap, vm1, vm1p, vm, vmp, vbp = (u[..., k] for k in range(6))
        d, p = self.d, self.p
        j1 = diode_junction(vap - vm1, d["is_"], d["n"], self.gmin)
        j2 = diode_junction(vm1p - vm, d["is_"], d["n"], self.gmin)
        vbody = torch.zeros_like(vb)
        ich = mos1_channel_partials(vmp, theta, vbp, vbody, p)[0]
        c_bd = mos1_junction(vbody - vmp, p["is_"], self.gmin)
        c_bs = mos1_junction(vbody - vbp, p["is_"], self.gmin)
        rsd, rd, rs = self.rsd, self.rd, self.rs
        r0 = (va - vap) / rsd - j1 - g_shunt * vap
        r1 = j1 - (vm1 - vm1p) / rsd - g_shunt * vm1
        r2 = (vm1 - vm1p) / rsd - j2 - g_shunt * vm1p
        r3 = j2 - (vm - vmp) / rd - g_shunt * vm
        r4 = (vm - vmp) / rd - ich - g_shunt * vmp + c_bd
        r5 = ich - (vbp - vb) / rs - g_shunt * vbp + c_bs
        return torch.stack([r0, r1, r2, r3, r4, r5], dim=-1)

    def terminals(self, u, va, vb, theta, g_shunt: float = 0.0):
        return (va - u[..., 0]) / self.rsd, (u[..., 5] - vb) / self.rs

    def initial_u(self, va, vb, theta):
        vm = torch.where(va > vb, torch.maximum(vb, va - 1.0), 0.5 * (va + vb))
        x = 0.5 * (va - vm)
        return torch.stack([va, va - x, va - x, vm, vm, vb], dim=-1)

    def limit_step(self, u, du):
        dvj = torch.maximum((du[..., 0] - du[..., 1]).abs(), (du[..., 2] - du[..., 3]).abs())
        scale = torch.clamp(self.vj_step_max / torch.clamp(dvj, min=1e-30), max=1.0)
        return du * scale.unsqueeze(-1)

    # ----- the chain: everything from V_m -----------------------------------------------------------------------
    def _diode_chain(self, vm, va, g_shunt: float):
        """The two-junction sub-chain given V_m: (vap, vm1, vm1p, j2 = current arriving at m, d j2 / d V_m)."""
        d = self.d
        is_d, n_d = d["is_"], d["n"]
        vte = n_d * VT_27C
        gmin = self.gmin
        rsd = self.rsd
        # equal split (identical junctions, the same current, the shunts ignored): the single-diode closed form with half the drop
        a0 = 0.5 * (va - vm) / rsd
        b0 = 1.0 / rsd
        c = a0 + is_d
        lz = math.log(is_d / (b0 * vte)) + c / (b0 * vte)
        x = c / b0 - vte * lambertw_pos(lz)
        j0 = diode_junction(x, is_d, n_d, gmin)
        vm1p = vm + x
        vm1 = vm1p + rsd * j0
        vap = vm1 + x
        g = g_shunt
        for _ in range(self.n_polish):
            x1 = vap - vm1; x2 = vm1p - vm
            j1 = diode_junction(x1, is_d, n_d, gmin); j2 = diode_junction(x2, is_d, n_d, gmin)
            dj1 = diode_junction_deriv(x1, is_d, n_d, gmin); dj2 = diode_junction_deriv(x2, is_d, n_d, gmin)
            r0 = (va - vap) / rsd - j1 - g * vap
            r1 = j1 - (vm1 - vm1p) / rsd - g * vm1
            r2 = (vm1 - vm1p) / rsd - j2 - g * vm1p
            J00 = -1.0 / rsd - dj1 - g; J01 = dj1
            J10 = dj1; J11 = -dj1 - 1.0 / rsd - g; J12 = torch.full_like(vm, 1.0 / rsd)
            J21 = torch.full_like(vm, 1.0 / rsd); J22 = -1.0 / rsd - dj2 - g
            d0, d1, d2 = _solve3_tri(J00, J01, J10, J11, J12, J21, J22, -r0, -r1, -r2)
            vap = vap + d0; vm1 = vm1 + d1; vm1p = vm1p + d2
        x1 = vap - vm1; x2 = vm1p - vm
        j2 = diode_junction(x2, is_d, n_d, gmin)
        dj1 = diode_junction_deriv(x1, is_d, n_d, gmin); dj2 = diode_junction_deriv(x2, is_d, n_d, gmin)
        # d(vap, vm1, vm1p)/d vm by the IFT on the sub-chain: J du = -dr/dvm with dr/dvm = (0, 0, dj2)
        J00 = -1.0 / rsd - dj1 - g; J01 = dj1
        J10 = dj1; J11 = -dj1 - 1.0 / rsd - g; J12 = torch.full_like(vm, 1.0 / rsd)
        J21 = torch.full_like(vm, 1.0 / rsd); J22 = -1.0 / rsd - dj2 - g
        z = torch.zeros_like(vm)
        _, _, dvm1p = _solve3_tri(J00, J01, J10, J11, J12, J21, J22, z, z, -dj2)
        dj2_dvm = dj2 * (dvm1p - 1.0)
        return vap, vm1, vm1p, j2, dj2_dvm

    def _chain(self, vm: Tensor, va: Tensor, vb: Tensor, theta: Tensor, g_shunt: float):
        p = self.p
        gmin = self.gmin
        rd, rs = self.rd, self.rs
        gj = p["is_"] / VT_27C + gmin
        vap, vm1, vm1p, ij, dij_dvm = self._diode_chain(vm, va, g_shunt)
        vmp = vm - rd * (ij - g_shunt * vm)
        vbody = torch.zeros_like(vb)
        c_bd = mos1_junction(vbody - vmp, p["is_"], gmin)
        jd = mos1_junction_deriv(vbody - vmp, p["is_"], gmin)
        ireq = (vm - vmp) / rd - g_shunt * vmp + c_bd
        gb = 1.0 / rs + g_shunt + gj
        vbp = (ireq + vb / rs + gj * vbody) / gb
        for _ in range(2):
            f3 = ireq - (vbp - vb) / rs - g_shunt * vbp + mos1_junction(vbody - vbp, p["is_"], gmin)
            js = mos1_junction_deriv(vbody - vbp, p["is_"], gmin)
            vbp = vbp + f3 / (1.0 / rs + g_shunt + js)
        js = mos1_junction_deriv(vbody - vbp, p["is_"], gmin)
        gb = 1.0 / rs + g_shunt + js
        ich, dich_dvd, dich_dvs, dich_dvg, _ = mos1_channel_partials(vmp, theta, vbp, vbody, p)
        R = ireq - ich
        dvmp = 1.0 - rd * (dij_dvm - g_shunt)
        direq = (1.0 - dvmp) / rd - (g_shunt + jd) * dvmp
        dvbp = direq / gb
        dR = direq - (dich_dvd * dvmp + dich_dvs * dvbp)
        return R, dR, (vap, vm1, vm1p), ij, vmp, vbp

    def _finish(self, vm, va, vb, theta, g_shunt: float):
        R, dR, (vap, vm1, vm1p), ij, vmp, vbp = self._chain(vm, va, vb, theta, g_shunt)
        return torch.stack([vap, vm1, vm1p, vm, vmp, vbp], dim=-1)

    # ----- analytic Jacobians ------------------------------------------------------------------------------------
    def _parts(self, u, va, vb, theta, g_shunt):
        d, p = self.d, self.p
        vap, vm1, vm1p, vm, vmp, vbp = (u[..., k] for k in range(6))
        dj1 = diode_junction_deriv(vap - vm1, d["is_"], d["n"], self.gmin)
        dj2 = diode_junction_deriv(vm1p - vm, d["is_"], d["n"], self.gmin)
        vbody = torch.zeros_like(vb)
        _, dich_dvd, dich_dvs, dich_dvg, _ = mos1_channel_partials(vmp, theta, vbp, vbody, p)
        jd = mos1_junction_deriv(vbody - vmp, p["is_"], self.gmin)
        js = mos1_junction_deriv(vbody - vbp, p["is_"], self.gmin)
        z = torch.zeros_like(vm)
        g = g_shunt
        rsd, rd, rs = self.rsd, self.rd, self.rs
        c = lambda v: torch.full_like(z, v)
        J = torch.stack([
            torch.stack([-1.0 / rsd - dj1 - g, dj1, z, z, z, z], -1),
            torch.stack([dj1, -dj1 - 1.0 / rsd - g, c(1.0 / rsd), z, z, z], -1),
            torch.stack([z, c(1.0 / rsd), -1.0 / rsd - dj2 - g, dj2, z, z], -1),
            torch.stack([z, z, dj2, -dj2 - 1.0 / rd - g, c(1.0 / rd), z], -1),
            torch.stack([z, z, z, c(1.0 / rd), -1.0 / rd - dich_dvd - g - jd, -dich_dvs], -1),
            torch.stack([z, z, z, z, dich_dvd, dich_dvs - 1.0 / rs - g - js], -1),
        ], -2)
        dr_dva = torch.stack([c(1.0 / rsd), z, z, z, z, z], -1)
        dr_dvb = torch.stack([z, z, z, z, z, c(1.0 / rs)], -1)
        dr_dth = torch.stack([z, z, z, z, -dich_dvg, dich_dvg], -1)
        return J, dr_dva, dr_dvb, dr_dth, jd, js

    def spice_spec(self):
        return diode2_nmos_spec(self.body, self.theta_lo, self.theta_hi)

    def to_params(self):
        return dict(self.params)
