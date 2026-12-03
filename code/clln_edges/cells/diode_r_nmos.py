"""Candidate D3 (edge screen 2, results/edge_screen_2): cell A with a series resistor inside the edge.

  a --RS_d-- a' --junction-- m --R1-- mm --rd-- m' --channel(theta)-- b' --rs-- b
Cell A (clln_edges/cells/diode_nmos_var.py, plain wiring: gate and body at ground) with a resistor R1 between the diode's cathode m and
the knob nMOS's drain terminal mm; five internal unknowns u = (V_a', V_m, V_mm, V_m', V_b') with the simulator shunt g_shunt at each,
the same cards as cell A. Physics: a resistor in series with an exponential element linearizes the composed law above the current
I* = n V_T / R at which the resistor's incremental drop equals the diode's (R dI = n V_T dI / I): below I* the diode's exponential sets
the drop, above it the resistor's linear law does. R1 100 ohm puts I* at 0.45 mA (the tier's conducting input edges carry 0.7 to
1.1 mA, so the resistor softens the top of their range), R1 1 kohm at 45 uA (every conducting edge sits on the resistor's linear
branch and the diode is reduced to a turn-on). The knob device is unchanged, so this is a handle on the effective slope of the
exponential element without a new device.

Fast internal solve: the parent's scalar bracketed Newton on V_m; the chain from V_m adds one linear step (the KCL at m gives V_mm
from the diode current and the shunt, the KCL at mm gives V_m'), the rest is the parent's. The exact 5-D residual is checked at the
end as in the parent and elements outside the acceptance fall back to the parent's damped Newton (solve_n). The internal Jacobian,
the terminal derivatives (the parent's `didv_theta`, which reads the chain's node indices) and dI/dtheta are analytic, so the
cell-specific rule (rules.dith_update) applies. Registry name `diode_r_nmos` (params r_series, body ground only); SPICE spec
spice_specs.diode_r_nmos_spec (R1 as a resistor element between m and mm inside the subcircuit).
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from clln_edges.cells.diode_nmos import diode_junction
from clln_edges.cells.diode_nmos_var import DiodeNmosVarCell, diode_junction_deriv, lambertw_pos, mos1_channel_partials, mos1_junction_deriv
from clln_edges.cells.mos_lvl1 import mos1_junction
from clln_edges.cells.spice_specs import DIODE_1N4148, NMOS_LVL1, VT_27C, diode_r_nmos_spec

Tensor = torch.Tensor


class DiodeRNmosCell(DiodeNmosVarCell):
    name = "diode_r_nmos"
    n_internal = 5
    vm_index = 1
    vap_index = 0
    vmp_index = 3
    vbp_index = 4

    def __init__(self, r_series: float = 100.0, body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0, v_range=(0.0, 3.5),
                 mos_params=NMOS_LVL1, diode_params=DIODE_1N4148, compile: Optional[bool] = None):
        assert body == "ground", "D3 is gated with the body at ground (the tier's cell A wiring)"
        assert r_series > 0
        super().__init__("ground", body, theta_lo, theta_hi, v_range, mos_params, diode_params, compile)
        self.r1 = float(r_series)
        self.params = {"r_series": self.r1, "body": body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}

    # ----- exact residual (the parent's machinery) ------------------------------------------------------------
    def residual(self, u, va, vb, theta, g_shunt):
        vap, vm, vmm, vmp, vbp = (u[..., k] for k in range(5))
        d, p = self.d, self.p
        ij = diode_junction(vap - vm, d["is_"], d["n"], self.gmin)
        vbody = torch.zeros_like(vb)
        ich = mos1_channel_partials(vmp, theta, vbp, vbody, p)[0]
        c_bd = mos1_junction(vbody - vmp, p["is_"], self.gmin)
        c_bs = mos1_junction(vbody - vbp, p["is_"], self.gmin)
        rsd, rd, rs, r1 = self.rsd, self.rd, self.rs, self.r1
        r0 = (va - vap) / rsd - ij - g_shunt * vap
        r1_ = ij - (vm - vmm) / r1 - g_shunt * vm
        r2 = (vm - vmm) / r1 - (vmm - vmp) / rd - g_shunt * vmm
        r3 = (vmm - vmp) / rd - ich - g_shunt * vmp + c_bd
        r4 = ich - (vbp - vb) / rs - g_shunt * vbp + c_bs
        return torch.stack([r0, r1_, r2, r3, r4], dim=-1)

    def terminals(self, u, va, vb, theta, g_shunt: float = 0.0):
        return (va - u[..., 0]) / self.rsd, (u[..., 4] - vb) / self.rs

    def initial_u(self, va, vb, theta):
        vm = torch.where(va > vb, torch.maximum(vb, va - self.v_on), 0.5 * (va + vb))
        return torch.stack([va, vm, vm, vm, vb], dim=-1)

    # ----- the chain: everything from V_m -----------------------------------------------------------------------
    def _chain(self, vm: Tensor, va: Tensor, vb: Tensor, theta: Tensor, g_shunt: float):
        d, p = self.d, self.p
        is_d, n_d = d["is_"], d["n"]
        vte = n_d * VT_27C
        gmin = self.gmin
        rsd, rd, rs, r1 = self.rsd, self.rd, self.rs, self.r1
        gj = p["is_"] / VT_27C + gmin
        g_ad = 1.0 / rsd + g_shunt
        a0 = (va - vm) / rsd - g_shunt * vm
        b0 = g_ad + gmin
        c = a0 + is_d
        lz = math.log(is_d / (b0 * vte)) + c / (b0 * vte)
        x = c / b0 - vte * lambertw_pos(lz)
        for _ in range(2):
            ij = diode_junction(x, is_d, n_d, gmin)
            dij = diode_junction_deriv(x, is_d, n_d, gmin)
            h = a0 - g_ad * x - ij
            x = x + h / (g_ad + dij)
        ij = diode_junction(x, is_d, n_d, gmin)
        dij = diode_junction_deriv(x, is_d, n_d, gmin)
        i_r = ij - g_shunt * vm                       # the current through R1 (KCL at m)
        vmm = vm - r1 * i_r
        i_d = i_r - g_shunt * vmm                     # the current through rd (KCL at mm)
        vmp = vmm - rd * i_d
        vbody = torch.zeros_like(vb)
        c_bd = mos1_junction(vbody - vmp, p["is_"], gmin)
        jd = mos1_junction_deriv(vbody - vmp, p["is_"], gmin)
        ireq = i_d - g_shunt * vmp + c_bd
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
        dx = -g_ad / (g_ad + dij)
        dij_dvm = dij * dx
        di_r = dij_dvm - g_shunt
        dvmm = 1.0 - r1 * di_r
        di_d = di_r - g_shunt * dvmm
        dvmp = dvmm - rd * di_d
        direq = di_d - (g_shunt + jd) * dvmp
        dvbp = direq / gb
        dR = direq - (dich_dvd * dvmp + dich_dvs * dvbp)
        return R, dR, (x, vmm), ij, vmp, vbp

    def _finish(self, vm, va, vb, theta, g_shunt: float):
        R, dR, (x, vmm), ij, vmp, vbp = self._chain(vm, va, vb, theta, g_shunt)
        return torch.stack([vm + x, vm, vmm, vmp, vbp], dim=-1)

    # ----- analytic Jacobians ------------------------------------------------------------------------------------
    def _parts(self, u, va, vb, theta, g_shunt):
        d, p = self.d, self.p
        vap, vm, vmm, vmp, vbp = (u[..., k] for k in range(5))
        dij = diode_junction_deriv(vap - vm, d["is_"], d["n"], self.gmin)
        vbody = torch.zeros_like(vb)
        _, dich_dvd, dich_dvs, dich_dvg, _ = mos1_channel_partials(vmp, theta, vbp, vbody, p)
        jd = mos1_junction_deriv(vbody - vmp, p["is_"], self.gmin)
        js = mos1_junction_deriv(vbody - vbp, p["is_"], self.gmin)
        z = torch.zeros_like(vm)
        g = g_shunt
        rsd, rd, rs, r1 = self.rsd, self.rd, self.rs, self.r1
        c = lambda v: torch.full_like(z, v)
        J = torch.stack([
            torch.stack([-1.0 / rsd - dij - g, dij, z, z, z], -1),
            torch.stack([dij, -dij - 1.0 / r1 - g, c(1.0 / r1), z, z], -1),
            torch.stack([z, c(1.0 / r1), c(-1.0 / r1 - 1.0 / rd - g), c(1.0 / rd), z], -1),
            torch.stack([z, z, c(1.0 / rd), -1.0 / rd - dich_dvd - g - jd, -dich_dvs], -1),
            torch.stack([z, z, z, dich_dvd, dich_dvs - 1.0 / rs - g - js], -1),
        ], -2)
        dr_dva = torch.stack([c(1.0 / rsd), z, z, z, z], -1)
        dr_dvb = torch.stack([z, z, z, z, c(1.0 / rs)], -1)
        dr_dth = torch.stack([z, z, z, -dich_dvg, dich_dvg], -1)
        return J, dr_dva, dr_dvb, dr_dth, jd, js

    def spice_spec(self):
        return diode_r_nmos_spec(self.r1, self.body, self.theta_lo, self.theta_hi)

    def to_params(self):
        return dict(self.params)
