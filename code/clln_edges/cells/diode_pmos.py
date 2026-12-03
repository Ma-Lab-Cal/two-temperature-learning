"""Candidate D5 (edge screen 2, results/edge_screen_2): cell A with the ALD1107 pMOS (cell E's card) as the knob channel.

  a --RS_d-- a' --junction-- m --pMOS channel (source m, gate m - theta, body m)-- b
The 1N4148 conducts from terminal a into the internal node m; the pMOS's source is m, its drain the terminal b (holes flow m -> b,
so the diode conducts into the channel as in cell A), its n-well body is tied to its source (no body effect; the bulk-source junction
sits at zero bias, the bulk-drain junction is reverse biased whenever V_b < V_m and carries ngspice's IS / V_T + gmin conductance),
and its gate is held theta below its source by a behavioral source `BG g m V = -v(k)` (E2b's referenced-gate realization, gated on
ngspice there; a VCVS or a knob source between the gate and its reference fails ngspice's strict DC Newton on a few percent of the
I-V box). The card is cell E's ALD1107 Level-1 card at the lab's drive-matched sizing (W/L 110.6/10, so kp W/L = 1.106e-3 A/V^2, the
ALD1106 nMOS's beta): the same square law on holes with |V_t| 0.6 V (the nMOS 0.75 V plus its body effect at the operating point),
lambda 0.03 per volt (the nMOS 0.2) and no series resistance (the card has none), so with the same knob range the channel's
overdrive is theta - 0.6 on every edge whatever the node's absolute voltage. The cell current then depends on the drop V_a - V_b and
theta only, up to the simulator shunts at a', m and the gate node g (the shunt at g draws V(g) / rshunt = g_shunt (V_m - theta) from
m through the B source, carried here as E2b's gate_ref "m" wiring carries its term). Physics question: cell A with the knob channel's
threshold and body effect removed and the channel a pure gate-set triode; if the ceiling follows cell A's, the composed law's
exponential share, not the channel's details, sets the capacity (E2b found the referenced-gate wirings of the nMOS change neither
the gain nor the alignment).

Two internal unknowns u = (V_a', V_m). Fast internal solve: the parent's scalar bracketed Newton on V_m (the diode node a' is closed
form given V_m as in the parent; R(V_m) = I_diode - I_channel + I_bd - shunts is strictly decreasing in V_m: the diode current falls,
the channel current rises with its source-drain drop at fixed V_sg = theta, the junction leak falls). The exact 2-D residual is
checked at the end and elements outside the acceptance fall back to the parent's damped Newton. The Jacobian, the terminal
derivatives (`didv_theta`, rewritten for the two-node chain) and dI/dtheta are analytic, so the cell-specific rule applies.
Registry name `diode_pmos` (no wiring parameters); SPICE spec spice_specs.diode_pmos_spec.
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from clln_edges.cells.diode_nmos import diode_junction
from clln_edges.cells.diode_nmos_var import DiodeNmosVarCell, diode_junction_deriv, lambertw_pos, mos1_channel_partials, mos1_junction_deriv
from clln_edges.cells.mos_lvl1 import mos1_junction
from clln_edges.cells.spice_specs import DIODE_1N4148, NMOS_LVL1, PMOS_LVL1_OTA, VT_27C, diode_pmos_spec

Tensor = torch.Tensor


class DiodePmosCell(DiodeNmosVarCell):
    name = "diode_pmos"
    n_internal = 2
    vm_index = 1
    vap_index = 0

    def __init__(self, theta_lo: float = 0.4, theta_hi: float = 8.0, v_range=(0.0, 3.5), pmos_params=PMOS_LVL1_OTA,
                 diode_params=DIODE_1N4148, compile: Optional[bool] = None):
        super().__init__("ground", "ground", theta_lo, theta_hi, v_range, NMOS_LVL1, diode_params, compile)     # the parent's rd, rs are unused here
        self.pp = dict(pmos_params)            # |vto| positive: the pMOS law is the nMOS law on negated voltages (mos1load.c)
        self.params = {"theta_lo": self.theta_lo, "theta_hi": self.theta_hi}

    # ----- the pMOS channel from m (source) to b (drain), and its partials in (V_b, V_m, theta) ------------------
    def _channel(self, vm: Tensor, vb: Tensor, theta: Tensor):
        """(I_sd, dI/dV_b, dI/dV_m, dI/dtheta): the Level-1 law on negated voltages with V_g = V_m - theta and the body at V_m."""
        vg = vm - theta
        I, di_dvd, di_dvs, di_dvg, di_dvb = mos1_channel_partials(-vb, -vg, -vm, -vm, self.pp)
        dI_dvb = -di_dvd
        dI_dvm = -(di_dvs + di_dvb + di_dvg)        # source, body and gate all move with V_m (V_g = V_m - theta)
        dI_dth = di_dvg                             # d(-V_g)/dtheta = +1
        return I, dI_dvb, dI_dvm, dI_dth

    def _junction_bd(self, vm: Tensor, vb: Tensor):
        """Current from terminal b into the n-well at V_m through the bulk-drain junction (forward when V_b > V_m), and d/dV_b."""
        v = vb - vm
        return mos1_junction(v, self.pp["is_"], self.gmin), mos1_junction_deriv(v, self.pp["is_"], self.gmin)

    # ----- exact residual (the parent's machinery) ------------------------------------------------------------
    def residual(self, u, va, vb, theta, g_shunt):
        vap, vm = u[..., 0], u[..., 1]
        d = self.d
        ij = diode_junction(vap - vm, d["is_"], d["n"], self.gmin)
        ich = self._channel(vm, vb, theta)[0]
        jbd = self._junction_bd(vm, vb)[0]
        r0 = (va - vap) / self.rsd - ij - g_shunt * vap
        r1 = ij - ich + jbd - g_shunt * vm - g_shunt * (vm - theta)       # the gate node's shunt, drawn from m through the B source
        return torch.stack([r0, r1], dim=-1)

    def terminals(self, u, va, vb, theta, g_shunt: float = 0.0):
        vap, vm = u[..., 0], u[..., 1]
        Ia = (va - vap) / self.rsd
        Ib = self._channel(vm, vb, theta)[0] - self._junction_bd(vm, vb)[0]
        return Ia, Ib

    def initial_u(self, va, vb, theta):
        vm = torch.where(va > vb, torch.maximum(vb, va - self.v_on), vb)
        return torch.stack([va, vm], dim=-1)

    # ----- the chain: everything from V_m -----------------------------------------------------------------------
    def _chain(self, vm: Tensor, va: Tensor, vb: Tensor, theta: Tensor, g_shunt: float):
        d = self.d
        is_d, n_d = d["is_"], d["n"]
        vte = n_d * VT_27C
        gmin = self.gmin
        rsd = self.rsd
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
        ich, _, dich_dvm, _ = self._channel(vm, vb, theta)
        jbd, djbd = self._junction_bd(vm, vb)
        R = ij - ich + jbd - g_shunt * vm - g_shunt * (vm - theta)
        dx = -g_ad / (g_ad + dij)
        dij_dvm = dij * dx
        dR = dij_dvm - dich_dvm - djbd - 2.0 * g_shunt
        return R, dR, x, ij, vm, vm

    def _finish(self, vm, va, vb, theta, g_shunt: float):
        R, dR, x, ij, _, _ = self._chain(vm, va, vb, theta, g_shunt)
        return torch.stack([vm + x, vm], dim=-1)

    # ----- analytic Jacobians and terminal derivatives ------------------------------------------------------------
    def _parts(self, u, va, vb, theta, g_shunt):
        d = self.d
        vap, vm = u[..., 0], u[..., 1]
        dij = diode_junction_deriv(vap - vm, d["is_"], d["n"], self.gmin)
        _, dich_dvb, dich_dvm, dich_dth = self._channel(vm, vb, theta)
        _, djbd = self._junction_bd(vm, vb)
        z = torch.zeros_like(vm)
        g = g_shunt
        J = torch.stack([
            torch.stack([-1.0 / self.rsd - dij - g, dij], -1),
            torch.stack([dij, -dij - dich_dvm - djbd - 2.0 * g], -1),
        ], -2)
        dr_dva = torch.stack([torch.full_like(z, 1.0 / self.rsd), z], -1)
        dr_dvb = torch.stack([z, -dich_dvb + djbd], -1)
        dr_dth = torch.stack([z, -dich_dth + g], -1)
        return J, dr_dva, dr_dvb, dr_dth, z, z

    def didv_theta(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        """(Ia, Ib, dIa/dva, dIa/dvb, dIb/dva, dIb/dvb, dIa/dtheta, dIb/dtheta, state) by the IFT on the two-node chain."""
        with torch.no_grad():
            shape = torch.broadcast_shapes(va.shape, vb.shape, theta.shape)
            va = va.detach().expand(shape).reshape(-1); vb = vb.detach().expand(shape).reshape(-1); theta = theta.detach().expand(shape).reshape(-1)
            if state is not None:
                state = state.reshape(-1, self.n_internal)
            u_star, conv = self.solve_internal(va, vb, theta, state, g_shunt)
            r = self.residual(u_star, va, vb, theta, g_shunt)
            J, dr_a, dr_b, dr_t, _, _ = self._parts(u_star, va, vb, theta, g_shunt)
            sol = self._lin_solve(J, torch.stack([r, dr_a, dr_b, dr_t], -1))      # (N, 2, 4)
            u = u_star - sol[:, :, 0]
            du_a, du_b, du_t = -sol[:, :, 1], -sol[:, :, 2], -sol[:, :, 3]
            Ia, Ib = self.terminals(u, va, vb, theta, g_shunt)
            vm = u_star[:, 1]
            _, dich_dvb, dich_dvm, dich_dth = self._channel(vm, vb, theta)
            _, djbd = self._junction_bd(vm, vb)
            gm = dich_dvm + djbd              # d Ib / d V_m at fixed V_b, theta (Ib = I_sd - j_bd, d j_bd / d V_m = -djbd)
            rsd = self.rsd
            dIa_a = (1.0 - du_a[:, 0]) / rsd; dIa_b = -du_b[:, 0] / rsd; dIa_t = -du_t[:, 0] / rsd
            dIb_a = gm * du_a[:, 1]
            dIb_b = (dich_dvb - djbd) + gm * du_b[:, 1]
            dIb_t = dich_dth + gm * du_t[:, 1]
            self.last_converged = conv.reshape(shape)
            R = lambda t: t.reshape(shape)
            return (R(Ia), R(Ib), R(dIa_a), R(dIa_b), R(dIb_a), R(dIb_b), R(dIa_t), R(dIb_t), u_star.reshape(*shape, self.n_internal))

    def spice_spec(self):
        return diode_pmos_spec(self.theta_lo, self.theta_hi)

    def to_params(self):
        return dict(self.params)
