"""Cell A with a selectable gate reference and body wiring (E2b, results/e2b_physics): the 1N4148
diode from terminal a to the internal node m, the Level-1 ALD1106 nMOS from m (drain) to terminal b
(source), the same cards, series resistances, gmin junctions and simulator shunts as `DiodeNmosCell`,
the same four internal unknowns u = (V_a', V_m, V_m', V_b') and the same one-step IFT correction.

Wiring knobs (RESEARCH_PLAN.md section 2 allows fixed sources inside the cell):
  gate_ref  "ground": V_gate = theta (E1's cell A; the subcircuit and the SPICE spec are the parent's);
            "b":      V_gate = V_b + theta, a voltage source from the network terminal b to the gate
                      (the paper's ionosphere trainer referenced its gates to the drain, docs/SOLVER_AUDIT.md
                      3.7; here the reference is the source side so the gate overdrive is set by the knob
                      whatever the node's absolute voltage);
            "m":      V_gate = V_m + theta, referenced to the internal node between the diode and the drain.
  body      "ground" (the parent's default) or "source" (the body tied to terminal b: no body effect, the
            bulk junctions referenced to b).
With gate_ref "b" and body "source" the cell current depends on the drop V_a - V_b and theta only, up to
the simulator shunts at the internal nodes (a two-terminal element with a co-content, section 4.1).

Fast internal solve (following the chain reduction of E2's fast cell A, clln_edges/cells/diode_nmos_fast.py
on branch fm/clln-e2-cella-7x7; re-derived and generalized here for the gate reference and body wiring):
the four internal KCL equations reduce to one scalar equation in V_m,
  a --RS_d-- a' --junction-- m --rd-- m' --channel(V_g)-- b' --rs-- b
- given V_m the diode node a' is closed form (Lambert W on the forward junction law, polished by two Newton
  steps on ngspice's exact two-branch junction law);
- the KCL at m gives V_m'; the KCL at m' gives the channel current the chain requires, with the bulk-drain
  junction evaluated exactly (both branches, the body may sit above m' when the body is tied to b);
- the KCL at b' gives V_b' with the bulk-source junction in its reverse (linear) branch, which is the only
  branch a converged physical root visits (the source' node never sits below the body by more than nA
  times rs); the exact 4-D residual of the parent is checked at the end and elements outside the parent's
  acceptance fall back to the parent's damped Newton, warm-started;
- R(V_m) = I_required - I_channel is strictly decreasing in V_m for every wiring (the required current
  falls with V_m, the channel current rises with V_m', with V_g when the gate is referenced to m, and as
  V_b' falls), so a bracketed Newton with a bisection safeguard converges from any start in the bracket.
The internal Jacobian, the terminal derivatives (IFT) and dI/dtheta are analytic (no autograd inside the
network Newton); tests/test_e2b_physics.py checks them against the parent's autograd machinery.
The SPICE side realizes the reference with a behavioral source `BG g <ref> V = v(k)` (spice_specs.diode_nmos_var_spec);
the simulator's rshunt at the added gate node g draws V(g) / rshunt (up to 10 nA at theta 8 V) from the reference node
through that source, and the torch law carries the same term (on terminal b for gate_ref "b", on the internal node m
for gate_ref "m") so that both sides solve the same equations under the reference options.
Registry name `diode_nmos_var` (params gate_ref, body); for gate_ref "ground" and body "ground" the SPICE
spec, the subcircuit name and the currents are the parent's (cell A).
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch

from clln_edges.cells.diode_nmos import DiodeNmosCell, diode_junction
from clln_edges.cells.mos_lvl1 import mos1_junction
from clln_edges.cells.spice_specs import DIODE_1N4148, NMOS_LVL1, VT_27C, diode_card, diode_nmos_var_spec, diode_turn_on
from clln_edges.cells.thermal import diode_params_at, mos1_params_at, vt_at

Tensor = torch.Tensor
_E = math.e
GATE_REFS = ("ground", "b", "m")
BODIES = ("ground", "source")


def lambertw_pos(lz: Tensor, n_iter: int = 5) -> Tensor:
    """Principal branch W(z) for z = exp(lz) > 0 in log form (z never overflows): Newton on
    f(w) = log w + w - lz from w0 = log1p(z) (lz <= 2) or lz - log lz (lz > 2); the iterates converge
    monotonically and stay positive; five steps reach 1e-14 over [-700, 700]."""
    lz = lz.clamp(min=-700.0)
    z = torch.exp(lz.clamp(max=2.0))
    w = torch.where(lz > 2.0, lz - torch.log(lz.clamp(min=2.0)), torch.log1p(z))
    for _ in range(n_iter):
        w = w - (torch.log(w) + w - lz) * w / (1.0 + w)
    return w


def diode_junction_deriv(vd: Tensor, is_: float, n: float, gmin: float, vt: float = VT_27C) -> Tensor:
    """d I_j / d vd of `diode_junction` (same branch selection; `vt` the thermal voltage)."""
    vte = n * vt
    x = torch.clamp(vd / vte, max=300.0)
    fwd = is_ / vte * torch.exp(x) + gmin
    vd_rev = torch.clamp(vd, max=-3.0 * vte)
    rev = 3.0 * is_ * (3.0 * vte / _E) ** 3 / vd_rev ** 4 + gmin
    return torch.where(vd >= -3.0 * vte, fwd, rev)


def mos1_junction_deriv(vbx: Tensor, is_: float, gmin: float, vt: float = VT_27C) -> Tensor:
    """d/dv of `mos1_junction` (reverse: IS/vt + gmin; forward: IS/vt e^{v/vt} + gmin; `vt` the thermal voltage)."""
    x = torch.clamp(vbx / vt, max=300.0)
    fwd = is_ / vt * torch.exp(x) + gmin
    rev = torch.full_like(vbx, is_ / vt + gmin)
    return torch.where(vbx > 0, fwd, rev)


def mos1_channel_partials(vd: Tensor, vg: Tensor, vs: Tensor, vb: Tensor, p=NMOS_LVL1):
    """(I, dI/dvd, dI/dvs, dI/dvg, dI/dvb) of `clln_edges.cells.mos_lvl1.mos1_channel`: the Level-1 law
    (cutoff, saturation, linear; drain-source swap for vds < 0) differentiated by hand."""
    beta = p["kp"] * p["w"] / p["l"]
    gamma, phi, lam, vto = p["gamma"], p["phi"], p["lambda_"], p["vto"]
    vds = vd - vs
    fwd = vds >= 0
    s = torch.where(fwd, vs, vd)                 # source-side node
    d = torch.where(fwd, vd, vs)                 # drain-side node
    vgx = vg - s
    vbx = vb - s
    vdsx = d - s
    sphi = math.sqrt(phi)
    sarg_neg = torch.sqrt(torch.clamp(phi - vbx, min=1e-30))
    sarg_pos_raw = sphi - vbx / (2.0 * sphi)
    sarg = torch.where(vbx <= 0, sarg_neg, torch.clamp(sarg_pos_raw, min=0.0))
    dsarg_dvbx = torch.where(vbx <= 0, -0.5 / sarg_neg,
                             torch.where(sarg_pos_raw > 0, torch.full_like(vbx, -0.5 / sphi), torch.zeros_like(vbx)))
    von = (vto - gamma * sphi) + gamma * sarg
    vgst = vgx - von
    dvgst_ds = -1.0 + gamma * dsarg_dvbx         # d vbx / d s = -1
    dvgst_dvb = -gamma * dsarg_dvbx              # body effect through vbx
    betap = beta * (1.0 + lam * vdsx)
    sat = vgst <= vdsx
    q = vgst - 0.5 * vdsx
    i_sat = 0.5 * betap * vgst * vgst
    i_lin = betap * vdsx * q
    di_dd_sat = 0.5 * beta * lam * vgst * vgst
    di_ds_sat = -di_dd_sat + betap * vgst * dvgst_ds
    di_dg_sat = betap * vgst
    di_db_sat = betap * vgst * dvgst_dvb
    di_dd_lin = beta * lam * vdsx * q + betap * (vgst - vdsx)
    di_ds_lin = -beta * lam * vdsx * q - betap * q + betap * vdsx * (dvgst_ds + 0.5)
    di_dg_lin = betap * vdsx
    di_db_lin = betap * vdsx * dvgst_dvb
    on = vgst > 0
    z = torch.zeros_like(vgst)
    i = torch.where(on, torch.where(sat, i_sat, i_lin), z)
    di_dd = torch.where(on, torch.where(sat, di_dd_sat, di_dd_lin), z)
    di_ds = torch.where(on, torch.where(sat, di_ds_sat, di_ds_lin), z)
    di_dg = torch.where(on, torch.where(sat, di_dg_sat, di_dg_lin), z)
    di_db = torch.where(on, torch.where(sat, di_db_sat, di_db_lin), z)
    I = torch.where(fwd, i, -i)
    dI_dvd = torch.where(fwd, di_dd, -di_ds)
    dI_dvs = torch.where(fwd, di_ds, -di_dd)
    dI_dvg = torch.where(fwd, di_dg, -di_dg)
    dI_dvb = torch.where(fwd, di_db, -di_db)
    return I, dI_dvd, dI_dvs, dI_dvg, dI_dvb


def solve4(J: Tensor, B: Tensor) -> Tensor:
    """Elementwise Gaussian elimination (no pivoting) for a batch of 4x4 systems J X = B, J (N, 4, 4),
    B (N, 4, k): the internal KCL Jacobian is diagonally dominant with a negative diagonal."""
    A = [[J[:, i, j] for j in range(4)] for i in range(4)]
    R = [B[:, i] for i in range(4)]
    for c in range(4):
        for r in range(c + 1, 4):
            f = A[r][c] / A[c][c]
            for j in range(c + 1, 4):
                A[r][j] = A[r][j] - f * A[c][j]
            R[r] = R[r] - f.unsqueeze(-1) * R[c]
    X = [None] * 4
    for r in (3, 2, 1, 0):
        acc = R[r]
        for j in range(r + 1, 4):
            acc = acc - A[r][j].unsqueeze(-1) * X[j]
        X[r] = acc / A[r][r].unsqueeze(-1)
    return torch.stack(X, 1)


def solve_n(J: Tensor, B: Tensor) -> Tensor:
    """`solve4` for a batch of n x n systems (the six-node chain of cells/diode2_nmos.py): elementwise Gaussian elimination without
    pivoting, J (N, n, n), B (N, n, k); the internal KCL Jacobians are diagonally dominant with a negative diagonal."""
    n = J.shape[-1]
    A = [[J[:, i, j] for j in range(n)] for i in range(n)]
    R = [B[:, i] for i in range(n)]
    for c in range(n):
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            for j in range(c + 1, n):
                A[r][j] = A[r][j] - f * A[c][j]
            R[r] = R[r] - f.unsqueeze(-1) * R[c]
    X = [None] * n
    for r in range(n - 1, -1, -1):
        acc = R[r]
        for j in range(r + 1, n):
            acc = acc - A[r][j].unsqueeze(-1) * X[j]
        X[r] = acc / A[r][r].unsqueeze(-1)
    return torch.stack(X, 1)


FUSED_DEFAULT = os.environ.get("CLLN_FASTCELL_FUSED", "1") == "1"     # task clln-solver-speed: the fused float64 internal solve
FUSED_N_FIRST = int(os.environ.get("CLLN_FASTCELL_N_FIRST", "3")) or None   # its first-chunk length (None = n_chunk)


class DiodeNmosVarCell(DiodeNmosCell):
    name = "diode_nmos_var"
    n_chunk: int = 4
    n_chunks: int = 12
    scalar_tol: float = 1e-15
    scalar_step_tol: float = 1e-15
    scalar_tol32: float = 1e-8         # the float32 twin (ImplicitCell.newton_tol32): 100x the single-precision roundoff of a 1 mA current; below it the
                                       # chain runs to its chunk limit on the ohm-scale series resistances (2x the chunks at 1e-9, none at 1e-8)
    scalar_step_tol32: float = 1e-6    # and a relative step of 10x the float32 epsilon
    bracket_margin: float = 0.5
    vm_step_max: float = 0.15    # V per scalar Newton step (the parent's vj_step_max)
    far_residual: float = 1e-2   # A; a scalar residual above this is unphysical (bisection instead of Newton)
    # positions of the chain's nodes in u (a subclass with more internal nodes, cells/diode2_nmos.py, moves them): the scalar unknown V_m,
    # the diode's anode' node whose series resistance carries I_a, the nMOS drain' node (the bulk-drain junction) and the source' node (I_b)
    vm_index: int = 1
    vap_index: int = 0
    vmp_index: int = 2
    vbp_index: int = 3

    def __init__(self, gate_ref: str = "ground", body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0,
                 v_range=(0.0, 1.2), mos_params=NMOS_LVL1, diode_params=DIODE_1N4148, compile: Optional[bool] = None,
                 diode: str = "1n4148", temp_c: float = 27.0):
        """`diode` (edge screen 2): a stock diode card key of spice_specs.DIODE_CARDS in place of the 1N4148 (plain wiring only); the
        chain, the Jacobians and the SPICE spec follow the card's IS, N and RS. The cold start of the scalar solve puts the diode
        drop at the card's turn-on (1 mA) for the other cards and keeps the parent's 0.5 V guess for the 1N4148 (bit-identical runs).
        `temp_c` (task clln-temperature): the simulator temperature with the cards' TNOM at 27 C; the diode's IS and the Level-1 card's
        VTO, KP, PHI and junction IS are scaled as ngspice's diotemp.c / mos1temp.c do (cells/thermal.py) and every junction law takes
        the thermal voltage vt(T); 27 C leaves every parameter bit-identical. The SPICE side sets `.options TEMP=T TNOM=27`
        (spice/options.temperature_options) on the same card; the series resistances carry no temperature coefficient on either side."""
        assert gate_ref in GATE_REFS and body in BODIES
        if diode != "1n4148":
            assert gate_ref == "ground" and body == "ground", "the diode-card variants use the plain wiring"
            diode_params = diode_card(diode)[0]
            v_range = (0.0, 5.5) if v_range == (0.0, 1.2) else v_range
        super().__init__(body, theta_lo, theta_hi, v_range, mos_params, diode_params)
        self.gate_ref = gate_ref
        self.diode = diode
        self.temp_c = float(temp_c)
        self.vt = VT_27C if self.temp_c == 27.0 else vt_at(self.temp_c)
        if self.temp_c != 27.0:
            self.d = {k: v for k, v in diode_params_at(self.d, self.temp_c).items() if k not in ("vt", "temp_c")}
            self.p = {k: v for k, v in mos1_params_at(self.p, self.temp_c).items() if k not in ("vt", "temp_c")}
        self.v_on = 0.5 if diode == "1n4148" else min(max(diode_turn_on(self.d, vt=self.vt), 0.05), 3.0)
        # the scalar solve's bracket around [min(va, vb), max(va, vb)]: an edge below its turn-on lets the internal node float down until the
        # diode's gmin leak balances the channel side's (the node sits up to a turn-on below a), so the margin must cover the card's turn-on;
        # the 1N4148's 0.5 V (the parent's) is kept as is so the tier's cell A runs stay bit-identical
        if diode != "1n4148":
            self.bracket_margin = self.v_on + 0.5
        self.params = {"gate_ref": gate_ref, "body": body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}
        if diode != "1n4148":
            self.params["diode"] = diode
        if self.temp_c != 27.0:
            self.params["temp_c"] = self.temp_c
        self.reciprocal = False
        self.compile = (os.environ.get("CLLN_FASTCELL_COMPILE", "0") == "1") if compile is None else bool(compile)
        self._compiled = None
        # task clln-solver-speed: the fused float64 path (`_solve_fused`); False = the original path. The default applies to this
        # class only: the subclasses' chains (cells/diode2_nmos.py, diode_r_nmos.py, diode_pmos.py) have their own cold guesses, and
        # the fused start relies on the cold guess lying inside the bracket (checked here, not there)
        self.fused = FUSED_DEFAULT and type(self) is DiodeNmosVarCell
        self.n_first = FUSED_N_FIRST        # the fused path's first-chunk length (None = n_chunk); the iterates do not depend on it
        self.last_vm_sens = None            # (dVm/dva, dVm/dvb) of the last fused `didv_theta` call, None after any other call
        self._fused_fns = None
        self.n_fallback = 0
        self.n_solved = 0
        self.n_calls = 0
        self.n_chunks_used = 0

    # ----- wiring helpers ----------------------------------------------------------------------------------
    def _vgate(self, vm: Tensor, vb: Tensor, theta: Tensor) -> Tensor:
        if self.gate_ref == "b":
            return vb + theta
        if self.gate_ref == "m":
            return vm + theta
        return theta

    def _vbody(self, vb: Tensor) -> Tensor:
        return vb if self.body == "source" else torch.zeros_like(vb)

    def initial_u(self, va, vb, theta):
        vm = torch.where(va > vb, torch.maximum(vb, va - self.v_on), 0.5 * (va + vb))
        return torch.stack([va, vm, vm, vb], dim=-1)

    # ----- exact residual (the parent's machinery: autograd Jacobian, damped Newton, IFT) -----------------
    def residual(self, u, va, vb, theta, g_shunt):
        vap, vm, vmp, vbp = u[..., 0], u[..., 1], u[..., 2], u[..., 3]
        p = self.p
        ij = diode_junction(vap - vm, self.d["is_"], self.d["n"], self.gmin, self.vt)
        vg = self._vgate(vm, vb, theta)
        vbody = self._vbody(vb)
        ich = mos1_channel_partials(vmp, vg, vbp, vbody, p)[0]
        c_bd = mos1_junction(vbody - vmp, p["is_"], self.gmin, self.vt)
        c_bs = mos1_junction(vbody - vbp, p["is_"], self.gmin, self.vt)
        r0 = (va - vap) / self.rsd - ij - g_shunt * vap
        r1 = ij - (vm - vmp) / self.rd - g_shunt * vm
        if self.gate_ref == "m":
            r1 = r1 - g_shunt * vg                     # the gate node's shunt current, drawn from m through the B source
        r2 = (vm - vmp) / self.rd - ich - g_shunt * vmp + c_bd
        r3 = ich - (vbp - vb) / self.rs - g_shunt * vbp + c_bs
        return torch.stack([r0, r1, r2, r3], dim=-1)

    def terminals(self, u, va, vb, theta, g_shunt: float = 0.0):
        Ia = (va - u[..., 0]) / self.rsd
        Ib = (u[..., 3] - vb) / self.rs
        if self.body == "source":
            c_bd = mos1_junction(vb - u[..., 2], self.p["is_"], self.gmin, self.vt)
            c_bs = mos1_junction(vb - u[..., 3], self.p["is_"], self.gmin, self.vt)
            Ib = Ib - (c_bd + c_bs)
        if self.gate_ref == "b":
            Ib = Ib - g_shunt * (vb + theta)          # the gate node's shunt current, drawn from b through the B source
        return Ia, Ib

    # ----- the chain: everything from V_m ------------------------------------------------------------------
    def _chain(self, vm: Tensor, va: Tensor, vb: Tensor, theta: Tensor, g_shunt: float):
        d, p = self.d, self.p
        is_d, n_d = d["is_"], d["n"]
        vt = self.vt
        vte = n_d * vt
        gmin = self.gmin
        rsd, rd, rs = self.rsd, self.rd, self.rs
        gj = p["is_"] / vt + gmin
        g_ad = 1.0 / rsd + g_shunt
        a0 = (va - vm) / rsd - g_shunt * vm
        b0 = g_ad + gmin
        c = a0 + is_d
        lz = math.log(is_d / (b0 * vte)) + c / (b0 * vte)
        x = c / b0 - vte * lambertw_pos(lz)
        for _ in range(2):
            ij = diode_junction(x, is_d, n_d, gmin, vt)
            dij = diode_junction_deriv(x, is_d, n_d, gmin, vt)
            h = a0 - g_ad * x - ij
            x = x + h / (g_ad + dij)
        ij = diode_junction(x, is_d, n_d, gmin, vt)
        dij = diode_junction_deriv(x, is_d, n_d, gmin, vt)
        g_m = g_shunt * (2.0 * vm + theta) if self.gate_ref == "m" else g_shunt * vm     # shunt currents leaving m
        vmp = vm - rd * (ij - g_m)
        vbody = self._vbody(vb)
        c_bd = mos1_junction(vbody - vmp, p["is_"], gmin, vt)
        jd = mos1_junction_deriv(vbody - vmp, p["is_"], gmin, vt)
        ireq = (vm - vmp) / rd - g_shunt * vmp + c_bd
        gb = 1.0 / rs + g_shunt + gj
        vbp = (ireq + vb / rs + gj * vbody) / gb                 # exact when the bulk-source junction is reverse biased
        for _ in range(2):                                        # polish on the two-branch junction law (forward branch when b' < body)
            f3 = ireq - (vbp - vb) / rs - g_shunt * vbp + mos1_junction(vbody - vbp, p["is_"], gmin, vt)
            js = mos1_junction_deriv(vbody - vbp, p["is_"], gmin, vt)
            vbp = vbp + f3 / (1.0 / rs + g_shunt + js)
        js = mos1_junction_deriv(vbody - vbp, p["is_"], gmin, vt)
        gb = 1.0 / rs + g_shunt + js
        vg = self._vgate(vm, vb, theta)
        ich, dich_dvd, dich_dvs, dich_dvg, _ = mos1_channel_partials(vmp, vg, vbp, vbody, p)
        R = ireq - ich
        dx = -g_ad / (g_ad + dij)
        dij_dvm = dij * dx
        dvmp = 1.0 - rd * (dij_dvm - (2.0 * g_shunt if self.gate_ref == "m" else g_shunt))
        direq = (1.0 - dvmp) / rd - (g_shunt + jd) * dvmp
        dvbp = direq / gb
        dvg = 1.0 if self.gate_ref == "m" else 0.0
        dR = direq - (dich_dvd * dvmp + dich_dvs * dvbp + dich_dvg * dvg)
        return R, dR, x, ij, vmp, vbp

    def _solve_vm(self, vm, lo, hi, va, vb, theta, g_shunt: float, n_iter: Optional[int] = None):
        done = torch.zeros_like(vm, dtype=torch.bool)
        f64 = vm.dtype == torch.float64
        s_tol = self.scalar_tol if f64 else self.scalar_tol32
        st_tol = self.scalar_step_tol if f64 else self.scalar_step_tol32
        for _ in range(self.n_chunk if n_iter is None else n_iter):
            R, dR, x, ij, vmp, vbp = self._chain(vm, va, vb, theta, g_shunt)
            vm, lo, hi, done = self._vm_update(vm, lo, hi, done, R, dR, s_tol, st_tol)
        return vm, lo, hi, done

    def _vm_update(self, vm, lo, hi, done, R, dR, s_tol: float, st_tol: float):
        """One scalar Newton update of V_m from the chain's residual R and slope dR at vm (the body of `_solve_vm`)."""
        # a NaN residual arises on the low side of the root only (an iterate volts below the diode's cathode drives amperes through the
        # junction and the channel-side nodes past the junction laws' overflow); count it as a far positive residual so the bracket's
        # low end moves up and the bisection continues (a NaN left in place never moved the bracket and stalled the iterate at the
        # midpoint until the fallback; edge screen 2, the 3.5 V drop at a 6 V knob)
        R = torch.where(torch.isnan(R), torch.full_like(R, 2.0 * self.far_residual), R)
        lo = torch.where(R > 0, vm, lo)
        hi = torch.where(R < 0, vm, hi)
        step = (-R / dR).clamp(-self.vm_step_max, self.vm_step_max)     # the diode exponential makes far-side Newton steps crawl
        vm_new = vm + step
        # far from the root the chain's junction currents overflow (amperes through the diode, the bulk junction forward
        # biased by volts) and the Newton step collapses below the step tolerance: bisect on the bracket instead
        far = R.abs() > self.far_residual
        bad = far | ~torch.isfinite(vm_new) | (vm_new <= lo) | (vm_new >= hi)
        vm_new = torch.where(bad, 0.5 * (lo + hi), vm_new)
        done = done & ~far
        done = done | (R.abs() <= s_tol) | (step.abs() <= st_tol * (1.0 + vm.abs()))
        vm = torch.where(done, vm, vm_new)
        return vm, lo, hi, done

    def _finish(self, vm, va, vb, theta, g_shunt: float):
        R, dR, x, ij, vmp, vbp = self._chain(vm, va, vb, theta, g_shunt)
        return torch.stack([vm + x, vm, vmp, vbp], dim=-1)

    def _solver(self):
        if not self.compile:
            return self._solve_vm, self._finish
        if self._compiled is None:
            # the card's floats (IS, N, RS) are constants of the chain: specialize them (torch 2.11's default treats Python floats as
            # symbolic and builds a guard on the derived log(IS / (b0 n V_T)) that fails on the frame it was created for the Schottky and
            # LED cards of edge screen 2; the 1N4148 passed by the rounding of that expression alone)
            import torch._dynamo
            torch._dynamo.config.specialize_float = True
            self._compiled = (torch.compile(self._solve_vm, dynamic=True), torch.compile(self._finish, dynamic=True))
        return self._compiled

    # ----- the fused float64 path (task clln-solver-speed) ------------------------------------------------------
    # The same scalar Newton, the same bracket, the same warm/cold choice, the same acceptance test and the same IFT
    # derivatives as `solve_internal` + `didv_theta`, with (i) the warm-start choice, (ii) the finish, the residual check and
    # the derivatives each as one compiled function instead of hundreds of eager kernels, and (iii) every chunk after the
    # first run only on the edges that are not done yet (an edge's iterate is frozen once done, so compacting is exact). The
    # results equal the original path's to the last bits up to kernel fusion (FMA contraction); tests/test_runbatch.py.
    def _start_chunk(self, vm_w_raw, va, vb, theta, g_shunt: float, warm: bool, n_iter: int):
        """`solve_internal`'s start (the warm or the cold guess, whichever has the smaller scalar residual) and its first chunk.
        The chain at the chosen start is the one already evaluated for the choice, so the first update reuses it (the clamp to
        the bracket is a no-op there: the warm guess is clamped and the cold one lies between the terminal voltages)."""
        vm_cold = self.initial_u(va, vb, theta)[..., self.vm_index]
        lo = torch.minimum(va, vb) - self.bracket_margin
        hi = torch.maximum(va, vb) + self.bracket_margin
        R_c, dR_c = self._chain(vm_cold, va, vb, theta, g_shunt)[:2]
        if warm:
            vm_w = torch.minimum(torch.maximum(vm_w_raw, lo), hi)
            R_w, dR_w = self._chain(vm_w, va, vb, theta, g_shunt)[:2]
            pick = R_w.abs() <= R_c.abs()
            vm = torch.where(pick, vm_w, vm_cold); R = torch.where(pick, R_w, R_c); dR = torch.where(pick, dR_w, dR_c)
        else:
            vm, R, dR = vm_cold, R_c, dR_c
        f64 = vm.dtype == torch.float64
        s_tol = self.scalar_tol if f64 else self.scalar_tol32
        st_tol = self.scalar_step_tol if f64 else self.scalar_step_tol32
        done = torch.zeros_like(vm, dtype=torch.bool)
        vm, lo, hi, done = self._vm_update(vm, lo, hi, done, R, dR, s_tol, st_tol)
        for _ in range(n_iter - 1):
            R, dR = self._chain(vm, va, vb, theta, g_shunt)[:2]
            vm, lo, hi, done = self._vm_update(vm, lo, hi, done, R, dR, s_tol, st_tol)
        return vm, lo, hi, done

    def _derivs(self, u_star, va, vb, theta, g_shunt: float):
        """`didv_theta`'s body after the internal solve: (r2, Ia, Ib, dIa_a, dIa_b, dIb_a, dIb_b, dIa_t, dIb_t, dVm/dva, dVm/dvb) with
        r2 = |r(u*)|^2; the last two are the internal node's sensitivities that `RunBatch(predict=True)` uses to move the warm start
        along the outer Newton step."""
        r = self.residual(u_star, va, vb, theta, g_shunt)
        J, dr_a, dr_b, dr_t, jd, js = self._parts(u_star, va, vb, theta, g_shunt)
        sol = self._lin_solve(J, torch.stack([r, dr_a, dr_b, dr_t], -1))
        u = u_star - sol[:, :, 0]
        du_a, du_b, du_t = -sol[:, :, 1], -sol[:, :, 2], -sol[:, :, 3]
        Ia, Ib = self.terminals(u, va, vb, theta, g_shunt)
        rsd, rs = self.rsd, self.rs
        ka, km, kb = self.vap_index, self.vmp_index, self.vbp_index
        dIa_a = (1.0 - du_a[:, ka]) / rsd; dIa_b = -du_b[:, ka] / rsd; dIa_t = -du_t[:, ka] / rsd
        dIb_a = du_a[:, kb] / rs; dIb_b = (du_b[:, kb] - 1.0) / rs; dIb_t = du_t[:, kb] / rs
        if self.gate_ref == "b":
            dIb_b = dIb_b - g_shunt; dIb_t = dIb_t - g_shunt
        if self.body == "source":
            dIb_a = dIb_a + jd * du_a[:, km] + js * du_a[:, kb]
            dIb_b = dIb_b - jd * (1.0 - du_b[:, km]) - js * (1.0 - du_b[:, kb])
            dIb_t = dIb_t + jd * du_t[:, km] + js * du_t[:, kb]
        kv = self.vm_index
        return (r * r).sum(-1), Ia, Ib, dIa_a, dIa_b, dIb_a, dIb_b, dIa_t, dIb_t, du_a[:, kv], du_b[:, kv]

    def _post(self, vm, va, vb, theta, g_shunt: float):
        u = self._finish(vm, va, vb, theta, g_shunt)
        return (u,) + self._derivs(u, va, vb, theta, g_shunt)

    def _post_terminals(self, vm, va, vb, theta, g_shunt: float):
        u = self._finish(vm, va, vb, theta, g_shunt)
        r = self.residual(u, va, vb, theta, g_shunt)
        Ia, Ib = self.terminals(u, va, vb, theta, g_shunt)
        return u, (r * r).sum(-1), Ia, Ib

    def _fused(self):
        if self._fused_fns is None:
            fns = dict(start_chunk=self._start_chunk, post=self._post, post_t=self._post_terminals, derivs=self._derivs)
            if self.compile:
                import torch._dynamo
                torch._dynamo.config.specialize_float = True
                fns = {k: torch.compile(f, dynamic=True) for k, f in fns.items()}
            self._fused_fns = fns
        return self._fused_fns

    def _solve_fused(self, va, vb, theta, u0, g_shunt: float, derivs: bool):
        """(u*, conv, outs): outs = (Ia, Ib, dIa_a, dIa_b, dIb_a, dIb_b, dIa_t, dIb_t) with derivs, else (Ia, Ib)."""
        with torch.no_grad():
            va = va.detach(); vb = vb.detach(); theta = theta.detach()
            fns = self._fused()
            chunk, _ = self._solver()
            n_first = self.n_first or self.n_chunk
            vm, lo, hi, done = fns["start_chunk"](va if u0 is None else u0[..., self.vm_index], va, vb, theta, g_shunt, u0 is not None, n_first)
            self.n_chunks_used += 1
            idx = None
            left = self.n_chunks * self.n_chunk - n_first           # the original iteration cap, whatever the first chunk's length
            while left > 0:
                if bool(done.all()):
                    break
                # later chunks on the edges still iterating only (a done edge's iterate is frozen, the result is the same)
                sub = torch.nonzero(~done).squeeze(-1) if idx is None else idx[torch.nonzero(~done).squeeze(-1)]
                idx = sub
                n_it = min(self.n_chunk, left)
                left -= n_it
                vs, ls, hs, done = chunk(vm[sub], lo[sub], hi[sub], va[sub], vb[sub], theta[sub], g_shunt, n_it)
                vm = vm.index_copy(0, sub, vs); lo = lo.index_copy(0, sub, ls); hi = hi.index_copy(0, sub, hs)
                self.n_chunks_used += 1
            out = fns["post" if derivs else "post_t"](vm, va, vb, theta, g_shunt)
            u, r2, outs = out[0], out[1], list(out[2:])
            self.last_vm_sens = tuple(outs[8:]) if derivs else None
            conv = r2 < self.newton_tol_for(u.dtype) ** 2 * 1e4
            self.n_solved += int(u.numel() // self.n_internal); self.n_calls += 1
            if not bool(conv.all()):
                bad = torch.nonzero(~conv).squeeze(-1)
                self.n_fallback += int(bad.numel())
                u_sub, c_sub = self._fallback_newton(va[bad], vb[bad], theta[bad], g_shunt)
                u = u.clone(); u[bad] = u_sub
                conv = conv.clone(); conv[bad] = c_sub
                if derivs:
                    o_sub = fns["derivs"](u_sub, va[bad], vb[bad], theta[bad], g_shunt)[1:]
                else:
                    o_sub = self.terminals(u_sub, va[bad], vb[bad], theta[bad], g_shunt)
                for o, v in zip(outs, o_sub):
                    o[bad] = v
            return u, conv, outs[:8] if derivs else outs

    def solve_internal(self, va, vb, theta, u0=None, g_shunt: float = 0.0):
        if self.fused and va.dtype == torch.float64:
            u, conv, _ = self._solve_fused(va, vb, theta, u0, g_shunt, derivs=False)
            return u, conv
        with torch.no_grad():
            va = va.detach(); vb = vb.detach(); theta = theta.detach()
            vm_cold = self.initial_u(va, vb, theta)[..., self.vm_index]
            lo = torch.minimum(va, vb) - self.bracket_margin
            hi = torch.maximum(va, vb) + self.bracket_margin
            chunk, finish = self._solver()
            if u0 is None:
                vm = vm_cold
            else:
                # a warm start from another sample's equilibrium can sit on the wrong side of the diode turn-on (an edge that
                # was off and is now on): start from whichever of the warm and the cold guess has the smaller scalar residual
                vm_w = torch.minimum(torch.maximum(u0[..., self.vm_index], lo), hi)
                R_w = self._chain(vm_w, va, vb, theta, g_shunt)[0]
                R_c = self._chain(vm_cold, va, vb, theta, g_shunt)[0]
                vm = torch.where(R_w.abs() <= R_c.abs(), vm_w, vm_cold)
            vm = torch.minimum(torch.maximum(vm, lo), hi)
            for _ in range(self.n_chunks):
                vm, lo, hi, done = chunk(vm, lo, hi, va, vb, theta, g_shunt)
                self.n_chunks_used += 1
                if bool(done.all()):
                    break
            u = finish(vm, va, vb, theta, g_shunt)
            r = self.residual(u, va, vb, theta, g_shunt)
            tol2 = self.newton_tol_for(u.dtype) ** 2
            conv = (r * r).sum(-1) < tol2 * 1e4
            self.n_solved += int(u.numel() // self.n_internal); self.n_calls += 1
            if u.dtype != torch.float64:
                # the float32 phase of runbatch's mixed-precision solve: the chain's result is a warm start for the float64 polish, so
                # single-precision roundoff on the 4-D residual (the ohm-scale series resistances) must not trigger the 60-iteration fallback
                return u, done
            if not bool(conv.all()):
                idx = torch.nonzero(~conv).squeeze(-1)
                self.n_fallback += int(idx.numel())
                u_sub, c_sub = self._fallback_newton(va[idx], vb[idx], theta[idx], g_shunt)
                u = u.clone(); u[idx] = u_sub
                conv = conv.clone(); conv[idx] = c_sub
            return u, conv

    def _fallback_newton(self, va, vb, theta, g_shunt: float):
        """The parent's damped 4-D Newton (line search on the residual norm, junction step limit) from the safe initial guess,
        with the elementwise `solve4` in place of torch.linalg.solve so that an extreme iterate (a junction forward biased by volts
        gives a 1e120 S conductance and an exactly singular pivot) never raises; such elements take a zero step and the final
        acceptance test reports them as non-converged instead."""
        with torch.no_grad():
            u = self.initial_u(va, vb, theta)
            tol2 = self.newton_tol_for(u.dtype) ** 2
            conv = torch.zeros(u.shape[:-1], dtype=torch.bool, device=u.device)
            for _ in range(self.newton_max_iter):
                r = self.residual(u, va, vb, theta, g_shunt)
                nr = (r * r).sum(-1)
                conv = nr < tol2
                if bool(conv.all()):
                    break
                J = self._jac_u(u, va, vb, theta, g_shunt)
                du = self._lin_solve(J, -r.unsqueeze(-1)).squeeze(-1)
                du = torch.where(torch.isfinite(du), du, torch.zeros_like(du))
                du = self.limit_step(u, du)
                alpha = torch.ones_like(nr)
                accepted = conv.clone()
                u_new = u.clone()
                for _ in range(self.max_backtrack):
                    u_try = u + alpha.unsqueeze(-1) * du
                    r_try = self.residual(u_try, va, vb, theta, g_shunt)
                    nr_try = (r_try * r_try).sum(-1)
                    ok = (nr_try <= nr * (1.0 - 1e-4 * alpha)) & torch.isfinite(nr_try)
                    take = ok & ~accepted
                    u_new = torch.where(take.unsqueeze(-1), u_try, u_new)
                    accepted = accepted | ok
                    if bool(accepted.all()):
                        break
                    alpha = torch.where(accepted, alpha, alpha * 0.5)
                u_new = torch.where(accepted.unsqueeze(-1), u_new, u + alpha.unsqueeze(-1) * du)
                u = u_new
            r = self.residual(u, va, vb, theta, g_shunt)
            conv = ((r * r).sum(-1) < tol2 * 1e4) & torch.isfinite(u).all(-1)
            return u, conv

    # ----- analytic Jacobians --------------------------------------------------------------------------------
    def _parts(self, u, va, vb, theta, g_shunt):
        """Everything the Jacobians need at u: (J (N,4,4), dr/dva, dr/dvb, dr/dtheta (N,4), jd, js)."""
        d, p = self.d, self.p
        vap, vm, vmp, vbp = u[..., 0], u[..., 1], u[..., 2], u[..., 3]
        dij = diode_junction_deriv(vap - vm, d["is_"], d["n"], self.gmin, self.vt)
        vbody = self._vbody(vb)
        vg = self._vgate(vm, vb, theta)
        _, dich_dvd, dich_dvs, dich_dvg, dich_dvb = mos1_channel_partials(vmp, vg, vbp, vbody, p)
        jd = mos1_junction_deriv(vbody - vmp, p["is_"], self.gmin, self.vt)     # d c_bd / d vbody; d c_bd / d vmp = -jd
        js = mos1_junction_deriv(vbody - vbp, p["is_"], self.gmin, self.vt)
        z = torch.zeros_like(vm)
        rsd, rd, rs = self.rsd, self.rd, self.rs
        gm_m = dich_dvg if self.gate_ref == "m" else z
        g_m1 = 2.0 * g_shunt if self.gate_ref == "m" else g_shunt
        J = torch.stack([
            torch.stack([-1.0 / rsd - dij - g_shunt, dij, z, z], -1),
            torch.stack([dij, -dij - 1.0 / rd - g_m1, torch.full_like(vm, 1.0 / rd), z], -1),
            torch.stack([z, 1.0 / rd - gm_m, -1.0 / rd - dich_dvd - g_shunt - jd, -dich_dvs], -1),
            torch.stack([z, gm_m, dich_dvd, dich_dvs - 1.0 / rs - g_shunt - js], -1),
        ], -2)
        dr_dva = torch.stack([torch.full_like(z, 1.0 / rsd), z, z, z], -1)
        # d r / d vb: rs path, the gate reference (b), the body (source): junctions and the channel's body effect
        g_b = dich_dvg if self.gate_ref == "b" else z
        if self.body == "source":
            r2_b = -g_b + jd - dich_dvb
            r3_b = torch.full_like(z, 1.0 / rs) + g_b + js + dich_dvb
        else:
            r2_b = -g_b
            r3_b = torch.full_like(z, 1.0 / rs) + g_b
        dr_dvb = torch.stack([z, z, r2_b, r3_b], -1)
        r1_t = torch.full_like(z, -g_shunt) if self.gate_ref == "m" else z
        dr_dth = torch.stack([z, r1_t, -dich_dvg, dich_dvg], -1)
        return J, dr_dva, dr_dvb, dr_dth, jd, js

    def _jac_u(self, u, va, vb, theta, g_shunt):
        return self._parts(u.detach(), va.detach(), vb.detach(), theta.detach(), g_shunt)[0]

    def _lin_solve(self, J: Tensor, B: Tensor) -> Tensor:
        """Elementwise solve of the internal Jacobian systems: `solve4` for the four-node chain, `solve_n` for longer chains."""
        return solve4(J, B) if J.shape[-1] == 4 else solve_n(J, B)

    def terminal_currents(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        shape = torch.broadcast_shapes(va.shape, vb.shape, theta.shape)
        va = va.expand(shape).reshape(-1); vb = vb.expand(shape).reshape(-1); theta = theta.expand(shape).reshape(-1)
        if state is not None:
            state = state.reshape(-1, self.n_internal)
        grad = torch.is_grad_enabled() and (va.requires_grad or vb.requires_grad or theta.requires_grad)
        self.last_vm_sens = None
        if self.fused and va.dtype == torch.float64 and not grad:
            u_star, conv, (Ia, Ib) = self._solve_fused(va, vb, theta, state, g_shunt, derivs=False)
            self.last_converged = conv.reshape(shape)
            return Ia.reshape(shape), Ib.reshape(shape), u_star.reshape(*shape, self.n_internal)
        u_star, conv = self.solve_internal(va, vb, theta, state, g_shunt)
        self.last_converged = conv.reshape(shape)
        if grad:
            # the parent's differentiable path: one-step IFT correction u = u* - J^-1 r(u*; va, vb, theta), J detached
            r = self.residual(u_star, va, vb, theta, g_shunt)
            with torch.no_grad():
                J = self._jac_u(u_star, va.detach(), vb.detach(), theta.detach(), g_shunt)
            u = u_star - torch.linalg.solve(J, r.unsqueeze(-1)).squeeze(-1)
            Ia, Ib = self.terminals(u, va, vb, theta, g_shunt)
            return Ia.reshape(shape), Ib.reshape(shape), u_star.detach().reshape(*shape, self.n_internal)
        Ia, Ib = self.terminals(u_star, va, vb, theta, g_shunt)
        return Ia.reshape(shape), Ib.reshape(shape), u_star.reshape(*shape, self.n_internal)

    def didv_theta(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        """(Ia, Ib, dIa/dva, dIa/dvb, dIb/dva, dIb/dvb, dIa/dtheta, dIb/dtheta, state) by the implicit function
        theorem on the internal KCL with the analytic Jacobian (one elementwise 4x4 solve, four right-hand sides:
        the residual for the one-step correction and the three sensitivities)."""
        with torch.no_grad():
            shape = torch.broadcast_shapes(va.shape, vb.shape, theta.shape)
            va = va.detach().expand(shape).reshape(-1); vb = vb.detach().expand(shape).reshape(-1); theta = theta.detach().expand(shape).reshape(-1)
            if state is not None:
                state = state.reshape(-1, self.n_internal)
            if self.fused and va.dtype == torch.float64:
                u_star, conv, outs = self._solve_fused(va, vb, theta, state, g_shunt, derivs=True)
                self.last_vm_sens = tuple(x.reshape(shape) for x in self.last_vm_sens)
                self.last_converged = conv.reshape(shape)
                return tuple(o.reshape(shape) for o in outs) + (u_star.reshape(*shape, self.n_internal),)
            self.last_vm_sens = None
            u_star, conv = self.solve_internal(va, vb, theta, state, g_shunt)
            r = self.residual(u_star, va, vb, theta, g_shunt)
            J, dr_a, dr_b, dr_t, jd, js = self._parts(u_star, va, vb, theta, g_shunt)
            sol = self._lin_solve(J, torch.stack([r, dr_a, dr_b, dr_t], -1))      # (N, m, 4)
            u = u_star - sol[:, :, 0]
            du_a, du_b, du_t = -sol[:, :, 1], -sol[:, :, 2], -sol[:, :, 3]
            Ia, Ib = self.terminals(u, va, vb, theta, g_shunt)
            rsd, rs = self.rsd, self.rs
            ka, km, kb = self.vap_index, self.vmp_index, self.vbp_index
            dIa_a = (1.0 - du_a[:, ka]) / rsd; dIa_b = -du_b[:, ka] / rsd; dIa_t = -du_t[:, ka] / rsd
            dIb_a = du_a[:, kb] / rs; dIb_b = (du_b[:, kb] - 1.0) / rs; dIb_t = du_t[:, kb] / rs
            if self.gate_ref == "b":
                dIb_b = dIb_b - g_shunt; dIb_t = dIb_t - g_shunt
            if self.body == "source":
                # Ib -= c_bd(vb - vmp) + c_bs(vb - vbp)
                dIb_a = dIb_a + jd * du_a[:, km] + js * du_a[:, kb]
                dIb_b = dIb_b - jd * (1.0 - du_b[:, km]) - js * (1.0 - du_b[:, kb])
                dIb_t = dIb_t + jd * du_t[:, km] + js * du_t[:, kb]
            self.last_converged = conv.reshape(shape)
            R = lambda t: t.reshape(shape)
            return (R(Ia), R(Ib), R(dIa_a), R(dIa_b), R(dIb_a), R(dIb_b), R(dIa_t), R(dIb_t),
                    u_star.reshape(*shape, self.n_internal))

    def didv(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        Ia, Ib, daa, dab, dba, dbb, _, _, st = self.didv_theta(va, vb, theta, state, g_shunt)
        return Ia, Ib, daa, dab, dba, dbb, st

    def dI_dtheta(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        """dI/dtheta of the cell current (mean of the two terminal sensitivities) at (va, vb, theta), elementwise;
        the local ingredient of the cell-specific rule (rules.dith_update)."""
        out = self.didv_theta(va, vb, theta, state, g_shunt)
        return 0.5 * (out[6] + out[7]), out[8]

    def spice_spec(self):
        return diode_nmos_var_spec(self.gate_ref, self.body, self.theta_lo, self.theta_hi, self.diode)

    def to_params(self):
        return dict(self.params)
