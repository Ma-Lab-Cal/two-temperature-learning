"""Cell A with a fast internal solve (E2, results/e2_cella_7x7): the SAME law as `DiodeNmosCell`
(1N4148 diode plus the Level-1 ALD1106 nMOS, body to ground, gate = knob, series resistances,
gmin junctions, simulator shunt at every internal node), the same four internal unknowns
u = (V_a', V_m, V_m', V_b') and the same one-step IFT correction; only `solve_internal` differs.

The exact cell (E0 follow-up 4) re-solves each edge's four internal nodes by a damped 4-D Newton
with an autograd Jacobian and a backtracking line search at every network-solver line-search
trial, which made one lockstep step cost 0.4 to 0.6 s at 12 runs. Here the internal KCL is
reduced to ONE scalar equation in V_m (the node between the diode and the nMOS drain):

  a --RS_d-- a' --junction-- m --rd-- m' --channel(theta)-- b' --rs-- b

- given V_m, the diode node a' is closed form: the junction voltage x = V_a' - V_m solves
  (V_a - V_m - x)/RS_d - g_shunt (V_m + x) = I_j(x) with I_j = IS (e^{x/vte} - 1) + gmin x, a
  Lambert-W expression x = c/b - vte W(z), z = IS/(b vte) exp(c/(b vte)), polished by two Newton
  steps on ngspice's exact junction law (which selects the reverse branch for x < -3 vte);
- the KCL at m gives V_m' = V_m - rd (I_j - g_shunt V_m); the KCL at m' gives the channel current
  the chain requires, I_req = (V_m - V_m')/rd - (g_shunt + g_j) V_m' with g_j = IS_mos/V_T + gmin
  the bulk junction's reverse conductance (exact for V_m' >= 0, the only regime a physical root
  visits); the KCL at b' gives V_b' = (I_req + V_b/rs) / (1/rs + g_shunt + g_j);
- the scalar residual R(V_m) = I_req - I_channel(V_m', theta, V_b') is strictly decreasing in V_m
  (the required current falls, the channel current rises), so a bracketed Newton (bisection
  safeguard, analytic derivative through the chain and the piecewise Level-1 law) converges
  from any start inside [min(V_a, V_b) - 0.3, max(V_a, V_b) + 0.3] V.

The exact 4-D residual of the parent is evaluated at the result; elements that do not meet the
parent's acceptance (100x its 1e-15 A tolerance) fall back to the parent's Newton, warm-started
from the scalar solution. Everything is elementwise (no per-edge line search), so the cost is a
fixed number of elementwise kernels per solve; `CLLN_FASTCELL_COMPILE=1` fuses the scalar solve
with torch.compile (verified bit-for-bit against eager in tests/test_e2_fastcell.py).
Registry name `diode_nmos_fast`; the SPICE spec, artifacts and `name` stay `diode_nmos`.
"""
from __future__ import annotations

import math
import os

import torch

from clln_edges.cells.diode_nmos import DiodeNmosCell, diode_junction
from clln_edges.cells.spice_specs import DIODE_1N4148, NMOS_LVL1, VT_27C

Tensor = torch.Tensor
_E = math.e


def lambertw_pos(lz: Tensor, n_iter: int = 5) -> Tensor:
    """Principal branch W(z) for z = exp(lz) > 0, taken in log form so z never overflows.
    Newton on f(w) = log w + w - lz (concave, increasing): from w0 = log1p(z) (above the root) for
    lz <= 2 and w0 = lz - log lz (below the root) for lz > 2 the iterates converge monotonically and
    stay positive; five steps reach 1e-14 for every lz in [-700, 700] (two polish steps on the exact
    junction law follow in `_chain`)."""
    lz = lz.clamp(min=-700.0)
    z = torch.exp(lz.clamp(max=2.0))
    w = torch.where(lz > 2.0, lz - torch.log(lz.clamp(min=2.0)), torch.log1p(z))
    for _ in range(n_iter):
        w = w - (torch.log(w) + w - lz) * w / (1.0 + w)
    return w


def mos1_channel_partials(vd: Tensor, vg: Tensor, vs: Tensor, vb: Tensor, p=NMOS_LVL1):
    """(I, dI/dvd, dI/dvs) of `clln_edges.cells.mos_lvl1.mos1_channel` at fixed gate and body:
    the Level-1 law (cutoff, saturation, linear; drain-source swap for vds < 0) differentiated
    by hand; tests/test_e2_fastcell.py checks it against autograd."""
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
    dsarg_dvbx = torch.where(vbx <= 0, -0.5 / sarg_neg, torch.where(sarg_pos_raw > 0, torch.full_like(vbx, -0.5 / sphi), torch.zeros_like(vbx)))
    von = (vto - gamma * sphi) + gamma * sarg
    vgst = vgx - von
    dvgst_ds = -1.0 + gamma * dsarg_dvbx         # d vbx / d s = -1
    betap = beta * (1.0 + lam * vdsx)
    sat = vgst <= vdsx
    q = vgst - 0.5 * vdsx
    i_sat = 0.5 * betap * vgst * vgst
    i_lin = betap * vdsx * q
    di_dd_sat = 0.5 * beta * lam * vgst * vgst
    di_ds_sat = -di_dd_sat + betap * vgst * dvgst_ds
    di_dd_lin = beta * lam * vdsx * q + betap * (vgst - vdsx)
    di_ds_lin = -beta * lam * vdsx * q - betap * q + betap * vdsx * (dvgst_ds + 0.5)
    on = vgst > 0
    z = torch.zeros_like(vgst)
    i = torch.where(on, torch.where(sat, i_sat, i_lin), z)
    di_dd = torch.where(on, torch.where(sat, di_dd_sat, di_dd_lin), z)
    di_ds = torch.where(on, torch.where(sat, di_ds_sat, di_ds_lin), z)
    I = torch.where(fwd, i, -i)
    dI_dvd = torch.where(fwd, di_dd, -di_ds)
    dI_dvs = torch.where(fwd, di_ds, -di_dd)
    return I, dI_dvd, dI_dvs


def _diode_junction_deriv(vd: Tensor, is_: float, n: float, gmin: float) -> Tensor:
    """d I_j / d vd of `diode_junction` (same branch selection)."""
    vte = n * VT_27C
    x = torch.clamp(vd / vte, max=300.0)
    fwd = is_ / vte * torch.exp(x) + gmin
    vd_rev = torch.clamp(vd, max=-3.0 * vte)
    rev = 3.0 * is_ * (3.0 * vte / _E) ** 3 / vd_rev ** 4 + gmin
    return torch.where(vd >= -3.0 * vte, fwd, rev)


def _mos1_junction_deriv(vbx: Tensor, is_: float, gmin: float) -> Tensor:
    """d/dv of `clln_edges.cells.mos_lvl1.mos1_junction` (reverse: IS/vt + gmin; forward: IS/vt e^{v/vt} + gmin)."""
    x = torch.clamp(vbx / VT_27C, max=300.0)
    fwd = is_ / VT_27C * torch.exp(x) + gmin
    rev = torch.full_like(vbx, is_ / VT_27C + gmin)
    return torch.where(vbx > 0, fwd, rev)


def _thomas4(J: Tensor, B: Tensor) -> Tensor:
    """Solve J X = B for a batch of TRIDIAGONAL 4x4 matrices J (N, 4, 4) and RHS B (N, 4, k) by the Thomas
    algorithm (elementwise, no pivoting: the internal KCL Jacobian is diagonally dominant)."""
    a = [J[:, i, i - 1] for i in range(1, 4)]          # sub-diagonal a[i-1] = J[i, i-1]
    b = [J[:, i, i] for i in range(4)]                 # diagonal
    c = [J[:, i, i + 1] for i in range(3)]             # super-diagonal c[i] = J[i, i+1]
    d = [B[:, i] for i in range(4)]                    # (N, k) each
    cp = [c[0] / b[0]]
    dp = [d[0] / b[0].unsqueeze(-1)]
    for i in range(1, 4):
        denom = b[i] - a[i - 1] * cp[i - 1]
        if i < 3:
            cp.append(c[i] / denom)
        dp.append((d[i] - a[i - 1].unsqueeze(-1) * dp[i - 1]) / denom.unsqueeze(-1))
    x = [None] * 4
    x[3] = dp[3]
    for i in (2, 1, 0):
        x[i] = dp[i] - cp[i].unsqueeze(-1) * x[i + 1]
    return torch.stack(x, 1)


class DiodeNmosFastCell(DiodeNmosCell):
    name = "diode_nmos"          # same physical cell: same SPICE spec, same artifacts
    n_chunk: int = 4             # bracketed Newton steps per compiled chunk (no host sync inside)
    n_chunks: int = 10           # at most 40 steps; the 4-D residual check below is the acceptance
    scalar_tol: float = 1e-15    # A, on the scalar residual
    scalar_step_tol: float = 1e-15   # relative Newton step below which an element counts as converged
    scalar_tol32: float = 1e-8       # the float32 twins (ImplicitCell.newton_tol32; see diode_nmos_var)
    scalar_step_tol32: float = 1e-6
    bracket_margin: float = 0.3  # V beyond [min(va, vb), max(va, vb)]

    def __init__(self, body: str = "ground", theta_lo: float = 0.4, theta_hi: float = 8.0,
                 v_range=(0.0, 1.2), mos_params=NMOS_LVL1, diode_params=DIODE_1N4148, compile: bool = None):
        assert body == "ground", "the scalar reduction assumes the nMOS body at ground (bulk junctions to 0 V)"
        super().__init__(body, theta_lo, theta_hi, v_range, mos_params, diode_params)
        self.compile = (os.environ.get("CLLN_FASTCELL_COMPILE", "0") == "1") if compile is None else bool(compile)
        self._compiled = None
        self.n_fallback = 0          # elements sent to the parent's 4-D Newton (cumulative)
        self.n_solved = 0
        self.n_chunks_used = 0       # chunks of n_chunk scalar steps run (cumulative, over calls)
        self.n_calls = 0

    # ----- the chain: everything from V_m --------------------------------------------------------
    def _chain(self, vm: Tensor, va: Tensor, vb: Tensor, theta: Tensor, g_shunt: float):
        """Returns (R, dR/dvm, x, ij, vmp, vbp) at the given V_m (elementwise)."""
        d, p = self.d, self.p
        is_d, n_d = d["is_"], d["n"]
        vte = n_d * VT_27C
        gmin = self.gmin
        rsd, rd, rs = self.rsd, self.rd, self.rs
        gj = p["is_"] / VT_27C + gmin                  # bulk junction reverse conductance (mos1_junction, v < 0)
        g_ad = 1.0 / rsd + g_shunt                     # linear conductance seen by the junction node a'
        a0 = (va - vm) / rsd - g_shunt * vm
        b0 = g_ad + gmin
        c = a0 + is_d
        lz = math.log(is_d / (b0 * vte)) + c / (b0 * vte)
        x = c / b0 - vte * lambertw_pos(lz)
        for _ in range(2):                             # polish on ngspice's exact junction law (both branches)
            ij = diode_junction(x, is_d, n_d, gmin)
            dij = _diode_junction_deriv(x, is_d, n_d, gmin)
            h = a0 - g_ad * x - ij
            x = x + h / (g_ad + dij)
        ij = diode_junction(x, is_d, n_d, gmin)
        dij = _diode_junction_deriv(x, is_d, n_d, gmin)
        vmp = vm - rd * (ij - g_shunt * vm)
        ireq = (vm - vmp) / rd - (g_shunt + gj) * vmp
        gb = 1.0 / rs + g_shunt + gj
        vbp = (ireq + vb / rs) / gb
        ich, dich_dvd, dich_dvs = mos1_channel_partials(vmp, theta, vbp, torch.zeros_like(vb), p)
        R = ireq - ich
        # derivatives along the chain
        dx = -g_ad / (g_ad + dij)
        dij_dvm = dij * dx
        dvmp = 1.0 - rd * (dij_dvm - g_shunt)
        direq = (1.0 - dvmp) / rd - (g_shunt + gj) * dvmp
        dvbp = direq / gb
        dR = direq - (dich_dvd * dvmp + dich_dvs * dvbp)
        return R, dR, x, ij, vmp, vbp

    def _solve_vm(self, vm: Tensor, lo: Tensor, hi: Tensor, va: Tensor, vb: Tensor, theta: Tensor, g_shunt: float):
        """One chunk of `n_chunk` bracketed Newton steps on R(V_m) = 0 (R strictly decreasing); returns the
        new (vm, lo, hi, done). Fixed iteration count inside the chunk (no host sync), so it compiles to a
        few fused kernels; the caller checks convergence between chunks."""
        done = torch.zeros_like(vm, dtype=torch.bool)
        f64 = vm.dtype == torch.float64
        s_tol = self.scalar_tol if f64 else self.scalar_tol32
        st_tol = self.scalar_step_tol if f64 else self.scalar_step_tol32
        for _ in range(self.n_chunk):
            R, dR, x, ij, vmp, vbp = self._chain(vm, va, vb, theta, g_shunt)
            lo = torch.where(R > 0, vm, lo)
            hi = torch.where(R < 0, vm, hi)
            step = -R / dR
            vm_new = vm + step
            bad = ~torch.isfinite(vm_new) | (vm_new <= lo) | (vm_new >= hi)
            vm_new = torch.where(bad, 0.5 * (lo + hi), vm_new)
            done = done | (R.abs() <= s_tol) | (step.abs() <= st_tol * (1.0 + vm.abs()))
            vm = torch.where(done, vm, vm_new)
        return vm, lo, hi, done

    def _finish(self, vm: Tensor, va: Tensor, vb: Tensor, theta: Tensor, g_shunt: float):
        R, dR, x, ij, vmp, vbp = self._chain(vm, va, vb, theta, g_shunt)
        return torch.stack([vm + x, vm, vmp, vbp], dim=-1), R

    def _solver(self):
        if not self.compile:
            return self._solve_vm, self._finish
        if self._compiled is None:
            self._compiled = (torch.compile(self._solve_vm, dynamic=True), torch.compile(self._finish, dynamic=True))
        return self._compiled

    def solve_internal(self, va, vb, theta, u0=None, g_shunt: float = 0.0):
        with torch.no_grad():
            va = va.detach(); vb = vb.detach(); theta = theta.detach()
            vm = self.initial_u(va, vb, theta)[..., 1] if u0 is None else u0[..., 1]
            lo = torch.minimum(va, vb) - self.bracket_margin
            hi = torch.maximum(va, vb) + self.bracket_margin
            vm = torch.minimum(torch.maximum(vm, lo), hi)
            chunk, finish = self._solver()
            for k in range(self.n_chunks):
                vm, lo, hi, done = chunk(vm, lo, hi, va, vb, theta, g_shunt)
                self.n_chunks_used += 1
                if bool(done.all()):
                    break
            u, R = finish(vm, va, vb, theta, g_shunt)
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
                u_sub, c_sub = DiodeNmosCell.solve_internal(self, va[idx], vb[idx], theta[idx], u[idx], g_shunt)
                u = u.clone(); u[idx] = u_sub
                conv = conv.clone(); conv[idx] = c_sub
            return u, conv

    # ----- analytic Jacobians (no autograd inside the network Newton) -------------------------------
    def _jac_u_analytic(self, u: Tensor, va: Tensor, vb: Tensor, theta: Tensor, g_shunt: float) -> Tensor:
        """(N, 4, 4) d r_i / d u_j of the parent's residual, by hand; tests/test_e2_fastcell.py checks it
        against the parent's autograd `_jac_u` to roundoff."""
        d, p = self.d, self.p
        vap, vm, vmp, vbp = u[..., 0], u[..., 1], u[..., 2], u[..., 3]
        dij = _diode_junction_deriv(vap - vm, d["is_"], d["n"], self.gmin)
        _, dich_dvd, dich_dvs = mos1_channel_partials(vmp, theta, vbp, torch.zeros_like(vb), p)
        dj_d = _mos1_junction_deriv(-vmp, p["is_"], self.gmin)     # d c_bd / d vmp = -junction'(-vmp)
        dj_s = _mos1_junction_deriv(-vbp, p["is_"], self.gmin)
        z = torch.zeros_like(vm)
        rsd, rd, rs = self.rsd, self.rd, self.rs
        J = torch.stack([
            torch.stack([-1.0 / rsd - dij - g_shunt, dij, z, z], -1),
            torch.stack([dij, -dij - 1.0 / rd - g_shunt, torch.full_like(vm, 1.0 / rd), z], -1),
            torch.stack([z, torch.full_like(vm, 1.0 / rd), -1.0 / rd - dich_dvd - g_shunt - dj_d, -dich_dvs], -1),
            torch.stack([z, z, dich_dvd, dich_dvs - 1.0 / rs - g_shunt - dj_s], -1),
        ], -2)
        return J

    def _jac_u(self, u, va, vb, theta, g_shunt):
        """The parent's IFT step and fallback Newton use the analytic Jacobian too (same numbers, no autograd)."""
        return self._jac_u_analytic(u.detach(), va.detach(), vb.detach(), theta.detach(), g_shunt)

    def terminal_currents(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        """Under autograd (the IFT gradient path) the parent's differentiable path; under no_grad (line-search
        merit evaluations, evaluation solves) the converged internal state is used as is: its one-step IFT
        correction is J^-1 r with |r| < 1e-13 A, below 1e-9 V."""
        if torch.is_grad_enabled() and (va.requires_grad or vb.requires_grad or theta.requires_grad):
            return DiodeNmosCell.terminal_currents(self, va, vb, theta, state, g_shunt)
        shape = torch.broadcast_shapes(va.shape, vb.shape, theta.shape)
        va = va.expand(shape).reshape(-1); vb = vb.expand(shape).reshape(-1); theta = theta.expand(shape).reshape(-1)
        if state is not None:
            state = state.reshape(-1, self.n_internal)
        u_star, conv = self.solve_internal(va, vb, theta, state, g_shunt)
        Ia, Ib = self.terminals(u_star, va, vb, theta)
        self.last_converged = conv.reshape(shape)
        return Ia.reshape(shape), Ib.reshape(shape), u_star.reshape(*shape, self.n_internal)

    def didv(self, va, vb, theta, state=None, g_shunt: float = 0.0):
        """(Ia, Ib, dIa/dva, dIa/dvb, dIb/dva, dIb/dvb, state) by the implicit function theorem on the 4-D
        internal KCL with the analytic Jacobian: du/dva = -J^-1 e_0 / RS_d, du/dvb = -J^-1 e_3 / rs; the
        one-step IFT correction u = u* - J^-1 r is applied as in the parent (one batched solve, three RHS)."""
        with torch.no_grad():
            shape = torch.broadcast_shapes(va.shape, vb.shape, theta.shape)
            va = va.detach().expand(shape).reshape(-1); vb = vb.detach().expand(shape).reshape(-1); theta = theta.detach().expand(shape).reshape(-1)
            if state is not None:
                state = state.reshape(-1, self.n_internal)
            u_star, conv = self.solve_internal(va, vb, theta, state, g_shunt)
            r = self.residual(u_star, va, vb, theta, g_shunt)
            J = self._jac_u_analytic(u_star, va, vb, theta, g_shunt)
            z = torch.zeros_like(r[:, 0])
            e0 = torch.stack([torch.full_like(z, 1.0 / self.rsd), z, z, z], -1)
            e3 = torch.stack([z, z, z, torch.full_like(z, 1.0 / self.rs)], -1)
            sol = _thomas4(J, torch.stack([r, e0, e3], -1))       # (N, 4, 3): J is tridiagonal
            u = u_star - sol[:, :, 0]
            du_dva = -sol[:, :, 1]; du_dvb = -sol[:, :, 2]
            Ia, Ib = self.terminals(u, va, vb, theta)
            dIa_dva = (1.0 - du_dva[:, 0]) / self.rsd
            dIa_dvb = -du_dvb[:, 0] / self.rsd
            dIb_dva = du_dva[:, 3] / self.rs
            dIb_dvb = (du_dvb[:, 3] - 1.0) / self.rs
            self.last_converged = conv.reshape(shape)
            R = lambda t: t.reshape(shape)
            return R(Ia), R(Ib), R(dIa_dva), R(dIa_dvb), R(dIb_dva), R(dIb_dvb), u_star.reshape(*shape, self.n_internal)

    def to_params(self):
        return {"body": self.body, "theta_lo": self.theta_lo, "theta_hi": self.theta_hi}
