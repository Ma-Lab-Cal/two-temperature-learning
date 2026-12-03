"""Torch-free cell A (1N4148 diode from terminal a to the internal node m, Level-1 ALD1106 nMOS from m to
terminal b, gate = knob theta referenced to ground, body to ground) for the ngspice trainers: the internal
state from the terminal voltages and the knob sensitivity dI/dtheta of the cell-specific rule
(`clln_edges.rules.dith_update`, E2b), in numpy only, so that `spice/trainer.py` and the `trainer_k.py`
workers stay torch-free.

Why recompute rather than read: ngspice already solves the four internal nodes of every edge in the free
phase, but the resident netlist saves the network nodes only (`spice/netlist.py`; saving and reading the
thousands of internal vectors was a third of the per-`.op` cost, docs/NGSPICE_COST.md). Re-deriving the
state from the two terminal voltages costs a vectorized scalar Newton over the edges, iterated on the
unconverged elements only (25 ms per hinge-active sample on the 4500-edge k16h125 graph, a third of one `.op`
there; results/ngspice_rule/cost/cost.md), and needs no netlist change.

The chain is the one E2b's fast cell uses (`clln_edges/cells/diode_nmos_var.py`, gate_ref "ground", body
"ground"), re-derived here in numpy line by line:
  a --RS_d-- a' --junction-- m --rd-- m' --channel(theta)-- b' --rs-- b
- given V_m the diode node a' is closed form (Lambert W on the forward junction law, two polish steps on
  ngspice's two-branch junction law);
- the KCL at m gives V_m', the KCL at m' the channel current the chain requires (bulk-drain junction exact),
  the KCL at b' gives V_b' (bulk-source junction, two polish steps);
- R(V_m) = I_required - I_channel is strictly decreasing, a bracketed Newton with a bisection safeguard
  converges from the cold start; the exact 4-D residual is checked and elements outside the acceptance fall
  back to a damped 4-D Newton (counted, never raising).
dI/dtheta comes from the implicit function theorem on the 4-D internal KCL with the analytic Jacobian:
du/dtheta = -J^-1 dr/dtheta, dI_a/dtheta = -du_0/RS_d, dI_b/dtheta = du_3/rs, dI/dtheta = their mean, the
same quantity `DiodeNmosVarCell.dI_dtheta` returns (tests/test_ngspice_rule.py: 600 random points of the
validated box agree to 1e-9 relative).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from clln_edges.cells.spice_specs import DIODE_1N4148, NMOS_LVL1, VT_27C

_E = math.e
N_INTERNAL = 4
# solver settings, the fast cell's (diode_nmos_var.DiodeNmosVarCell)
N_CHUNK = 4
N_CHUNKS = 12
SCALAR_TOL = 1e-15
SCALAR_STEP_TOL = 1e-15
BRACKET_MARGIN = 0.5
VM_STEP_MAX = 0.15
FAR_RESIDUAL = 1e-2
NEWTON_TOL = 1e-15          # ImplicitCell.newton_tol
NEWTON_MAX_ITER = 60
MAX_BACKTRACK = 12
VJ_STEP_MAX = 0.15


def _params(mos_params=NMOS_LVL1, diode_params=DIODE_1N4148):
    p = dict(mos_params); d = dict(diode_params)
    return p, d, p["rsh"] * p["nrd"], p["rsh"] * p["nrs"], d["rs"]


def lambertw_pos(lz: np.ndarray, n_iter: int = 5) -> np.ndarray:
    """Principal branch W(z) for z = exp(lz) > 0 in log form (the fast cell's five Newton steps)."""
    lz = np.maximum(lz, -700.0)
    z = np.exp(np.minimum(lz, 2.0))
    w = np.where(lz > 2.0, lz - np.log(np.maximum(lz, 2.0)), np.log1p(z))
    for _ in range(n_iter):
        w = w - (np.log(w) + w - lz) * w / (1.0 + w)
    return w


def diode_junction(vd, is_, n, gmin):
    """ngspice DC diode junction current (dioload.c), both branches, as `diode_nmos.diode_junction`."""
    vte = n * VT_27C
    x = np.minimum(vd / vte, 300.0)
    fwd = is_ * np.expm1(x) + gmin * vd
    vd_rev = np.minimum(vd, -3.0 * vte)
    rev = -is_ * (1.0 + (3.0 * vte / (vd_rev * _E)) ** 3) + gmin * vd
    return np.where(vd >= -3.0 * vte, fwd, rev)


def diode_junction_deriv(vd, is_, n, gmin):
    vte = n * VT_27C
    x = np.minimum(vd / vte, 300.0)
    fwd = is_ / vte * np.exp(x) + gmin
    vd_rev = np.minimum(vd, -3.0 * vte)
    rev = 3.0 * is_ * (3.0 * vte / _E) ** 3 / vd_rev ** 4 + gmin
    return np.where(vd >= -3.0 * vte, fwd, rev)


def mos1_junction(vbx, is_, gmin):
    x = np.minimum(vbx / VT_27C, 300.0)
    fwd = is_ * np.expm1(x) + gmin * vbx
    rev = (is_ / VT_27C + gmin) * vbx
    return np.where(vbx > 0, fwd, rev)


def mos1_junction_deriv(vbx, is_, gmin):
    x = np.minimum(vbx / VT_27C, 300.0)
    fwd = is_ / VT_27C * np.exp(x) + gmin
    return np.where(vbx > 0, fwd, is_ / VT_27C + gmin)


def mos1_channel_partials(vd, vg, vs, vb, p=NMOS_LVL1):
    """(I, dI/dvd, dI/dvs, dI/dvg) of the Level-1 channel law (mos1load.c; cutoff, saturation, linear,
    drain-source swap for vds < 0), the numpy twin of `diode_nmos_var.mos1_channel_partials`."""
    beta = p["kp"] * p["w"] / p["l"]
    gamma, phi, lam, vto = p["gamma"], p["phi"], p["lambda_"], p["vto"]
    vds = vd - vs
    fwd = vds >= 0
    s = np.where(fwd, vs, vd)
    d = np.where(fwd, vd, vs)
    vgx = vg - s
    vbx = vb - s
    vdsx = d - s
    sphi = math.sqrt(phi)
    sarg_neg = np.sqrt(np.maximum(phi - vbx, 1e-30))
    sarg_pos_raw = sphi - vbx / (2.0 * sphi)
    sarg = np.where(vbx <= 0, sarg_neg, np.maximum(sarg_pos_raw, 0.0))
    dsarg_dvbx = np.where(vbx <= 0, -0.5 / sarg_neg, np.where(sarg_pos_raw > 0, -0.5 / sphi, 0.0))
    von = (vto - gamma * sphi) + gamma * sarg
    vgst = vgx - von
    dvgst_ds = -1.0 + gamma * dsarg_dvbx
    betap = beta * (1.0 + lam * vdsx)
    sat = vgst <= vdsx
    q = vgst - 0.5 * vdsx
    i_sat = 0.5 * betap * vgst * vgst
    i_lin = betap * vdsx * q
    di_dd_sat = 0.5 * beta * lam * vgst * vgst
    di_ds_sat = -di_dd_sat + betap * vgst * dvgst_ds
    di_dg_sat = betap * vgst
    di_dd_lin = beta * lam * vdsx * q + betap * (vgst - vdsx)
    di_ds_lin = -beta * lam * vdsx * q - betap * q + betap * vdsx * (dvgst_ds + 0.5)
    di_dg_lin = betap * vdsx
    on = vgst > 0
    i = np.where(on, np.where(sat, i_sat, i_lin), 0.0)
    di_dd = np.where(on, np.where(sat, di_dd_sat, di_dd_lin), 0.0)
    di_ds = np.where(on, np.where(sat, di_ds_sat, di_ds_lin), 0.0)
    di_dg = np.where(on, np.where(sat, di_dg_sat, di_dg_lin), 0.0)
    I = np.where(fwd, i, -i)
    dI_dvd = np.where(fwd, di_dd, -di_ds)
    dI_dvs = np.where(fwd, di_ds, -di_dd)
    dI_dvg = np.where(fwd, di_dg, -di_dg)
    return I, dI_dvd, dI_dvs, dI_dvg


def _chain(vm, va, vb, theta, gmin, g_shunt, p, d, rd, rs, rsd):
    """(R, dR/dvm, x, vmp, vbp) at V_m: the fast cell's `_chain` with the gate at ground and the body at ground."""
    is_d, n_d = d["is_"], d["n"]
    vte = n_d * VT_27C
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
    vmp = vm - rd * (ij - g_shunt * vm)
    c_bd = mos1_junction(-vmp, p["is_"], gmin)
    jd = mos1_junction_deriv(-vmp, p["is_"], gmin)
    ireq = (vm - vmp) / rd - g_shunt * vmp + c_bd
    gb = 1.0 / rs + g_shunt + gj
    vbp = (ireq + vb / rs) / gb
    for _ in range(2):
        f3 = ireq - (vbp - vb) / rs - g_shunt * vbp + mos1_junction(-vbp, p["is_"], gmin)
        js = mos1_junction_deriv(-vbp, p["is_"], gmin)
        vbp = vbp + f3 / (1.0 / rs + g_shunt + js)
    js = mos1_junction_deriv(-vbp, p["is_"], gmin)
    gb = 1.0 / rs + g_shunt + js
    ich, dich_dvd, dich_dvs, _ = mos1_channel_partials(vmp, theta, vbp, np.zeros_like(vb), p)
    R = ireq - ich
    dx = -g_ad / (g_ad + dij)
    dij_dvm = dij * dx
    dvmp = 1.0 - rd * (dij_dvm - g_shunt)
    direq = (1.0 - dvmp) / rd - (g_shunt + jd) * dvmp
    dvbp = direq / gb
    dR = direq - (dich_dvd * dvmp + dich_dvs * dvbp)
    return R, dR, x, vmp, vbp


def residual(u, va, vb, theta, gmin, g_shunt, p, d, rd, rs, rsd):
    """The exact 4-D internal KCL (DiodeNmosCell.residual with the body at ground), (N, 4)."""
    vap, vm, vmp, vbp = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    ij = diode_junction(vap - vm, d["is_"], d["n"], gmin)
    ich = mos1_channel_partials(vmp, theta, vbp, np.zeros_like(vb), p)[0]
    c_bd = mos1_junction(-vmp, p["is_"], gmin)
    c_bs = mos1_junction(-vbp, p["is_"], gmin)
    r0 = (va - vap) / rsd - ij - g_shunt * vap
    r1 = ij - (vm - vmp) / rd - g_shunt * vm
    r2 = (vm - vmp) / rd - ich - g_shunt * vmp + c_bd
    r3 = ich - (vbp - vb) / rs - g_shunt * vbp + c_bs
    return np.stack([r0, r1, r2, r3], axis=-1)


def _parts(u, va, vb, theta, gmin, g_shunt, p, d, rd, rs, rsd):
    """(J (N, 4, 4), dr/dtheta (N, 4)) at u: the analytic internal Jacobian of `DiodeNmosVarCell._parts`."""
    vap, vm, vmp, vbp = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    dij = diode_junction_deriv(vap - vm, d["is_"], d["n"], gmin)
    _, dich_dvd, dich_dvs, dich_dvg = mos1_channel_partials(vmp, theta, vbp, np.zeros_like(vb), p)
    jd = mos1_junction_deriv(-vmp, p["is_"], gmin)
    js = mos1_junction_deriv(-vbp, p["is_"], gmin)
    z = np.zeros_like(vm)
    o = np.ones_like(vm)
    J = np.stack([
        np.stack([-1.0 / rsd - dij - g_shunt, dij, z, z], -1),
        np.stack([dij, -dij - 1.0 / rd - g_shunt, o / rd, z], -1),
        np.stack([z, o / rd, -1.0 / rd - dich_dvd - g_shunt - jd, -dich_dvs], -1),
        np.stack([z, z, dich_dvd, dich_dvs - 1.0 / rs - g_shunt - js], -1),
    ], -2)
    dr_dth = np.stack([z, z, -dich_dvg, dich_dvg], -1)
    return J, dr_dth


def solve4(J: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Elementwise Gaussian elimination without pivoting for a batch of 4x4 systems J X = B (J (N, 4, 4), B (N, 4, k)):
    the internal KCL Jacobian is diagonally dominant with a negative diagonal (`diode_nmos_var.solve4`)."""
    A = [[J[:, i, j].copy() for j in range(4)] for i in range(4)]
    R = [B[:, i].copy() for i in range(4)]
    for c in range(4):
        for r in range(c + 1, 4):
            f = A[r][c] / A[c][c]
            for j in range(c + 1, 4):
                A[r][j] = A[r][j] - f * A[c][j]
            R[r] = R[r] - f[:, None] * R[c]
    X = [None] * 4
    for r in (3, 2, 1, 0):
        acc = R[r]
        for j in range(r + 1, 4):
            acc = acc - A[r][j][:, None] * X[j]
        X[r] = acc / A[r][r][:, None]
    return np.stack(X, 1)


def _initial_u(va, vb):
    vm = np.where(va > vb, np.maximum(vb, va - 0.5), 0.5 * (va + vb))
    return np.stack([va, vm, vm, vb], -1)


def _fallback_newton(va, vb, theta, gmin, g_shunt, P):
    """Damped 4-D Newton (line search on the residual norm, junction step limit) from the safe initial guess; an element
    whose pivot is singular takes a zero step and is reported as non-converged (never raises)."""
    u = _initial_u(va, vb)
    tol2 = NEWTON_TOL ** 2
    conv = np.zeros(u.shape[0], dtype=bool)
    with np.errstate(all="ignore"):
        for _ in range(NEWTON_MAX_ITER):
            r = residual(u, va, vb, theta, gmin, g_shunt, *P)
            nr = (r * r).sum(-1)
            conv = nr < tol2
            if conv.all():
                break
            J, _ = _parts(u, va, vb, theta, gmin, g_shunt, *P)
            du = solve4(J, -r[:, :, None])[:, :, 0]
            du = np.where(np.isfinite(du), du, 0.0)
            dvj = np.abs(du[:, 0] - du[:, 1])
            du = du * np.minimum(VJ_STEP_MAX / np.maximum(dvj, 1e-30), 1.0)[:, None]
            alpha = np.ones_like(nr)
            accepted = conv.copy()
            u_new = u.copy()
            for _ in range(MAX_BACKTRACK):
                u_try = u + alpha[:, None] * du
                r_try = residual(u_try, va, vb, theta, gmin, g_shunt, *P)
                nr_try = (r_try * r_try).sum(-1)
                ok = (nr_try <= nr * (1.0 - 1e-4 * alpha)) & np.isfinite(nr_try)
                take = ok & ~accepted
                u_new = np.where(take[:, None], u_try, u_new)
                accepted = accepted | ok
                if accepted.all():
                    break
                alpha = np.where(accepted, alpha, alpha * 0.5)
            u = np.where(accepted[:, None], u_new, u + alpha[:, None] * du)
        r = residual(u, va, vb, theta, gmin, g_shunt, *P)
        conv = ((r * r).sum(-1) < tol2 * 1e4) & np.isfinite(u).all(-1)
    return u, conv


class CellAState:
    """Counters of the last solve (the torch cell's n_fallback and last_converged)."""
    n_fallback = 0
    n_solved = 0
    n_calls = 0


COUNTERS = CellAState()


def solve_internal(va, vb, theta, gmin: float, g_shunt: float, mos_params=NMOS_LVL1, diode_params=DIODE_1N4148) -> Tuple[np.ndarray, np.ndarray]:
    """Internal state u = (V_a', V_m, V_m', V_b') (N, 4) and the convergence mask (N,) of cell A at the terminal voltages
    va, vb (N,) and knobs theta (N,) under the simulator's gmin and shunt conductance."""
    va = np.asarray(va, dtype=np.float64).reshape(-1); vb = np.asarray(vb, dtype=np.float64).reshape(-1)
    theta = np.broadcast_to(np.asarray(theta, dtype=np.float64), va.shape).astype(np.float64)
    P = _params(mos_params, diode_params)
    with np.errstate(all="ignore"):
        vm = _initial_u(va, vb)[:, 1].copy()
        lo = np.minimum(va, vb) - BRACKET_MARGIN
        hi = np.maximum(va, vb) + BRACKET_MARGIN
        vm = np.minimum(np.maximum(vm, lo), hi)
        done = np.zeros(vm.shape, dtype=bool)
        act = np.arange(vm.size)                     # elements still iterating (the chain is evaluated on these only)
        for _ in range(N_CHUNKS):
            for _ in range(N_CHUNK):
                v, l, h = vm[act], lo[act], hi[act]
                R, dR, x, vmp, vbp = _chain(v, va[act], vb[act], theta[act], gmin, g_shunt, *P)
                l = np.where(R > 0, v, l)
                h = np.where(R < 0, v, h)
                step = np.clip(-R / dR, -VM_STEP_MAX, VM_STEP_MAX)
                v_new = v + step
                far = np.abs(R) > FAR_RESIDUAL
                bad = far | ~np.isfinite(v_new) | (v_new <= l) | (v_new >= h)
                v_new = np.where(bad, 0.5 * (l + h), v_new)
                dn = done[act] & ~far
                dn = dn | (np.abs(R) <= SCALAR_TOL) | (np.abs(step) <= SCALAR_STEP_TOL * (1.0 + np.abs(v)))
                vm[act] = np.where(dn, v, v_new); lo[act] = l; hi[act] = h; done[act] = dn
            act = np.flatnonzero(~done)
            if act.size == 0:
                break
        R, dR, x, vmp, vbp = _chain(vm, va, vb, theta, gmin, g_shunt, *P)
        u = np.stack([vm + x, vm, vmp, vbp], -1)
        r = residual(u, va, vb, theta, gmin, g_shunt, *P)
        conv = ((r * r).sum(-1) < (NEWTON_TOL ** 2) * 1e4) & np.isfinite(u).all(-1)
    COUNTERS.n_solved += int(u.shape[0]); COUNTERS.n_calls += 1
    if not conv.all():
        idx = np.flatnonzero(~conv)
        COUNTERS.n_fallback += int(idx.size)
        u_sub, c_sub = _fallback_newton(va[idx], vb[idx], theta[idx], gmin, g_shunt, P)
        u = u.copy(); u[idx] = u_sub
        conv = conv.copy(); conv[idx] = c_sub
    return u, conv


def terminal_currents(va, vb, theta, gmin: float, g_shunt: float, u=None):
    """(I_a, I_b) of the cell at the terminal voltages (I_a leaving a into the cell, I_b entering b)."""
    va = np.asarray(va, dtype=np.float64).reshape(-1); vb = np.asarray(vb, dtype=np.float64).reshape(-1)
    p, d, rd, rs, rsd = _params()
    if u is None:
        u, _ = solve_internal(va, vb, theta, gmin, g_shunt)
    return (va - u[:, 0]) / rsd, (u[:, 3] - vb) / rs


def dI_dtheta(va, vb, theta, gmin: float, g_shunt: float, mos_params=NMOS_LVL1, diode_params=DIODE_1N4148) -> Tuple[np.ndarray, np.ndarray]:
    """dI/dtheta of the cell current at (va, vb, theta), the mean of the two terminal sensitivities by the implicit
    function theorem on the internal KCL (`DiodeNmosVarCell.dI_dtheta`); returns (dI/dtheta (N,), converged (N,))."""
    shape = np.broadcast(np.asarray(va), np.asarray(vb), np.asarray(theta)).shape
    va = np.broadcast_to(np.asarray(va, dtype=np.float64), shape).reshape(-1)
    vb = np.broadcast_to(np.asarray(vb, dtype=np.float64), shape).reshape(-1)
    theta = np.broadcast_to(np.asarray(theta, dtype=np.float64), shape).reshape(-1)
    P = _params(mos_params, diode_params)
    p, d, rd, rs, rsd = P
    u, conv = solve_internal(va, vb, theta, gmin, g_shunt, mos_params, diode_params)
    with np.errstate(all="ignore"):
        J, dr_dth = _parts(u, va, vb, theta, gmin, g_shunt, *P)
        du_t = -solve4(J, dr_dth[:, :, None])[:, :, 0]
        dIa_t = -du_t[:, 0] / rsd
        dIb_t = du_t[:, 3] / rs
        out = 0.5 * (dIa_t + dIb_t)
    return out.reshape(shape), conv.reshape(shape)
