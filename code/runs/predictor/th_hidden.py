"""Task e4-th-hidden: the learned hidden pattern of the first transition, predicted from a machine's initial couplings, its two noise levels and
its data (no input from that machine's training).

The learning-dynamics model (the theory note, Supplementary Note "the learned hidden pattern"):
  The mean flow of the PCD product rule, dW/dt = (eps/2) [<x y^T>_data - <x y^T>_model] (t in updates), projected on the visible pattern u (the
  top eigenvector of the data's uncentered second moment, unit norm), gives for every hidden unit j the column projection c_j = u . W_:j and
      dc_j/dt = (eps/2) sqrt(N_v) [ <m F_D,j(a_j m)>_data - <m_v y_j>_model ],      a_j = kappa_h,j sqrt(N_v) c_j,   m = u . x / sqrt(N_v),
  with F_D,j the law's mean response smoothed by the unit's bulk field over the data rows (variance d_j^2 = kappa_h,j^2 Var_x(W0perp_:j . x)),
  and the model term <m_v y_j> = a_j F'_M <m_v^2>_model in the paramagnet (<m_v^2> from the reduced chain at the current coupling).
  The other directions of W are held at W0 (W(t) = W0 + u (c(t) - c(0))^T); the stopping coupling is w_eff of that W, exactly as the rows
  read it (probit: sqrt(kappa_h kappa_v) sigma_1(W); circuit: sqrt(u1^T J' J^T u1) with the per-node conductance normalization).
  The hidden pattern is the top right singular vector v1 of W(t), scaled to mean square 1; its fourth moment is the rows' kurt_h1.

Functions:
  machine_gains(spec, W0)            the unit-slope gains (probit and logistic: kappa_l = sqrt(V_l) / (sqrt(N_other) sigma0); circuit: per node)
  flow(spec, W0, spins, ...)         the per-unit flow; returns the pattern along w (eta at every recorded coupling), the predicted update count
  kurt_at(path, w)                   the fourth moment of the pattern at coupling w (linear interpolation in the recorded path)
  chain_with_flow(...)               the reduced chain of pred_theory with the pattern taken from the flow at each coupling (the dense reader)
spec: dict(law='probit'|'logistic', circuit=bool, n_v, n_h, tau, V_h, V_v), as pred_machines.json.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import special

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pred_theory as T  # noqa: E402

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(48); GH_W = GH_W / GH_W.sum()
SQPI2 = math.sqrt(math.pi) / 2
SIGMA0 = 1e-3
BETA = 0.1
G_LEAK = 1e-4
RATE = 1.2750000000000002e-05 * 0.1


# ---------------------------------------------------------------------------------------------------------------------
# the law and its smoothed response
# ---------------------------------------------------------------------------------------------------------------------
def F_smooth(law, z, d):
    """E f(z + d zeta), zeta ~ N(0, 1), unit-slope f (probit erf(sqrt(pi) x / 2), logistic tanh); z and d broadcast."""
    z = np.asarray(z, float); d = np.asarray(d, float)
    if law == "probit":
        return special.erf(SQPI2 * z / np.sqrt(1 + math.pi * d * d / 2))
    y = np.tanh(z[..., None] + d[..., None] * GH_X)
    return y @ GH_W


def Fprime0(law, d):
    """the slope at 0 of E f(z + d zeta)."""
    d = np.asarray(d, float)
    if law == "probit":
        return 1 / np.sqrt(1 + math.pi * d * d / 2)
    return (1 - np.tanh(d[..., None] * GH_X) ** 2) @ GH_W


def visible_pattern(spins):
    """u (unit norm, the sign of the data mean) and m = u . x / sqrt(N_v) per data row: the top eigenvector of <x x^T>."""
    M = spins.T @ spins / spins.shape[0]
    w, V = np.linalg.eigh(M); u = V[:, -1]
    if u @ spins.mean(0) < 0:
        u = -u
    return u, spins @ u / math.sqrt(spins.shape[1])


def quantile_bins(m, n_bins=64):
    """the data overlaps as (values, weights): equal-count bins of the sorted overlaps with their means (the drive is an average over rows)."""
    a = np.sort(m); n = a.size; e = np.linspace(0, n, n_bins + 1).astype(int)
    vals = np.array([a[e[i]:e[i + 1]].mean() for i in range(n_bins)]); wts = np.diff(e) / n
    return vals, wts


# ---------------------------------------------------------------------------------------------------------------------
# gains and couplings
# ---------------------------------------------------------------------------------------------------------------------
def machine_gains(spec, W, sigma0=SIGMA0, beta=BETA, g_leak=G_LEAK):
    """unit-slope gains in W units, per node (arrays of N_h and N_v). Probit and logistic machines (rkm.ProbitRBM.set_betas(V_h, V_v), frozen
    normalization c_l = N_other sigma0 sqrt(2/pi)): kappa_h = sqrt(2/pi) g_h = sqrt(V_h) / (sqrt(N_v) sigma0), the same for every node. Circuit
    (rkm_noneq.CircuitChain): kappa_h,j = sqrt(2/pi) sqrt(beta N_v) / M_j, M_j = sum_i |w_ij| + g_leak (biases zero at the first transition)."""
    n_v, n_h = spec["n_v"], spec["n_h"]
    if spec.get("circuit"):
        Mh = np.abs(W).sum(0) + g_leak; Mv = np.abs(W).sum(1) + g_leak
        return math.sqrt(2 / math.pi) * math.sqrt(beta * n_v) / Mh, math.sqrt(2 / math.pi) * math.sqrt(beta * n_h) / Mv
    kh = math.sqrt(spec["V_h"]) / (math.sqrt(n_v) * sigma0); kv = math.sqrt(spec["V_v"]) / (math.sqrt(n_h) * sigma0)
    return np.full(n_h, kh), np.full(n_v, kv)


def top_pair(W, u0=None, iters=60, tol=1e-12):
    """the top singular triplet of W by power iteration on W W^T (warm start u0)."""
    u = np.linalg.svd(W, full_matrices=False)[0][:, 0] if u0 is None else u0 / np.linalg.norm(u0)
    s_old = 0.0
    for _ in range(iters):
        v = W.T @ u; s = np.linalg.norm(v); v /= s
        u = W @ v; u /= np.linalg.norm(u)
        if abs(s - s_old) < tol * s:
            break
        s_old = s
    v = W.T @ u; s = np.linalg.norm(v)
    return u, s, v / s


def w_eff(spec, W, u1, kh, kv):
    """the rows' w_eff along u1: sqrt(u1^T J' J^T u1) with J = (2/pi)^(-1/2) kappa_h W (columns), J' = (2/pi)^(-1/2) kappa_v W (rows) in the unit-slope
    convention; for the probit and logistic machines this is sqrt(kappa_h kappa_v) |W^T u1| (e4_rkm_disorder.effective_coupling)."""
    a = (W * kh[None, :]).T @ u1             # J^T u1 (N_h)
    b = (W * kv[:, None]) @ a                # J' J^T u1 (N_v)
    return math.sqrt(max(float(u1 @ b), 0.0))


# ---------------------------------------------------------------------------------------------------------------------
# the flow
# ---------------------------------------------------------------------------------------------------------------------
def bulk_d2(W0, spins, u, kh):
    """per hidden unit: kappa_h,j^2 times the second moment over the data rows of the field from W0's part orthogonal to u (the data bulk)."""
    Wp = W0 - np.outer(u, u @ W0)
    n = spins @ Wp                                           # (rows, N_h) the bulk field in W units
    return kh ** 2 * (n ** 2).mean(0), kh * n.mean(0)


def flow(spec, W0, spins, w_stop=1.45, model_m2=None, rate=RATE, sigma0=SIGMA0, dlogt=0.003, record_dw=0.0025, max_steps=200000,
         bulk="data", n_bins=64, drive="annealed", exact_rows=1500):
    """The per-unit flow of the column projections from W0 until w_eff reaches w_stop.

    model_m2: None (no model term) or a callable w -> <m_v^2>_model (the PCD chain's second moment of the visible overlap at coupling w).
    bulk: 'data' (d_j^2 from W0's orthogonal part over the data rows), 'V' (the annealed chain's V_h), 'none'.
    drive: 'annealed' (Gaussian smoothing by d_j) or 'exact' (the per-unit, per-row field of W0's orthogonal part, no smoothing assumption).
    Returns dict(path=list of dict(w, t_updates, logt, eta (N_h, mean square 1, the top right singular vector of W(t), sign of c), c (N_h)),
                 u (visible pattern), m stats, a0)."""
    law = spec["law"]; n_v, n_h = spec["n_v"], spec["n_h"]
    W0 = np.asarray(W0, float); spins = np.asarray(spins, float)
    u, m = visible_pattern(spins)
    mv, mw = quantile_bins(m, n_bins); m2 = float((m ** 2).mean())
    kh0, kv0 = machine_gains(spec, W0, sigma0)
    c0 = u @ W0; c = c0.copy()
    if bulk == "data":
        d2, _ = bulk_d2(W0, spins, u, kh0); d_unit = np.sqrt(d2) / kh0           # the bulk in W units (scales with the node's gain)
    elif bulk == "V":
        d_unit = np.full(n_h, math.sqrt(spec["V_h"]) / kh0.mean())
    else:
        d_unit = np.zeros(n_h)
    if bulk == "evolving":
        # the data's other directions grow (or decay) at their own linear rates while the mode grows: W_perp(t) = E_perp P(t), each column's
        # projections P_kj growing at (eps/2) kappa_h,j (lambda_k S_j - F_M') with S_j the unit's mean slope over the data rows (saturation lowers it)
        lam, E = np.linalg.eigh(spins.T @ spins / spins.shape[0]); o = np.argsort(lam)[::-1]; lam, E = lam[o], E[:, o]
        if E[:, 0] @ u < 0:
            E[:, 0] = -E[:, 0]
        Ep, lamp = E[:, 1:], lam[1:]
        Pk = Ep.T @ W0; Pk0 = Pk.copy()                                            # (N_v - 1, N_h)
        d_unit = np.sqrt((lamp[:, None] * Pk ** 2).sum(0))
    if drive == "exact":
        sub = np.random.default_rng(5).choice(spins.shape[0], min(exact_rows, spins.shape[0]), replace=False)
        Wp = W0 - np.outer(u, c0); nfield = spins[sub] @ Wp; m_ex = m[sub]        # (rows, N_h) W units, a fixed subsample of the data rows
    Wt = W0.copy(); u1 = None
    kh, kv = kh0, kv0
    t = 0.0; logt = 0.0
    path = []; next_w = None; hist_w = []
    Gam0 = 0.5 * rate * float(kh0.mean()) * n_v * m2 * float(np.mean(Fprime0(law, kh0 * d_unit)))   # the linear growth rate per update
    dt = dlogt / Gam0
    for step in range(max_steps):
        Wt = W0 + np.outer(u, c - c0)
        if bulk == "evolving":
            Wt = Wt + Ep @ (Pk - Pk0)
        if spec.get("circuit"):
            kh, kv = machine_gains(spec, Wt, sigma0)
        u1, s1, v1 = top_pair(Wt, u1)
        if u1 @ u < 0:
            u1, v1 = -u1, -v1
        w = w_eff(spec, Wt, u1, kh, kv)
        if next_w is None:
            next_w = math.ceil(w / record_dw) * record_dw
        if w >= next_w or w >= w_stop:
            eta = v1 * math.sqrt(n_h)
            path.append(dict(w=w, t_updates=t, logt=logt, eta=eta.copy(), c=c.copy(), kurt=float((eta ** 4).mean()),
                             kurt_c=float(((c / np.sqrt((c ** 2).mean())) ** 4).mean()), K_h=float(np.sqrt(((kh * math.sqrt(n_v) * c) ** 2).mean()))))
            while next_w <= w:
                next_w += record_dw
        if w >= w_stop:
            break
        a = kh * math.sqrt(n_v) * c                                                   # (N_h) the unit-slope field per unit overlap
        if drive == "exact":
            z = kh[None, :] * (math.sqrt(n_v) * np.outer(m_ex, c) + nfield)          # (u . x)(u . W_:j) + the orthogonal part
            D = (m_ex[:, None] * (special.erf(SQPI2 * z) if law == "probit" else np.tanh(z))).mean(0) * (m2 / float((m_ex ** 2).mean()))
        else:
            z = a[:, None] * mv[None, :]
            D = (F_smooth(law, z, (kh * d_unit)[:, None]) * mv[None, :]) @ mw       # <m F_D(a m)>
        dc = 0.5 * rate * math.sqrt(n_v) * D
        if bulk == "evolving":
            dd = kh * d_unit
            if law == "probit":
                Sj = (Fprime0(law, dd)[:, None] * np.exp(-math.pi * z * z / (4 * (1 + math.pi * dd[:, None] ** 2 / 2)))) @ mw   # <F_D'(a m)> over the rows
            else:
                eps_ = 1e-4; Sj = ((F_smooth(law, z + eps_, dd[:, None]) - F_smooth(law, z - eps_, dd[:, None])) / (2 * eps_)) @ mw
            FM = Fprime0(law, kh * sigma0 * math.sqrt(n_v))
            Pk = Pk * (1 + dt * 0.5 * rate * kh[None, :] * (lamp[:, None] * Sj[None, :] - FM[None, :] if np.ndim(FM) else lamp[:, None] * Sj[None, :] - FM))
            d_unit = np.sqrt((lamp[:, None] * Pk ** 2).sum(0))
        if model_m2 is not None:
            dM = kh * sigma0 * math.sqrt(n_v)                                          # the model's bulk: kappa_h sigma0 sqrt(N_v) = sqrt(V_h)
            if isinstance(model_m2, ModelTerm):
                dc = dc - 0.5 * rate * math.sqrt(n_v) * model_m2.term(law, w, a, dM)    # <m_v F_M(a m_v)> over the chain's m_v (saturating)
            else:
                dc = dc - 0.5 * rate * math.sqrt(n_v) * a * Fprime0(law, dM) * model_m2(w)   # the paramagnet's linear form
        c = c + dt * dc
        t += dt; logt += dlogt
        hist_w.append(w)
        if len(hist_w) > 4000 and w - hist_w[-4000] < 1e-4:                       # the growth has stalled (the model term balances the data drive)
            break
    return dict(path=path, u=u, m_mean=float(m.mean()), m2=m2, m4_over_m2=float((m ** 4).mean() / m2), a0_rms=float(np.sqrt(((kh0 * math.sqrt(n_v) * c0) ** 2).mean())),
                Gamma0=Gam0, kurt_c0=float(((c0 / np.sqrt((c0 ** 2).mean())) ** 4).mean()))


class ModelTerm:
    """the PCD model term per hidden unit, <m_v F_M(a m_v)>_model, from the reduced chain's samples of m_v on a coupling grid (quantiles of |m_v|);
    in the paramagnet it reduces to a F_M'(0) <m_v^2>, in the ordered phase it saturates like the data drive."""

    def __init__(self, w_grid, qvals, m2):
        self.w = np.asarray(w_grid, float); self.q = np.asarray(qvals, float); self.m2 = np.asarray(m2, float)
        self.wq = np.full(self.q.shape[1], 1.0 / self.q.shape[1])

    def table(self, w):
        i = int(np.clip(np.searchsorted(self.w, w), 1, len(self.w) - 1)); f = float(np.clip((w - self.w[i - 1]) / (self.w[i] - self.w[i - 1]), 0, 1))
        return (1 - f) * self.q[i - 1] + f * self.q[i]

    def term(self, law, w, a, d):
        q = self.table(w)
        return (F_smooth(law, a[:, None] * q[None, :], np.asarray(d, float)[:, None] if np.ndim(d) else d) * q[None, :]) @ self.wq

    def __call__(self, w):
        return float(np.interp(w, self.w, self.m2))


def at_w(res, w, key="eta"):
    """the recorded quantity at coupling w (linear interpolation between the two neighbouring path points)."""
    P = res["path"]; ws = np.array([p["w"] for p in P])
    if w <= ws[0]:
        return P[0][key]
    if w >= ws[-1]:
        return P[-1][key]
    i = int(np.searchsorted(ws, w)); f = (w - ws[i - 1]) / (ws[i] - ws[i - 1])
    return (1 - f) * np.asarray(P[i - 1][key]) + f * np.asarray(P[i][key])


def kurt_at(res, w):
    eta = at_w(res, w); return float((eta ** 4).mean() / (eta ** 2).mean() ** 2)


# ---------------------------------------------------------------------------------------------------------------------
# the chain with the flow's pattern
# ---------------------------------------------------------------------------------------------------------------------
def model_m2_from_chain(spec, xi, eta, m_rows, w_grid, reps=4, seed=11, var="marg", n_q=32):
    """The model term from the reduced chain (the training rows' protocol: 128 chains from data rows, 300 sweeps, 75 discarded) on a coupling
    grid: a ModelTerm (the quantiles of |m_v| over the samples at each w) and the table of <m_v^2>."""
    pc = T.PatternChain(spec["law"], spec["n_v"], spec["n_h"], spec["tau"], spec["V_h"], spec["V_v"], xi, eta, var=var)
    rng = np.random.default_rng(seed); out = []; qs = []
    for w in w_grid:
        m0 = rng.choice(m_rows, 128 * reps, replace=True)
        XV, XH = pc.run(w, m0, 300, 75, rng)
        x = np.abs(XV[75:]).ravel(); out.append(float((x ** 2).mean()))
        xs = np.sort(x); e = np.linspace(0, xs.size, n_q + 1).astype(int)
        qs.append([xs[e[k]:e[k + 1]].mean() for k in range(n_q)])
    out = np.array(out)
    return ModelTerm(w_grid, np.array(qs), out), out


class FastPatternChain(T.PatternChain):
    """pred_theory.PatternChain with the probit law's Gaussian smoothing in closed form, E erf(sqrt(pi)(x + d z)/2) = erf(sqrt(pi) x / (2 s)),
    s^2 = 1 + pi d^2 / 2, instead of the 40-node Gauss-Hermite rule (identical to quadrature precision; per-unit variance 'marg' only)."""

    _tanh_tab = {}

    def tables(self, K, p, w, d, N):
        if self.var != "marg":
            return super().tables(K, p, w, d, N)
        x = K * p[None, :] * self.mg[:, None]
        if self.law == "probit":
            mu = special.erf(SQPI2 * x / math.sqrt(1 + math.pi * d * d / 2))
        else:                                                   # logistic: E tanh(x + d z) tabulated once per d (40-node rule), then interpolated
            key = round(float(d), 12)
            if key not in self._tanh_tab:
                zg = np.linspace(-40.0, 40.0, 160001)
                self._tanh_tab[key] = (zg, np.tanh(zg[:, None] + d * T.GH_X) @ T.GH_W)
            zg, Ft = self._tanh_tab[key]
            mu = np.interp(x, zg, Ft)
        q = 1 - mu ** 2
        M = (mu * p[None]) @ w; S2 = ((q * p[None] ** 2) @ w) / N
        return M, np.sqrt(np.maximum(S2, 0))


FAST = False   # the X declaration (2026-11-26) used the Gauss-Hermite tables; FAST=True gives the same numbers to quadrature precision


def chain_with_flow(spec, xi, res, m_rows, w_grid, reps=16, seed=0, var="marg", fixed_eta=None):
    """pred_theory.transition with the hidden pattern taken from the flow at each coupling of the grid (fixed_eta: one pattern for every w).
    The dense reader: per repetition each layer's raw maximum of the connected chi over the grid, their ratio, w at the visible maximum."""
    rng = np.random.default_rng(seed)
    C = {k: [] for k in ("chi_v", "chi_h", "e", "mabs_v", "mabs_h")}
    for w in w_grid:
        eta = fixed_eta if fixed_eta is not None else at_w(res, w)
        PC = FastPatternChain if FAST else T.PatternChain
        pc = PC(spec["law"], spec["n_v"], spec["n_h"], spec["tau"], spec["V_h"], spec["V_v"], xi, eta, var=var)
        m0 = np.concatenate([rng.choice(m_rows, 128, replace=True) for _ in range(reps)])
        o = pc.measure(w, m0, reps=reps, rng=rng)
        for k in C:
            C[k].append(o[k])
    C = {k: np.array(v) for k, v in C.items()}
    pk = []
    for j in range(reps):
        i = int(np.argmax(C["chi_v"][:, j])); ih = int(np.argmax(C["chi_h"][:, j]))
        pk.append((C["chi_v"][i, j], C["chi_h"][ih, j], w_grid[i], C["chi_h"][ih, j] / C["chi_v"][i, j], w_grid[ih]))
    pk = np.array(pk)
    mean = {k: C[k].mean(1) for k in C}
    i2 = int(np.argmax(mean["e"] >= 0.2)) if (mean["e"] >= 0.2).any() else None
    out = dict(chi_v=float(pk[:, 0].mean()), chi_h=float(pk[:, 1].mean()), w_peak=float(pk[:, 2].mean()), ratio=float(pk[:, 3].mean()), w_peak_h=float(pk[:, 4].mean()),
               chi_v_sd=float(pk[:, 0].std(ddof=1)), chi_h_sd=float(pk[:, 1].std(ddof=1)), ratio_sd=float(pk[:, 3].std(ddof=1)), w_peak_sd=float(pk[:, 2].std(ddof=1)),
               curves=dict(w=list(map(float, w_grid)), **{k: list(map(float, v)) for k, v in mean.items()}))
    if i2 is not None:
        out.update(w_e02=float(w_grid[i2]), s_e02=float(mean["mabs_h"][i2] / mean["mabs_v"][i2]))
    return out
