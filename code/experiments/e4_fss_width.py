"""Task clln-e4-fss-width: the width law off the diagonal, the finite-N constants and the harmonic-mean law far from the diagonal, on the
finite-size-scaling theory scout's static machinery (experiments/e4_fss_theory.py: planted matrices, the block-Gibbs sampler sample_chi, the
Landau laws per_layer_law, the peak reader static_peaks).

Commands (results under results/e4_fss_width/):
  theory      the analytic predictions per shape and per realization: the Landau one-width law, the mode-dressing (inverse participation
              ratio) renormalisation of the cubic coefficient, the second-order (m^6) correction, for every job of the plan (predictions.json)
  reduced     Part 2: the stationary density of the reduced two-step chain of the two overlaps with the exact erf (probit) and tanh
              (logistic) maps and the exact per-layer noise, integrated numerically on a grid (no Landau truncation); the peak constants,
              positions and widths per layer at N 250 to 4000, flat and dressed modes, and for every realization of the plan
  enum        the check on enumerable instances: the exact chain against the reduced chain at (12, 12) and (16, 8)
  declare | amend | coord
  static      a lane: claims the plan's jobs in priority order and runs the fine static scans (one JSON per (shape, seed) row, resumable)
  analyze | figures
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from clln_edges.paths import results_dir  # noqa: E402
import e4_fss_theory as T  # noqa: E402

EXP = "e4_fss_width"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_fss_width_agent.json")
BETA = T.BETA
GRID_FINE = [round(0.90 + 0.01 * i, 2) for i in range(41)]          # Part 1: 0.01 in bare w_eff across the peak (the probit peak sits at 1.09 to 1.11)
GRID_RBM = [round(0.90 + 0.02 * i, 2) for i in range(31)]           # Part 3: the RBM's peak sits at 1.14 to 1.20
GRID_PROBIT3 = [round(0.90 + 0.02 * i, 2) for i in range(26)]
SWEEPS, BURN, CHAINS = 1200, 300, 128

# the plan: priority order (claimed in this order by the lanes); one JSON per (shape, seed)
def plan():
    jobs = []
    pr = 0
    def add(part, machine, nv, nh, seeds, grid, bh=None, bv=None):
        nonlocal pr
        bh = (BETA if machine == "probit" else 1) if bh is None else bh; bv = (BETA if machine == "probit" else 1) if bv is None else bv
        for s in seeds:
            pr += 1
            jobs.append(dict(part=part, machine=machine, n_v=nv, n_h=nh, beta_h=bh, beta_v=bv, seed=s, grid=grid, priority=pr, id=f"{machine}_{nv}x{nh}_{bh:g}_{bv:g}_s{s}"))
    add("part3", "rbm", 4000, 250, [0, 1, 2], GRID_RBM); add("part3", "rbm", 250, 4000, [0, 1, 2], GRID_RBM)
    add("part1", "probit", 2000, 500, [0, 1, 2, 3, 4], GRID_FINE); add("part1", "probit", 500, 2000, [0, 1, 2, 3, 4], GRID_FINE)
    # reordered 2026-10-28T13:55Z (amendment 3): the diagonal (1000, 1000) rows moved before the N 4000 pair, since the (2000, 500) rows read the
    # landed constants' deficit as the 0.04 grid's and the diagonal fine rows decide that at low cost
    add("diag", "probit", 1000, 1000, [0, 1, 2, 3, 4], GRID_FINE)
    add("part1", "probit", 4000, 1000, [0, 1, 2, 3, 4], GRID_FINE); add("part1", "probit", 1000, 4000, [0, 1, 2, 3, 4], GRID_FINE)
    add("part3", "probit", 4000, 250, [0, 1, 2], GRID_PROBIT3); add("part3", "probit", 250, 4000, [0, 1, 2], GRID_PROBIT3)
    add("part1", "probit", 3000, 750, [0, 1, 2, 3, 4], GRID_FINE); add("part1", "probit", 750, 3000, [0, 1, 2, 3, 4], GRID_FINE)
    add("diag", "probit", 2000, 2000, [0, 1, 2, 3, 4], GRID_FINE)
    return jobs


utcnow, jdump, jload, gm, mean = T.utcnow, T.jdump, T.jload, T.gm, T.mean


def log(msg, name="log.txt"):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = f"[{utcnow()}] {msg}"; print(line, flush=True)
    with open(ROOT / name, "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# the planted instance (the theory scout's definition) with a secant solve for lam instead of the 41-step bisection
# ---------------------------------------------------------------------------------------------------------------------
def top_triplet(W):
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    return U[:, 0], Vt[0], S[:3]


def instance_at_weff(machine, n_v, n_h, beta_h, beta_v, w_target, seed, tol=1e-7):
    """The theory scout's matrix_at_weff (W = sigma Z + lam xi eta^T / sqrt(N_v N_h), lam such that the bare two-sweep gain along the top left
    singular vector u1 equals w_target), solved by a secant iteration on lam (5 to 7 full SVDs instead of 41); same W for the same (lam, seed).
    Refuses a target at or below the realization's bulk edge (T.check_above_edge; task clln-e4-rkm-selfconsistent Part 3)."""
    T.check_above_edge(machine, n_v, n_h, beta_h, beta_v, w_target, seed, where="instance_at_weff")
    g_h, g_v = T.gains(machine, n_v, n_h, beta_h, beta_v)
    def at(lam):
        W, xi, eta, sigma = T.planted_matrix(machine, n_v, n_h, lam, seed)
        u, v, S = top_triplet(W)
        return dict(W=W, u1=u, v1=v, xi=xi, eta=eta, sigma=sigma, weff=T.weff_along(machine, W, u, g_h, g_v), lam=lam, sv=S.tolist(), g_h=g_h, g_v=g_v)
    # w_eff is close to linear in lam above the bulk edge; start from the landed scans' relation (lam 0.0687 at w 1.10 on the probit (500, 500)
    # at beta 0.1, scaling as (N_v N_h)^(1/4) / sqrt(beta); lam 0.99 at w 1.10 on the RBM) so that both starts lie above the bulk edge
    if machine == "probit":
        guess = 0.0687 * (w_target / 1.10) * (math.sqrt(n_v * n_h) / 500) ** 0.5 * math.sqrt(0.1 / math.sqrt(beta_h * beta_v))
    else:
        guess = 0.90 * w_target
    lams = [0.9 * guess, 1.1 * guess]
    recs = [at(l) for l in lams]; ws = [r["weff"] for r in recs]
    for _ in range(12):
        if abs(ws[-1] - w_target) < tol:
            break
        d = (ws[-1] - ws[-2])
        lam_new = lams[-1] + (w_target - ws[-1]) * (lams[-1] - lams[-2]) / d if abs(d) > 1e-12 else lams[-1] * 1.05
        lam_new = max(lam_new, 1e-6)
        recs.append(at(lam_new)); lams.append(lam_new); ws.append(recs[-1]["weff"])
    best = min(recs, key=lambda r: abs(r["weff"] - w_target))
    best["n_svd"] = len(recs)
    return best


def mode_profile(inst, n_v, n_h):
    """The realized shape of the slow mode: the normalized inverse participation ratios I4 = N sum u^4, I6 = N^2 sum u^6 of the two singular
    vectors and their alignment with the planted patterns."""
    u, v = inst["u1"], inst["v1"]
    return dict(I4_v=float(n_v * np.sum(u ** 4)), I4_h=float(n_h * np.sum(v ** 4)), I6_v=float(n_v ** 2 * np.sum(u ** 6)), I6_h=float(n_h ** 2 * np.sum(v ** 6)),
                align_u1_xi=float(abs(u @ inst["xi"]) / math.sqrt(n_v)), align_v1_eta=float(abs(v @ inst["eta"]) / math.sqrt(n_h)), s1=float(inst["sv"][0]), s2=float(inst["sv"][1]))


# ---------------------------------------------------------------------------------------------------------------------
# the maps of the two layers: phi(a) = E_z f(a + D z) with f = erf(. / sqrt 2) (probit) or tanh (logistic), and their Gauss-Hermite moments
# ---------------------------------------------------------------------------------------------------------------------
_GX, _GW = np.polynomial.hermite_e.hermegauss(120)
_GW = _GW / _GW.sum()


def layer_D2(machine, n_v, n_h, beta_h, beta_v):
    """The bulk field variances D_h^2 (hidden units' fields) and D_v^2 in the units of each layer's response function."""
    if machine == "rbm":
        s = T.rbm_sigma(n_v, n_h); return n_v * s * s, n_h * s * s
    return math.pi * beta_h / 2, math.pi * beta_v / 2


class LayerMap:
    """One layer's response: given the realized unit profile w (N values, mean square 1) and the mode gain kappa, the conditional mean of the
    layer's overlap F(m) = (1/N) sum_j w_j phi(kappa w_j m), its thermal noise variance v(m) = (1/N^2) sum_j w_j^2 (1 - q(kappa w_j m)) with
    q(a) = E_z f(a + D z)^2, both from the exact f; also the Taylor coefficients K, C, E of F at m = 0 (with the profile's I4, I6)."""
    def __init__(self, machine, D2, profile):
        self.machine = machine; self.D = math.sqrt(D2); self.w = np.asarray(profile, float); self.N = self.w.size
        self.I4 = float(np.mean(self.w ** 4)); self.I6 = float(np.mean(self.w ** 6))
        if machine == "probit":
            self.r = 1 - (2 / math.pi) * math.asin(D2 / (1 + D2))
        else:
            self.r = float(np.sum(_GW / np.cosh(self.D * _GX) ** 2))
        # a compact set of distinct profile values for the sums (the realized vectors have N distinct values: bin them to 400 levels)
        qs = np.quantile(self.w, np.linspace(0, 1, 401)); mids = 0.5 * (qs[1:] + qs[:-1])
        idx = np.clip(np.searchsorted(qs, self.w, side="right") - 1, 0, 399)
        self.levels = np.array([self.w[idx == k].mean() if np.any(idx == k) else mids[k] for k in range(400)]); self.counts = np.bincount(idx, minlength=400) / self.N

    _TA = np.linspace(-14.0, 14.0, 28001)

    def _tables(self):
        """phi(a) = E_z f(a + D z) and q(a) = E_z f(a + D z)^2 tabulated once on a fine grid of the unit field a (linear interpolation after)."""
        if getattr(self, "_tab", None) is None:
            A = self._TA
            if self.machine == "probit":
                from scipy.special import erf
                ph = erf(A / math.sqrt(2 * (1 + self.D ** 2)))
                q = np.empty_like(A)
                for k in range(0, A.size, 2000):
                    q[k:k + 2000] = erf((A[k:k + 2000, None] + self.D * _GX) / math.sqrt(2)) ** 2 @ _GW
            else:
                ph = np.empty_like(A); q = np.empty_like(A)
                for k in range(0, A.size, 2000):
                    th = np.tanh(A[k:k + 2000, None] + self.D * _GX); ph[k:k + 2000] = th @ _GW; q[k:k + 2000] = (th ** 2) @ _GW
            self._tab = (ph, q)
        return self._tab

    def phi(self, a):
        """E_z f(a + D z) (tabulated; the probit's closed form erf(a / sqrt(2 (1 + D^2))) is what the table holds)."""
        ph, _ = self._tables()
        return np.interp(np.asarray(a, float), self._TA, ph)

    def q(self, a):
        """E_z f(a + D z)^2."""
        _, q = self._tables()
        return np.interp(np.asarray(a, float), self._TA, q)

    def F(self, kappa, m):
        m = np.asarray(m, float)
        return (self.counts * self.levels) @ self.phi(kappa * np.multiply.outer(m, self.levels)).T if m.ndim else float(np.sum(self.counts * self.levels * self.phi(kappa * m * self.levels)))

    def noise_var(self, kappa, m):
        """Thermal variance of the layer's overlap (the quenched part of the rest field is orthogonal to the mode and does not enter)."""
        m = np.asarray(m, float)
        if m.ndim:
            return (self.counts * self.levels ** 2) @ (1 - self.q(kappa * np.multiply.outer(m, self.levels))).T / self.N
        return float(np.sum(self.counts * self.levels ** 2 * (1 - self.q(kappa * m * self.levels)))) / self.N

    def slope(self):
        """phi'(0): the linear gain per unit kappa."""
        if self.machine == "probit":
            return math.sqrt(2 / math.pi) / math.sqrt(1 + self.D ** 2)
        return self.r

    def taylor(self, kappa):
        """F(m) = K m - C m^3 + E m^5 + ... with the profile's I4 and I6 (the mode-dressing renormalisation)."""
        if self.machine == "probit":
            s = 1 / math.sqrt(2 * (1 + self.D ** 2))                  # erf(s a): erf(x) = 2/sqrt(pi) (x - x^3/3 + x^5/10)
            p1 = (2 / math.sqrt(math.pi)) * s; p3 = (2 / math.sqrt(math.pi)) * s ** 3 / 3; p5 = (2 / math.sqrt(math.pi)) * s ** 5 / 10
        else:
            z = self.D * _GX; sech2 = 1 / np.cosh(z) ** 2; th = np.tanh(z)
            p1 = float(np.sum(_GW * sech2))
            p3 = float(np.sum(_GW * (2 * sech2 ** 2 - 4 * sech2 * th ** 2))) / 6
            # tanh^(5)(x) = 16 s^3 - 88 t^2 s^2 + 16 t^4 s with s = sech^2, t = tanh (16 at 0); E = kappa^5 E_z[tanh^(5)(D z)] I6 / 120
            p5 = float(np.sum(_GW * (16 * sech2 ** 3 - 88 * th ** 2 * sech2 ** 2 + 16 * th ** 4 * sech2))) / 120
        return dict(K=kappa * p1, C=kappa ** 3 * p3 * self.I4, E=kappa ** 5 * p5 * self.I6, p1=p1, p3=p3, p5=p5)


def build_layers(machine, n_v, n_h, beta_h, beta_v, prof_v, prof_h):
    Dh2, Dv2 = layer_D2(machine, n_v, n_h, beta_h, beta_v)
    return LayerMap(machine, Dh2, prof_h), LayerMap(machine, Dv2, prof_v)


def kappas_for_gain(Lh, Lv, g, rho):
    """The mode gains kappa_h, kappa_v of the two maps for a two-sweep gain g = K_h K_v and gain ratio rho = K_h / K_v."""
    Kh = math.sqrt(g * rho); Kv = math.sqrt(g / rho)
    return Kh / Lh.slope(), Kv / Lv.slope()


def gain_ratio(machine, n_v, n_h, beta_h, beta_v, Lh, Lv):
    """rho = K_h / K_v at any g: the probit's sqrt(beta_h N_v / (beta_v N_h)); the logistic RBM's kappa_h r_h / (kappa_v r_v) with kappa_h / kappa_v = N_v / N_h."""
    if machine == "probit":
        return math.sqrt(beta_h * n_v / (beta_v * n_h))
    return (n_v / n_h) * Lh.r / Lv.r


def g_of_weff(machine, w, Lh, Lv):
    """The two-sweep gain from the bare w_eff: w^2 / sqrt((1 + D_h^2)(1 + D_v^2)) for the probit, w^2 r_h r_v for the logistic RBM."""
    if machine == "probit":
        return w * w / math.sqrt((1 + Lh.D ** 2) * (1 + Lv.D ** 2))
    return w * w * Lh.r * Lv.r


# ---------------------------------------------------------------------------------------------------------------------
# the Landau laws with the mode dressing, and the second-order (m^6) form
# ---------------------------------------------------------------------------------------------------------------------
def landau(machine, n_v, n_h, beta_h, beta_v, I4_v=1.0, I4_h=1.0, I6_v=1.0, I6_h=1.0):
    """The composed visible map at g = 1: m' = g m - c_v m^3 + e_v m^5 + noise of variance v_v (and the hidden mirror); the quartic
    stationary density gives chiabs_peak = G_c N sqrt(v / c) and the half-maximum width Delta X sqrt(c v) in g; the m^6 term and the
    multiplicative noise v(m) = v0 (1 - a m^2) give the second-order density exp[(g-1) m^2 / v0 - c m^4 / (2 v0) + (e - a c) m^6 / (3 v0)] (1 + a m^2)."""
    Lh, Lv = build_layers(machine, n_v, n_h, beta_h, beta_v, np.ones(1), np.ones(1))
    Lh.I4, Lh.I6, Lv.I4, Lv.I6 = I4_h, I6_h, I4_v, I6_v
    rho = gain_ratio(machine, n_v, n_h, beta_h, beta_v, Lh, Lv)
    kh, kv = kappas_for_gain(Lh, Lv, 1.0, rho)
    th, tv = Lh.taylor(kh), Lv.taylor(kv)
    Kh, Kv = th["K"], tv["K"]
    c_v = Kv * th["C"] + tv["C"] * Kh ** 3; c_h = Kh * tv["C"] + th["C"] * Kv ** 3
    e_v = Kv * th["E"] + 3 * tv["C"] * th["C"] * Kh ** 2 + tv["E"] * Kh ** 5
    e_h = Kh * tv["E"] + 3 * th["C"] * tv["C"] * Kv ** 2 + th["E"] * Kv ** 5
    v_v = Kv ** 2 * Lh.r / n_h + Lv.r / n_v; v_h = Kh ** 2 * Lv.r / n_v + Lh.r / n_h
    # the noise's m-dependence: the composed map's noise v(m) = F_out'(F_in(m))^2 var_in(m) + var_out(F_in(m)) = v0 (1 - a m^2 + ...)
    def composed_noise(Lin, kin, Lout, kout, m):
        mh = Lin.F(kin, m); h = 1e-4
        dF = (Lout.F(kout, mh + h) - Lout.F(kout, mh - h)) / (2 * h)
        return dF ** 2 * Lin.noise_var(kin, m) + Lout.noise_var(kout, mh)
    def a_of(Lin, kin, Lout, kout):
        v0 = composed_noise(Lin, kin, Lout, kout, 0.0); v1 = composed_noise(Lin, kin, Lout, kout, 0.1)
        return (v0 - v1) / (0.01 * v0)
    a_v = a_of(Lh, kh, Lv, kv); a_h = a_of(Lv, kv, Lh, kh)
    out = dict(rho=rho, K_h=Kh, K_v=Kv, c_v=c_v, c_h=c_h, e_v=e_v, e_h=e_h, v_v=v_v, v_h=v_h, a_v=a_v, a_h=a_h, r_v=Lv.r, r_h=Lh.r, I4_v=I4_v, I4_h=I4_h,
               chiabs_v_peak=T.GC_MAX * n_v * math.sqrt(v_v / c_v), chiabs_h_peak=T.GC_MAX * n_h * math.sqrt(v_h / c_h),
               chi_v_onset=T.G0 * n_v * math.sqrt(v_v / c_v), chi_h_onset=T.G0 * n_h * math.sqrt(v_h / c_h),
               g_at_peak=1 + T.X_STAR * math.sqrt(c_v * v_v), width_g=(T.X_HALF[1] - T.X_HALF[0]) * math.sqrt(c_v * v_v), X_scale=math.sqrt(c_v * v_v),
               m2_scale_v=math.sqrt(v_v / c_v), m6_relative_v=(2 / 3) * ((e_v - a_v * c_v) / c_v) * math.sqrt(v_v / c_v) * 1.0)
    return out


def second_order_density(law, n, X_grid=None, layer="v"):
    """The second-order stationary density of the layer's amplitude, treated PERTURBATIVELY (the m^6 and prefactor terms are O(N^-1/2)
    corrections and are kept to first order, never exponentiated): P = P0 (1 + delta), P0 = exp(X y^2 - y^4 / 2), delta = k6 y^6 / 3 + a2 y^2,
    y = m / (v / c)^(1/4), k6 = (e - a c) sqrt(v / c) / c, a2 = a sqrt(v / c); <f> = <f>_0 + <f delta>_0 - <f>_0 <delta>_0. Returns the peak of the
    connected chiabs over X and its half-maximum width, relative to the quartic theory's (0.2102 at X 1.52; width 3.96)."""
    c, v, e, a = law[f"c_{layer}"], law[f"v_{layer}"], law[f"e_{layer}"], law[f"a_{layer}"]
    s = math.sqrt(v / c)                        # m^2 scale
    k6 = (e - a * c) * s / c; a2 = a * s
    X = np.arange(-3, 6, 0.01) if X_grid is None else X_grid
    y = np.linspace(-5.0, 5.0, 4001)
    out = []
    for x in X:
        lp = x * y ** 2 - y ** 4 / 2
        p0 = np.exp(lp - lp.max()); p0 /= p0.sum()
        d = k6 * y ** 6 / 3 + a2 * y ** 2
        def av(f):
            f0 = float(np.sum(p0 * f)); return f0 + float(np.sum(p0 * f * d)) - f0 * float(np.sum(p0 * d))
        m2 = av(y ** 2); mabs = av(np.abs(y))
        out.append((m2, m2 - mabs ** 2))
    out = np.array(out); Gc = out[:, 1]
    i = int(np.argmax(Gc)); half = 0.5 * Gc[i]; above = np.where(Gc > half)[0]
    return dict(Gc_peak=float(Gc[i]), X_at_peak=float(X[i]), width_X=float(X[above[-1]] - X[above[0]]), k6=k6, a2=a2, G_at_0=float(out[np.argmin(np.abs(X)), 0]),
                peak_factor=float(Gc[i] / T.GC_MAX), width_factor=float((X[above[-1]] - X[above[0]]) / (T.X_HALF[1] - T.X_HALF[0])))


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: the reduced two-step chain of the two overlaps, integrated exactly on a grid
# ---------------------------------------------------------------------------------------------------------------------
def kernel(Lout, kappa, m_in, m_out, n_out):
    """T[k, i] = P(m_out[k] | m_in[i]): Gaussian in m_out with mean F(m_in) and variance v(m_in) (the overlap of n_out spins at the realized
    profile), normalized over k. The Gaussian form is exact to relative order 1 / N (the third cumulant of the Bernoulli sum)."""
    mu = Lout.F(kappa, m_in); var = np.maximum(Lout.noise_var(kappa, m_in), 1e-12)
    Tm = np.exp(-(m_out[:, None] - mu[None, :]) ** 2 / (2 * var[None, :]))
    Tm /= np.maximum(Tm.sum(0, keepdims=True), 1e-300)
    return Tm


def reduced_chain(machine, n_v, n_h, beta_h, beta_v, prof_v, prof_h, g_values, n_grid=1201, m_max=1.0):
    """The stationary densities of m_v (after the visible half step) and m_h (after the hidden one) of the reduced chain at each g; returns
    chi = N var(m), chiabs = N (<m^2> - <|m|>^2), <|m|>, the Binder ratio per layer, and the kernels' gain ratio."""
    Lh, Lv = build_layers(machine, n_v, n_h, beta_h, beta_v, prof_v, prof_h)
    rho = gain_ratio(machine, n_v, n_h, beta_h, beta_v, Lh, Lv)
    m = np.linspace(-m_max, m_max, n_grid)
    rows = []
    for g in g_values:
        kh, kv = kappas_for_gain(Lh, Lv, g, rho)
        Th = kernel(Lh, kh, m, m, n_h); Tv = kernel(Lv, kv, m, m, n_v)
        M = Tv @ Th                                  # one two-step map on the visible density
        # the stationary vector: solve (M - I) p = 0 with the normalization row
        A = M - np.eye(n_grid); A[-1, :] = 1.0; b = np.zeros(n_grid); b[-1] = 1.0
        p_v = np.linalg.solve(A, b); p_v = np.maximum(p_v, 0); p_v /= p_v.sum()
        p_h = Th @ p_v; p_h /= p_h.sum()
        def mom(p, n):
            m1 = float(p @ m); m2 = float(p @ m ** 2); ma = float(p @ np.abs(m)); m4 = float(p @ m ** 4)
            return dict(chi=n * (m2 - m1 ** 2), chiabs=n * (m2 - ma ** 2), m_abs=ma, binder=m4 / max(m2 ** 2, 1e-30))
        rows.append(dict(g=float(g), v=mom(p_v, n_v), h=mom(p_h, n_h)))
    return dict(rho=rho, r_v=Lv.r, r_h=Lh.r, I4_v=Lv.I4, I4_h=Lh.I4, I6_v=Lv.I6, I6_h=Lh.I6, rows=rows)


def curve_peaks(g, y, baseline=0.0):
    """Peak height and position by a local quadratic through the three points around the maximum, and the full width at half maximum (relative
    to `baseline`) by linear interpolation of the crossings."""
    g = np.asarray(g, float); y = np.asarray(y, float)
    i = int(np.argmax(y))
    if 0 < i < y.size - 1:
        c = np.polyfit(g[i - 1:i + 2], y[i - 1:i + 2], 2); gp = -c[1] / (2 * c[0]); yp = float(np.polyval(c, gp))
    else:
        gp, yp = float(g[i]), float(y[i])
    half = baseline + 0.5 * (yp - baseline); above = np.where(y > half)[0]
    lo = hi = float("nan")
    if above.size and above[0] > 0:
        j = above[0]; lo = g[j - 1] + (half - y[j - 1]) * (g[j] - g[j - 1]) / (y[j] - y[j - 1])
    if above.size and above[-1] < y.size - 1:
        j = above[-1]; hi = g[j] + (half - y[j]) * (g[j + 1] - g[j]) / (y[j + 1] - y[j])
    return dict(peak=yp, g_at_peak=float(gp), width=float(hi - lo), lo=float(lo), hi=float(hi), closed=bool(np.isfinite(lo) and np.isfinite(hi)))


def dressed_profile(N, align2, seed):
    """A synthetic dressed mode: alpha (pattern) + beta (random unit vector), alpha^2 = align2, scaled to mean square 1."""
    rng = np.random.default_rng(99 + seed); pat = rng.choice([-1.0, 1.0], N); r = rng.standard_normal(N); r -= (r @ pat) * pat / N; r /= np.linalg.norm(r)
    u = math.sqrt(align2) * pat / math.sqrt(N) + math.sqrt(1 - align2) * r
    return u * math.sqrt(N) / math.sqrt(np.sum(u ** 2) )


def profiles_from_instance(inst, n_v, n_h):
    return inst["u1"] * math.sqrt(n_v), inst["v1"] * math.sqrt(n_h)


def g_grid_for(machine, n_v, n_h, beta_h, beta_v, law=None):
    law = law or landau(machine, n_v, n_h, beta_h, beta_v)
    s = law["X_scale"]
    return np.round(np.arange(1 - 3.5 * s, 1 + 7.5 * s, 0.1 * s), 6)


# ---------------------------------------------------------------------------------------------------------------------
# the enumerable check: the exact chain on a small instance against the reduced chain with the realized profiles
# ---------------------------------------------------------------------------------------------------------------------
def exact_chain(machine, n_v, n_h, beta_h, beta_v, inst):
    """The exact stationary distribution of the block-alternating chain on 2^(n_v) x 2^(n_h) states (by the visible marginal's eigenvector),
    and chi, chiabs of both layers along u1 / v1."""
    from scipy.special import erf
    W = inst["W"]; g_h, g_v = inst["g_h"], inst["g_v"]
    Sv = np.array([[1 - 2 * ((k >> i) & 1) for i in range(n_v)] for k in range(2 ** n_v)], float)
    Sh = np.array([[1 - 2 * ((k >> j) & 1) for j in range(n_h)] for k in range(2 ** n_h)], float)
    def cond(X, Wm, gain, S_out):
        a = X @ Wm                                                      # fields of the output units for every input state
        p1 = 0.5 * (1 + erf(gain * a / math.sqrt(2))) if machine == "probit" else 1 / (1 + np.exp(-2 * a))
        # P(out state | in state) = prod_j p1^(s=+1) (1-p1)^(s=-1)
        lp1 = np.log(np.clip(p1, 1e-300, 1)); lp0 = np.log(np.clip(1 - p1, 1e-300, 1))
        up = (S_out > 0).astype(float)
        return np.exp(lp1 @ up.T + lp0 @ (1 - up).T)                   # (n_in_states, n_out_states)
    Thv = cond(Sv, W, g_h, Sh)                 # P(h | v), (2^n_v, 2^n_h)
    Tvh = cond(Sh, W.T, g_v, Sv)               # P(v | h), (2^n_h, 2^n_v)
    # the stationary distribution through the smaller layer's marginal (the hidden one: n_h <= n_v in the instances used)
    Mh = Tvh @ Thv                             # P(h' | h) over two half steps, (2^n_h, 2^n_h)
    A = Mh.T - np.eye(Mh.shape[0]); A[-1, :] = 1.0; b = np.zeros(Mh.shape[0]); b[-1] = 1.0
    ph = np.linalg.solve(A, b); ph = np.maximum(ph, 0); ph /= ph.sum()
    pv = ph @ Tvh
    mv = Sv @ inst["u1"] / math.sqrt(n_v); mh = Sh @ inst["v1"] / math.sqrt(n_h)
    def mom(p, m, n):
        m1 = p @ m; m2 = p @ m ** 2; ma = p @ np.abs(m)
        return dict(chi=float(n * (m2 - m1 ** 2)), chiabs=float(n * (m2 - ma ** 2)), m_abs=float(ma))
    return dict(v=mom(pv, mv, n_v), h=mom(ph, mh, n_h))


def cmd_enum(a):
    out = []
    for (nv, nh) in [(12, 12), (16, 8), (14, 10)]:
        for seed in a.seeds:
            for w in a.weff:
                inst = instance_at_weff("probit", nv, nh, BETA, BETA, w, seed)
                ex = exact_chain("probit", nv, nh, BETA, BETA, inst)
                pv, ph = profiles_from_instance(inst, nv, nh)
                Lh, Lv = build_layers("probit", nv, nh, BETA, BETA, pv, ph)
                g = g_of_weff("probit", inst["weff"], Lh, Lv)
                rc = reduced_chain("probit", nv, nh, BETA, BETA, pv, ph, [g], n_grid=801, m_max=1.0)["rows"][0]
                rec = dict(n_v=nv, n_h=nh, seed=seed, weff=inst["weff"], g=g, exact=ex, reduced=dict(v=rc["v"], h=rc["h"]), profile=mode_profile(inst, nv, nh))
                out.append(rec)
                print(f"({nv},{nh}) s{seed} w {w:.2f} g {g:.3f}: exact chi_v {ex['v']['chi']:.3f} chiabs_v {ex['v']['chiabs']:.3f} chi_h {ex['h']['chi']:.3f} chiabs_h {ex['h']['chiabs']:.3f} | "
                      f"reduced chi_v {rc['v']['chi']:.3f} chiabs_v {rc['v']['chiabs']:.3f} chi_h {rc['h']['chi']:.3f} chiabs_h {rc['h']['chiabs']:.3f}", flush=True)
    jdump(dict(generated=utcnow(), rows=out), ROOT / "enum_check.json")


# ---------------------------------------------------------------------------------------------------------------------
# the plan's predictions (theory) and the declaration
# ---------------------------------------------------------------------------------------------------------------------
def peak_w_guess(machine):
    return 1.10 if machine == "probit" else 1.16


def shape_key(j):
    return f"{j['machine']}_{j['n_v']}x{j['n_h']}_{j['beta_h']:g}_{j['beta_v']:g}"


def cmd_theory(a):
    """Per shape: the flat Landau law (the theory scout's), the dressed Landau law with the BBP-asymptotic profile model and with each
    realization's measured I4 (from the instance at the guessed peak w: an SVD, no chain), the second-order density factors; per
    realization: the dressed Landau peaks and widths. predictions.json."""
    jobs = plan(); out = []; done = set()
    for j in jobs:
        key = shape_key(j)
        if key not in done:
            done.add(key)
            flat = landau(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"])
            out.append(dict(kind="shape", key=key, machine=j["machine"], n_v=j["n_v"], n_h=j["n_h"], beta_h=j["beta_h"], beta_v=j["beta_v"], part=j["part"], flat=flat,
                            N_harm=2 * j["n_v"] * j["n_h"] / (j["n_v"] + j["n_h"]), N_geom=math.sqrt(j["n_v"] * j["n_h"]), N_width=4 * j["n_v"] * j["n_h"] / (math.sqrt(j["n_v"]) + math.sqrt(j["n_h"])) ** 2))
        t0 = time.time()
        inst = instance_at_weff(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], peak_w_guess(j["machine"]), j["seed"])
        prof = mode_profile(inst, j["n_v"], j["n_h"])
        dressed = landau(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], prof["I4_v"], prof["I4_h"], prof["I6_v"], prof["I6_h"])
        so_v = second_order_density(dressed, j["n_v"], layer="v"); so_h = second_order_density(dressed, j["n_h"], layer="h")
        Lh, Lv = build_layers(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], np.ones(1), np.ones(1))
        g_c = 1.0; w_c = math.sqrt(g_c * ((1 + Lh.D ** 2) ** 0.5 * (1 + Lv.D ** 2) ** 0.5 if j["machine"] == "probit" else 1 / (Lh.r * Lv.r)))
        rec = dict(kind="realization", id=j["id"], key=key, part=j["part"], machine=j["machine"], n_v=j["n_v"], n_h=j["n_h"], beta_h=j["beta_h"], beta_v=j["beta_v"], seed=j["seed"],
                   profile_at_w=inst["weff"], profile=prof, dressed=dressed, second_order_v=so_v, second_order_h=so_h, w_onset=w_c,
                   pred=dict(chiabs_v_peak_landau=dressed["chiabs_v_peak"] * so_v["peak_factor"], chiabs_h_peak_landau=dressed["chiabs_h_peak"] * so_h["peak_factor"],
                             width_g_landau=dressed["width_g"] * so_v["width_factor"], g_at_peak=1 + so_v["X_at_peak"] * dressed["X_scale"],
                             w_at_peak=w_c * math.sqrt(1 + so_v["X_at_peak"] * dressed["X_scale"])), seconds=time.time() - t0)
        out.append(rec)
        print(f"{j['id']}: I4 v {prof['I4_v']:.3f} h {prof['I4_h']:.3f} align {prof['align_u1_xi']:.3f} {prof['align_v1_eta']:.3f} | flat chiabs {out[[o['key'] for o in out].index(key)]['flat']['chiabs_v_peak']:.2f} {out[[o['key'] for o in out].index(key)]['flat']['chiabs_h_peak']:.2f} width {out[[o['key'] for o in out].index(key)]['flat']['width_g']:.4f} | "
              f"dressed+2nd chiabs {rec['pred']['chiabs_v_peak_landau']:.2f} {rec['pred']['chiabs_h_peak_landau']:.2f} width {rec['pred']['width_g_landau']:.4f} w_peak {rec['pred']['w_at_peak']:.4f} ({rec['seconds']:.0f}s)", flush=True)
    jdump(dict(generated=utcnow(), rows=out), ROOT / "predictions.json")


def cmd_reduced_plan(a):
    """The reduced-chain prediction for every realization of the plan (its realized profile at the guessed peak w), written as one file per
    realization under reduced/<id>.json with a time stamp; the prediction a row is read against."""
    jobs = [j for j in plan() if (a.parts is None or j["part"] in a.parts) and (a.ids is None or j["id"] in a.ids)]
    (ROOT / "reduced").mkdir(parents=True, exist_ok=True)
    for j in jobs:
        path = ROOT / "reduced" / f"{j['id']}.json"
        if path.exists() and not a.fresh:
            print("exists", j["id"]); continue
        t0 = time.time()
        inst = instance_at_weff(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], peak_w_guess(j["machine"]), j["seed"])
        pv, ph = profiles_from_instance(inst, j["n_v"], j["n_h"])
        law = landau(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"])
        gg = g_grid_for(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], law)
        rc = reduced_chain(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], pv, ph, gg, n_grid=a.grid)
        rc0 = reduced_chain(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], np.ones(j["n_v"]), np.ones(j["n_h"]), gg, n_grid=a.grid) if a.flat else None
        Lh, Lv = build_layers(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], pv, ph)
        w_of_g = lambda g: math.sqrt(g * (math.sqrt((1 + Lh.D ** 2) * (1 + Lv.D ** 2)) if j["machine"] == "probit" else 1 / (Lh.r * Lv.r)))
        summ = {}
        for lab, r in (("dressed", rc), ("flat", rc0)):
            if r is None:
                continue
            g = [x["g"] for x in r["rows"]]
            for layer in ("v", "h"):
                for q in ("chiabs", "chi"):
                    pk = curve_peaks(g, [x[layer][q] for x in r["rows"]])
                    pk["w_at_peak"] = w_of_g(pk["g_at_peak"]); pk["width_w2"] = (pk["hi"] - pk["lo"]) * (w_of_g(1.0) ** 2) if pk["closed"] else float("nan")
                    summ[f"{lab}_{q}_{layer}"] = pk
        rec = dict(id=j["id"], part=j["part"], machine=j["machine"], n_v=j["n_v"], n_h=j["n_h"], beta_h=j["beta_h"], beta_v=j["beta_v"], seed=j["seed"], profile=mode_profile(inst, j["n_v"], j["n_h"]),
                   profile_at_w=inst["weff"], g_grid=[float(x) for x in gg], w_grid=[w_of_g(x) for x in gg], dressed=rc, flat=rc0, summary=summ, n_grid=a.grid, generated=utcnow(), seconds=time.time() - t0)
        jdump(rec, path)
        s = summ["dressed_chiabs_v"]; sh = summ["dressed_chiabs_h"]
        print(f"{j['id']}: reduced dressed chiabs_v {s['peak']:.2f} at w {s['w_at_peak']:.4f} width_g {s['width']:.4f}; chiabs_h {sh['peak']:.2f} width_g {sh['width']:.4f}"
              + (f" | flat chiabs_v {summ['flat_chiabs_v']['peak']:.2f} width {summ['flat_chiabs_v']['width']:.4f}" if rc0 else "") + f" ({rec['seconds']:.0f}s)", flush=True)


def cmd_reduced_grid(a):
    """Part 2: the finite-N constants on a grid of sizes with the flat profile and with the dressed (BBP-model) profile, erf and tanh maps."""
    (ROOT / "reduced").mkdir(parents=True, exist_ok=True)
    rows = []
    for machine in a.machines:
        bh = bv = (BETA if machine == "probit" else 1)
        shapes = [(n, n) for n in a.sizes] + [(4 * n, n) for n in a.sizes if 4 * n <= 4000] + [(n, 4 * n) for n in a.sizes if 4 * n <= 4000]
        for (nv, nh) in shapes:
            law = landau(machine, nv, nh, bh, bv); gg = g_grid_for(machine, nv, nh, bh, bv, law)
            for prof_name in a.profiles:
                t0 = time.time()
                if prof_name == "flat":
                    pv, ph = np.ones(nv), np.ones(nh)
                else:
                    inst = instance_at_weff(machine, nv, nh, bh, bv, peak_w_guess(machine), 0); pv, ph = profiles_from_instance(inst, nv, nh)
                rc = reduced_chain(machine, nv, nh, bh, bv, pv, ph, gg, n_grid=a.grid)
                g = [x["g"] for x in rc["rows"]]
                rec = dict(machine=machine, n_v=nv, n_h=nh, profile=prof_name, I4_v=rc["I4_v"], I4_h=rc["I4_h"], law_flat=law,
                           law_dressed=landau(machine, nv, nh, bh, bv, rc["I4_v"], rc["I4_h"], rc["I6_v"], rc["I6_h"]), seconds=time.time() - t0)
                for layer in ("v", "h"):
                    pk = curve_peaks(g, [x[layer]["chiabs"] for x in rc["rows"]]); rec[f"chiabs_{layer}"] = pk
                    rec[f"chi_{layer}_at_1"] = float(np.interp(1.0, g, [x[layer]["chi"] for x in rc["rows"]]))
                    n_l = nv if layer == "v" else nh
                    rec[f"const_{layer}"] = pk["peak"] / math.sqrt(n_l)
                    rec[f"frac_landau_flat_{layer}"] = pk["peak"] / law[f"chiabs_{layer}_peak"]
                    rec[f"frac_landau_dressed_{layer}"] = pk["peak"] / rec["law_dressed"][f"chiabs_{layer}_peak"]
                rec["width_frac_flat"] = rec["chiabs_v"]["width"] / law["width_g"]; rec["width_frac_dressed"] = rec["chiabs_v"]["width"] / rec["law_dressed"]["width_g"]
                rows.append(rec)
                print(f"{machine} ({nv},{nh}) {prof_name}: I4 {rc['I4_v']:.2f} {rc['I4_h']:.2f} chiabs_v {rec['chiabs_v']['peak']:.2f} (flat Landau {law['chiabs_v_peak']:.2f}, dressed {rec['law_dressed']['chiabs_v_peak']:.2f}) "
                      f"chiabs_h {rec['chiabs_h']['peak']:.2f} width_g {rec['chiabs_v']['width']:.4f} (flat {law['width_g']:.4f}, dressed {rec['law_dressed']['width_g']:.4f}) g* {rec['chiabs_v']['g_at_peak']:.4f} ({rec['seconds']:.0f}s)", flush=True)
                jdump(dict(generated=utcnow(), rows=rows), ROOT / "reduced_grid.json")


def cmd_declare(a):
    if not (ROOT / "predictions.json").exists():
        cmd_theory(a)
    doc = jload(ROOT / "declaration_text.json") if (ROOT / "declaration_text.json").exists() else {}
    doc.update(declared_at=utcnow(), task="clln-e4-fss-width", base="main 03340934", predictions_file="results/e4_fss_width/predictions.json (written by `theory` before this declaration: per shape the flat Landau law, per realization the dressed Landau law with the realized inverse participation ratios and the second-order factors)")
    doc.setdefault("amendments", [])
    jdump(doc, ROOT / "declared.json"); print(json.dumps(doc, indent=1)[:4000])


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amendment", len(d["amendments"]))


def cmd_coord(a):
    doc = dict(agent="clln_edges_fss_width_agent",
               task="clln-edges E4 (task clln-e4-fss-width): the width law off the diagonal, the finite-N constants and the harmonic-mean law far from the diagonal (static planted-coupling scans of the probit machine and the RBM); CPU only, four single-thread lanes on logical cores 4, 6, 7, 8 (coordinator's brief), no GPU process",
               proc_pattern="e4_fss_width.py", updated=utcnow(),
               using=dict(cpu_cores=int(a.cpu), gpu_procs=0, gpu_note="none: CPU only by the brief"),
               granted_to_peer=dict(cpu_cores=32 - int(a.cpu), gpu_procs=8, note="cores 4, 6, 7, 8 only; every other core and the card are the peers'"),
               requests_to_peer=[], marginal_utility="low: static scan rows of 10 to 40 minutes; the plan fits the four lanes in under 8 hours")
    jdump(doc, COORD); print(json.dumps(doc))


# ---------------------------------------------------------------------------------------------------------------------
# the lanes: fine static scans, one JSON per (shape, seed), resumable point by point
# ---------------------------------------------------------------------------------------------------------------------
def run_job(j, a):
    import torch
    out_dir = ROOT / "static"; out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{j['id']}.json"
    rec = jload(path) if path.exists() else dict(id=j["id"], part=j["part"], machine=j["machine"], n_v=j["n_v"], n_h=j["n_h"], beta_h=j["beta_h"], beta_v=j["beta_v"], seed=j["seed"],
                                                 sweeps=SWEEPS, burn=BURN, chains=CHAINS, protocol="stationary: random starts", law=T.per_layer_law(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"]), points=[], started=utcnow())
    done = {round(p["w_target"], 4) for p in rec["points"]}
    t0 = time.time(); n_new = 0
    for w in j["grid"]:
        if round(w, 4) in done:
            continue
        inst = instance_at_weff(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], w, j["seed"])
        n_v, n_h = j["n_v"], j["n_h"]
        dirs_v = np.stack([inst["u1"], inst["xi"] / math.sqrt(n_v)], 1); dirs_h = np.stack([inst["v1"], inst["eta"] / math.sqrt(n_h)], 1)
        gen = torch.Generator().manual_seed(777 + j["seed"] * 13 + int(round(w * 1000)))
        t1 = time.time()
        st = T.sample_chi(j["machine"], inst["W"], inst["g_h"], inst["g_v"], dirs_v, dirs_h, CHAINS, SWEEPS, BURN, "random", gen, xi=inst["xi"])
        pt = dict(w_target=w, weff=inst["weff"], lam=inst["lam"], sv=inst["sv"], n_svd=inst["n_svd"], profile=mode_profile(inst, n_v, n_h), stationary=st, seconds=time.time() - t1)
        rec["points"].append(pt); rec["points"].sort(key=lambda p: p["w_target"]); rec["updated"] = utcnow()
        jdump(rec, path); n_new += 1
        print(f"{j['id']} w {w:.2f} ({inst['weff']:.4f}) chi {st['v']['chi'][0]:.2f} {st['h']['chi'][0]:.2f} chiabs {st['v']['chiabs'][0]:.3f} {st['h']['chiabs'][0]:.3f} mabs {st['v']['m_abs'][0]:.3f} corr {st['corr_vh']:.3f} "
              f"I4 {pt['profile']['I4_v']:.2f} {pt['profile']['I4_h']:.2f} {pt['seconds']:.0f}s", flush=True)
    rec["finished"] = utcnow(); rec["seconds_total"] = rec.get("seconds_total", 0.0) + time.time() - t0
    jdump(rec, path)
    return n_new


def cmd_static(a):
    jobs = [j for j in plan() if (a.parts is None or j["part"] in a.parts) and (a.ids is None or j["id"] in a.ids)]
    out_dir = ROOT / "static"; out_dir.mkdir(parents=True, exist_ok=True)
    for j in jobs:
        path = out_dir / f"{j['id']}.json"
        if path.exists() and jload(path).get("finished"):
            continue
        claim = out_dir / f"{j['id']}.claim"
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{os.getpid()} lane {a.lane} {utcnow()}".encode()); os.close(fd)
        except FileExistsError:
            continue
        log(f"lane {a.lane} starts {j['id']} ({len(j['grid'])} points)", name="lanes.txt")
        t0 = time.time()
        try:
            n_new = run_job(j, a)
        finally:
            claim.unlink(missing_ok=True)
        log(f"lane {a.lane} finished {j['id']}: {n_new} new points in {time.time() - t0:.0f} s", name="lanes.txt")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("theory")
    s = sub.add_parser("declare")
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("coord"); s.add_argument("--cpu", type=int, default=4)
    s = sub.add_parser("static"); s.add_argument("--lane", default="0"); s.add_argument("--parts", nargs="+", default=None); s.add_argument("--ids", nargs="+", default=None)
    s = sub.add_parser("reduced_plan"); s.add_argument("--parts", nargs="+", default=None); s.add_argument("--ids", nargs="+", default=None); s.add_argument("--grid", type=int, default=1201)
    s.add_argument("--flat", action="store_true"); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("reduced_grid"); s.add_argument("--machines", nargs="+", default=["probit", "rbm"]); s.add_argument("--sizes", nargs="+", type=int, default=[250, 500, 1000, 2000, 4000])
    s.add_argument("--profiles", nargs="+", default=["flat", "dressed"]); s.add_argument("--grid", type=int, default=1201)
    s = sub.add_parser("enum"); s.add_argument("--seeds", nargs="+", type=int, default=[0, 1]); s.add_argument("--weff", nargs="+", type=float, default=[0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3])
    s = sub.add_parser("reduced_loop"); s.add_argument("--parts", nargs="+", default=None); s.add_argument("--ids", nargs="+", default=None); s.add_argument("--seeds", nargs="+", type=int, default=[0])
    s.add_argument("--modes", nargs="+", default=["static", "react"]); s.add_argument("--grid", type=int, default=1201); s.add_argument("--fresh", action="store_true")
    s.add_argument("--span", nargs=2, type=float, default=[2.0, 5.0]); s.add_argument("--step", type=float, default=0.2); s.add_argument("--levels", type=int, default=60); s.add_argument("--react-iters", type=int, default=12)
    s = sub.add_parser("bulk"); s.add_argument("--ids", nargs="+", required=True); s.add_argument("--wmax", type=float, default=1.08); s.add_argument("--tag", default="check")
    s = sub.add_parser("analyze")
    s = sub.add_parser("figures")
    a = p.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    cmds = {"theory": cmd_theory, "declare": cmd_declare, "amend": cmd_amend, "coord": cmd_coord, "static": cmd_static, "reduced_plan": cmd_reduced_plan,
            "reduced_grid": cmd_reduced_grid, "enum": cmd_enum, "bulk": cmd_bulk, "reduced_loop": cmd_reduced_loop}
    if a.cmd in ("analyze", "figures"):
        import e4_fss_width_analysis as A  # noqa: E402
        cmds = {"analyze": A.cmd_analyze, "figures": A.cmd_figures}
    cmds[a.cmd](a)



# ---------------------------------------------------------------------------------------------------------------------
# the coherent loop: the bulk modes' self-consistent fluctuation enhancement renormalises the field variance and the onset per realization
# ---------------------------------------------------------------------------------------------------------------------
def bulk_renorm(machine, n_v, n_h, beta_h, beta_v, S, g_h, g_v, n_iter=60, exclude_top=True, slope_factor=(1.0, 1.0)):
    """Linear (paramagnetic) self-consistency over the realized spectrum S of W: each mode k is a linear two-step chain with gains
    K_h,k = g_h s_k sqrt(N_v / N_h) phi_h'(0; D_h), K_v,k = g_v s_k sqrt(N_h / N_v) phi_v'(0; D_v) and the layers' thermal variances r_h, r_v;
    its stationary variances feed the units' rest-field variances D_h^2 = g_h^2 (1 / N_h) sum_{k >= 2} s_k^2 chi_v,k and D_v^2 = g_v^2 (1 / N_v)
    sum_{k >= 2} s_k^2 chi_h,k, which set the slopes phi'(0) = E_z f'(D z) and r = 1 - E_z f(D z)^2. Returns the fixed point, the top mode's
    effective gain and its paramagnetic chi along u1 / v1. `slope_factor` multiplies the two layers' slopes (the ordered state's saturation)."""
    S = np.asarray(S, float); s2 = S ** 2
    bulk = s2[1:] if exclude_top else s2
    x = n_v / n_h
    if machine == "probit":
        D2h, D2v = (g_h ** 2) * bulk.sum() / n_h, (g_v ** 2) * bulk.sum() / n_v    # the random-spin start (sigma^2 N_v and sigma^2 N_h)
        slope = lambda D2: math.sqrt(2 / math.pi) / math.sqrt(1 + D2); rfun = lambda D2: 1 - (2 / math.pi) * math.asin(D2 / (1 + D2))
        ch, cv = g_h * math.sqrt(x), g_v / math.sqrt(x)
    else:
        D2h, D2v = bulk.sum() / n_h, bulk.sum() / n_v
        slope = lambda D2: float(np.sum(_GW / np.cosh(math.sqrt(D2) * _GX) ** 2)); rfun = lambda D2: 1 - float(np.sum(_GW * np.tanh(math.sqrt(D2) * _GX) ** 2))
        ch, cv = math.sqrt(x), 1 / math.sqrt(x)
    for _ in range(n_iter):
        ph, pv = slope(D2h) * slope_factor[0], slope(D2v) * slope_factor[1]; rh, rv = rfun(D2h), rfun(D2v)
        Kh = ch * S * ph; Kv = cv * S * pv; gk = np.minimum(Kh * Kv, 0.999999)
        chi_v = (Kv ** 2 * rh * x + rv) / (1 - gk ** 2); chi_h = (Kh ** 2 * rv / x + rh) / (1 - gk ** 2)
        sel = slice(1, None) if exclude_top else slice(0, None)
        D2h_new = (g_h ** 2 if machine == "probit" else 1.0) * float(np.sum(s2[sel] * chi_v[sel])) / n_h
        D2v_new = (g_v ** 2 if machine == "probit" else 1.0) * float(np.sum(s2[sel] * chi_h[sel])) / n_v
        if abs(D2h_new - D2h) < 1e-12 and abs(D2v_new - D2v) < 1e-12:
            D2h, D2v = D2h_new, D2v_new; break
        D2h, D2v = 0.5 * (D2h + D2h_new), 0.5 * (D2v + D2v_new)
    ph, pv = slope(D2h) * slope_factor[0], slope(D2v) * slope_factor[1]; rh, rv = rfun(D2h), rfun(D2v)
    g1 = (ch * S[0] * ph) * (cv * S[0] * pv)
    D2h0 = (g_h ** 2 if machine == "probit" else 1.0) * bulk.sum() / n_h; D2v0 = (g_v ** 2 if machine == "probit" else 1.0) * bulk.sum() / n_v
    g1_naive = (ch * S[0] * slope(D2h0)) * (cv * S[0] * slope(D2v0))
    return dict(D2_h=D2h, D2_v=D2v, D2_h_naive=D2h0, D2_v_naive=D2v0, r_h=rh, r_v=rv, slope_h=ph, slope_v=pv, g1=float(g1), g1_naive=float(g1_naive),
                chi_v_top=float((cv * S[0] * pv) ** 2 * rh * x + rv) / (1 - g1 ** 2) if g1 < 1 else float("inf"),
                chi_h_top=float((ch * S[0] * ph) ** 2 * rv / x + rh) / (1 - g1 ** 2) if g1 < 1 else float("inf"),
                bulk_chi_v_weighted=float(np.sum(s2[1:] * chi_v[1:]) / np.sum(s2[1:])), bulk_chi_h_weighted=float(np.sum(s2[1:] * chi_h[1:]) / np.sum(s2[1:])),
                g_edge=float(gk[1]), n_modes=int(S.size))


def cmd_bulk(a):
    """The coherent-loop check: the realized spectrum at each scanned w of a row, the self-consistent D_eff, the effective gain of the top mode,
    the predicted paramagnetic chi of both layers against the measured ones (static/<id>.json) and the onset w where g1_eff = 1."""
    out = []
    for rid in a.ids:
        rec = jload(ROOT / "static" / f"{rid}.json"); m, nv, nh, bh, bv, seed = rec["machine"], rec["n_v"], rec["n_h"], rec["beta_h"], rec["beta_v"], rec["seed"]
        rows = []
        for pt in rec["points"]:
            if pt["w_target"] > a.wmax:
                continue
            W_, xi, eta, sigma = T.planted_matrix(m, nv, nh, pt["lam"], seed)
            S = np.linalg.svd(W_, compute_uv=False); g_h, g_v = T.gains(m, nv, nh, bh, bv)
            br = bulk_renorm(m, nv, nh, bh, bv, S, g_h, g_v)
            st = pt["stationary"]
            rows.append(dict(w=pt["weff"], g_naive=br["g1_naive"], g_eff=br["g1"], D2_h=br["D2_h"], D2_h_naive=br["D2_h_naive"], D2_v=br["D2_v"], D2_v_naive=br["D2_v_naive"], r_h=br["r_h"], r_v=br["r_v"],
                             bulk_chi_v_w=br["bulk_chi_v_weighted"], bulk_chi_h_w=br["bulk_chi_h_weighted"], g_edge=br["g_edge"],
                             chi_v_pred=br["chi_v_top"], chi_h_pred=br["chi_h_top"], chi_v_meas=st["v"]["chi"][0], chi_h_meas=st["h"]["chi"][0],
                             chi_v_naive=((br["g1_naive"] / (bh * nv / (bv * nh)) ** 0.5 if m == "probit" else 0) * 0 + float("nan"))))
            r = rows[-1]
            print(f"{rid} w {r['w']:.3f}: g naive {r['g_naive']:.4f} eff {r['g_eff']:.4f} | D2_h {r['D2_h_naive']:.4f} -> {r['D2_h']:.4f}, D2_v {r['D2_v_naive']:.4f} -> {r['D2_v']:.4f} (bulk chi weights {r['bulk_chi_v_w']:.3f} {r['bulk_chi_h_w']:.3f}, edge gain {r['g_edge']:.3f}) | "
                  f"chi_v pred {r['chi_v_pred']:.2f} meas {r['chi_v_meas']:.2f}; chi_h pred {r['chi_h_pred']:.2f} meas {r['chi_h_meas']:.2f}", flush=True)
        # the onset: g_eff(w) = 1 by interpolation in w^2 (g_eff is close to linear in w^2)
        w = np.array([r["w"] for r in rows]); ge = np.array([r["g_eff"] for r in rows]); gn = np.array([r["g_naive"] for r in rows])
        ok = np.isfinite(ge) & (ge < 1.2)
        w_c_eff = float(np.sqrt(np.interp(1.0, ge[ok], (w ** 2)[ok]))) if ok.sum() > 1 else float("nan"); w_c_naive = float(np.sqrt(np.interp(1.0, gn, w ** 2)))
        out.append(dict(id=rid, machine=m, n_v=nv, n_h=nh, seed=seed, rows=rows, w_c_eff=w_c_eff, w_c_naive=w_c_naive, shift_g=float((w_c_eff / w_c_naive) ** 2 - 1)))
        print(f"{rid}: onset w_c naive {w_c_naive:.4f} effective {w_c_eff:.4f} (shift in g {(w_c_eff / w_c_naive) ** 2 - 1:+.4f})", flush=True)
    jdump(dict(generated=utcnow(), rows=out), ROOT / f"bulk_{a.tag}.json")


# ---------------------------------------------------------------------------------------------------------------------
# the reduced chain with the coherent loop: the field variance of each layer renormalised by the bulk modes' self-consistent fluctuations,
# at the paramagnetic value (loop "static") or re-solved at every amplitude with the units' saturated slopes (loop "react")
# ---------------------------------------------------------------------------------------------------------------------
class LoopLayer:
    """A layer's response with a per-point field variance: phi(a, D2) = E_z f(a + D z), q(a, D2) = E_z f(a + D z)^2 and the slope
    fp(a, D2) = E_z f'(a + D z), tabulated once on a grid of (a, D2) and read by bilinear interpolation; r(D2) = 1 - q(0, D2); the
    realized profile binned to `n_levels` values."""
    A_GRID = np.linspace(-14.0, 14.0, 2801)

    def __init__(self, machine, profile, D2_range, n_levels=120, n_D=25):
        self.machine = machine; w = np.asarray(profile, float); self.N = w.size
        qs = np.quantile(w, np.linspace(0, 1, n_levels + 1)); idx = np.clip(np.searchsorted(qs, w, side="right") - 1, 0, n_levels - 1)
        self.levels = np.array([w[idx == k].mean() if np.any(idx == k) else 0.5 * (qs[k] + qs[k + 1]) for k in range(n_levels)]); self.counts = np.bincount(idx, minlength=n_levels) / self.N
        self.I4 = float(np.mean(w ** 4))
        self.D2s = np.linspace(D2_range[0], D2_range[1], n_D); A = self.A_GRID
        self.tab = {}
        for name, fun in (("phi", self.f), ("q", lambda u: self.f(u) ** 2), ("fp", self.fp)):
            tab = np.empty((n_D, A.size))
            for k, D2 in enumerate(self.D2s):
                D = math.sqrt(D2)
                for c in range(0, A.size, 700):
                    tab[k, c:c + 700] = fun(A[c:c + 700, None] + D * _GX) @ _GW
            self.tab[name] = tab

    def f(self, u):
        from scipy.special import erf
        return erf(u / math.sqrt(2)) if self.machine == "probit" else np.tanh(u)

    def fp(self, u):
        return math.sqrt(2 / math.pi) * np.exp(-u * u / 2) if self.machine == "probit" else 1 / np.cosh(u) ** 2

    def look(self, name, a, D2):
        """Bilinear interpolation of a table at a (..., L) and D2 (...,)."""
        tab = self.tab[name]; A = self.A_GRID
        D2 = np.clip(np.asarray(D2, float), self.D2s[0], self.D2s[-1]); kD = np.clip(np.searchsorted(self.D2s, D2) - 1, 0, self.D2s.size - 2)
        tD = (D2 - self.D2s[kD]) / (self.D2s[kD + 1] - self.D2s[kD])
        a = np.clip(a, A[0], A[-1]); ka = np.clip(np.searchsorted(A, a) - 1, 0, A.size - 2); ta = (a - A[ka]) / (A[1] - A[0])
        kD_b = np.broadcast_to(kD[..., None], ka.shape); tD_b = np.broadcast_to(tD[..., None], ka.shape)
        v0 = tab[kD_b, ka] * (1 - ta) + tab[kD_b, ka + 1] * ta; v1 = tab[kD_b + 1, ka] * (1 - ta) + tab[kD_b + 1, ka + 1] * ta
        return v0 * (1 - tD_b) + v1 * tD_b

    def slope0(self, D2):
        D2 = np.asarray(D2, float)
        return self.look("fp", np.zeros(D2.shape + (1,)), D2)[..., 0]

    def r(self, D2):
        D2 = np.asarray(D2, float)
        return 1 - self.look("q", np.zeros(D2.shape + (1,)), D2)[..., 0]

    def maps(self, kappa, m, D2):
        """F(m), v(m) N and the mean slope factor at the amplitudes m (array) with the per-m field variance D2 (array)."""
        a = kappa * np.multiply.outer(m, self.levels)
        phi = self.look("phi", a, D2); q = self.look("q", a, D2); fp = self.look("fp", a, D2)
        F = phi @ (self.counts * self.levels); vN = (1 - q) @ (self.counts * self.levels ** 2)
        sf = (fp @ self.counts) / self.slope0(D2)
        return F, vN, sf


def bulk_D2(machine, S, g_h, g_v, n_v, n_h, slope_h, slope_v, r_h, r_v, D2h0, D2v0, n_iter=40):
    """The bulk modes' stationary variances at given layer slopes (arrays over states), returning D2_h, D2_v (arrays). Slopes include the
    saturation factors; the thermal factors r are those of the current D2 (the caller iterates if it wants full self-consistency)."""
    s2 = S[1:] ** 2; x = n_v / n_h
    ch, cv = ((g_h * math.sqrt(x), g_v / math.sqrt(x)) if machine == "probit" else (math.sqrt(x), 1 / math.sqrt(x)))
    pre_h, pre_v = ((g_h ** 2, g_v ** 2) if machine == "probit" else (1.0, 1.0))
    Kh = ch * S[1:][None, :] * slope_h[:, None]; Kv = cv * S[1:][None, :] * slope_v[:, None]; gk = np.minimum(Kh * Kv, 0.999)
    chi_v = (Kv ** 2 * r_h[:, None] * x + r_v[:, None]) / (1 - gk ** 2); chi_h = (Kh ** 2 * r_v[:, None] / x + r_h[:, None]) / (1 - gk ** 2)
    return pre_h * (chi_v @ s2) / n_h, pre_v * (chi_h @ s2) / n_v


def reduced_chain_loop(machine, n_v, n_h, beta_h, beta_v, inst, g_values, mode="react", n_grid=1201, m_max=1.0, n_levels=120, n_react=12):
    """The reduced chain whose layer field variances carry the coherent loop. mode "static": D_eff at the paramagnetic fixed point (the onset
    shift only); mode "react": at every amplitude the bulk gains are reduced by the units' mean saturated slopes and the bulk variances
    re-solved, so the field variance returns toward its bare value as the mode orders. `inst` holds W's spectrum (sv_full), u1, v1 and gains."""
    S = np.asarray(inst["sv_full"], float); g_h, g_v = inst["g_h"], inst["g_v"]
    pv, ph = profiles_from_instance(inst, n_v, n_h)
    x = n_v / n_h
    s2b = S[1:] ** 2
    D2h_bare = ((g_h ** 2) if machine == "probit" else 1.0) * s2b.sum() / n_h; D2v_bare = ((g_v ** 2) if machine == "probit" else 1.0) * s2b.sum() / n_v
    Lh, Lv = LoopLayer(machine, ph, (0.5 * D2h_bare, 3 * D2h_bare), n_levels), LoopLayer(machine, pv, (0.5 * D2v_bare, 3 * D2v_bare), n_levels)
    m = np.linspace(-m_max, m_max, n_grid); one = np.ones(n_grid)
    # the paramagnetic fixed point (states at m = 0): the gain of the top mode and the layers' D2 at the chosen w are set by the realized s_1
    D2h, D2v = one * D2h_bare, one * D2v_bare
    for _ in range(60):
        sh, sv = Lh.slope0(D2h), Lv.slope0(D2v); rh, rv = Lh.r(D2h), Lv.r(D2v)
        D2h_new, D2v_new = bulk_D2(machine, S, g_h, g_v, n_v, n_h, sh, sv, rh, rv, D2h_bare, D2v_bare)
        if np.max(np.abs(D2h_new - D2h)) < 1e-12 and np.max(np.abs(D2v_new - D2v)) < 1e-12:
            break
        D2h, D2v = 0.5 * (D2h + D2h_new), 0.5 * (D2v + D2v_new)
    D2h_para, D2v_para = float(D2h[0]), float(D2v[0])
    rows = []
    kh_of = lambda s1: (g_h * s1 * math.sqrt(x)) if machine == "probit" else s1 * math.sqrt(x)
    kv_of = lambda s1: (g_v * s1 / math.sqrt(x)) if machine == "probit" else s1 / math.sqrt(x)
    for g in g_values:
        # the realized top singular value that gives the two-sweep gain g at the BARE slopes (the scan's definition of g through w_eff); the
        # loop then lowers the actual gain through the renormalised slopes
        s1 = math.sqrt(g / (kh_of(1.0) * kv_of(1.0) * float(Lh.slope0(D2h_bare)) * float(Lv.slope0(D2v_bare))))
        Sg = S.copy(); Sg[0] = s1
        kh, kv = kh_of(s1), kv_of(s1)
        if mode == "static":
            D2h_m, D2v_m = one * D2h_para, one * D2v_para
            Fh, vNh, _ = Lh.maps(kh, m, D2h_m); Fv, vNv, _ = Lv.maps(kv, m, D2v_m)
        else:
            # iterate: slopes at the amplitudes (hidden layer at m_v = m, visible layer at m_h = F_h(m)) -> bulk D2 at those states
            D2h_m, D2v_m = one * D2h_para, one * D2v_para
            for _ in range(n_react):
                Fh, vNh, sfh = Lh.maps(kh, m, D2h_m)                    # hidden layer at visible amplitude m
                Fv_at_Fh, _, sfv_at = Lv.maps(kv, Fh, D2v_m)          # visible slopes at the hidden amplitude that follows
                rh, rv = Lh.r(D2h_m), Lv.r(D2v_m)
                D2h_new, _ = bulk_D2(machine, Sg, g_h, g_v, n_v, n_h, Lh.slope0(D2h_m) * sfh, Lv.slope0(D2v_m) * sfv_at, rh, rv, D2h_bare, D2v_bare)
                Fv, vNv, sfv = Lv.maps(kv, m, D2v_m)                    # visible layer at hidden amplitude m
                Fh_at_Fv, _, sfh_at = Lh.maps(kh, Fv, D2h_m)
                _, D2v_new = bulk_D2(machine, Sg, g_h, g_v, n_v, n_h, Lh.slope0(D2h_m) * sfh_at, Lv.slope0(D2v_m) * sfv, rh, rv, D2h_bare, D2v_bare)
                D2h_new = np.minimum(np.maximum(D2h_new, 0.5 * D2h_bare), 3 * D2h_bare); D2v_new = np.minimum(np.maximum(D2v_new, 0.5 * D2v_bare), 3 * D2v_bare)
                if np.max(np.abs(D2h_new - D2h_m)) < 1e-9 and np.max(np.abs(D2v_new - D2v_m)) < 1e-9:
                    D2h_m, D2v_m = D2h_new, D2v_new; break
                D2h_m, D2v_m = 0.5 * (D2h_m + D2h_new), 0.5 * (D2v_m + D2v_new)
            Fh, vNh, _ = Lh.maps(kh, m, D2h_m); Fv, vNv, _ = Lv.maps(kv, m, D2v_m)
        def kern(F, vN, n):
            var = np.maximum(vN / n, 1e-12)
            Tm = np.exp(-(m[:, None] - F[None, :]) ** 2 / (2 * var[None, :])); Tm /= np.maximum(Tm.sum(0, keepdims=True), 1e-300); return Tm
        Th = kern(Fh, vNh, n_h); Tv = kern(Fv, vNv, n_v)
        M = Tv @ Th; A = M - np.eye(n_grid); A[-1, :] = 1.0; b = np.zeros(n_grid); b[-1] = 1.0
        p_v = np.linalg.solve(A, b); p_v = np.maximum(p_v, 0); p_v /= p_v.sum(); p_h = Th @ p_v; p_h /= p_h.sum()
        def mom(p, n):
            m1 = float(p @ m); m2 = float(p @ m ** 2); ma = float(p @ np.abs(m)); m4 = float(p @ m ** 4)
            return dict(chi=n * (m2 - m1 ** 2), chiabs=n * (m2 - ma ** 2), m_abs=ma, binder=m4 / max(m2 ** 2, 1e-30))
        i0 = n_grid // 2
        g_eff = float(Lh.slope0(D2h_m[i0]) * Lv.slope0(D2v_m[i0]) * kh * kv) if True else g
        rows.append(dict(g=float(g), g_eff_at_0=g_eff, D2_h_at_0=float(D2h_m[i0]), D2_v_at_0=float(D2v_m[i0]), D2_h_at_half=float(D2h_m[int(0.75 * n_grid)]), v=mom(p_v, n_v), h=mom(p_h, n_h)))
    return dict(mode=mode, D2_h_bare=D2h_bare, D2_v_bare=D2v_bare, D2_h_para=D2h_para, D2_v_para=D2v_para, I4_v=Lv.I4, I4_h=Lh.I4, rows=rows)


def cmd_reduced_loop(a):
    """The loop variants of the reduced chain for the plan's realizations (post hoc, amendment 3): reduced_loop/<id>.json with the static and
    the reacting loop, read with the same peak and width readers."""
    jobs = [j for j in plan() if (a.parts is None or j["part"] in a.parts) and (a.ids is None or j["id"] in a.ids) and j["seed"] in a.seeds]
    (ROOT / "reduced_loop").mkdir(parents=True, exist_ok=True)
    for j in jobs:
        path = ROOT / "reduced_loop" / f"{j['id']}.json"
        if path.exists() and not a.fresh:
            print("exists", j["id"]); continue
        t0 = time.time()
        inst = instance_at_weff(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], peak_w_guess(j["machine"]), j["seed"])
        inst["sv_full"] = np.linalg.svd(inst["W"], compute_uv=False)
        law = landau(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"]); gg = g_grid_for(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], law)
        gg = np.round(np.arange(1 - a.span[0] * law["X_scale"], 1 + a.span[1] * law["X_scale"], a.step * law["X_scale"]), 6)
        Lh0, Lv0 = build_layers(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], np.ones(1), np.ones(1))
        w_of_g = lambda g: math.sqrt(g * (math.sqrt((1 + Lh0.D ** 2) * (1 + Lv0.D ** 2)) if j["machine"] == "probit" else 1 / (Lh0.r * Lv0.r)))
        out = dict(id=j["id"], part=j["part"], machine=j["machine"], n_v=j["n_v"], n_h=j["n_h"], beta_h=j["beta_h"], beta_v=j["beta_v"], seed=j["seed"], profile=mode_profile(inst, j["n_v"], j["n_h"]),
                   g_grid=[float(x) for x in gg], w_grid=[w_of_g(x) for x in gg], n_grid=a.grid, summary={})
        for mode in a.modes:
            t1 = time.time()
            rc = reduced_chain_loop(j["machine"], j["n_v"], j["n_h"], j["beta_h"], j["beta_v"], inst, gg, mode=mode, n_grid=a.grid, n_levels=a.levels, n_react=a.react_iters)
            out[mode] = rc; g = [x["g"] for x in rc["rows"]]
            for layer in ("v", "h"):
                for q in ("chiabs", "chi"):
                    pk = curve_peaks(g, [x[layer][q] for x in rc["rows"]]); pk["w_at_peak"] = w_of_g(pk["g_at_peak"]); out["summary"][f"{mode}_{q}_{layer}"] = pk
            s = out["summary"][f"{mode}_chiabs_v"]; sh = out["summary"][f"{mode}_chiabs_h"]
            print(f"{j['id']} loop {mode}: D2_h bare {rc['D2_h_bare']:.4f} para {rc['D2_h_para']:.4f}, D2_v bare {rc['D2_v_bare']:.4f} para {rc['D2_v_para']:.4f}; chiabs_v {s['peak']:.2f} at g {s['g_at_peak']:.4f} (w {s['w_at_peak']:.4f}) width {s['width']:.4f}; "
                  f"chiabs_h {sh['peak']:.2f} width {sh['width']:.4f} ({time.time() - t1:.0f}s)", flush=True)
        out["generated"] = utcnow(); out["seconds"] = time.time() - t0
        jdump(out, path)


if __name__ == "__main__":
    main()
